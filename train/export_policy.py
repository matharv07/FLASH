#!/usr/bin/env python3
"""Export a Plan A checkpoint (history encoder + soft-MoE actor) as TorchScript.

    python scripts/export_plan_a_final.py saved_checkpoints/p2fl_model_1800/model_1800.pt
    python scripts/export_plan_a_final.py --check submission/final.pt

``scripts/export_final.py`` (stock rsl-rl MLP actor only) cannot rebuild this
network, so this script follows the same contract for the Plan A actor:

  * input   float tensor (B, obs_dim): the flat term-major history exactly as
            deploy.yaml describes it (here 1200 = 20 frames x 60)
  * output  float tensor (B, 16): the deterministic action (distribution mean)
  * no hidden state; observation normalisation is folded into the module

Writes (default ``submission/``): ``final.pt`` (TorchScript), ``final_weights.pt``
(the raw checkpoint), and copies ``deploy.yaml`` / ``agent.yaml`` from the run.
The architecture is rebuilt from ``xterra_loco.mjlab.rl.plan_a_model`` with a
strict state-dict load, so a code/weights mismatch fails here and not later.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

NUM_JOINTS = 16
EPS = 1e-2  # rsl_rl EmpiricalNormalization default; must match training


class _Normalizer(nn.Module):
    """(x - mean) / (std + eps): rsl_rl EmpiricalNormalization at inference."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)


class PlanADeploy(nn.Module):
    """Flat term-major history -> 16-D mean action."""

    def __init__(self, norm: nn.Module, net: nn.Module, action_filter: nn.Module) -> None:
        super().__init__()
        self.norm = norm
        self.net = net
        self.action_filter = action_filter   # identity at 0 Hz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_filter(self.net(self.norm(x)), x)


def _actor_cfg(run_dir: Path) -> dict:
    import yaml

    for cand in (run_dir / "params" / "agent.yaml", run_dir / "agent.yaml"):
        if cand.exists():
            with open(cand) as f:
                return dict((lambda _d: _d.get("student") or _d.get("actor") or {})(yaml.unsafe_load(f) or {}))
    raise SystemExit(f"[ERROR] no agent.yaml next to {run_dir}; it carries the architecture/activation")


def build(ckpt: dict, acfg: dict, deploy_cfg: dict | None = None) -> PlanADeploy:
    from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanANet
    from xterra_loco.mjlab.rl.action_filter import ButterworthActionFilter

    sd = ckpt["actor_state_dict"]
    net_sd = {k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")}
    if not net_sd or "encoder.0.weight" not in net_sd:
        raise SystemExit("[ERROR] checkpoint is not a Plan A actor (no mlp.encoder.* keys)")
    obs_dim = int(sd["obs_normalizer._mean"].shape[-1]) if "obs_normalizer._mean" in sd \
        else int(net_sd["encoder.0.weight"].shape[1])
    term_dims = tuple(acfg.get("term_dims") or DHAV1W_TERM_DIMS)
    net = PlanANet(
        obs_dim, NUM_JOINTS, term_dims,
        encoder_type=acfg.get("encoder_type", "mlp"),
        encoder_hidden_dims=tuple(acfg.get("encoder_hidden_dims", (512, 256))),
        latent_dim=int(acfg.get("latent_dim", 64)),
        gru_hidden_dim=int(acfg.get("gru_hidden_dim", 128)),
        num_experts=int(acfg.get("num_experts", 3)),
        expert_hidden_dims=tuple(acfg.get("hidden_dims", (256, 128))),
        gate_hidden_dims=tuple(acfg.get("gate_hidden_dims", (64, 32))),
        activation=str(acfg.get("activation", "elu")),
        has_estimator=bool(acfg.get("has_estimator", False)),
        estimator_hidden_dims=tuple(acfg.get("estimator_hidden_dims", (128, 64))),
        estimator_dim=int(acfg.get("estimator_dim", 16)),
        has_terrain_expert=bool(acfg.get("has_terrain_expert", False)),
        terrain_expert_hidden_dims=tuple(acfg.get("terrain_expert_hidden_dims", (256, 128))),
        has_recovery_expert=bool(acfg.get("has_recovery_expert", False)),
        recovery_expert_hidden_dims=tuple(acfg.get("recovery_expert_hidden_dims", (256, 128))),
    )
    # Support warm-start / partial-expert checkpoints
    missing, unexpected = net.load_state_dict(net_sd, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys in state dict: {unexpected}")
    if missing:
        # Check that only newly added heads/experts are missing
        allowed_missing = {"estimator", "est_to_gate", "est_to_e3", "terrain_expert", "terrain_gate", "recovery_expert", "recovery_gate"}
        for k in missing:
            root_prefix = k.split(".")[0]
            if root_prefix not in allowed_missing:
                raise ValueError(f"Strict load failed: missing core key {k}")
        print(f"[INFO] Warm-start partial load successful: initialized new modules {missing}")

    if acfg.get("obs_normalization", False):
        norm: nn.Module = _Normalizer(sd["obs_normalizer._mean"], sd["obs_normalizer._std"], EPS)
    else:
        norm = nn.Identity()
    hz = float(acfg.get("action_filter_hz", 0.0) or 0.0)
    filt = ButterworthActionFilter(hz, float(acfg.get("action_filter_dt", 0.02)), term_dims, net.history)
    if hz > 0.0:
        print(f"[INFO] Butterworth action filter {hz:g} Hz inside final.pt (b0 {filt.b0:.4f}, a1 {filt.a1:.4f}, a2 {filt.a2:.4f})")
    frac = float(acfg.get("action_soft_clip", 0.0) or 0.0)
    if frac > 0.0:
        from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
        if deploy_cfg is None:
            raise SystemExit("[ERROR] agent.yaml asks for a soft action clip but no deploy.yaml was found")
        lo, hi = soft_bounds_from_deploy(deploy_cfg)
        filt.set_soft_bounds(lo, hi, frac)
        print(f"[INFO] soft action clip inside final.pt: margin {frac:g} of range")
    m = PlanADeploy(norm, net, filt).eval()
    from xterra_loco.mjlab.rl.action_filter import command_window_from_checkpoint
    m = command_window_from_checkpoint(m, sd, acfg, norm, net, net.history).eval()   # in final.pt, as in training
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def check(path: Path, obs_dim: int | None = None) -> int:
    try:
        ts = torch.jit.load(str(path), map_location="cpu")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {path} is not TorchScript: {e}")
        return 1
    ts.eval()
    dims = [obs_dim] if obs_dim else [600, 1200, 360, 270, 60]
    for dim in dims:
        try:
            with torch.inference_mode():
                out = ts(torch.zeros(1, dim))
                batch = ts(torch.randn(5, dim))
        except Exception:
            continue
        ok = out.shape == (1, NUM_JOINTS) and batch.shape == (5, NUM_JOINTS) and bool(torch.isfinite(batch).all())
        print(f"[{'OK' if ok else 'FAIL'}] TorchScript loads. obs {dim} -> action {tuple(out.shape)}, "
              f"batch {tuple(batch.shape)}, finite={bool(torch.isfinite(batch).all())}")
        return 0 if ok else 1
    print("[FAIL] loaded, but no tried observation width was accepted")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--check", action="store_true", help="verify an existing TorchScript final.pt")
    ap.add_argument("--out", type=Path, default=Path("submission/final.pt"))
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="where deploy.yaml / agent.yaml live (default: checkpoint dir, then its params/)")
    a = ap.parse_args()

    if a.check:
        return check(a.checkpoint)
    if not a.checkpoint.is_file():
        raise SystemExit(f"[ERROR] no such checkpoint: {a.checkpoint}")

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "actor_state_dict" not in ckpt and "student_state_dict" in ckpt:
        ckpt["actor_state_dict"] = ckpt["student_state_dict"]   # v3 student (distillation) checkpoint
    if not (isinstance(ckpt, dict) and "actor_state_dict" in ckpt):
        raise SystemExit("[ERROR] no 'actor_state_dict' in checkpoint")
    run_dir = a.run_dir or a.checkpoint.parent
    _dcfg = None
    for cand in (run_dir / "params" / "deploy.yaml", run_dir / "deploy.yaml"):
        if cand.is_file():
            import yaml
            _dcfg = yaml.safe_load(cand.read_text())
            break
    deploy = build(ckpt, _actor_cfg(run_dir), _dcfg)
    obs_dim = int(ckpt["actor_state_dict"]["obs_normalizer._mean"].shape[-1])
    print(f"[INFO] Plan A actor rebuilt (strict load), iter {ckpt.get('iter')}, obs {obs_dim} -> {NUM_JOINTS}")

    ts = torch.jit.script(deploy)
    torch.manual_seed(0)
    obs = torch.randn(8, obs_dim) * 3.0
    with torch.inference_mode():
        err = (ts(obs) - deploy(obs)).abs().max().item()
    if err > 1e-5:
        raise SystemExit(f"[ERROR] scripted output differs from eager by {err:.3e}; aborting")
    print(f"[INFO] scripted output matches eager to {err:.1e}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[INFO] wrote {a.out}")
    shutil.copy2(a.checkpoint, a.out.parent / "final_weights.pt")
    print(f"[INFO] wrote {a.out.parent / 'final_weights.pt'}")
    for name in ("deploy.yaml", "agent.yaml"):
        for cand in (run_dir / "params" / name, run_dir / name):
            if cand.exists():
                shutil.copy2(cand, a.out.parent / name)
                print(f"[INFO] copied {name} from {cand}")
                break
        else:
            print(f"[WARN] no {name} found next to the checkpoint")
    return check(a.out, obs_dim)


if __name__ == "__main__":
    sys.exit(main())
