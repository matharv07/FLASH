#!/usr/bin/env python3
"""Export a checkpoint to one stateless TorchScript (1200 -> 16): SWAQ speed estimate -> ACS window on the forward command ->
network (3 experts); with --guard, the joint-limit guard is added on top as an extra safety plug-in. Writes final.pt, final_weights.pt, deploy.yaml (the run's, without leg position
clips: the guard keeps every request inside 95 % of the joint ranges, and the organisers' sample has no leg clips) and
agent.yaml.

    python scripts/v9distill/export.py <run>/model_N.pt <out folder> [--guard]
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402


def build(ckpt: str, guard: bool = False) -> nn.Module:
    from rsl_rl.modules import MLP, EmpiricalNormalization
    from xterra_loco.mjlab.rl.action_filter import ButterworthActionFilter, apply_cmd_window
    from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanANet
    from xterra_loco.mjlab.v9distill.guard import Guard

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    sub = lambda p: {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}  # noqa: E731
    net = PlanANet(1200, 16, DHAV1W_TERM_DIMS, encoder_type="fd_mlp", encoder_hidden_dims=(512, 256), latent_dim=64,
                   num_experts=3, expert_hidden_dims=(256, 128), gate_hidden_dims=(64, 32), activation="elu")
    net.load_state_dict(sub("mlp."), strict=True)
    norm = EmpiricalNormalization(1200)
    norm.load_state_dict(sub("obs_normalizer."))
    dsd = sub("decoder.")
    recon_dim = dsd[max((k for k in dsd if k.endswith("weight")), key=lambda k: int(k.split(".")[0]))].shape[0]
    decoder = MLP(64, recon_dim, [128, 128], "elu")
    decoder.load_state_dict(dsd, strict=True)
    rn = sub("recon_normalizer.")

    # tuning runs with a residual head (algo.DistillActor): kind from its output width, scale stored in the checkpoint
    rsd = sub("resid.")
    kind, resid, scale = 0, nn.Identity(), 0.0
    if rsd:
        n_out = rsd[max((k for k in rsd if k.endswith("weight")), key=lambda k: int(k.split(".")[0]))].shape[0]
        kind, resid = {16: 1, 60: 2, 64: 3}[n_out], MLP(64 + 4 * 60, n_out, [256, 128], "elu")
        resid.load_state_dict(rsd, strict=True)
        scale = float(sd["resid_scale"])

    class NoGuard(nn.Module):
        def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            return a

    plug = Guard() if guard else NoGuard()

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.net, self.decoder, self.guard = norm, net, decoder, plug
            self.resid, self.resid_kind, self.resid_scale = resid, kind, scale      # 0 none, 1 action, 2 observation, 3 latent
            self.register_buffer("frame_index", net.frame_index.reshape(-1).clone())
            self.acs = float(os.environ.get("V9D_ACS_DELTA", "2.0"))    # same default as algo.DistillActor
            self.acs_from = float(os.environ.get("V9D_ACS_FROM", "0"))  # > 0: ACS only above this estimated speed
            # action EMA (the repo's earlier ActionEMA): a_t = (1 - b) pi + b a_{t-1}, a_{t-1} = newest last_action frame
            legs, wheels = float(os.environ.get("V9D_EMA_LEGS", "0")), float(os.environ.get("V9D_EMA_WHEELS", "0"))
            self.register_buffer("ema", torch.tensor([wheels if i % 4 == 3 else legs for i in range(16)]))
            # v9's in-network action filter (2-pole Butterworth at V9D_BW_HZ, 0 = off), on all actions or the wheels only
            self.bw = ButterworthActionFilter(float(os.environ.get("V9D_BW_HZ", "0")), 0.02, DHAV1W_TERM_DIMS, 20)
            soft = float(os.environ.get("V9D_SOFT_CLIP", "0"))       # v9's soft bound, from the run's own deploy.yaml
            if soft > 0:
                from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
                self.bw.set_soft_bounds(*soft_bounds_from_deploy(yaml.safe_load((Path(ckpt).parent / "params/deploy.yaml").read_text())), soft)
            part = os.environ.get("V9D_BW_PART", "all")
            assert part in ("all", "wheels")
            self.register_buffer("bw_on", torch.tensor([part == "all" or i % 4 == 3 for i in range(16)]))
            self.register_buffer("v_mean", rn["_mean"][:, 0:1].clone())
            self.register_buffer("v_std", rn["_std"][:, 0:1].clone() + 1e-2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, _ = self.net.encode(self.norm(x))
            v = self.decoder(h)[:, 0:1] * self.v_std + self.v_mean
            xw = apply_cmd_window(x, v, self.acs, 60)
            if self.acs_from > 0.0:                      # launch with the full command, window it only once moving
                xw = torch.where(v.abs() > self.acs_from, xw, x)
            z = self.norm(xw)
            if self.resid_kind == 0:
                a = self.net(z)
            else:
                hz, frames = self.net.encode(z)
                r = self.resid_scale * torch.tanh(self.resid(torch.cat([hz, frames[:, -4:].flatten(1)], dim=-1)))
                if self.resid_kind == 1:
                    a = self.net(z) + r
                elif self.resid_kind == 3:
                    a, _ = self.net.heads(hz + r, frames[:, -1], z, frames)
                else:
                    y = z.clone()
                    y[:, self.frame_index] = (frames + r[:, None, :]).flatten(1)
                    a = self.net(y)
            a = torch.where(self.bw_on, self.bw(a, x), a)           # filter first (identity when V9D_BW_HZ is 0), as in v9 ...
            a = self.guard(x, a)                                    # ... then the optional guard
            return (1.0 - self.ema) * a + self.ema * x[:, 1124:1140]

    from rsl_rl.modules import EmpiricalNormalization as E

    assert abs(E(1).eps - 1e-2) < 1e-12, "recon normaliser eps changed: update v_std"
    m = Deploy().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main() -> None:
    ck, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    use_guard = "--guard" in sys.argv[3:]
    m = build(str(ck), use_guard)
    ts = torch.jit.script(m)
    x = torch.randn(32, 1200, generator=torch.Generator().manual_seed(0)) * 2.0
    with torch.no_grad():
        err = float((ts(x) - m(x)).abs().max())
        one = float((torch.cat([ts(x[i:i + 1]) for i in range(32)]) - ts(x)).abs().max())
        outside = 0.0
        if use_guard:
            tgt = m.guard.default + m.guard.scale * ts(x * 2)
            outside = float(torch.maximum(m.guard.clip_lo - tgt, tgt - m.guard.clip_hi)[:, m.guard.leg].max())
    assert err < 1e-5 and one < 1e-3 and outside < 1e-5 and tuple(ts(x[:1]).shape) == (1, 16), (err, one, outside)
    ts.save(str(out / "final.pt"))
    shutil.copy2(ck, out / "final_weights.pt")
    dep = yaml.unsafe_load((ck.parent / "params/deploy.yaml").read_text())
    for term in dep["actions"].values():
        if term["kind"] == "position":
            term["clip"] = None
    (out / "deploy.yaml").write_text(yaml.dump(dep, sort_keys=False))
    shutil.copy2(ck.parent / "params/agent.yaml", out / "agent.yaml")
    print(f"[export] {out}: scripted = eager {err:.1e}, single = batch {one:.1e}, guard {'ON (leg requests within 95 %)' if use_guard else 'off'}; "
          f"top command {dep['twist_command']['lin_vel_x'][1]}")


if __name__ == "__main__":
    main()
