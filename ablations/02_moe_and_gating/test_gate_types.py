#!/usr/bin/env python3
"""Checks of the gating options (CPU). Run from the repo root:

    python scripts/test_gate_types.py [--teacher-weights m1800_final_weights.pt --teacher-dir DIR]

1. softmax (default) is unchanged: same state-dict keys as before, no temperature in the checkpoint.
2. cos_temp: the schedule goes tau_start -> tau_end (cosine), is monotonic, and stays at tau_end afterwards.
3. Stage hand-off: tau and the update counter come back from a saved state dict (the chain loads it strictly).
4. Export: TorchScript output equals the training net's output, for each gate type, and a cos_temp checkpoint
   can NOT be rebuilt silently as a softmax policy (agent.yaml without gate_type fails loudly).
5. cos_temp changes the gate (sharper as tau falls) and its balance loss is the L2 form.
6. Optional: the m1800 checkpoint exported with this code gives the same output as its own final.pt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from export_plan_a_final import build  # noqa: E402
from xterra_loco.mjlab.rl.gate_regime import regime_gate_loss, regime_labels  # noqa: E402
from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanAActorModel, PlanANet  # noqa: E402

OBS = 20 * sum(DHAV1W_TERM_DIMS)


def make(gate_type: str, seed: int = 0, **kw) -> PlanANet:
    torch.manual_seed(seed)
    net = PlanANet(OBS, 16, DHAV1W_TERM_DIMS, encoder_type="fd_mlp", has_estimator=True, gate_type=gate_type, **kw)
    with torch.no_grad():                                   # a non-uniform gate, so the temperature matters
        last = [m for m in net.gate.modules() if isinstance(m, torch.nn.Linear)][-1]
        last.weight.normal_(0, 0.5)
    return net.eval()


def ckpt_of(net: PlanANet) -> dict:
    return {"actor_state_dict": {f"mlp.{k}": v.clone() for k, v in net.state_dict().items()}}


def acfg_of(gate_type: str | None) -> dict:
    cfg = {"encoder_type": "fd_mlp", "has_estimator": True, "obs_normalization": False}
    if gate_type is not None:
        cfg["gate_type"] = gate_type
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-weights", type=Path)
    ap.add_argument("--teacher-dir", type=Path, help="folder with m1800's agent.yaml, deploy.yaml and final.pt")
    a = ap.parse_args()
    x = torch.randn(256, OBS)

    soft, cos = make("softmax"), make("cos_temp")
    keys_soft, keys_cos = set(soft.state_dict()), set(cos.state_dict())
    assert not any(k.startswith("gate_tau") or k == "gate_updates" for k in keys_soft)
    assert keys_cos - keys_soft == {"gate_tau", "gate_updates"} and not keys_soft - keys_cos
    assert make("regime").state_dict().keys() == soft.state_dict().keys()
    print("ok 1  softmax checkpoint keys unchanged; cos_temp adds only gate_tau, gate_updates")

    taus = [float(cos.gate_tau)]
    for _ in range(2000):
        cos.gate_schedule_step()
        taus.append(float(cos.gate_tau))
    assert abs(taus[0] - 1.0) < 1e-6 and abs(taus[750] - 0.625) < 1e-5 and abs(taus[1500] - 0.25) < 1e-6
    assert abs(taus[-1] - 0.25) < 1e-6 and all(b <= c + 1e-7 for c, b in zip(taus, taus[1:]))
    soft.gate_schedule_step()
    assert float(soft.gate_tau) == 1.0 and int(soft.gate_updates) == 0
    print(f"ok 2  tau: start {taus[0]:.3f}, after 750 {taus[750]:.3f}, after 1500 {taus[1500]:.3f}, after 2000 {taus[-1]:.3f}")

    half = make("cos_temp")
    for _ in range(600):
        half.gate_schedule_step()
    nxt = make("cos_temp", seed=1)
    nxt.load_state_dict(half.state_dict(), strict=True)         # what the next stage's warm start does
    assert int(nxt.gate_updates) == 600 and abs(float(nxt.gate_tau) - float(half.gate_tau)) < 1e-7
    nxt.gate_schedule_step()
    assert int(nxt.gate_updates) == 601 and float(nxt.gate_tau) < float(half.gate_tau)
    print(f"ok 3  hand-off keeps tau {float(half.gate_tau):.4f} and counter 600; the schedule continues from there")

    for kind in ("softmax", "cos_temp", "regime"):
        net = make(kind)
        for _ in range(900):
            net.gate_schedule_step()
        exported = torch.jit.script(build(ckpt_of(net), acfg_of(kind)))
        with torch.no_grad():
            gap = (exported(x) - net(x)).abs().max().item()
        assert gap < 1e-5, (kind, gap)
        print(f"ok 4  {kind:8s} TorchScript export = training net (largest gap {gap:.1e})")
    for bad in (None, "softmax"):
        try:
            build(ckpt_of(make("cos_temp")), acfg_of(bad))
        except (ValueError, RuntimeError):
            continue
        raise AssertionError(f"a cos_temp checkpoint was rebuilt with gate_type={bad!r} without an error")
    print("ok 4  a cos_temp checkpoint cannot be rebuilt as a softmax policy without an error")

    net = make("cos_temp")
    def gate(n, inp):
        h, fr = n.encode(inp)
        return n.heads(h, fr[:, -1], raw_x=inp, frames=fr)[1]
    with torch.no_grad():
        w1 = gate(net, x)
        net.gate_tau.fill_(0.25)
        w2 = gate(net, x)
    ent = lambda w: -(w.clamp_min(1e-9).log() * w).sum(-1).mean().item()
    assert ent(w2) < ent(w1) and torch.allclose(w2.sum(-1), torch.ones(len(x)))
    class Probe:                                             # gate_losses only reads these two attributes
        pass
    probe = Probe()
    probe.last_gate, probe.mlp = w2, net
    bal, _ = PlanAActorModel.gate_losses(probe)
    assert abs(bal.item() - ((w2.mean(0) - 1 / 3) ** 2).sum().item()) < 1e-7
    probe.mlp = make("softmax")
    kl, _ = PlanAActorModel.gate_losses(probe)
    p = w2.mean(0)
    assert abs(kl.item() - (p * (p * 3).log()).sum().item()) < 1e-7
    print(f"ok 5  lower tau is sharper (mean gate entropy {ent(w1):.3f} -> {ent(w2):.3f}); L2 balance for cos_temp, KL otherwise")

    flat = torch.tensor([True, True, True, True, False, False])
    cmd = torch.tensor([0.0, 5.0, 5.0, -2.0, 0.0, 5.0])
    vel = torch.tensor([0.0, 0.0, 3.0, -2.0, 0.0, 3.0])        # 2nd: sprint asked from standstill, policy is shown 2 m/s
    assert regime_labels(flat, cmd, vel).tolist() == [0, 0, 1, 0, 2, 2]
    good = torch.tensor([[0.85, 0.075, 0.075], [0.075, 0.85, 0.075]])
    lab = torch.tensor([0, 1])
    assert regime_gate_loss(good, lab) < regime_gate_loss(torch.full((2, 3), 1 / 3), lab) < regime_gate_loss(good.flip(0), lab)
    w = torch.full((4, 3), 1 / 3, requires_grad=True)
    regime_gate_loss(w, torch.tensor([2, 2, 0, 1])).backward()
    assert w.grad[0, 2] < w.grad[0, 0] and w.grad[2, 0] < w.grad[2, 2]   # descent raises the labelled expert's weight
    # a regime that is absent: its expert is neither pushed down nor up (a normalised-weights gate: scale-free in it)
    logits = torch.randn(512, 3, requires_grad=True)
    lab = torch.randint(0, 2, (512,)) * 2                       # only flat-slow (0) and rough (2), never sprint (1)
    regime_gate_loss(torch.softmax(logits, -1), lab).backward()
    assert logits.grad[:, 1].abs().max() < 1e-7 and logits.grad[:, [0, 2]].abs().max() > 1e-5
    rare = torch.zeros(1000, dtype=torch.long)
    rare[:5] = 1                                                # 0.5 % sprint is below MIN_SHARE, 0 % rough
    assert regime_gate_loss(torch.softmax(torch.randn(1000, 3), -1), rare).item() == 0.0
    print("ok 6a regime labels (flat slow / flat sprint / rough, command as the policy is shown it) and loss direction")

    if a.teacher_weights and a.teacher_dir:
        ck = torch.load(a.teacher_weights, map_location="cpu", weights_only=False)
        actor = yaml.unsafe_load(open(a.teacher_dir / "agent.yaml"))["actor"]
        deploy = yaml.safe_load(open(a.teacher_dir / "deploy.yaml"))
        mine = torch.jit.script(build(ck, dict(actor), deploy))
        theirs = torch.jit.load(str(a.teacher_dir / "final.pt"), map_location="cpu").eval()
        torch.manual_seed(1)
        obs = torch.randn(512, OBS)
        with torch.no_grad():
            gap = (mine(obs) - theirs(obs)).abs().max().item()
        assert gap < 1e-4, gap
        print(f"ok 6  m1800 rebuilt with this code = m1800's own final.pt (largest gap {gap:.1e})")
    print("ALL GATE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
