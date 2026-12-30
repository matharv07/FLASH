#!/usr/bin/env python3
"""Offline checks of the policy networks on recorded situations. No simulator, nothing is changed or trained.

  PYTHONPATH=<xterra repo> python tools/arch_probe.py --obs sample.pt --v9 <folder: final.pt, deploy.yaml, agent.yaml>
      --v9-weights model_999.pt name=final.pt [...]

--obs is a [N, 1200] tensor of observations (here: states v9 visited while driving, so every model is probed on v9's
states, not its own). "Action change" is the squared difference between two sets of 16 actions, summed over the joints
and averaged over states: the same measure as the copy error in the distillation runs.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml
from tensordict import TensorDict

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--obs", type=Path, required=True)
p.add_argument("--v9", type=Path, required=True)
p.add_argument("--v9-weights", type=Path, required=True)
p.add_argument("models", nargs="*")
a = p.parse_args()
torch.set_num_threads(4)

from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy  # noqa: E402
from xterra_loco.mjlab.rl.plan_a_model import PlanAActorModel, dhav1w_mirror_maps  # noqa: E402

x = torch.load(a.obs, map_location="cpu", weights_only=True).float()
deploy = yaml.safe_load((a.v9 / "deploy.yaml").read_text())
cfg = yaml.full_load((a.v9 / "agent.yaml").read_text())["actor"]
v9_jit = torch.jit.load(str(a.v9 / "final.pt"), map_location="cpu").eval()


def gap(u, v):
    return (u - v).pow(2).sum(-1).mean().item()


@torch.no_grad()
def run(model, obs):
    return torch.cat([model(b) for b in obs.split(2048)])


# ---- rebuild v9 so its parts can be inspected, and prove it is the same network
obs_td = TensorDict({"actor": x[:8]}, batch_size=[8])
v9 = PlanAActorModel(obs_td, {"actor": ["actor"]}, "actor", 16, **{k: v for k, v in cfg.items() if k != "class_name"})
v9.action_filter.set_soft_bounds(*soft_bounds_from_deploy(deploy), float(cfg["action_soft_clip"]))
state = torch.load(a.v9_weights, map_location="cpu", weights_only=False)["actor_state_dict"]
missing, _ = v9.load_state_dict(state, strict=False)
assert not [k for k in missing if k.startswith(("mlp.", "obs_normalizer."))], missing
v9.eval()
y9 = run(v9_jit, x)
with torch.no_grad():
    mine = torch.cat([v9(TensorDict({"actor": b}, batch_size=[len(b)])) for b in x.split(2048)])
print(f"states: {len(x)} | rebuilt v9 vs final.pt, largest difference: {(mine - y9).abs().max().item():.1e}")

# ---- 1. the three experts
with torch.no_grad():
    z = v9.obs_normalizer(x)
    h, frames = v9.mlp.encode(z)
    head = torch.cat([h, frames[:, -1]], -1)
    est = v9.mlp.estimator(z)
    w = torch.softmax(v9.mlp.gate(head) + v9.mlp.est_to_gate(est), -1)
    outs = [e(head) for e in v9.mlp.experts]
    outs[2] = outs[2] + v9.mlp.est_to_e3(est)
    outs = torch.stack(outs, -1)

    def finish(weights, o=outs):
        return v9.action_filter((o * weights.unsqueeze(1)).sum(-1), x)

    assert gap(finish(w), y9) < 1e-6
    ent = -(w.clamp(min=1e-9).log() * w).sum(-1) / torch.log(torch.tensor(3.0))
    cmd = x[:, 57:60]
    vx, vy, wz = cmd[:, 0], cmd[:, 1].abs(), cmd[:, 2].abs()
    groups = {"all": torch.ones(len(x), dtype=bool), "stand": cmd.abs().amax(1) < 0.1, "reverse": vx < -0.1,
              "forward 0.1-2": (vx > 0.1) & (vx <= 2), "forward 2-4": (vx > 2) & (vx <= 4), "forward 4+": vx > 4,
              "sideways": vy > 0.1, "turn in place": (vx.abs() < 0.1) & (vy < 0.1) & (wz > 0.1)}
    print("\n[experts] mean weight of expert 1 / 2 / 3, share of states where one expert has > 90 %, mixing (1 = equal thirds)")
    for name, m in groups.items():
        if m.sum() == 0:
            continue
        print(f"  {name:14s} n={int(m.sum()):5d}  " + " / ".join(f"{v:.2f}" for v in w[m].mean(0))
              + f"   one > 90 %: {100 * (w[m].max(1).values > 0.9).float().mean():4.1f} %   mixing {ent[m].mean():.2f}")
    print(f"  action change if the weights are frozen at their average (no switching): {gap(finish(w.mean(0).expand_as(w)), y9):.4f}")
    for k in range(3):
        one = torch.zeros_like(w)
        one[:, k] = 1
        print(f"  action change if only expert {k + 1} is used: {gap(finish(one), y9):.4f}")

    # ---- 2. the estimator
    w0 = torch.softmax(v9.mlp.gate(head), -1)
    o0 = torch.stack([e(head) for e in v9.mlp.experts], -1)
    print(f"\n[estimator] action change if v9's estimator is disconnected (gate and expert 3): {gap(finish(w0, o0), y9):.4f}")

# ---- the other models
models = {"v9": v9_jit}
for item in a.models:
    name, path = item.split("=", 1)
    models[name] = torch.jit.load(path, map_location="cpu").eval()
out = {n: run(m, x) for n, m in models.items()}
print("\n[scale] action change against v9: " + ", ".join(f"{n} {gap(y, y9):.3f}" for n, y in out.items() if n != "v9"))

# ---- 3. left/right symmetry
op, osign, ap, asign = dhav1w_mirror_maps()
xm = x[:, op] * osign
assert torch.allclose(xm[:, op] * osign, x)
print("\n[symmetry] action change between the policy and its mirror image (0 = treats left and right the same)")
for n, m in models.items():
    ym = run(m, xm)[:, ap] * asign
    print(f"  {n:22s} {gap(out[n], ym):.4f}")

# ---- 4. leg targets outside the joint range
rng = {"hip": (-0.838, 0.838), "thigh": (-1.717, 2.576), "calf": (-2.80, -0.86)}
order = deploy["action_joint_order"]
dflt = dict(zip(deploy["joint_names"], deploy["default_joint_pos"]))
scale = {}
for g in deploy["actions"].values():
    for j, s in zip(g["joint_names"], g["scale"]):
        scale[j] = s
legs = [(i, j, j.split("_")[1]) for i, j in enumerate(order) if j.split("_")[1] in rng]
print("\n[joint range] % of states where the policy asks for a leg angle outside the joint range")
for n in models:
    bad = {k: torch.zeros(len(x), dtype=bool) for k in rng}
    worst = {k: 0.0 for k in rng}
    for i, j, part in legs:
        target = dflt[j] + scale[j] * out[n][:, i]
        over = torch.maximum(rng[part][0] - target, target - rng[part][1])
        bad[part] |= over > 1e-4
        worst[part] = max(worst[part], over.max().item())
    anyb = bad["hip"] | bad["thigh"] | bad["calf"]
    print(f"  {n:22s} any {100 * anyb.float().mean():5.1f} %  (hip {100 * bad['hip'].float().mean():.1f}, "
          f"thigh {100 * bad['thigh'].float().mean():.1f}, knee {100 * bad['calf'].float().mean():.1f}); furthest [rad]: "
          f"hip {worst['hip']:.3f}, thigh {worst['thigh']:.3f}, knee {worst['calf']:.3f}")

# ---- 5. how much of the 0.4 s history changes the action
dims, hist = (3, 3, 3, 16, 16, 16, 3), 20


def keep_newest(obs, keep):
    y, off = obs.clone(), 0
    for d in dims:
        block = y[:, off:off + hist * d].view(len(y), hist, d)
        block[:, :hist - keep] = block[:, hist - keep:hist - keep + 1]
        off += hist * d
    return y


print("\n[history] action change when frames older than the newest N are replaced by the oldest kept frame")
for n, m in models.items():
    if n.startswith("guard"):
        continue
    print(f"  {n:22s} " + "   ".join(f"N={k}: {gap(run(m, keep_newest(x, k)), out[n]):.3f}" for k in (3, 5, 10, 15)))
