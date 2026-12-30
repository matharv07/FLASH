#!/usr/bin/env python3
"""How far is each model's action from the teacher's, on stored teacher-driven states, per kind of command?

  python retention_gap.py <buffer.pt> name=path/to/final.pt [...]

The number is the XT_BC_BUFFER loss: squared gap of the 16 actions, summed, averaged over states (lower = closer).
It compares ACTIONS on states the teacher visited; it does not show how the model drives by itself.
Use states that were NOT used in training for a fair comparison.
Commands are read from the 1200-D observation (term-major, oldest first: 20 frames of (vx, vy, wz) come first).
"""
import sys

import torch

buffer, specs = sys.argv[1], sys.argv[2:]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
data = torch.load(buffer, map_location="cpu", weights_only=True)
obs, target = data["obs"].to(device), data["teacher_action"].to(device)

cmd, oldest = obs[:, 57:60], obs[:, 0:3]
vx, vy, wz = cmd[:, 0], cmd[:, 1].abs(), cmd[:, 2].abs()
no_move = (vx.abs() < 0.1) & (vy < 0.1)
groups = {
    "all states": torch.ones_like(vx, dtype=torch.bool),
    "stand still": cmd.abs().amax(1) < 0.1,
    "slow turn in place (<=0.35)": no_move & (wz > 0.1) & (wz <= 0.35),
    "faster turn in place": no_move & (wz > 0.35),
    "sideways from near still": (vy > 0.25) & (vx.abs() < 0.1),
    "reverse": vx < -0.1,
    "forward 0.1-4 m/s": (vx >= 0.1) & (vx < 4),
    "forward 4+ m/s": vx >= 4,
    "just told to stop from 3+ m/s": (oldest[:, 0] >= 3) & (cmd.abs().amax(1) < 0.1),
}

gaps = {}
with torch.no_grad():
    for spec in specs:
        name, path = spec.split("=", 1)
        policy = torch.jit.load(path, map_location=device).eval()
        out = torch.cat([policy(x) for x in obs.split(8192)])
        gaps[name] = (out - target).pow(2).sum(dim=-1)

print(f"{len(obs):,} states from {buffer}")
print(f"{'kind of command':32s}{'states':>9s}" + "".join(f"{n:>10s}" for n in gaps))
for label, mask in groups.items():
    n = int(mask.sum())
    print(f"{label:32s}{n:9d}" + "".join(f"{(g[mask].mean().item() if n else float('nan')):10.4f}" for g in gaps.values()))
