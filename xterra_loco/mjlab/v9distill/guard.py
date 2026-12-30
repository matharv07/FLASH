"""Joint-limit braking guard (same law as dhav `scripts/hw/guard_policy.py`, RUNS.md 21): requests clipped to 95 % of each leg
joint range; when the joint is predicted (angle + speed x 0.05 s) within 0.10 rad of an end, the request is pulled away from it,
gain 4, braking kept inside the 95 % range. Wheels untouched. Used on actions in training and inside the exported file."""
from __future__ import annotations

import torch
import torch.nn as nn

RANGE = {"hip": (-0.838, 0.838), "thigh": (-1.717, 2.576), "calf": (-2.80, -0.86)}
SCALE = {"hip": 0.125, "thigh": 0.25, "calf": 0.25, "wheel": 5.0}
DEFAULT = (0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0)
PARTS = ("hip", "thigh", "calf", "wheel") * 4
CLIP, MARGIN, AHEAD, GAIN = 0.95, 0.10, 0.05, 4.0


class Guard(nn.Module):
    def __init__(self):
        super().__init__()
        lo, hi, clo, chi = [], [], [], []
        for part in PARTS:
            if part == "wheel":
                lo.append(0.0), hi.append(0.0), clo.append(-1e6), chi.append(1e6)
                continue
            a, b = RANGE[part]
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            lo.append(a), hi.append(b), clo.append(mid - CLIP * half), chi.append(mid + CLIP * half)
        t = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
        self.register_buffer("lo", t(lo))
        self.register_buffer("hi", t(hi))
        self.register_buffer("clip_lo", t(clo))
        self.register_buffer("clip_hi", t(chi))
        self.register_buffer("default", t(list(DEFAULT)))
        self.register_buffer("scale", t([SCALE[p] for p in PARTS]))
        self.register_buffer("leg", torch.tensor([p != "wheel" for p in PARTS]))

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """x: raw actor observation [B, 1200] (term-major, newest joint pos at 484, newest joint vel x 0.05 at 804)."""
        q = x[:, 484:500] + self.default
        dq = x[:, 804:820] / 0.05
        target = torch.minimum(torch.maximum(self.default + self.scale * a, self.clip_lo), self.clip_hi)
        ahead = q + 0.05 * dq
        edge_hi = self.hi - 0.10
        edge_lo = self.lo + 0.10
        over_hi = torch.relu(ahead - edge_hi)
        over_lo = torch.relu(edge_lo - ahead)
        cap_hi = torch.maximum(edge_hi - 4.0 * over_hi, self.clip_lo)
        cap_lo = torch.minimum(edge_lo + 4.0 * over_lo, self.clip_hi)
        target = torch.where(over_hi > 0, torch.minimum(target, cap_hi), target)
        target = torch.where(over_lo > 0, torch.maximum(target, cap_lo), target)
        return torch.where(self.leg, (target - self.default) / self.scale, a)
