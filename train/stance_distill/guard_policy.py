#!/usr/bin/env python3
"""Wrap a TorchScript policy with a braking guard for the leg joints, all inside one stateless 1200 -> 16 TorchScript file.

    python scripts/guard_policy.py <in final.pt> <out final.pt> [--flip] [--clip 0.95 | --clip none]
                                      [--margin 0.10] [--ahead 0.05] [--gain 4] [--brake-limit clip|range]

--flip first averages the policy with its left/right mirror image (xterra_loco.mjlab.rl.plan_a_model.MirrorAveraged).
Used by scripts/export_flip_guard.py; method and results: Guide.md.

Every step, from the newest frame of the observation (joint angle and speed):
    predicted = angle + speed * ahead
    if predicted is within `margin` of a range end (or past it): the requested angle is pulled back from that end,
        request <= (end - margin) - gain * (predicted - (end - margin))        (upper end; mirrored for the lower end)
    otherwise the action is left alone. With --clip F EVERY request, braking ones too, stays inside that F range
    (--brake-limit range lets braking use the organisers' full range, the first version); it never leaves the organisers' range.
--clip F: requests are first clipped to the share F of each range (around its middle). --clip none: no fixed clip, so a
request may go past a range end while the joint is far from it. Wheels are never touched.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn


class L:
    """The organisers' joint ranges (rad), action scales and default pose (policy order: hip, thigh, calf, wheel x FL, FR, RL, RR)."""
    RANGE = {"hip": (-0.838, 0.838), "thigh": (-1.717, 2.576), "calf": (-2.80, -0.86)}
    SCALE = {"hip": 0.125, "thigh": 0.25, "calf": 0.25, "wheel": 5.0}
    DEFAULT = (0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0)
    PARTS = ("hip", "thigh", "calf", "wheel") * 4
    NO_BOUND = 1e6

# term-major history, oldest frame first: cmd 3, gyro 3, gravity 3, joint pos 16, joint vel 16, last action 16, pose 3
Q_NEWEST = 20 * 9 + 19 * 16          # first of the 16 newest joint positions (relative to default)
DQ_NEWEST = 20 * 25 + 19 * 16        # first of the 16 newest joint velocities (scaled by DQ_SCALE)
DQ_SCALE = 0.05


class Guarded(nn.Module):
    def __init__(self, inner, clip: float, margin: float, ahead: float, gain: float, brake_inside: bool = True):
        super().__init__()
        self.inner = inner
        self.margin, self.ahead, self.gain = float(margin), float(ahead), float(gain)
        lo, hi, clo, chi = [], [], [], []
        for part in L.PARTS:
            if part == "wheel":
                lo.append(0.0), hi.append(0.0), clo.append(-L.NO_BOUND), chi.append(L.NO_BOUND)
                continue
            r_lo, r_hi = L.RANGE[part]
            mid, half = 0.5 * (r_lo + r_hi), 0.5 * (r_hi - r_lo)
            lo.append(r_lo), hi.append(r_hi)
            clo.append(mid - clip * half if clip > 0 else -L.NO_BOUND)
            chi.append(mid + clip * half if clip > 0 else L.NO_BOUND)
        t = lambda v: torch.tensor(v, dtype=torch.float32)  # noqa: E731
        self.register_buffer("lo", t(lo))
        self.register_buffer("hi", t(hi))
        self.register_buffer("clip_lo", t(clo))
        self.register_buffer("clip_hi", t(chi))
        inside = brake_inside and clip > 0                # how far a braking request may go
        self.register_buffer("brake_lo", t(clo if inside else lo))
        self.register_buffer("brake_hi", t(chi if inside else hi))
        self.register_buffer("default", t(list(L.DEFAULT)))
        self.register_buffer("scale", t([L.SCALE[p] for p in L.PARTS]))
        self.register_buffer("leg", torch.tensor([p != "wheel" for p in L.PARTS]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.inner(x)
        q = x[:, 484:500] + self.default
        dq = x[:, 804:820] / 0.05
        target = self.default + self.scale * a
        target = torch.minimum(torch.maximum(target, self.clip_lo), self.clip_hi)
        ahead = q + self.ahead * dq
        edge_hi = self.hi - self.margin
        edge_lo = self.lo + self.margin
        over_hi = torch.relu(ahead - edge_hi)
        over_lo = torch.relu(edge_lo - ahead)
        cap_hi = torch.maximum(edge_hi - self.gain * over_hi, self.brake_lo)
        cap_lo = torch.minimum(edge_lo + self.gain * over_lo, self.brake_hi)
        target = torch.where(over_hi > 0, torch.minimum(target, cap_hi), target)
        target = torch.where(over_lo > 0, torch.maximum(target, cap_lo), target)
        return torch.where(self.leg, (target - self.default) / self.scale, a)


def main() -> None:
    assert Q_NEWEST == 484 and DQ_NEWEST == 804 and DQ_SCALE == 0.05      # the literals in forward()
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--clip", default="0.95")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--ahead", type=float, default=0.05)
    ap.add_argument("--gain", type=float, default=4.0)
    ap.add_argument("--brake-limit", choices=("clip", "range"), default="clip")
    a = ap.parse_args()
    clip = 0.0 if a.clip == "none" else float(a.clip)
    base = torch.jit.load(a.inp, map_location="cpu").eval()
    if a.flip:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from xterra_loco.mjlab.rl.plan_a_model import MirrorAveraged
        base = torch.jit.script(MirrorAveraged(base).eval())
    m = Guarded(base, clip, a.margin, a.ahead, a.gain, a.brake_limit == "clip").eval()
    ts = torch.jit.script(m)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ts.save(a.out)
    # checks on the saved file: shape, no state, and that it brakes
    s = torch.jit.load(a.out)
    x = torch.randn(16, 1200, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        y = s(x)
        assert tuple(y.shape) == (16, 16) and torch.equal(y, s(x)), "not a stateless 1200 -> 16 module"
        assert float((torch.cat([s(x[i:i + 1]) for i in range(16)]) - y).abs().max()) < 1e-4
        z = torch.zeros(1, 1200)
        z[0, Q_NEWEST + 2] = -1.0 - L.DEFAULT[2]        # FL knee at -1.0 rad ...
        z[0, DQ_NEWEST + 2] = 8.0 * DQ_SCALE            # ... moving at +8 rad/s towards -0.86
        ask = float(L.DEFAULT[2] + L.SCALE["calf"] * s(z)[0, 2])
        # hard check on extreme joint readings: with --brake-limit clip no leg request may leave the clip range
        w = torch.randn(4000, 1200, generator=torch.Generator().manual_seed(1)) * 3.0
        w[:, Q_NEWEST:Q_NEWEST + 16] *= 1.5
        tgt = m.default + m.scale * s(w)
        bound_lo = m.brake_lo if clip > 0 else m.lo
        bound_hi = m.brake_hi if clip > 0 else m.hi
        out = torch.maximum(bound_lo - tgt, tgt - bound_hi)[:, m.leg]
        if clip > 0:
            assert float(out.max()) < 1e-5, f"a leg request left the allowed range by {float(out.max()):.3f} rad"
    print(f"[guard] wrote {a.out} (clip {a.clip}, margin {a.margin}, ahead {a.ahead}, gain {a.gain}); knee at -1.0 rad moving "
          f"+8 rad/s -> asks {ask:.2f} rad")


if __name__ == "__main__":
    main()
