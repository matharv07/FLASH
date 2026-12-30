#!/usr/bin/env python3
"""Generalisation test on obstacle types the policies never trained on (training used boxes, curbs, slopes, domes, field).

New corridors (flat 3 m run-up, obstacles to x = 63 m, 3 random layouts each, full corridor width):
  logs        horizontal cylinders lying across the path, 5-10 cm high, rounded (training: sharp-edged boxes)
  speedbumps  wide low half-cylinders, 5-8 cm high, smooth profile
  rocks       randomly TILTED boxes (roll / pitch up to 25 deg), 4-10 cm: sharp edges at unpredictable angles
  planks      thin tilted planks: ramp up 6-12 cm then an abrupt drop (training: step up AND down with vertical faces)
  slabs       0.9 m slabs tilted +-8 deg at random: the surface orientation under the wheels changes every metre

Each policy runs every layout at two commands (4.5 and 6.8 m/s) with the benchmark's own runner / metrics / autopilot
(dhav-bench), so the numbers are comparable with the standard benchmark. Success = the base reaches x >= 60 m without
falling. Usage: python scripts/novel_obstacle_test.py [--workers 24]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BENCH = Path("/home/vishesh/test-time-alignment/dhav-bench")
sys.path.insert(0, str(BENCH / "benchmark"))
sys.path.insert(0, str(BENCH / "scripts"))

import scenes  # noqa: E402
import runner  # noqa: E402
import _terrain_scenes as ts  # noqa: E402
from spec import load_submission  # noqa: E402
from suite import RunSpec  # noqa: E402

PAD, X1, HW = 3.0, 63.0, ts.HALF_WIDTH
GOAL_X = 60.0
FAMILIES = ("logs", "speedbumps", "rocks", "planks", "slabs")
POLICIES = {                                           # name -> exported submission folder
    "baseline 9600": REPO / "submissions_unified/model_9600",
    "VAE1 10942": REPO / "submissions_vae1/model_10942",
    "VAE2 10401": REPO / "submissions_vae2/model_10401",
}
SPEEDS = (4.5, 6.8)
SEEDS = (0, 1, 2)


def _geom(name, typ, size, pos, euler="0 0 0"):
    return (f'    <geom name="{name}" type="{typ}" size="{size}" pos="{pos}" euler="{euler}" '
            f'material="stair" contype="1" conaffinity="1"/>\n')


def build_body(family: str, seed: int) -> str:
    rng = np.random.default_rng(1000 + seed)
    out, k = [], 0
    if family == "logs":
        x = PAD + 2.0
        while x < X1:
            r, h = rng.uniform(0.05, 0.10), rng.uniform(0.05, 0.10)
            out.append(_geom(f"log_{k}", "cylinder", f"{r:.3f} {HW:.2f}", f"{x:.3f} 0 {h - r:.4f}", "90 0 0"))
            x += rng.uniform(2.5, 4.0)
            k += 1
    elif family == "speedbumps":
        x = PAD + 2.0
        while x < X1:
            h, c = rng.uniform(0.05, 0.08), 0.30
            R = (c * c + h * h) / (2 * h)
            out.append(_geom(f"bump_{k}", "cylinder", f"{R:.3f} {HW:.2f}", f"{x:.3f} 0 {h - R:.4f}", "90 0 0"))
            x += rng.uniform(2.5, 3.5)
            k += 1
    elif family == "rocks":
        for x in np.arange(PAD + 1.0, X1, 0.9):
            for y in np.arange(-HW, HW, 0.9):
                if rng.uniform() > 0.45:
                    continue
                hh, top = rng.uniform(0.05, 0.10), rng.uniform(0.04, 0.10)
                sx, sy = rng.uniform(0.08, 0.20, size=2)
                e = f"{rng.uniform(-25, 25):.1f} {rng.uniform(-25, 25):.1f} {rng.uniform(0, 180):.1f}"
                out.append(_geom(f"rock_{k}", "box", f"{sx:.3f} {sy:.3f} {hh:.3f}",
                                 f"{x + rng.uniform(-0.3, 0.3):.3f} {y + rng.uniform(-0.3, 0.3):.3f} {top - hh * 0.9:.4f}", e))
                k += 1
    elif family == "planks":
        x = PAD + 2.0
        while x < X1:
            L, h = 1.4, rng.uniform(0.06, 0.12)
            th = math.asin(h / L)
            out.append(_geom(f"plank_{k}", "box", f"{L / 2:.3f} {HW:.2f} 0.01",
                             f"{x + L / 2 * math.cos(th):.3f} 0 {h / 2 + 0.01 * math.cos(th):.4f}",
                             f"0 {-math.degrees(th):.2f} 0"))
            x += rng.uniform(3.5, 5.0)
            k += 1
    elif family == "slabs":
        for x in np.arange(PAD + 1.0, X1, 1.1):
            for y in np.arange(-HW, HW, 1.1):
                if rng.uniform() > 0.5:
                    continue
                e = f"{rng.uniform(-8, 8):.1f} {rng.uniform(-8, 8):.1f} {rng.uniform(0, 180):.1f}"
                out.append(_geom(f"slab_{k}", "box", "0.45 0.45 0.02",
                                 f"{x + rng.uniform(-0.2, 0.2):.3f} {y + rng.uniform(-0.2, 0.2):.3f} {rng.uniform(0.01, 0.03):.4f}", e))
                k += 1
    return "".join(out)


_orig_build = scenes._build


def _build(key: str) -> str:
    if key.startswith("novel_"):
        fam, _, seed = key[len("novel_"):].partition("_s")
        return ts._wrap(f"scene_bench_{key}", build_body(fam, int(seed)))
    return _orig_build(key)


scenes._build = _build


def specs() -> list[RunSpec]:
    out = []
    for fam in FAMILIES:
        for s in SEEDS:
            for v in SPEEDS:
                dur = float(math.ceil(GOAL_X / (0.6 * v) + 8.0))
                out.append(RunSpec(f"novel_{fam}_s{s}_v{v:g}", "novel", f"novel_{fam}_s{s}", (v, 0.0, 0.0), dur,
                                   autopilot=True, tags={"family": fam, "speed": v}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default=str(REPO / "reports/novel_obstacles"))
    a = ap.parse_args()
    out = Path(a.out)
    S = specs()
    allrec = {}
    for name, path in POLICIES.items():
        sub = load_submission(path, name=name.replace(" ", "_"))
        d = out / name.replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {name}: {path}", flush=True)
        allrec[name] = runner.run_all(S, sub, d, a.workers, label=name.split()[0] + " ")
    rows = []
    for name, recs in allrec.items():
        for r in recs:
            ok = (not r.get("fell")) and (r.get("x_end") or 0.0) >= GOAL_X
            rows.append(dict(policy=name, family=r["tags"]["family"], speed=r["tags"]["speed"], rid=r["rid"],
                             fell=bool(r.get("fell")), x_end=r.get("x_end"), fell_at_s=r.get("fell_at_s"),
                             stalled=bool(r.get("stalled")), peak_v=r.get("peak_v"), success=ok))
    with open(out / "novel_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "novel_runs.csv")


if __name__ == "__main__":
    main()
