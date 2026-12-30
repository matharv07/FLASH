#!/usr/bin/env python3
"""Motor-limit audit: run a flat dash per checkpoint and report limit usage + speed.

usage: XT_ENCODER_TYPE=mlp PYTORCH_JIT=0 python scripts/audit_motor_limits.py CKPT [CKPT ...] [--cmd 6.0]

Limits follow XT_MOTOR_CURVE (motor_model.limits_for; default hardware): repo law hip/thigh 19.03 rad/s & 40 N.m, calf 9.516 & 80;
hardware (v3) hip/thigh 24.3 rad/s & 38.7 N.m, calf 12.15 & 77.4; wheel 45 rad/s no-load (40 usable) & 14 N.m. Steady state = t > 5 s.
Flags: calf overspeed > 2 % of steps, thigh/hip torque at cap > 1 %, any other speed > 100 %.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, tempfile
import numpy as np

TYPES = ["hip", "thigh", "calf", "wheel"] * 4
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from xterra_loco.mjlab.assets.dhav1w.motor_model import limits_for  # noqa: E402
LIM = limits_for()   # (no-load, peak) per joint: v3 by default, repo law with XT_MOTOR_CURVE=linear (same as the sim2sim it runs)
X = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"


def run(ckpt, cmd, dur, out):
    npz, tr = out + ".npz", out + "_trace.csv"
    args = [sys.executable, "-u", "scripts/sim2sim_mujoco_dhav1w.py", "--model", X, "--policy", ckpt,
            "--cmd-vel", str(cmd), "0", "0", "--duration", str(dur), "--autopilot",
            "--joint-trace-out", npz, "--trace-out", tr]
    subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False)
    return npz, tr


def report(ckpt, npz, tr):
    d = np.load(npz)
    m = d["t"] > 5
    dq, ta = np.abs(d["dq"][m]), np.abs(d["tau_app"][m])
    rows = np.genfromtxt(tr, delimiter=",", names=True)
    t100 = next((t for t, x in zip(rows["t"], rows["base_x"]) if x >= 100.0), float("nan"))
    print(f"\n== {ckpt}\n   peak {rows['vfwd_body'].max():.2f} m/s, 100 m @ {t100:.2f} s")
    flags = []
    for g in ("hip", "thigh", "calf", "wheel"):
        idx = [i for i, t in enumerate(TYPES) if t == g]
        v, tq = LIM[g]
        x, a = dq[:, idx], ta[:, idx]
        over = 100 * (x > v).mean()
        cap = 100 * (a >= 0.98 * tq).mean()
        print(f"   {g:6s} speed max {x.max():6.2f} ({100*x.max()/v:4.0f}% of {v}) over {over:5.2f}% | "
              f"torque max {a.max():5.1f}/{tq} at-cap {cap:5.2f}%")
        if g == "calf" and over > 2.0: flags.append("calf overspeed >2% of steps")
        if g in ("hip", "thigh") and cap > 1.0: flags.append(f"{g} torque at cap >1%")
        if g in ("hip", "thigh", "wheel") and over > 0: flags.append(f"{g} over speed limit")
    print("   FLAGS: " + ("; ".join(flags) if flags else "none"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--cmd", type=float, default=6.0)
    ap.add_argument("--duration", type=float, default=24.0)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        for i, c in enumerate(a.ckpts):
            npz, tr = run(c, a.cmd, a.duration, os.path.join(td, f"r{i}"))
            if os.path.exists(npz):
                report(c, npz, tr)
            else:
                print(f"\n== {c}\n   no trace produced (sim2sim failed; check XT_ENCODER_TYPE)")


if __name__ == "__main__":
    main()
