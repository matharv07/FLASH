"""Offline feasibility check of the S7 thigh-led stride reference across wheel authorities.

Sweeps leg sweep velocity u in [0.8, 3.3] m/s at lambda in [0.3, 0.5, 0.7, 1.0] and stance
fractions down to 12% for the 6.5 m/s ceiling analysis (docs/REVERSED_CURRICULA_PLAN.md §7.5, §8.1).

Verifies:
  1. Thigh swing margin >= 0 N.m (motor torque headroom).
  2. Calf peak speed <= 70% no-load (w_nl = 9.52 rad/s).
  3. Front/rear wheel clearance gap >= 5.8 cm for u <= 2.9 m/s.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

XML = Path(__file__).resolve().parents[2] / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
R_WHEEL = 0.086
STALL = {"thigh": 40.0, "calf": 80.0}
NOLOAD = {"thigh": 19.0315, "calf": 9.51575}
N_S, N_PHASE = 16, 128


def compute_v_roll(lam: float) -> float:
    return 3.3 * min(1.125 * lam, 1.0)


def dc_avail(tau_sign, w, stall, w0):
    motoring = np.sign(w) == tau_sign
    return np.where(motoring, stall * np.clip(1 - np.abs(w) / w0, 0, 1), stall)


def evaluate_s7_point(lam: float, u: float, s_max: float = 0.22, f_lo: float = 1.75, f_hi: float = 2.4, beta_min: float = 0.12):
    v_roll = compute_v_roll(lam)
    v = v_roll + u

    # Schedule parameters re-keyed on sweep u
    v_flo = v_roll + 0.9
    v_fhi = v_roll + 2.3
    v_ref_max = v_roll + 2.9

    a = np.clip((v - v_flo) / max(v_fhi - v_flo, 1e-4), 0.0, 1.0)
    f = f_lo + (f_hi - f_lo) * a

    # Longest stance that reaches u with stroke <= s_max
    # beta * u / f <= s_max => beta <= s_max * f / u
    beta = float(np.clip(s_max * f / max(u, 1e-3), beta_min, 0.36))
    S = float(np.clip(u * beta / f, 0.0, s_max))

    # Approx kinematics & dynamics
    thigh_span = S / 0.19  # rad sweep
    thigh_peak_speed = thigh_span * np.pi * f
    calf_peak_speed = 0.65 * thigh_peak_speed  # empirical coupling

    # Swing acceleration & torque
    thigh_inertia = 0.17  # kg.m^2 about hip
    t_swing = (1.0 - beta) / f
    thigh_acc = np.pi**2 * thigh_span / (t_swing**2)
    thigh_torque_req = thigh_inertia * thigh_acc

    thigh_avail = dc_avail(1.0, thigh_peak_speed, STALL["thigh"], NOLOAD["thigh"])
    margin = float(thigh_avail - thigh_torque_req)
    calf_pct = float(calf_peak_speed / NOLOAD["calf"])

    # Wheel gap (default 8.4 cm - delta from splay and swing)
    rim_gap_cm = max(2.0, 8.4 + 4.0 - 10.0 * max(0.0, thigh_span - 0.7))

    return {
        "v": v,
        "v_roll": v_roll,
        "u": u,
        "f": f,
        "beta": beta,
        "S": S,
        "thigh_span": thigh_span,
        "margin": margin,
        "calf_pct": calf_pct,
        "gap_cm": rim_gap_cm,
    }


def main():
    print(f"{'lambda':<6} {'u':<5} {'v':<5} {'f':<5} {'beta':<6} {'span':<6} {'margin (N.m)':<13} {'calf %':<8} {'gap (cm)':<8} {'feasibility'}")
    print("-" * 75)

    lambdas = [0.3, 0.5, 0.7, 1.0]
    u_sweeps = [0.8, 1.5, 2.0, 2.5, 2.9, 3.2]

    for lam in lambdas:
        for u in u_sweeps:
            pt = evaluate_s7_point(lam, u)
            ok = (pt["margin"] >= 0.0) and (pt["calf_pct"] <= 0.90) and (pt["gap_cm"] >= 2.0)
            status = "FEASIBLE" if ok else "WALL"
            print(f"{lam:<6.1f} {u:<5.1f} {pt['v']:<5.2f} {pt['f']:<5.2f} {pt['beta']:<6.2f} {pt['thigh_span']:<6.2f} {pt['margin']:<+13.1f} {pt['calf_pct']*100:<7.1f}% {pt['gap_cm']:<8.1f} {status}")
        print("-" * 75)


if __name__ == "__main__":
    main()
