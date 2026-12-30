"""Offline feasibility check of the thigh-led stride reference (Scratch-6 variant "thigh").

For each commanded speed: stride frequency, stroke, stance sweep and wheel speed of the reference,
then per joint the peak speed, the torque the thigh needs to swing the leg back (rigid-body inverse
dynamics with the base held, swing phase only) against the DC motor torque-speed curve, the calf
speed against 90 % of no-load, and the smallest front/rear wheel rim gap over the cycle.

  python scripts/gait/check_thigh_ref.py            # uses S6_THIGH_REF from apex_p2_env_cfg
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa  # noqa: E402

REF = {"v_roll": 3.3, "f_lo": 1.75, "f_hi": 2.3, "beta_lo": 0.36, "beta_hi": 0.16, "n_beta": 6,
       "v_flo": 4.2, "v_fhi": 5.6, "v_ref_max": 6.2, "s_max": 0.22, "splay": 0.04, "lift": 0.06, "lift_full_s": 0.05,
       "lift_shape": "thigh"}  # keep in sync with S6_THIGH_REF in apex_p2_env_cfg.py (checked in main)
XML = Path(__file__).resolve().parents[2] / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
R_WHEEL, WHEEL_LIM = 0.086, 40.0
STALL = {"thigh": 40.0, "calf": 80.0}
NOLOAD = {"thigh": 19.0315, "calf": 9.51575}
N_S, N_PHASE = 16, 128


def sched(v, lo, hi, v0=None, v1=None):
    v0 = REF["v_flo"] if v0 is None else v0
    v1 = REF["v_fhi"] if v1 is None else v1
    a = np.clip((v - v0) / (v1 - v0), 0, 1)
    return lo + (hi - lo) * a


def beta_level(v):
    """Nearest of the n_beta stance tables, as thigh_stride_mimic picks it."""
    nb = REF["n_beta"]
    levels = [REF["beta_lo"] + (REF["beta_hi"] - REF["beta_lo"]) * k / max(nb - 1, 1) for k in range(nb)]
    f = sched(v, REF["f_lo"], REF["f_hi"])
    want = float(np.clip(REF["s_max"] * f / max(v - REF["v_roll"], 1e-3), REF["beta_hi"], REF["beta_lo"]))
    i = int(np.clip(np.ceil((REF["beta_lo"] - want) / (REF["beta_lo"] - REF["beta_hi"]) * (nb - 1) - 1e-4), 0, nb - 1))
    return levels[i]


MOTOR = {"model": "repo"}   # set by --motor: repo (linear 40 / 19.03) | v2 (motor_model.py hardware envelope)


def dc_avail(tau_sign, w, stall, w0):
    """Torque the motor can give in direction tau_sign at speed w (motoring side droops to 0 at
    no-load; braking side keeps stall). With --motor v2 (name kept; it now means the CURRENT hardware model, v3): flat F to the corner, then S (1 - w / w_nl),
    using motor_model.py's hardware envelope (F = stall x HW_PEAK_SCALE, w_nl = w0 x HW_NOLOAD_SCALE)."""
    motoring = np.sign(w) == tau_sign
    if MOTOR["model"] == "v2":
        from xterra_loco.mjlab.assets.dhav1w import motor_model as M
        F, wnl = stall * M.HW_PEAK_SCALE, w0 * M.HW_NOLOAD_SCALE
        S = F / (1.0 - M.HW_CORNER_FRAC)
        return np.where(motoring, np.minimum(F, S * np.clip(1 - np.abs(w) / wnl, 0, None)), F)
    return np.where(motoring, stall * np.clip(1 - np.abs(w) / w0, 0, 1), stall)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor", choices=("repo", "v2"), default="repo", help="motor envelope for the margins (v2 = the current hardware model, v3 since 2026-11-22)")
    for k, v in REF.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    REF.update(vars(ap.parse_args()))
    MOTOR["model"] = REF.pop("motor")
    if MOTOR["model"] == "v2":
        from xterra_loco.mjlab.assets.dhav1w import motor_model as M
        NOLOAD["calf"] = NOLOAD["calf"] * M.HW_NOLOAD_SCALE   # calf speed limit check against the hardware no-load
        print(f"[motor] hardware envelope (legs peak x{M.HW_PEAK_SCALE:.4f}, no-load x{M.HW_NOLOAD_SCALE:.4f}, "
              f"corner {M.HW_CORNER_FRAC})")
    try:  # the training config is the source of truth
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.apex_p2_env_cfg import S6_THIGH_REF
        diff = {k: (REF[k], S6_THIGH_REF[k]) for k in REF if k in S6_THIGH_REF and REF[k] != S6_THIGH_REF[k]}
        if diff:
            print(f"[note] differs from S6_THIGH_REF (script, config): {diff}")
    except Exception as e:  # noqa: BLE001
        print(f"[note] could not import S6_THIGH_REF ({type(e).__name__}); using the script's REF")
    tables = {}

    def table(beta):
        if beta not in tables:
            tables[beta] = pa._build_trot_table(REF["s_max"], N_S, N_PHASE, REF["lift"], REF["lift_full_s"],
                                                beta, REF["lift_shape"], REF["splay"])
        return tables[beta]
    names = table(REF["beta_lo"])[0]
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in names}
    vadr = {n: m.jnt_dofadr[m.joint(n).id] for n in names}
    wheel = {l: m.body(f"{l}_wheel").id for l in ("FL", "FR", "RL", "RR")}
    dphi = 2 * np.pi / N_PHASE
    print(f"reference {REF}")
    print(" v    f[Hz] S[m] stance  wheel  | thigh span  |dq|max  swing-torque margin | calf |dq|max (lim 8.6) | wheel gap")
    worst = []
    for v in (3.5, 4.2, 4.5, 5.0, 5.5, 5.8, 6.0, 6.25, 6.5, 6.75):
        vr = min(v, REF["v_ref_max"])
        f = sched(vr, REF["f_lo"], REF["f_hi"])
        beta = beta_level(vr)
        _, q_tab, stance = table(beta)
        S = float(np.clip((vr - REF["v_roll"]) * beta / f, 0, REF["s_max"]))
        x = S / REF["s_max"] * (N_S - 1)
        i0 = int(np.floor(x)); i1 = min(i0 + 1, N_S - 1); a = x - i0
        q = q_tab[i0] * (1 - a) + q_tab[i1] * a                          # [P, 12]
        dq = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2 * dphi) * 2 * np.pi * f
        ddq = (np.roll(dq, -1, 0) - np.roll(dq, 1, 0)) / (2 * dphi) * 2 * np.pi * f
        w_wheel = (v - S * f / beta) / R_WHEEL
        thigh_span, thigh_dq, calf_dq, margin, gap = 0.0, 0.0, 0.0, 9e9, 9e9
        for k in range(N_PHASE):
            d.qpos[:] = 0; d.qpos[2] = 1.0; d.qpos[3] = 1.0; d.qvel[:] = 0; d.qacc[:] = 0
            for j, n in enumerate(names):
                d.qpos[qadr[n]] = q[k, j]; d.qvel[vadr[n]] = dq[k, j]; d.qacc[vadr[n]] = ddq[k, j]
            mujoco.mj_inverse(m, d)
            for side in ("L", "R"):
                g = np.linalg.norm(d.xpos[wheel["F" + side]] - d.xpos[wheel["R" + side]]) - 2 * R_WHEEL
                gap = min(gap, g)
            for li, leg in enumerate(("FL", "FR", "RL", "RR")):
                if stance[k, li]:
                    continue  # stance torque depends on ground forces; swing-back is the reversal limit
                n = f"{leg}_thigh_joint"; jj = names.index(n)
                tau = d.qfrc_inverse[vadr[n]]
                avail = dc_avail(np.sign(tau), dq[k, jj], STALL["thigh"], NOLOAD["thigh"])
                margin = min(margin, float(avail - abs(tau)))
        for leg in ("FL", "FR", "RL", "RR"):
            jt, jc = names.index(f"{leg}_thigh_joint"), names.index(f"{leg}_calf_joint")
            thigh_span = max(thigh_span, np.ptp(q[:, jt])); thigh_dq = max(thigh_dq, np.abs(dq[:, jt]).max())
            calf_dq = max(calf_dq, np.abs(dq[:, jc]).max())
        flags = []
        if margin < -1.0: flags.append("THIGH TORQUE")   # rigid-body estimate; 1 N.m tolerance
        if calf_dq > 0.9 * NOLOAD["calf"]: flags.append("CALF SPEED")
        if gap < 0.05: flags.append("WHEEL GAP")
        if abs(w_wheel) > WHEEL_LIM:
            flags.append("ref saturated")    # above the reference's top speed: tracking reward only
        worst += [x for x in flags if x != "ref saturated"]
        print(f"{v:4.1f}  {f:4.2f}  {S:.3f}  {beta:.2f}  {w_wheel:5.1f} | {thigh_span:5.2f} rad  {thigh_dq:5.1f}   "
              f"{margin:+6.1f} N.m          | {calf_dq:5.1f}               | {gap*100:5.1f} cm  {' '.join(flags) or 'ok'}")
    print("PASS" if not worst else f"FAIL: {sorted(set(worst))}")


if __name__ == "__main__":
    main()
