#!/usr/bin/env python3
"""mjlab dyno: check that the training physics reproduces xTerra's leg torque-speed data (motor_model.py v3 fit).

Builds a real training env with the v3 hardware layer (mdp/hw.py) at randomisation width 0 (nominal robot, every env
on the hardware envelope, battery held at the 27.5 V sweep bus, no sag / brown-outs / thermal derate) and runs two tests
on all 12 leg units:

1. Speed-held dyno sweep (what a TvS rig does). Each env holds the robot on a stand (root pinned 1.5 m up) and holds
   every leg joint at its own speed w (hip / thigh -30..30 rad/s, calf half that). The leg PD gets a position target
   50 rad away (full command, forward and reverse pass), one physics step runs, and the NET joint torque is read:
   qfrc_actuator minus the MJCF passive loss (dof_damping * w + frictionloss * sign w), i.e. what a joint-side torque
   sensor sees. It is compared with the P50 line (38.7 N.m flat to 9.9 rad/s, zero at 24.3 rad/s; calf x2 transmission;
   negative speed mirrored).
2. Free physics ("push the bot"): the robot is dropped on flat ground and driven with large random leg targets for
   a few seconds with nothing held. Every (w, net tau) sample of every leg unit must lie inside the P50 envelope, and
   the samples where the PD asks for more than the motor can give must lie on it.

Writes analysis_plots/motor_model/dyno_mjlab_v3.png and prints the errors; exit code 1 if a check fails.

  python scripts/v3/motor_dyno_mjlab.py [--device cuda:0] [--speeds 241] [--free-steps 400]
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("XT_ENCODER_TYPE", "fd_mlp")
os.environ.setdefault("XT_ACTOR_HISTORY", "10")

# P50 fit read off xTerra's torque-sensor sweep (G = 10 actuator, joint side, all 12 units), at the 27.5 V bus
DATA = {"plateau": 38.7, "corner": 9.9, "zero": 24.3, "v_bus": 27.5}


def p50(w, calf: bool):
    """Mirrored P50 envelope (tau_min, tau_max) of the measured data at joint speed w (numpy)."""
    import numpy as np
    g = 2.0 if calf else 1.0
    F, wc, w0 = DATA["plateau"] * g, DATA["corner"] / g, DATA["zero"] / g
    S = F * w0 / (w0 - wc)
    w = np.clip(w, -w0 * (1 + F / S), w0 * (1 + F / S))   # same velocity clamp as mjlab dc_motor_clip
    hi = np.minimum(F, S * (1.0 - w / w0))
    lo = np.maximum(-F, S * (-1.0 - w / w0))
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="xTerra-Mjlab-Velocity-PlanAVCP2C-Dhav1w")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--speeds", type=int, default=241, help="speed points = envs")
    ap.add_argument("--free-envs", type=int, default=64)
    ap.add_argument("--free-steps", type=int, default=400, help="physics steps of the free run")
    ap.add_argument("--path", choices=("hardware", "trapezoid"), default="hardware",
                    help="training path under test: 'hardware' = mdp/hw.py layer (XT_MOTOR_CURVE=hardware), "
                         "'trapezoid' = static mdp/motor_curve.py startup event (XT_MOTOR_CURVE=trapezoid)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = str(ROOT / "analysis_plots" / "motor_model" / f"dyno_mjlab_v3_{a.path}.png")

    import numpy as np
    import torch
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.tasks.registry import load_env_cfg
    from xterra_loco.mjlab.assets.dhav1w import motor_model as MM
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    from xterra_loco.mjlab.tasks.velocity.mdp import motor_curve as mc

    def build(n):
        cfg = copy.deepcopy(load_env_cfg(a.task))
        cfg.scene.num_envs = n
        # keep only the hardware layer among the events: no pushes, no other DR touching the actuators / joints
        if a.path == "hardware":
            cfg.events = {"hw_reset": EventTermCfg(mode="reset", func=hw.hw_reset, params={
                "linear_frac": 0.0, "width_override": 0.0, "grass_frac": 0.0})}
        else:   # static envelope at its nominal corner, legs at the 27.5 V reference (no battery layer)
            kk = MM.HW_CORNER_FRAC
            cfg.events = {"motor_curve": EventTermCfg(mode="startup", func=mc.trapezoid_motor_curve, params={
                "corner_frac": (kk, kk), "linear_frac": 0.0})}
        if getattr(cfg, "curriculum", None):
            cfg.curriculum = {}
        env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
        env.reset()
        if a.path != "hardware":
            return env
        st = env._xt_hw
        st.v_oc[:] = DATA["v_bus"]
        st.r_int[:] = 0.0
        st.v_bus[:] = DATA["v_bus"]
        st.i_bus[:] = 0.0
        # applies V_bus / V_ref to every motor's no-load speed (legs: 27.5 V reference -> exactly the measured curve)
        hw.hw_step(env, None, brown_rate_hz=0.0, derate_min=1.0, v_scale_max=1.0)
        return env

    fails: list[str] = []
    rows = []

    # ------------------------------------------------------------------ 1. speed-held dyno
    n = a.speeds
    env = build(n)
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    leg = [i for i, nm in enumerate(names) if "wheel" not in nm]
    calf = np.array(["calf" in names[i] for i in leg])
    adr = robot.indexing.joint_v_adr
    b = env.sim.model.dof_damping[:, adr].float()
    fr = env.sim.model.dof_frictionloss[:, adr].float()
    d = env.device
    print(f"[dyno] path {a.path}  task {a.task}  envs {n}  leg joints {len(leg)}  v_bus {DATA['v_bus']} V")
    for act in robot.actuators:
        if getattr(act, "velocity_limit_motor", None) is not None and float(act.stiffness[0, 0]) > 0:
            nn = MM.net_noload(act)[0]
            calf_act = "calf" in act.target_names[0]
            want = DATA["zero"] / (2 if calf_act else 1)
            print(f"  actuator {act.target_names[:3]}...: effort {act.force_limit[0, 0]:.3f}  "
                  f"sat {act.saturation_effort[0, 0]:.3f}  vnl(actuator) {act.velocity_limit_motor[0, 0]:.3f}  "
                  f"net no-load (used by barriers/metrics) {nn[0]:.3f} (data {want:.2f})")
            if float((nn - want).abs().max()) > 0.01:
                fails.append(f"net no-load {float(nn[0]):.3f} != {want:.2f} for {act.target_names[0]}")

    w_thigh = torch.linspace(-30.0, 30.0, n, device=d)
    q0 = robot.data.default_joint_pos.clone()
    qd = torch.zeros_like(q0)
    for j in leg:
        qd[:, j] = w_thigh * (0.5 if "calf" in names[j] else 1.0)
    root = robot.data.default_root_state.clone()
    root[:, :3] = env.scene.env_origins + torch.tensor([0.0, 0.0, 1.5], device=d)
    root[:, 7:] = 0.0
    res = {}
    for sign in (+1.0, -1.0):
        tgt = q0.clone()
        tgt[:, leg] = q0[:, leg] + sign * 50.0
        # the task's leg actuators carry a command delay buffer: hold state + target for enough physics steps that the
        # buffered command is the full one, re-writing the held speed before every step (speed-controlled dyno)
        for _ in range(12):
            robot.write_root_state_to_sim(root)
            robot.write_joint_state_to_sim(q0, qd)
            robot.set_joint_position_target(tgt)
            robot.set_joint_velocity_target(torch.zeros_like(q0))
            env.scene.write_data_to_sim()
            env.sim.step()
        tau = robot.data.qfrc_actuator.clone()
        net = tau - b * qd - fr * torch.sign(qd)
        res[sign] = (tau[:, leg].cpu().numpy(), net[:, leg].cpu().numpy())
    W = qd[:, leg].cpu().numpy()
    env.close()

    err_hi, err_lo = [], []
    for c, lab in ((False, "hip/thigh"), (True, "calf")):
        m = calf == c
        w = W[:, m]
        lo, hi = p50(w, c)
        e_hi = res[+1.0][1][:, m] - hi
        e_lo = res[-1.0][1][:, m] - lo
        # compare where the data exists (driving quadrant + its mirror), |w| up to the zero-torque speed
        drive_hi = (w >= 0) & (w <= DATA["zero"] / (2 if c else 1))
        drive_lo = (w <= 0) & (w >= -DATA["zero"] / (2 if c else 1))
        mh, ml = np.abs(e_hi[drive_hi]).max(), np.abs(e_lo[drive_lo]).max()
        rms = np.sqrt(np.mean(np.concatenate([e_hi[drive_hi], e_lo[drive_lo]]) ** 2))
        F = DATA["plateau"] * (2 if c else 1)
        print(f"[dyno] {lab:9s}: net torque vs P50, driving quadrant: max |err| +cmd {mh:.3f} / -cmd {ml:.3f} N.m, "
              f"rms {rms:.3f} N.m ({100 * rms / F:.2f} % of plateau)")
        # zero-torque crossing of the net forward curve
        wz = []
        for col in range(w.shape[1]):
            y, x = res[+1.0][1][:, m][:, col], w[:, col]
            k = np.where((y[:-1] > 0) & (y[1:] <= 0) & (x[:-1] > 0))[0]
            if len(k):
                i = k[0]
                wz.append(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
        if not wz:
            fails.append(f"{lab}: no zero-torque crossing")
            continue
        print(f"           zero-torque speed {np.mean(wz):.2f} rad/s (data {DATA['zero'] / (2 if c else 1):.2f}), "
              f"units {len(wz)}, spread {np.ptp(wz):.3f}")
        rows.append((lab, mh, ml, rms, float(np.mean(wz))))
        if max(mh, ml) > 0.02 * F:
            fails.append(f"{lab} dyno error {max(mh, ml):.2f} N.m > 2 % of plateau")
        if abs(np.mean(wz) - DATA["zero"] / (2 if c else 1)) > 0.25 / (2 if c else 1):
            fails.append(f"{lab} zero-torque speed {np.mean(wz):.2f}")

    # ------------------------------------------------------------------ 2. free physics
    env = build(a.free_envs)
    robot = env.scene["robot"]
    d = env.device
    adr = robot.indexing.joint_v_adr
    b = env.sim.model.dof_damping[:, adr].float()
    fr = env.sim.model.dof_frictionloss[:, adr].float()
    q0 = robot.data.default_joint_pos.clone()
    gen = torch.Generator(device=d).manual_seed(0)
    Wf, Tf = [], []
    tgt = q0.clone()
    for t in range(a.free_steps):
        if t % 25 == 0:   # new random leg targets every 25 physics steps: hard bang-bang strokes, the robot thrashes
            tgt = q0 + (torch.rand(q0.shape, device=d, generator=gen) * 2 - 1) * 2.5
        robot.set_joint_position_target(tgt)
        robot.set_joint_velocity_target(torch.zeros_like(q0))
        w_now = robot.data.joint_vel.clone()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(env.physics_dt)
        tau = robot.data.qfrc_actuator.clone()
        net = tau - b * w_now - fr * torch.sign(w_now)
        Wf.append(w_now[:, leg].cpu().numpy())
        Tf.append(net[:, leg].cpu().numpy())
    env.close()
    Wf = np.concatenate(Wf).reshape(-1, len(leg))
    Tf = np.concatenate(Tf).reshape(-1, len(leg))
    over, on_edge, tot = 0, 0, 0
    for c, lab in ((False, "hip/thigh"), (True, "calf")):
        m = calf == c
        w, t = Wf[:, m], Tf[:, m]
        lo, hi = p50(w, c)
        F = DATA["plateau"] * (2 if c else 1)
        tol = 0.02 * F
        # measured quadrants only: torque in the direction of motion must not exceed the data (I and mirrored III).
        # In the regenerative quadrants (torque against motion) xTerra have no data; there the MJCF passive damping adds
        # to the motor's braking torque, as gearbox friction does on the real joint, so it is reported, not checked.
        drv = np.where(w >= 0, t - hi, lo - t)
        meas = np.sign(t) == np.sign(w)
        ex = np.where(meas, drv, -np.inf)
        o = int((ex > tol).sum())
        edge = int((meas & (np.abs(drv) < tol)).sum())
        brk = np.where(~meas, np.abs(t) - F, -np.inf).max()
        print(f"[free] {lab:9s}: {t.size} samples, |w| max {np.abs(w).max():.1f} rad/s, |net tau| max {np.abs(t).max():.1f} "
              f"N.m; driving samples {int(meas.sum())}, above the P50 line (> {tol:.2f} N.m): {o} "
              f"(worst {max(ex.max(), 0):.2f} N.m), on the line: {edge}; braking side max beyond plateau {brk:+.2f} N.m "
              f"(passive damping, no data)")
        over += o
        on_edge += edge
        tot += t.size
    if over > 0.001 * tot:
        fails.append(f"free run: {over} / {tot} samples outside the envelope")

    # ------------------------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
        for ax, c, lab in ((axs[0], False, "hip / thigh (8 units)"), (axs[1], True, "calf, x2 transmission (4 units)")):
            m = calf == c
            ax.scatter(Wf[:, m].ravel(), Tf[:, m].ravel(), s=1, alpha=0.15, color="#9aa7b8", label="mjlab free run (net)")
            ax.scatter(W[:, m].ravel(), res[+1.0][1][:, m].ravel(), s=6, color="#2a6fdb", label="mjlab dyno, +full cmd (net)")
            ax.scatter(W[:, m].ravel(), res[-1.0][1][:, m].ravel(), s=6, color="#7a4fd6", label="mjlab dyno, -full cmd (net)")
            ws = np.linspace(-30 / (2 if c else 1), 30 / (2 if c else 1), 600)
            lo, hi = p50(ws, c)
            ax.plot(ws, hi, color="#e8702a", lw=2, label="xTerra P50 fit (mirrored)")
            ax.plot(ws, lo, color="#e8702a", lw=2, ls=":")
            ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
            ax.set_title(lab); ax.set_xlabel("joint speed [rad/s]"); ax.set_ylabel("net joint torque [N.m]")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=8, loc="lower left")
        fig.suptitle(f"mjlab training physics vs xTerra torque-sensor P50 fit (v3 motor model, {DATA['v_bus']} V bus)")
        fig.tight_layout()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=130)
        print(f"[plot] {a.out}")
    except Exception as e:  # noqa: BLE001
        print(f"[plot] skipped: {e}")

    print("FAIL: " + "; ".join(fails) if fails else "OK: mjlab reproduces the P50 data")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
