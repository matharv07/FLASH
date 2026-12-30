"""Scripted feasibility test for a "trot stride-roll" gait on DHAV-1W (no policy, no RL).

Question: can legs + wheels PHYSICALLY beat the ~3.1 m/s rolling ceiling on this robot?

Gait (per leg, diagonal pairs FL+RR / FR+RL half a cycle apart), foot = wheel axle, in the
base frame, about the nominal stance foot (x0, z0):
  stance (phase s in [0,1), fraction beta of the cycle):
      x = x0 + S/2 - S*s,  z = z0          -> axle moves BACKWARD relative to body at
                                              u = S*f/beta, so body speed v = w*r + u
  swing:
      x = x0 - S/2 + S*(1 - cos(pi*s))/2,  z = z0 + h*sin(pi*s)
Joint targets by numerical IK on the real MJCF; leg PD (stiff, DC-motor clipped exactly as
sim2sim, scripts/_actuator.py). Stance wheels: full throttle (velocity target 45 rad/s,
DC-clipped). Swing wheels: spun to their touchdown no-slip speed (v - u)/r.

Help given: an external TORQUE on the base (roll/pitch/yaw PD) so we measure propulsion, not
balance. No force: weight and all propulsion are the robot's own. Its size is reported
(an RL policy would have to provide that balance itself).

Protocol per run: 0-8 s pure rolling at full throttle (S = h = 0), 8-11 s ramp S and h in,
11-25 s steady. Reported: mean forward speed over 17-25 s, versus the pure-rolling baseline.

usage: .venv/bin/python scripts/gait/stride_feasibility.py --grid    (sweep, parallel)
       .venv/bin/python scripts/gait/stride_feasibility.py --S 0.2 --f 2 --beta 0.5 --h 0.03 [--no-stab]
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from _actuator import ActuatorModel  # noqa: E402

SCENE = os.path.join(ROOT, "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml")
# Policy joint order / nominal pose / effort limits. Read from a deploy.yaml when given
# (STRIDE_DEPLOY=<path>), else the DHAV-1W values every Plan A run uses.
DEPLOY = os.environ.get("STRIDE_DEPLOY")
_DEFAULT_DEPLOY = {
    "joint_names": [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")],
    "default_joint_pos": [0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
                          0.0, 0.87, -1.3753, 0.0, 0.0, 0.87, -1.3753, 0.0],
    "effort_limit": [40.0, 40.0, 80.0, 14.0] * 4,
}
LEGS = ("FL", "FR", "RL", "RR")
PHASE_OFF = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}   # trot
R_WHEEL = 0.086
W_FULL = 45.0
KP_LEG, KD_LEG = 150.0, 4.0        # stiffer than the policy's 40/1: stands in for feed-forward
KD_WHEEL = 0.5
STAB_KP, STAB_KD = 400.0, 40.0     # roll/pitch/yaw torque help on the base [N.m/rad, N.m.s/rad]


class Robot:
    def __init__(self, scene=SCENE):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        dep = yaml.safe_load(open(DEPLOY)) if DEPLOY else _DEFAULT_DEPLOY
        self.names = list(dep["joint_names"])
        self.q0 = np.array(dep["default_joint_pos"], dtype=float)
        eff = np.array(dep["effort_limit"], dtype=float)
        self.act = ActuatorModel(self.names, eff, None, SimpleNamespace(actuator_model="dcmotor"))
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in self.names])
        self.dadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in self.names])
        self.aid = np.array([next(a for a in range(self.m.nu) if self.m.actuator_trnid[a, 0] == self.m.joint(n).id)
                             for n in self.names])
        self.base = self.m.body("base").id
        self.wheel_body = {l: self.m.body(f"{l}_wheel").id for l in LEGS}
        self.is_wheel = np.array(["wheel" in n for n in self.names])
        # scratch data for IK: base pinned at the origin, identity orientation
        self.dk = mujoco.MjData(self.m)
        self.lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in self.names])
        self.hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in self.names])
        # nominal foot (axle) positions in the base frame at the policy's default pose
        self.foot0 = {l: self._fk_leg(l, self.q0[self._ix(l, "thigh")], self.q0[self._ix(l, "calf")]) for l in LEGS}

    def _ix(self, leg, j):
        return self.names.index(f"{leg}_{j}_joint")

    def _fk_leg(self, leg, qt, qc):
        dk = self.dk
        dk.qpos[:] = 0.0
        dk.qpos[3] = 1.0
        dk.qpos[self.qadr] = self.q0
        dk.qpos[self.qadr[self._ix(leg, "thigh")]] = qt
        dk.qpos[self.qadr[self._ix(leg, "calf")]] = qc
        mujoco.mj_kinematics(self.m, dk)
        p = dk.xpos[self.wheel_body[leg]]
        return np.array([p[0], p[2]])

    def ik(self, leg, target_xz, guess):
        q = np.array(guess, dtype=float)
        it, ic = self._ix(leg, "thigh"), self._ix(leg, "calf")
        for _ in range(6):
            p = self._fk_leg(leg, q[0], q[1])
            e = target_xz - p
            if np.abs(e).max() < 1e-5:
                break
            J = np.zeros((2, 2))
            for k in range(2):
                dq = np.zeros(2); dq[k] = 1e-5
                J[:, k] = (self._fk_leg(leg, *(q + dq)) - p) / 1e-5
            q = q + np.linalg.lstsq(J, e, rcond=None)[0]
            q = np.clip(q, [self.lo[it], self.lo[ic]], [self.hi[it], self.hi[ic]])
        return q


def foot_path(p, S, h, beta, x0, z0):
    """(x, z, xdot_per_S_f) for gait phase p in [0,1)."""
    if p < beta:
        s = p / beta
        return x0 + S / 2 - S * s, z0, True
    s = (p - beta) / (1 - beta)
    lift = min(1.0, s / 0.3, (1.0 - s) / 0.3)
    lift = 0.5 - 0.5 * np.cos(np.pi * max(0.0, lift))
    return x0 - S / 2 + S * (1 - np.cos(np.pi * s)) / 2, z0 + h * lift, False


def yaw_roll_pitch(q_wxyz):
    w, x, y, z = q_wxyz
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return yaw, roll, pitch


def run(S, f, beta, h, stab=True, t_end=25.0, t_ramp=(8.0, 11.0), t_meas=(17.0, 25.0), trace=None,
        wheel_mode="traction", slip_margin=0.05, video=None, video_from=0.0, scene=SCENE,
        ramp_mode="joint"):
    rb = Robot(scene)
    m, d = rb.m, rb.d
    renderer = cam = None
    frames = []
    if video:
        m.vis.global_.offwidth, m.vis.global_.offheight = max(960, m.vis.global_.offwidth), max(540, m.vis.global_.offheight)
        renderer = mujoco.Renderer(m, width=960, height=540)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = rb.base
        cam.distance, cam.elevation, cam.azimuth = 2.2, -12.0, 90.0   # side view: legs visible
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.45
    d.qpos[3] = 1.0
    d.qpos[rb.qadr] = rb.q0
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    ik_every = 4                                     # IK at 500 Hz
    targets = rb.q0.copy()
    tvel = np.zeros_like(targets)
    guess = {l: np.array([rb.q0[rb._ix(l, "thigh")], rb.q0[rb._ix(l, "calf")]]) for l in LEGS}
    stance = {l: True for l in LEGS}
    vx_log, h_log, rp_log, stab_log, tau_ratio, dq_ratio, slip_log = [], [], [], [], [], [], []
    self_steps = 0
    p_wheel, p_leg_pos = [], []
    n_meas = 0
    rows = []
    n = int(t_end / dt)
    for k in range(n):
        t = k * dt
        a = float(np.clip((t - t_ramp[0]) / (t_ramp[1] - t_ramp[0]), 0.0, 1.0))
        if ramp_mode == "lift-first":   # full lift within the first 15 % of the ramp, then grow the stroke
            S_t = S * float(np.clip((a - 0.15) / 0.85, 0.0, 1.0))
            h_t = h * float(np.clip(a / 0.15, 0.0, 1.0))
        else:
            S_t, h_t = a * S, a * h
        rot = d.xmat[rb.base].reshape(3, 3)
        v_b = rot.T @ d.qvel[0:3]
        vx = float(v_b[0])
        if k % ik_every == 0:
            prev = targets.copy()
            for l in LEGS:
                p = (f * t + PHASE_OFF[l]) % 1.0
                x0, z0 = rb.foot0[l]
                x, z, st = foot_path(p, S_t, h_t, beta, x0, z0)
                stance[l] = st or S_t == 0.0
                q = rb.ik(l, np.array([x, z]), guess[l])
                guess[l] = q
                targets[rb._ix(l, "thigh")], targets[rb._ix(l, "calf")] = q
                u = S_t * f / beta                          # stance axle speed backward vs body
                iw = rb._ix(l, "wheel")
                w_noslip = max(0.0, (vx - (u if S_t > 0 else 0.0)) / R_WHEEL)
                if wheel_mode in ("free", "locked") and t >= t_ramp[0]:
                    targets[iw] = 0.0       # free: torque forced to 0 below; locked: brake to 0 rad/s
                elif wheel_mode == "full" or S_t == 0.0:
                    targets[iw] = W_FULL if stance[l] else w_noslip
                else:  # traction control: just above the no-slip speed, so torque stays below grip
                    targets[iw] = min(W_FULL, w_noslip * (1.0 + slip_margin) + 0.5) if stance[l] else w_noslip
            tvel = np.where(rb.is_wheel, 0.0, (targets - prev) / (ik_every * dt))
        qj, dqj = d.qpos[rb.qadr], d.qvel[rb.dadr]
        tau = np.where(rb.is_wheel, KD_WHEEL * 100.0 * (targets - dqj),   # high gain -> rides the DC limit
                       KP_LEG * (targets - qj) + KD_LEG * (tvel - dqj))   # velocity feed-forward
        tau_app, lo, hi = rb.act.clip(tau, dqj)
        if wheel_mode == "free" and t >= t_ramp[0]:
            tau_app = np.where(rb.is_wheel, 0.0, tau_app)    # unpowered wheels: spin freely
        d.ctrl[rb.aid] = tau_app
        yaw, roll, pitch = yaw_roll_pitch(d.xquat[rb.base])
        if stab:
            w_b = d.qvel[3:6]                                      # free-joint angular vel is body-frame
            tq_b = -STAB_KP * np.array([roll, pitch, yaw]) - STAB_KD * np.asarray(w_b)
            d.xfrc_applied[rb.base, 3:6] = rot @ tq_b
        mujoco.mj_step(m, d)
        if t >= t_meas[0]:
            pw = tau_app * dqj
            p_wheel.append(float(np.sum(pw[rb.is_wheel])))
            p_leg_pos.append(float(np.sum(np.clip(pw[~rb.is_wheel], 0, None))))
            n_meas += 1
            if any(m.geom_bodyid[d.contact[i].geom1] != 0 and m.geom_bodyid[d.contact[i].geom2] != 0
                   for i in range(d.ncon)):   # neither side is ground (world-body geoms: floor, hfield, ...)
                self_steps += 1
            vx_log.append(vx)
            h_log.append(d.qpos[2])
            rp_log.append(max(abs(roll), abs(pitch)))
            stab_log.append(np.linalg.norm(d.xfrc_applied[rb.base, 3:5]))
            legs = ~rb.is_wheel
            tau_ratio.append(np.max(np.abs(tau_app[legs]) / np.maximum(np.abs(np.where(tau_app[legs] >= 0, hi[legs], lo[legs])), 1e-6)))
            dq_ratio.append(np.max(np.abs(dqj[legs]) / getattr(rb.act, "v_nl_net", rb.act.v_nl)[legs]))
            slip = [abs(dqj[rb._ix(l, "wheel")] * R_WHEEL - (vx - S_t * f / beta)) for l in LEGS if stance[l] and S_t > 0]
            slip_log.extend(slip)
        if renderer is not None and t >= video_from and k % 80 == 0:   # 25 fps
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if trace is not None and k % 10 == 0:
            clear = [d.xpos[rb.wheel_body[l]][2] - R_WHEEL for l in LEGS]
            terr = [abs(targets[rb._ix(l, j)] - qj[rb._ix(l, j)]) for l in LEGS for j in ("thigh", "calf")]
            rows.append((t, vx, d.qpos[2], roll, pitch, *[dqj[rb._ix(l, "wheel")] for l in LEGS],
                         *clear, *[float(stance[l]) for l in LEGS], max(terr),
                         *[tau_app[rb._ix(l, j)] for l in ("FL",) for j in ("thigh", "calf")]))
        if abs(roll) > np.radians(70) or abs(pitch) > np.radians(70) or d.qpos[2] < 0.2:
            if frames:
                import imageio
                imageio.mimwrite(video, frames, fps=25)
            return dict(S=S, f=f, beta=beta, h=h, stab=stab, fell_at=round(t, 2), v_mean=float("nan"))
    if frames:
        import imageio
        imageio.mimwrite(video, frames, fps=25)
    if trace is not None:
        np.savetxt(trace, np.array(rows), delimiter=",", header="t,vx,z,roll,pitch,wFL,wFR,wRL,wRR,cFL,cFR,cRL,cRR,stFL,stFR,stRL,stRR,max_track_err,tauFLthigh,tauFLcalf", comments="")
    return dict(S=S, f=f, beta=beta, h=h, stab=stab, fell_at=None,
                v_mean=round(float(np.mean(vx_log)), 3), v_max=round(float(np.max(vx_log)), 3),
                u_design=round(S * f / beta, 3), z_min=round(float(np.min(h_log)), 3),
                rp_max_deg=round(float(np.degrees(np.max(rp_log))), 1),
                stab_mean_Nm=round(float(np.mean(stab_log)), 1) if stab else 0.0,
                leg_tau_peak_frac=round(float(np.max(tau_ratio)), 2),
                leg_dq_peak_frac=round(float(np.max(dq_ratio)), 2),
                stance_slip_mps=round(float(np.mean(slip_log)), 3) if slip_log else 0.0,
                self_contact_pct=round(100.0 * self_steps / max(n_meas, 1), 2),
                wheel_power_W=round(float(np.mean(p_wheel)), 1),
                leg_power_pos_W=round(float(np.mean(p_leg_pos)), 1))


def _job(kw):
    return run(**kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--S", type=float, default=0.2)
    ap.add_argument("--f", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--h", type=float, default=0.03)
    ap.add_argument("--no-stab", action="store_true")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--wheel-mode", choices=("traction", "full", "free", "locked"), default="traction",
                    help="free/locked: from the stride switch-on, wheels unpowered (spin freely) or braked to 0")
    ap.add_argument("--slip-margin", type=float, default=0.05)
    ap.add_argument("--video", default=None, help="mp4 path (side view, tracking); needs MUJOCO_GL=egl")
    ap.add_argument("--video-from", type=float, default=6.0)
    ap.add_argument("--ramp-mode", choices=("joint", "lift-first"), default="joint",
                    help="how the stride is switched on: S and h together, or full lift first, then stroke")
    ap.add_argument("--ramp", type=float, nargs=2, default=[8.0, 11.0], metavar=("T0", "T1"))
    ap.add_argument("--scene", default="flat", help="scene name under the dhav1w xmls dir (flat, field, field_rough, ...)")
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis/stride_feasibility"))
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.grid:
        print(json.dumps(run(a.S, a.f, a.beta, a.h, stab=not a.no_stab, trace=a.trace,
                             wheel_mode=a.wheel_mode, slip_margin=a.slip_margin,
                             video=a.video, video_from=a.video_from,
                             scene=os.path.join(os.path.dirname(SCENE), f"scene_{a.scene}.xml"),
                             ramp_mode=a.ramp_mode, t_ramp=tuple(a.ramp))))
        return
    jobs = [dict(S=0.0, f=2.0, beta=0.5, h=0.0)]  # pure-rolling baseline
    grid = os.environ.get("STRIDE_GRID", "wide")
    axes = {
        "wide": ((0.15, 0.20, 0.25, 0.30), (1.5, 2.0, 2.5, 3.0), (0.5, 0.55, 0.6), (0.05, 0.06, 0.08)),
        "focus": ((0.25, 0.30, 0.35), (1.25, 1.5, 1.75, 2.0), (0.45, 0.5), (0.04, 0.05, 0.06)),
    }[grid]
    for S, f, beta, h in itertools.product(*axes):
        jobs.append(dict(S=S, f=f, beta=beta, h=h))
    with mp.Pool(a.procs) as pool:
        res = pool.map(_job, jobs)
    with open(os.path.join(a.out, f"grid_{os.environ.get('STRIDE_GRID', 'wide')}.jsonl"), "w") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")
    base = res[0]["v_mean"]
    print(f"pure rolling baseline: {base} m/s")
    cols = ("S", "f", "beta", "h", "u_design", "v_mean", "v_max", "fell_at", "z_min", "rp_max_deg",
            "stab_mean_Nm", "leg_tau_peak_frac", "leg_dq_peak_frac", "stance_slip_mps", "self_contact_pct")
    print("  ".join(c for c in cols))
    for r in sorted(res[1:], key=lambda r: -(r["v_mean"] if r["v_mean"] == r["v_mean"] else -1)):
        print("  ".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
