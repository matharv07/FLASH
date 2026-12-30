"""Gait lab: score a parametrised hybrid (leg-stroke + wheel-roll) gait on the real DHAV-Hy MJCF, no policy.

For a body moving at constant forward speed v, level and at constant height, every leg follows a periodic
wheel-hub path in its leg plane:
  stance (fraction beta of the cycle): hub moves straight backward at u = v - w_wheel * r at constant height,
      so the wheel rolls without slip at w_wheel (Rule 1: every grounded hub must sweep back at v - w r);
  swing: quintic in x that leaves and lands with the stance velocity (-u, zero acceleration: ground-speed-matched
      touchdown), and a sin^2 lift of `lift` m in z (zero vertical speed at touchdown: soft landing).
Joint angles by analytic 2-link IK (thigh 0.25 m, calf-to-axle 0.2209 m, checked against MuJoCo FK).

Floating-base inverse dynamics (mj_inverse, base at constant velocity) gives the generalised force the whole
robot needs. Ground forces on the stance wheels are half-sine bumps per stance, scaled (front / rear separately)
so that, averaged over the cycle, they carry the weight and balance the pitch moment; each also carries a
propulsive force c_rr * Fz. Then
  joint torques = qfrc_inverse[joints] - J^T F                (what the motors must give)
  base residual = qfrc_inverse[base]   - J^T F                (zero-mean wrench the body is left with; integrated
                                                               through the whole-robot inertia it is the heave /
                                                               pitch / roll / yaw rocking the policy must absorb)
Self-collision clearance: MuJoCo narrow phase with a 10 cm margin over every robot geom pair at every sample.

Everything is an idealised lower bound (perfect tracking, no impacts, no slip, prescribed GRF shape); use it to
rank gaits and to pick reference parameters, then confirm in training / sim2sim.

  python scripts/gait/gait_lab.py --gait trot --v 6 --f 3.3 --beta 0.2 --w 29        # one gait, full report
  python scripts/gait/gait_lab.py --search --v 6                                       # constrained grid search
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
LEGS = ("FL", "FR", "RL", "RR")
L1, L2, R_WHEEL = 0.25, 0.22088353, 0.086

# v3 motor envelope (docs/MOTOR_MODEL_V3.md, motor_model.py CURRENT BEST FIT): flat top F to k * w_nl, then
# S (1 - w / w_nl). Leg no-load speeds are at V_REF_LEG (27.5 V, xTerra's torque-sensor sweep), the wheel's at V_SPEC.
ENV = {"hip": (38.7, 24.3), "thigh": (38.7, 24.3), "calf": (77.4, 12.15), "wheel": (14.0, 45.0)}
CORNER = 0.585          # wheel (assumed)
CORNER_LEG = 9.9 / 24.3  # 0.407, measured
V_REF_LEG = 27.5
# weakest randomised robot in training (mdp/hw.py hw_reset): strength 0.80, leg corner 0.37, wheel corner 0.45,
# speed spread 0.95, 24 V pack; the wheel damping is re-derived so free spin stays at 40 rad/s
WEAK = {"strength": 0.80, "corner_leg": 0.37, "corner_wheel": 0.45, "speed": 0.95}   # x bus sag (computed)
WHEEL_FREE_SPIN, WHEEL_FL = 40.0, 0.2


# copper-loss analogue (docs/TARGET_METRICS.md section 3): Kt at the joint output [N.m/A], R [Ohm]
KT = {"hip": 0.93, "thigh": 0.93, "calf": 1.86}   # 1.5 * 0.95 * 27.5 / sqrt(3) / 24.3 (v3 envelope)
R_PH = 0.32
BATT = {"nominal": (25.2, 0.06), "weak": (24.0, 0.08)}   # open-circuit V, internal R [Ohm] (hw_reset ranges)
V_SPEC = 25.2
WHEEL_MODEL = {"m": "hw"}   # hw: hw.py (damping re-derived so free spin = 40 rad/s, zero net torque at 40)
                            # loaded40: 40 rad/s is a loaded figure, no extra damping (free spin from the envelope)


def bus_voltage(P, v_oc, r):
    """Steady bus voltage under electrical load P: V = V_oc - (P / V) r."""
    disc = v_oc * v_oc - 4 * P * r
    return (v_oc + np.sqrt(max(disc, 0.0))) / 2


WHEEL_KD = 0.5          # deploy.yaml wheel damping: the wheel is a VELOCITY PD, tau = kd (w_target - w), then the envelope
WHEEL_TARGET_MAX = {"v": 40.0}   # highest target the policy uses without penalty (target_beyond_range wheel_soft); hard clip 45


def wheel_net_torque(w, weak=False, v_scale=1.0):
    """Net propulsive wheel torque at rolling speed w: min(drive envelope (no-load scaled by the bus), the velocity-PD
    cap kd (w_target_max - w)) minus the passive loss. Model 'hw' re-derives the damping at reset (bus at spec) so free
    spin is 40 rad/s on every robot. 2026-11-20 correction: the PD cap was missing, and it is the binding term at the
    dash (net push ~0 at 33.6 rad/s with targets <= 40; NEXT_RUN_PLAN 3.5 CORRECTION)."""
    F, wnl = ENV["wheel"]
    k = CORNER
    if weak:
        F, wnl, k = F * WEAK["strength"], wnl * 0.95, WEAK["corner_wheel"]
    sat = F / (1 - k)
    damp = (sat * (1 - WHEEL_FREE_SPIN / wnl) - WHEEL_FL) / WHEEL_FREE_SPIN if WHEEL_MODEL["m"] == "hw" else 0.0
    if WHEEL_MODEL["m"] == "hw":   # v3.1 (motor_model.WHEEL_DAMPING) unless XT_WHEEL_LOSS=freespin
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from xterra_loco.mjlab.assets.dhav1w import motor_model as _MM
        if _MM.wheel_loss_model() == "v3.1":
            damp = _MM.WHEEL_DAMPING
    wnl_b = wnl * v_scale
    env = min(F, sat * max(0.0, 1 - w / wnl_b), WHEEL_KD * max(0.0, WHEEL_TARGET_MAX["v"] - w))
    return env - WHEEL_FL - damp * w


# phase offsets (fraction of the cycle) per leg FL, FR, RL, RR
GAITS = {
    "trot":        (0.00, 0.50, 0.50, 0.00),
    "trot_stag":   (0.00, 0.50, 0.56, 0.06),   # what eval-cluster P2DMid actually does (rear lags front by 0.06)
    "trot_lead":   (0.06, 0.56, 0.50, 0.00),   # rear leads front by 0.06
    "pace":        (0.00, 0.50, 0.00, 0.50),
    "bound":       (0.00, 0.00, 0.50, 0.50),
    "half_bound":  (0.00, 0.10, 0.50, 0.50),
    "gallop_tr":   (0.00, 0.10, 0.55, 0.45),   # transverse gallop: FL, FR, then RR, RL
    "gallop_rot":  (0.00, 0.10, 0.60, 0.50),   # rotary: FL FR, RR RL (contralateral sequence)
    "amble":       (0.00, 0.50, 0.75, 0.25),   # 4-beat lateral sequence
    "pronk":       (0.00, 0.00, 0.00, 0.00),
}


@dataclass
class Gait:
    gait: str = "trot"
    v: float = 6.0            # body speed [m/s]
    f: float = 3.3            # stride frequency [Hz]
    beta: float = 0.20        # stance duty, front legs
    beta_r: float = -1.0      # stance duty, rear legs (-1: same as front)
    w: float = 29.0           # wheel speed in stance [rad/s]
    z0: float = -0.30         # hub height below the thigh joint [m]
    x0f: float = 0.02         # front hub mid-stroke x relative to the thigh joint [m] (+ forward)
    x0r: float = -0.10        # rear hub mid-stroke x
    lift: float = 0.04        # swing hub lift [m]
    splay_f: float = 0.0      # hip abduction outward, front [rad]
    splay_r: float = 0.0      # hip abduction outward, rear [rad]
    c_rr: float = 0.02        # propulsive force per stance wheel / its normal force (rolling + slip losses)
    hip_allow: float = 15.0   # hip-abduction torque the hips carry before lateral ground force takes over [N.m]
    mu_y: float = 0.5         # max lateral / normal force used to null the hip-abduction torque
    drag: float = 0.15        # losses the wheels must overcome, as a fraction of m g (impacts, slip, rolling)
    swing: str = "quintic"    # swing x profile: quintic | cubic
    sag: int = 1             # 1: battery sag from the gait's own electrical power (hw_step); 0: open-circuit bus
    grf_p: float = 1.0        # stance normal-force shape sin(pi s)^p: 1 half-sine, < 1 flatter (lower peak)
    n: int = 240              # samples per cycle
    phases: tuple = field(default_factory=tuple)   # override GAITS[gait]


def ik(x, z):
    """Hub (x forward, z up) relative to the thigh joint in the leg plane -> thigh, calf (knee-back branch)."""
    X, Y = -np.asarray(x), -np.asarray(z)
    D2 = X * X + Y * Y
    c2 = np.clip((D2 - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1)
    q2 = -np.arccos(c2)
    q1 = np.arctan2(X, Y) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return q1, q2


def quintic(p0, v0, p1, v1, T, s):
    """Quintic with zero end accelerations from (p0, v0) to (p1, v1) over T, evaluated at s in [0, 1]."""
    a0, a1, a2 = p0, v0 * T, 0.0
    # solve for a3..a5 with p(1)=p1, p'(1)=v1 T, p''(1)=0
    A = np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], float)
    b = np.array([p1 - a0 - a1 - a2, v1 * T - a1 - 2 * a2, -2 * a2])
    a3, a4, a5 = np.linalg.solve(A, b)
    return a0 + a1 * s + a2 * s**2 + a3 * s**3 + a4 * s**4 + a5 * s**5


def hub_path(g: Gait, leg: str, ph: np.ndarray):
    """Hub x, z in the leg plane and stance mask over the cycle phase array ph in [0, 1)."""
    front = leg[0] == "F"
    beta = g.beta if (front or g.beta_r < 0) else g.beta_r
    u = g.v - g.w * R_WHEEL
    S = u * beta / g.f                     # stance stroke [m]
    x0 = g.x0f if front else g.x0r
    phases = g.phases or GAITS[g.gait]
    p = (ph + phases[LEGS.index(leg)]) % 1.0
    st = p < beta
    x = np.empty_like(p); z = np.full_like(p, g.z0)
    s = p[st] / beta
    x[st] = x0 + S / 2 - S * s
    T_sw = (1 - beta) / g.f
    s = (p[~st] - beta) / (1 - beta)
    if g.swing in ("sinvel", "bang"):
        # hub velocity relative to the body: -u + bump, bump area set so the swing covers +S in T_sw
        p0, Tn = x0 - S / 2, T_sw
        if g.swing == "sinvel":   # v = -u + A sin(pi s): peak accel pi^2/2 (S + u T)/T^2, smooth at mid-swing
            A = (S / Tn + u) * np.pi / 2
            x[~st] = p0 - u * Tn * s + A * Tn * (1 - np.cos(np.pi * s)) / np.pi
        else:                     # bang-bang accel: minimum peak accel 4 (S + u T)/T^2, accel step at mid-swing
            a = 4 * (S + u * Tn) / Tn**2
            t = s * Tn
            x[~st] = np.where(s < 0.5, p0 - u * t + a * t**2 / 2,
                              x0 + S / 2 + u * (Tn - t) - a * (Tn - t) ** 2 / 2)
    elif g.swing == "cubic":   # Hermite: lower peak acceleration, acceleration steps at lift-off / touchdown
        p0, p1, m0 = x0 - S / 2, x0 + S / 2, -u * T_sw
        x[~st] = (2*s**3 - 3*s**2 + 1) * p0 + (s**3 - 2*s**2 + s) * m0 + (-2*s**3 + 3*s**2) * p1 + (s**3 - s**2) * m0
    else:
        x[~st] = quintic(x0 - S / 2, -u, x0 + S / 2, -u, T_sw, s)
    z[~st] = g.z0 + g.lift * np.sin(np.pi * s) ** 2
    load = np.zeros_like(p); load[st] = np.sin(np.pi * p[st] / beta) ** g.grf_p
    return x, z, st, load, S


class Lab:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(XML))          # inverse dynamics: contacts off
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.d = mujoco.MjData(self.m)
        self.mc = mujoco.MjModel.from_xml_path(str(XML))         # clearance: 10 cm margin narrow phase
        self.mc.geom_margin[:] = 0.10
        self.dc = mujoco.MjData(self.mc)
        m = self.m
        self.jn = {}
        for leg in LEGS:
            for j in ("hip", "thigh", "calf", "wheel"):
                jid = m.joint(f"{leg}_{j}_joint").id
                self.jn[(leg, j)] = (m.jnt_qposadr[jid], m.jnt_dofadr[jid], tuple(m.jnt_range[jid]))
        self.wheel = {l: m.body(f"{l}_wheel").id for l in LEGS}
        self.robot_geoms = np.array([i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]])
        self.M = float(sum(m.body_mass))
        self.gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"g{i}" for i in range(m.ngeom)]
        self.gbody = m.geom_bodyid.copy()
        # whole-robot spatial inertia about the base origin at the nominal pose (for the residual rocking)
        d = self.d
        d.qpos[:] = 0; d.qpos[2] = 0.6; d.qpos[3] = 1
        mujoco.mj_forward(m, d)
        Mf = np.zeros((m.nv, m.nv))
        try:
            mujoco.mj_fullM(m, Mf, d.qM)
        except TypeError:
            mujoco.mj_fullM(m, d, Mf)
        self.M6 = Mf[:6, :6].copy()

    def run(self, g: Gait, detail=False):
        m, d = self.m, self.d
        n = g.n
        ph = np.arange(n) / n
        dt = 1.0 / (g.f * n)
        q = {}; st = {}; load = {}; strokes = {}
        for leg in LEGS:
            x, z, s_, ld, S = hub_path(g, leg, ph)
            q1, q2 = ik(x, z)
            q[leg] = (q1, q2); st[leg] = s_; load[leg] = ld; strokes[leg] = S
        def fd(a):
            return (np.roll(a, -1) - np.roll(a, 1)) / (2 * dt)
        dq = {l: (fd(q[l][0]), fd(q[l][1])) for l in LEGS}
        ddq = {l: (fd(dq[l][0]), fd(dq[l][1])) for l in LEGS}
        nv = m.nv
        qfrc = np.zeros((n, nv)); Jf = {l: np.zeros((n, nv, 3)) for l in LEGS}
        clear = np.full(n, 1.0); clear_pair = [None] * n
        jac = np.zeros((3, nv))
        for k in range(n):
            d.qpos[:] = 0; d.qpos[2] = 0.6; d.qpos[3] = 1.0
            d.qvel[:] = 0; d.qacc[:] = 0; d.qvel[0] = g.v
            for leg in LEGS:
                side = 1.0 if leg[1] == "L" else -1.0
                sp = g.splay_f if leg[0] == "F" else g.splay_r
                a, b, _ = self.jn[(leg, "hip")]; d.qpos[a] = side * sp
                a, b, _ = self.jn[(leg, "thigh")]; d.qpos[a] = q[leg][0][k]; d.qvel[b] = dq[leg][0][k]; d.qacc[b] = ddq[leg][0][k]
                a, b, _ = self.jn[(leg, "calf")]; d.qpos[a] = q[leg][1][k]; d.qvel[b] = dq[leg][1][k]; d.qacc[b] = ddq[leg][1][k]
                a, b, _ = self.jn[(leg, "wheel")]; d.qvel[b] = g.w
            mujoco.mj_inverse(m, d)
            qfrc[k] = d.qfrc_inverse
            dc = self.dc
            dc.qpos[:] = d.qpos
            mujoco.mj_kinematics(self.mc, dc); mujoco.mj_collision(self.mc, dc)
            for i in range(dc.ncon):
                c = dc.contact[i]
                if c.dist < clear[k]:
                    clear[k] = c.dist; clear_pair[k] = (self.gname[c.geom1], self.gname[c.geom2])
            for leg in LEGS:
                if st[leg][k]:
                    pt = d.xpos[self.wheel[leg]].copy(); pt[2] -= R_WHEEL
                    mujoco.mj_jac(m, d, jac, None, pt, self.wheel[leg])
                    Jf[leg][k] = jac.T
        # ground forces: Fz = k_group * load, Fx = c_rr Fz; solve k_f, k_r for mean base z-force and pitch balance
        def wrench(leg, scale):
            F = np.zeros((n, 3)); F[:, 2] = scale * load[leg]; F[:, 0] = g.c_rr * F[:, 2]
            return np.einsum("kvi,ki->kv", Jf[leg], F)
        Bf = sum(wrench(l, 1.0) for l in LEGS if l[0] == "F")
        Br = sum(wrench(l, 1.0) for l in LEGS if l[0] == "R")
        A = np.array([[Bf[:, 2].mean(), Br[:, 2].mean()], [Bf[:, 4].mean(), Br[:, 4].mean()]])
        rhs = np.array([qfrc[:, 2].mean(), qfrc[:, 4].mean()])
        try:
            kf, kr = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            kf = kr = np.nan
        JF = kf * Bf + kr * Br
        # lateral ground force per stance wheel that nulls its hip-abduction torque, within |Fy| <= mu_y Fz
        for leg in LEGS:
            hb = self.jn[(leg, "hip")][1]
            Fz_l = (kf if leg[0] == "F" else kr) * load[leg]
            jy = Jf[leg][:, hb, 1]
            need = qfrc[:, hb] - JF[:, hb]
            need = np.sign(need) * np.clip(np.abs(need) - g.hip_allow, 0, None)   # hips carry up to hip_allow
            Fy = np.where(np.abs(jy) > 1e-6, need / np.where(np.abs(jy) > 1e-6, jy, 1.0), 0.0)
            Fy = np.clip(Fy, -g.mu_y * Fz_l, g.mu_y * Fz_l) * st[leg]
            JF = JF + Jf[leg][:, :, 1] * Fy[:, None]
        tau_all = qfrc - JF
        resid = tau_all[:, :6] - tau_all[:, :6].mean(0)
        # rocking: integrate residual acceleration twice (zero-mean periodic)
        acc = np.linalg.solve(self.M6, resid.T).T
        vel = np.cumsum(acc, 0) * dt; vel -= vel.mean(0)
        pos = np.cumsum(vel, 0) * dt; pos -= pos.mean(0)
        rock = np.ptp(pos, 0)
        # per joint stats
        out = {"gait": g.gait, "v": g.v, "f": g.f, "beta": g.beta, "beta_r": g.beta if g.beta_r < 0 else g.beta_r,
               "w": g.w, "u": g.v - g.w * R_WHEEL, "kf": float(kf), "kr": float(kr),
               "stroke_f": strokes["FL"], "stroke_r": strokes["RL"], "z0": g.z0, "lift": g.lift}
        P_pos = P_neg = P_cu = 0.0
        rows = []
        for leg in LEGS:
            for j, qq, ww in (("thigh", q[leg][0], dq[leg][0]), ("calf", q[leg][1], dq[leg][1]), ("hip", None, None), ("wheel", None, None)):
                a, b, rng = self.jn[(leg, j)]
                tau = tau_all[:, b]
                om = ww if ww is not None else (np.full(n, g.w) if j == "wheel" else np.zeros(n))
                P = tau * om
                P_pos += np.clip(P, 0, None).mean(); P_neg += np.clip(P, None, 0).mean()
                if j in KT:
                    P_cu += ((tau / KT[j]) ** 2 * R_PH).mean()
                rows.append((leg, j, qq, tau, om, rng))
        D = g.drag * self.M * 9.81
        P_elec = P_pos + P_cu + D * g.v / 0.8          # + wheel propulsion against the losses (80 % drive efficiency)
        vb_n = bus_voltage(P_elec, *BATT["nominal"]); vb_w = bus_voltage(P_elec, *BATT["weak"])
        sf_n, sf_w = vb_n / V_SPEC, WEAK["speed"] * vb_w / V_SPEC
        if not g.sag:
            sf_n, sf_w = 1.0, WEAK["speed"] * BATT["weak"][0] / V_SPEC
        out["P_elec"] = P_elec; out["v_bus"] = vb_n; out["v_bus_weak"] = vb_w; out["sf_n"] = sf_n; out["sf_w"] = sf_w
        jst = {}
        for leg, j, qq, tau, om, rng in rows:
                F, wnl0 = ENV[j]
                vr = 1.0 if j == "wheel" else V_SPEC / V_REF_LEG   # sf_* are bus / V_SPEC; legs are quoted at 27.5 V
                wnl0 = wnl0 * vr
                wnl = wnl0 * sf_n
                Sl = F / (1 - (CORNER if j == "wheel" else CORNER_LEG))
                drive = np.sign(tau) == np.sign(om)
                avail = np.where(drive, np.minimum(F, Sl * np.clip(1 - np.abs(om) / wnl, 0, None)), F)
                use = np.minimum(np.abs(tau) / np.maximum(avail, 1e-6), 9.99)
                if j != "wheel":
                    Fw, wnw, kw = F * WEAK["strength"], wnl0 * sf_w, WEAK["corner_leg"]
                    Sw = Fw / (1 - kw)
                    avw = np.where(drive, np.minimum(Fw, Sw * np.clip(1 - np.abs(om) / wnw, 0, None)), Fw)
                    use_w = np.minimum(np.abs(tau) / np.maximum(avw, 1e-6), 9.99)
                    spd_w = float(np.abs(om).max() / wnw)
                else:
                    use_w = use; spd_w = 0.0
                key = f"{'F' if leg[0]=='F' else 'R'}_{j}"
                stj = jst.setdefault(key, {"use_max": 0, "use_weak": 0, "use_p95": 0, "near_bound": 0, "speed_frac": 0,
                                           "speed_weak": 0, "rms_peak": 0, "tau_peak": 0, "stop_margin": 9})
                stj["use_max"] = max(stj["use_max"], float(use.max()))
                stj["use_weak"] = max(stj["use_weak"], float(use_w.max()))
                stj["use_p95"] = max(stj["use_p95"], float(np.percentile(use, 95)))
                stj["near_bound"] = max(stj["near_bound"], float((use > 0.9).mean()))
                stj["speed_frac"] = max(stj["speed_frac"], float(np.abs(om).max() / wnl))
                stj["speed_weak"] = max(stj["speed_weak"], spd_w)
                stj["rms_peak"] = max(stj["rms_peak"], float(np.sqrt((tau**2).mean()) / F))
                stj["tau_peak"] = max(stj["tau_peak"], float(np.abs(tau).max()))
                if qq is not None:
                    stj["stop_margin"] = min(stj["stop_margin"], float(min(qq.min() - rng[0], rng[1] - qq.max())))
        out["joints"] = jst
        Mgv = self.M * 9.81 * g.v
        out["P_pos"] = P_pos; out["P_neg"] = P_neg; out["P_cu"] = P_cu
        out["cot_mech_pos"] = P_pos / Mgv
        out["cot_elec_est"] = (P_pos + P_cu) / Mgv                     # legs + wheel passive, no regen
        out["cot_elec_total"] = P_elec / Mgv                           # + wheel propulsion against the losses
        out["cot_elec_regen"] = (P_pos + P_neg + P_cu) / Mgv            # perfect regen (lower bound)
        Fz = {l: (kf if l[0] == "F" else kr) * load[l] for l in LEGS}
        out["grf_peak_bw"] = float(max(Fz[l].max() for l in LEGS) / (self.M * 9.81))
        anyst = np.any([st[l] for l in LEGS], 0)
        out["flight"] = float(1 - anyst.mean())
        out["min_support"] = int(np.sum([st[l] for l in LEGS], 0).min())
        out["heave_cm"] = float(rock[2] * 100); out["surge_cm"] = float(rock[0] * 100)
        out["roll_deg"] = float(np.degrees(rock[3])); out["pitch_deg"] = float(np.degrees(rock[4]))
        out["yaw_deg"] = float(np.degrees(rock[5]))
        kmin = int(np.argmin(clear))
        out["clearance_cm"] = float(clear[kmin] * 100); out["clearance_pair"] = clear_pair[kmin]
        wt = np.abs(tau_all[:, [self.jn[(l, 'wheel')][1] for l in LEGS]]).max()
        Fw, wnl = ENV["wheel"]
        out["wheel_tau_peak"] = float(wt)
        out["wheel_tau_avail"] = float(min(Fw, Fw / (1 - CORNER) * max(0, 1 - g.w / wnl)))
        bsum = sum((g.beta if (l[0] == "F" or g.beta_r < 0) else g.beta_r) for l in LEGS)
        out["prop_margin"] = float(bsum * wheel_net_torque(g.w, False, sf_n) / R_WHEEL / D)
        out["prop_margin_weak"] = float(bsum * wheel_net_torque(g.w, True, sf_w / WEAK["speed"]) / R_WHEEL / D)
        out["wheel_power_frac"] = float((g.v - out["u"]) / g.v)   # share of propulsive power from the wheels
        if detail:
            out["_q"] = q; out["_st"] = st; out["_tau"] = tau_all
        return out


GATES = {  # comfortable on the nominal robot AND legal on the weakest randomised one
    "use_max": 0.85, "use_weak": 1.0, "near_bound": 0.05, "thigh_speed": 0.80, "calf_speed": 0.85, "hip_speed": 0.8,
    "rms_peak": 0.45, "clearance_cm": 4.0, "grf_peak_bw": 2.6, "stop_margin": 0.15,
    "pitch_deg": 4.0, "roll_deg": 3.0, "heave_cm": 2.5, "yaw_deg": 4.0, "prop_margin": 1.3, "prop_margin_weak": 1.0,
}
MOTOR_TAGS = ("thigh", "calf", "hip", "wheel", "prop")
_COMFORT = dict(GATES)


def set_gates(kind="comfort"):
    """comfort: the margins above; legal: only the physical limits (use <= 1, below no-load, budget >= 1)."""
    GATES.clear(); GATES.update(_COMFORT)
    if kind == "legal":
        GATES.update({"use_max": 1.0, "near_bound": 1.0, "thigh_speed": 1.0, "calf_speed": 1.0, "hip_speed": 1.0,
                      "rms_peak": 9.0, "prop_margin": 1.0})


ROBOT = {"mode": "both"}   # both: comfortable nominal AND legal weak | nominal | weak


def check(o):
    fails = []
    mode = ROBOT["mode"]
    for k, s in o["joints"].items():
        if mode != "weak" and s["use_max"] > GATES["use_max"]: fails.append(f"{k} use {s['use_max']:.2f}")
        if mode != "nominal" and "wheel" not in k and s["use_weak"] > GATES["use_weak"]: fails.append(f"{k} weak-use {s['use_weak']:.2f}")
        if mode != "weak" and s["near_bound"] > GATES["near_bound"]: fails.append(f"{k} >0.9 {s['near_bound']:.2f}")
        lim = GATES["calf_speed"] if "calf" in k else GATES["thigh_speed"] if "thigh" in k else 9 if "wheel" in k else GATES["hip_speed"]
        if mode != "weak" and s["speed_frac"] > lim: fails.append(f"{k} speed {s['speed_frac']:.2f}")
        if mode != "nominal" and "wheel" not in k and s["speed_weak"] > 0.97: fails.append(f"{k} weak-speed {s['speed_weak']:.2f}")
        if "wheel" not in k and s["rms_peak"] > GATES["rms_peak"]: fails.append(f"{k} rms {s['rms_peak']:.2f}")
        if s["stop_margin"] < GATES["stop_margin"]: fails.append(f"{k} stop {s['stop_margin']:.2f}")
    if o["clearance_cm"] < GATES["clearance_cm"]: fails.append(f"clear {o['clearance_cm']:.1f}cm {o['clearance_pair']}")
    if o["grf_peak_bw"] > GATES["grf_peak_bw"]: fails.append(f"grf {o['grf_peak_bw']:.2f}BW")
    for k in ("pitch_deg", "roll_deg", "heave_cm", "yaw_deg"):
        if o[k] > GATES[k]: fails.append(f"{k} {o[k]:.1f}")
    if mode != "weak" and o["prop_margin"] < GATES["prop_margin"]: fails.append(f"prop {o['prop_margin']:.2f}")
    if mode != "nominal" and o["prop_margin_weak"] < GATES["prop_margin_weak"]: fails.append(f"prop-weak {o['prop_margin_weak']:.2f}")
    if not np.isfinite(o["kf"]) or o["kf"] < 0 or o["kr"] < 0: fails.append("no GRF balance")
    return fails


def score(o, mode="both"):
    """Worst motor constraint as a fraction of its gate (<= 1: passes). Returns (score, top-3 offenders)."""
    rt = {}
    for k, s in o["joints"].items():
        if "wheel" in k:
            continue
        j = k.split("_")[1]
        if mode != "weak":
            rt[k + " use"] = s["use_max"] / GATES["use_max"]
            rt[k + " spd"] = s["speed_frac"] / (GATES["calf_speed"] if j == "calf" else GATES["thigh_speed"] if j == "thigh" else GATES["hip_speed"])
        if mode != "nominal":
            rt[k + " weak-use"] = s["use_weak"] / GATES["use_weak"]
            rt[k + " weak-spd"] = s["speed_weak"] / 0.97
        rt[k + " stop"] = GATES["stop_margin"] / max(s["stop_margin"], 1e-3)
    if mode != "weak":
        rt["prop"] = GATES["prop_margin"] / max(o["prop_margin"], 1e-3)
    if mode != "nominal":
        rt["prop-weak"] = GATES["prop_margin_weak"] / max(o["prop_margin_weak"], 1e-3)
    top = sorted(rt.items(), key=lambda t: -t[1])[:3]
    return top[0][1], ", ".join(f"{a} {b:.2f}" for a, b in top)


def fmt(o):
    j = o["joints"]
    s = (f"{o['gait']:11s} v {o['v']:.1f} f {o['f']:.2f} b {o['beta']:.2f}/{o['beta_r']:.2f} w {o['w']:4.1f} u {o['u']:.2f} "
         f"S {o['stroke_f']:.2f}/{o['stroke_r']:.2f} | CoT mech+ {o['cot_mech_pos']:.3f} elec {o['cot_elec_est']:.3f} "
         f"(regen {o['cot_elec_regen']:.3f}) | thigh F/R use {j['F_thigh']['use_max']:.2f}/{j['R_thigh']['use_max']:.2f} "
         f"spd {j['F_thigh']['speed_frac']:.2f}/{j['R_thigh']['speed_frac']:.2f} rms {j['F_thigh']['rms_peak']:.2f}/{j['R_thigh']['rms_peak']:.2f} "
         f"| calf use {j['F_calf']['use_max']:.2f}/{j['R_calf']['use_max']:.2f} spd {j['F_calf']['speed_frac']:.2f}/{j['R_calf']['speed_frac']:.2f} "
         f"rms {j['F_calf']['rms_peak']:.2f}/{j['R_calf']['rms_peak']:.2f} | grf {o['grf_peak_bw']:.2f}BW flight {o['flight']:.2f} "
         f"| heave {o['heave_cm']:.1f}cm pitch {o['pitch_deg']:.1f} roll {o['roll_deg']:.1f} yaw {o['yaw_deg']:.1f} "
         f"| clear {o['clearance_cm']:.1f}cm | prop {o['prop_margin']:.2f}/{o['prop_margin_weak']:.2f} "
         f"| weak-use th {max(j['F_thigh']['use_weak'], j['R_thigh']['use_weak']):.2f} ca {max(j['F_calf']['use_weak'], j['R_calf']['use_weak']):.2f} "
         f"| z0 {o.get('z0', 0):.2f} lift {o.get('lift', 0):.2f} | bus {o['v_bus']:.1f}/{o['v_bus_weak']:.1f}V CoTtot {o['cot_elec_total']:.2f}")
    return s


_LAB = None


def _worker(kw):
    global _LAB
    ROBOT["mode"] = kw.pop("_mode", "both")
    WHEEL_MODEL["m"] = kw.pop("_wheel", "hw")
    WHEEL_TARGET_MAX["v"] = kw.pop("_wtmax", 40.0)
    set_gates(kw.pop("_gates", "comfort"))
    if _LAB is None:
        _LAB = Lab()
    g = Gait(**kw)
    try:
        o = _LAB.run(g)
    except Exception as e:  # noqa: BLE001
        return {"kw": kw, "err": repr(e)}
    o["fails"] = check(o); o["kw"] = kw
    return o


def search(args):
    gaits = args.gaits.split(",")
    grid = []
    for gname, f, beta, w, x0f, x0r, sp, z0, lift, sw, gp in itertools.product(
            gaits, args.fs, args.betas, args.ws, args.x0fs, args.x0rs, args.splays, args.z0s, args.lifts, args.swings,
            args.grf_ps):
        for br in (args.beta_rs or [-1.0]):
            grid.append(dict(gait=gname, v=args.v, f=f, beta=beta, beta_r=br, w=w, x0f=x0f, x0r=x0r,
                             splay_f=sp, splay_r=sp, z0=z0, lift=lift, n=args.n, drag=args.drag, swing=sw,
                             grf_p=gp, sag=args.sag_search, _mode=args.robot, _wheel=args.wheel_model,
                             _wtmax=args.wheel_target_max, _gates=args.gates))
    print(f"[search] {len(grid)} gaits at v = {args.v}", file=sys.stderr)
    with mp.Pool(args.workers) as pool:
        res = pool.map(_worker, grid, chunksize=4)
    res = [r for r in res if "err" not in r]
    ROBOT["mode"] = args.robot; set_gates(args.gates)
    if args.out:
        slim = [{k: v for k, v in r.items() if not k.startswith("_")} for r in res]
        Path(args.out).write_text(json.dumps(slim, default=float))
    for gname in gaits:
        rs = [r for r in res if r["gait"] == gname]
        key = (lambda r: [x for x in r["fails"] if any(t in x for t in MOTOR_TAGS)]) \
            if args.motor_only else (lambda r: r["fails"])
        ok = sorted([r for r in rs if not key(r)], key=lambda r: r["cot_elec_est"])
        print(f"\n=== {gname}: {len(ok)} of {len(rs)} pass every gate")
        for r in ok[:args.top]:
            print("  " + fmt(r) + f" | x0 {r['kw']['x0f']:+.2f}/{r['kw']['x0r']:+.2f} grf_p {r['kw']['grf_p']} {r['kw']['swing']}")
        if not ok:
            near = sorted(rs, key=lambda r: score(r, args.robot)[0])[:args.top]
            for r in near:
                sc, worst3 = score(r, args.robot)
                print(f"  [closest, score {sc:.2f}: {worst3}] " + fmt(r) + f" | x0 {r['kw']['x0f']:+.2f}/{r['kw']['x0r']:+.2f}\n      fails: {r['fails']}")


def main():
    ap = argparse.ArgumentParser()
    for k, v in asdict(Gait()).items():
        if k == "phases":
            continue
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--gaits", default=",".join(GAITS))
    ap.add_argument("--fs", type=float, nargs="+", default=[2.5, 3.0, 3.5, 4.0, 4.5])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5])
    ap.add_argument("--beta-rs", type=float, nargs="*", default=None)
    ap.add_argument("--ws", type=float, nargs="+", default=[29, 33, 36, 38])
    ap.add_argument("--x0fs", type=float, nargs="+", default=[0.02])
    ap.add_argument("--x0rs", type=float, nargs="+", default=[-0.10])
    ap.add_argument("--splays", type=float, nargs="+", default=[0.0])
    ap.add_argument("--z0s", type=float, nargs="+", default=[-0.30])
    ap.add_argument("--lifts", type=float, nargs="+", default=[0.04])
    ap.add_argument("--swings", nargs="+", default=["quintic"])
    ap.add_argument("--grf-ps", type=float, nargs="+", default=[1.0])
    ap.add_argument("--robot", choices=("both", "nominal", "weak"), default="both")
    ap.add_argument("--wheel-model", choices=("hw", "loaded40"), default="hw")
    ap.add_argument("--wheel-target-max", type=float, default=40.0,
                    help="highest wheel velocity target without penalty (velocity-PD cap kd (target - w)); v4 uses 45")
    ap.add_argument("--gates", choices=("comfort", "legal"), default="comfort")
    ap.add_argument("--sag-search", type=int, default=1)
    ap.add_argument("--motor-only", action="store_true", help="gate on the motor envelope only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    WHEEL_MODEL["m"] = a.wheel_model; WHEEL_TARGET_MAX["v"] = a.wheel_target_max; ROBOT["mode"] = a.robot; set_gates(a.gates)
    if a.search:
        search(a); return
    kw = {k: getattr(a, k) for k in asdict(Gait()) if k != "phases"}
    lab = Lab()
    o = lab.run(Gait(**kw))
    print(fmt(o))
    print("fails:", check(o) or "none")
    print(json.dumps({k: v for k, v in o.items() if k not in ("joints",) and not k.startswith("_")}, default=float, indent=None))
    for k, s in o["joints"].items():
        print(f"  {k:8s} " + " ".join(f"{a}={b:.2f}" for a, b in s.items()))


if __name__ == "__main__":
    main()
