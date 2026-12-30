"""Actuator torque-speed model for the sim2sim recorders.

Reproduces mjlab's ``DcMotorActuator`` law bit-for-bit, from
``mjlab/actuator/dc_actuator.py::dc_motor_clip``::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
    tau      = clamp(tau_desired, tau_min, tau_max)

The law is asymmetric, so a symmetric magnitude cap cannot express it: at the
no-load speed the motor can still BRAKE at full torque but can no longer DRIVE
at all. The achievable region in (dq, tau) is a parallelogram clipped by
+-effort_limit, not a rectangle.

Everything here is JOINT-side -- the space mjlab clips in. A geared joint such
as the DHAV-1 knee (2:1 after the actuator) reports 2x the motor torque and
half the motor speed.
"""

from __future__ import annotations
from pathlib import Path

import argparse
import os

import numpy as np

# Measured leg actuator (hip / thigh, G = 10; hardware torque-speed sweep, P50 fit of the motoring side, ACTUATOR side):
#     tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)       0 <= w <= 24.3 rad/s   (corner 9.9, zero torque at 24.3)
# The knee has a 2:1 reduction after the actuator: tau_knee(w) = 2 tau(2 w) (plateau 77.4 N.m, zero torque at 12.15 rad/s).
# Wheels keep the DC-motor law. No braking-side data yet; two estimates for the braking side:
#   ``measured_bemf`` (upstream default since 2026-11-27; opt-in here): braking from back-EMF. Along the direction of motion (w >= 0):
#     -38.71 <= tau <= h(w); h = the measured curve up to 24.3 rad/s and 69.9 (1 - w / 24.3) < 0 beyond (forced braking),
#     floored at -38.71. The line is a voltage limit (back-EMF + winding resistance) fitted to the falling part of the
#     measured curve (rmse 0.8 N.m). Assumed: current limit = plateau when braking too, no field weakening, constant bus
#     voltage. A prediction, not a measurement.
#   ``measured`` (the earlier default): braking is the mirror of the motoring curve, so the envelope is symmetric,
#     |tau| <= tau(|w|), and zero beyond the zero-torque speed. Harsher on the policies in simulation.
# ``--leg-motor-curve descriptor`` restores the old legs.
MEAS_PLATEAU = 38.71
MEAS_A0, MEAS_A1, MEAS_A2 = 53.34, -0.9759, -0.04997
MEAS_ZERO_SPEED = 24.3
BEMF_STALL = 69.9            # voltage-only stall torque of the fitted back-EMF line (hip / thigh, actuator side)
MEAS_CURVES = ("measured", "measured_bemf")
MEAS_CORNER = (-MEAS_A1 - np.sqrt(MEAS_A1 ** 2 - 4.0 * MEAS_A2 * (MEAS_A0 - MEAS_PLATEAU))) / (2.0 * MEAS_A2)  # 9.94 rad/s

# Fallback table, mirroring xterra_loco/mjlab/assets/*/‌*_constants.py, used only
# when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a
# substring of the joint name. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # 40 N.m gear-10 leg actuator (dhav1w_constants.py)
    "_hip_joint": (40.0, 19.0315),
    "_thigh_joint": (40.0, 19.0315),
    "_calf_joint": (80.0, 9.5157),  # 2:1 reduction after the motor
    # PLACEHOLDER until the DHAV-1W actuator report lands: 14 N.m stall is
    # measured, the 45 rad/s no-load speed is pinned to the wheel command clip.
    "_wheel_joint": (14.0, 45.0),
}


def motor_model_preset() -> str:
    """XT_MOTOR_MODEL: unset / '' = the v3 hardware envelope (model of record, every existing bench) or 'v4' = the merged
    model (docs/HANDOFF_V16.md section 9). Legs: driving side = the official P50 curve of xTerra's torque-sensor sweep
    (organisers' formula tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), knee 2 tau(2 w)), reverse speed = its point
    mirror (as xTerra's plot, "assumed"); braking (torque against motion; no data) = the full current limit at every speed,
    and past the zero-torque speed forced braking along the fitted back-EMF line 69.9 (1 - w / 24.3) (as training's DC law and
    contributor's measured_bemf); everything raised by the MJCF leg passive loss (0.1 |w| + 0.2 N.m) because the sensor reads NET
    joint torque. Battery: as swept by default (no sag: the legs keep the sweep's speed axis, read as the 27.5 V bus; user
    2026-12-01 "keep it as default for the battery"). Wheels v3.1 (corner 0.585, damping 0.045). Variants:
    BENCH_LEG_MOTOR_CURVE=measured (braking capped by the mirrored driving curve); XT_EVAL_SAG=1 (battery sag, V_oc
    XT_EVAL_VOC default 25.2 V nominal, R_int 0.06 Ohm: speed axis x min(V_bus / 27.5, 1), wheels x V_bus / 25.2)."""
    m = os.environ.get("XT_MOTOR_MODEL", "").strip().lower()
    if m not in ("", "v3", "v4"):
        raise ValueError(f"XT_MOTOR_MODEL={m!r}: expected v3 | v4")
    return "v4" if m == "v4" else "v3"


def default_leg_curve() -> str:
    return os.environ.get("BENCH_LEG_MOTOR_CURVE", "measured_bemf" if motor_model_preset() == "v4" else "motor-curve")


def sag_default() -> bool:
    """Battery sag in eval: XT_EVAL_SAG=1 / 0; unset = OFF for v3 and v4 (the legs run at the sweep's speed axis)."""
    e = os.environ.get("XT_EVAL_SAG")
    return e is not None and e.strip() == "1"


def model_label() -> str:
    """One line describing the actuator physics every rollout of this run uses (for meta.json / reports)."""
    mode, k = resolve_motor_curve(None)
    leg = default_leg_curve()
    if mode != "hardware":
        lab = f"trapezoid k={k:.3f}" if mode == "trapezoid" else "linear (repo)"
    elif motor_model_preset() == "v4":
        lab = ("v4 merged: legs official P50 quadratic, reverse = point mirror, "
               + ("full current-limit braking + forced braking past zero torque (back-EMF line)" if leg == "measured_bemf"
                  else "braking capped by the mirrored driving curve") + ", passive-compensated; wheels v3.1 (corner 0.585, damping 0.045)")
    else:
        lab = f"hardware v3 (legs 38.7 N.m / 24.3 rad/s @ 27.5 V, corner {k:.3f})"
        if leg != "motor-curve":
            lab += f"; LEGS overridden: {leg}"
    lab += (f"; battery sag ON (V_oc {float(os.environ.get('XT_EVAL_VOC', '25.2')):.1f} V, R_int 0.06 Ohm)" if sag_default()
            else "; battery sag OFF (legs at the 27.5 V sweep speed)")
    der = os.environ.get("XT_EVAL_DERATE", "off").strip().lower() or "off"
    return lab + f"; thermal derate {der}"


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("auto", "dcmotor", "ideal"), default="auto",
        help="Torque limit law. 'auto' (default) uses the DC motor torque-speed "
             "curve whenever the checkpoint or the fallback table defines one, "
             "else the flat effort cap. 'ideal' forces the flat cap, which is "
             "what runs before 2026-07-23 used -- pass it to reproduce them.")
    parser.add_argument(
        "--motor-curve", choices=("env", "linear", "trapezoid", "hardware"), default="env",
        help="Torque-speed SHAPE between the deploy.yaml endpoints. 'linear' = the repo law "
             "(stall = peak, torque falls from 0 rad/s). 'trapezoid' = retired k = 0.35 trapezium, now an alias "
             "of 'hardware'. 'env' (default) reads XT_MOTOR_CURVE (unset = 'hardware' since 2026-11-23), so benchmark / "
             "screen subprocesses follow `export XT_MOTOR_CURVE=linear` (repo law) without extra flags. "
             "'hardware' = the measured leg envelope (motor_model.py CURRENT BEST FIT, xTerra torque-sensor P50 fit: "
             "legs 38.7 N.m flat to 9.9 rad/s, zero torque 24.3 rad/s at the 27.5 V sweep bus, i.e. peak x0.9675, "
             "no-load x1.2768, corner 0.407; wheel corner 0.585, assumed).")
    parser.add_argument(
        "--motor-k", type=float, default=None,
        help="Trapezium corner as a fraction of no-load speed (default: XT_MOTOR_K, else the "
             "midpoint of XT_MOTOR_K_LO/HI, else 0.35).")
    parser.add_argument(
        "--derate", choices=("off", "cool", "cold", "warm", "hot"), default=None,
        help="v5 thermal model + derate in sim2sim (mdp/hw.py DERATE_V5, middle of its ranges, legs + A2 wheel), start "
             "temperature 'cool' / 'warm' / 'hot' (0.07 / 0.5 / 0.85 of the way from ambient to the derate knee; shared "
             "robots). 'cold' = 'cool'. Default: XT_EVAL_DERATE, else off (old reports unchanged).")
    parser.add_argument(
        "--sag", action="store_true", default=None,
        help="v5 battery sag in sim2sim: bus = V_oc - I R_int (V_oc XT_EVAL_VOC, default 25.2 V; R_int 0.06 Ohm); leg "
             "no-load scales with V/27.5, wheel with V/25.2, both capped at 1.0 (as training). Default: XT_EVAL_SAG (unset = OFF).")
    parser.add_argument(
        "--leg-motor-curve", choices=("motor-curve", *MEAS_CURVES, "descriptor"),
        default=default_leg_curve(),
        help="Leg (hip / thigh / calf) law override. 'motor-curve' (default) = the legs follow --motor-curve (the v3 "
             "hardware envelope, the law training uses). The rest come from upstream-branch 'measured_bemf' = "
             "quadratic fit of the hardware sweep, tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) (knee 2 tau(2 w)), "
             "braking from a back-EMF estimate (their default; a prediction, no braking data); 'measured' = same motoring "
             "side, braking mirrors it; 'descriptor' = the DC-motor law from the checkpoint's deploy.yaml. Wheels always "
             "follow --motor-curve. Env: BENCH_LEG_MOTOR_CURVE.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


def _hw_mm():
    _mm = _load_motor_model()
    return _mm


WHEEL_FREE_SPIN = 40.0  # rad/s, dhav1w_constants.WHEEL_MAX_SPEED: wheel free-spin balance to preserve


def resolve_motor_curve(args=None) -> tuple[str, float]:
    """('linear' | 'trapezoid', k). CLI wins over the environment; the environment uses the same
    variables as training (XT_MOTOR_CURVE, XT_MOTOR_K or the XT_MOTOR_K_LO/HI band)."""
    import os
    mode = getattr(args, "motor_curve", "env") if args is not None else "env"
    if mode in (None, "env"):
        # default since 2026-11-23: the hardware envelope (motor model v3); XT_MOTOR_CURVE=linear for the repo law
        mode = os.environ.get("XT_MOTOR_CURVE", "hardware").strip().lower() or "hardware"
        if mode in ("0", "off"):
            mode = "linear"
    if mode not in ("linear", "trapezoid", "hardware"):
        raise ValueError(f"motor curve {mode!r}: expected linear | trapezoid | hardware")
    if mode == "trapezoid":   # the k = 0.35 trapezium is retired (2026-11-22): it now means the v3 hardware envelope
        mode = "hardware"
    if motor_model_preset() == "v4":   # the merged model is built on the hardware path (wheel corner / damping)
        mode = "hardware"
    if mode == "hardware":
        _mm = _load_motor_model()
        return mode, float(_mm.HW_CORNER_FRAC)
    k = getattr(args, "motor_k", None) if args is not None else None
    if k is None:
        if os.environ.get("XT_MOTOR_K"):
            k = float(os.environ["XT_MOTOR_K"])
        elif os.environ.get("XT_MOTOR_K_LO") or os.environ.get("XT_MOTOR_K_HI"):
            k = 0.5 * (float(os.environ.get("XT_MOTOR_K_LO", "0.30")) + float(os.environ.get("XT_MOTOR_K_HI", "0.40")))
        else:
            k = 0.35
    if not 0.0 <= k < 1.0:
        raise ValueError(f"motor k {k}: expected 0 <= k < 1")
    return mode, (float(k) if mode == "trapezoid" else 0.0)


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.source = ["none"] * n

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] == "dc_motor"
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        self.meas = np.zeros(n, dtype=bool)       # joints on the measured quadratic curve (--leg-motor-curve)
        self.tm = np.ones(n)                       # torque multiplier of that curve (knee 2)
        self.kstr = np.ones(n)                     # strength perturbation (scale_strength / fail_joint)
        self.leg_curve = getattr(args, "leg_motor_curve", default_leg_curve())
        self.pb = np.zeros(n)                      # v4: MJCF passive loss of the measured joints, b |dq| + f (joint side)
        self.pf = np.zeros(n)
        self.meas_comp = False
        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        self.v_nl_net = self.v_nl.copy()   # NET no-load (output minus MJCF passive loss reaches 0): for limits / metrics
        # Hardware envelope (motor_model.py CURRENT BEST FIT; 'trapezoid' resolves to it). Same law as training.
        self.motor_curve, self.motor_k = resolve_motor_curve(args)
        if self.motor_curve == "hardware" and args.actuator_model != "ideal":
            _mm = _load_motor_model()
            for i, jn in enumerate(self.names):
                if not self.active[i]:
                    continue
                if "wheel" not in jn and self.leg_curve != "motor-curve":
                    continue
                if "wheel" in jn:
                    self.sat[i] = self.effort[i] / (1.0 - _mm.WHEEL_CORNER_FRAC)
                else:
                    F = self.effort[i] * _mm.HW_PEAK_SCALE
                    vnl = self.v_nl[i] * _mm.HW_NOLOAD_SCALE
                    S = F / (1.0 - _mm.HW_CORNER_FRAC)
                    # the fit is net joint torque; MJCF leg damping / friction come on top -> compensate below
                    sp = _mm.HW_SPECS["calf" if "calf" in jn else "thigh"]
                    self.v_nl_net[i] = vnl
                    if _mm.HW_COMPENSATE_PASSIVE:
                        F, S, vnl = _mm.compensate_passive(F, S, vnl, sp.joint_damping, sp.frictionloss,
                                                           _mm.HW_CORNER_FRAC)
                    self.effort[i], self.sat[i], self.v_nl[i] = F, S, vnl
        curve = self.leg_curve
        if curve not in ("motor-curve", *MEAS_CURVES, "descriptor"):
            raise ValueError(f"unknown leg motor curve {curve!r}")
        self.bemf = curve == "measured_bemf"
        if args.actuator_model != "ideal" and curve in MEAS_CURVES:
            for i, jn in enumerate(self.names):
                if jn.endswith(("_hip_joint", "_thigh_joint")):
                    tm = 1.0
                elif jn.endswith("_calf_joint"):
                    tm = 2.0
                else:
                    continue
                self.meas[i], self.tm[i] = True, tm
                self.effort[i] = tm * MEAS_PLATEAU
                self.sat[i] = tm * MEAS_A0                       # extrapolated stall torque of the fit
                self.v_nl[i] = MEAS_ZERO_SPEED / tm              # zero-torque speed
                self.source[i] = "measured"
                self.v_nl_net[i] = self.v_nl[i]
            if motor_model_preset() == "v4":
                # the sweep is NET joint torque (sensor on the joint side); the sim subtracts the MJCF passive loss on top,
                # so raise the actuator side by it (as motor_model.compensate_passive does for the v3 linear law)
                _mm = _hw_mm()
                for i, jn in enumerate(self.names):
                    if self.meas[i]:
                        sp = _mm.HW_SPECS["calf" if "calf" in jn else "thigh"]
                        self.pb[i], self.pf[i] = float(sp.joint_damping), float(sp.frictionloss)
                self.meas_comp = True
        self._refresh()

    def apply_to_mujoco(self, model) -> list[str]:
        """Hardware curve only: set the passive wheel damping as training does. v3.1 (default): the nominal
        motor_model.WHEEL_DAMPING (calibrated to xTerra's 3.44 m/s rolling figure). XT_WHEEL_LOSS=freespin (v3):
        re-derive it so the wheel free-spins at WHEEL_FREE_SPIN (sat*(1 - W/v_nl) = frictionloss + damping*W).
        Call once after the model is built, before any strength/speed perturbation. Returns a log line per
        patched joint. The eval XML's wheel contact (condim 6, rolling 0.01 m) is left as the organisers set it."""
        if self.motor_curve not in ("trapezoid", "hardware"):
            return []
        import mujoco
        _mm = _load_motor_model()
        v31 = _mm.wheel_loss_model() == "v3.1"   # v3.1: nominal damping set directly (motor_model.WHEEL_DAMPING)
        out = []
        for i, jn in enumerate(self.names):
            if "_wheel_joint" not in jn or not self.active[i]:
                continue
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                continue
            dof = int(model.jnt_dofadr[jid])
            old = float(model.dof_damping[dof])
            new = _mm.WHEEL_DAMPING if v31 else \
                (self.sat[i] * (1.0 - WHEEL_FREE_SPIN / self.v_nl[i]) - float(model.dof_frictionloss[dof])) / WHEEL_FREE_SPIN
            model.dof_damping[dof] = new
            out.append(f"{jn} damping {old:.5f} -> {new:.5f}")
        return out

    def _refresh(self) -> None:
        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        # Corner speed where the sloped curve meets the continuous cap (sat = 0, a dead motor, must not give nan).
        with np.errstate(invalid="ignore", divide="ignore"):
            self.v_corner = np.where(
                self.active, self.v_nl * (1.0 + self.effort / np.where(self.sat > 0, self.sat, 1e-9)), np.inf)
        self.v_corner = np.where(self.meas, MEAS_CORNER * self.v_nl / MEAS_ZERO_SPEED, self.v_corner)

    def fail_joint(self, i: int, k: float) -> None:
        """Scale ONE joint's torque curve by ``k`` from now on (--joint-fail; 0 = dead motor)."""
        self.effort[i] *= k
        self.sat[i] *= k
        self.kstr[i] *= k
        active = self.active.copy()
        self._refresh()
        self.active = active

    def scale_strength(self, k: float) -> None:
        """Scale the torque side of every curve (stall torque and continuous cap) by ``k``.

        The no-load speed is a property of the motor's back-EMF and supply voltage, not
        its torque constant, so it is left alone; the corner speed is recomputed."""
        self.effort = self.effort * float(k)
        self.sat = self.sat * float(k)
        self.kstr = self.kstr * float(k)
        self._refresh()

    def scale_speed(self, k: float) -> None:
        """Scale every motor's no-load speed (the omega cap of the torque-speed curve) by ``k``: a different
        supply voltage / back-EMF constant. Torque at stall is unchanged; the corner speed moves with it."""
        self.v_nl = self.v_nl * float(k)
        self.v_nl_net = self.v_nl_net * float(k)
        self._refresh()

    def _sm(self):
        """Speed multiplier of the measured curve, from the no-load speed (so scale_speed and battery sag apply)."""
        return MEAS_ZERO_SPEED / self.v_nl

    def _meas_mag(self, dq_abs):
        """Motoring-side torque magnitude of the measured curve for the measured joints, at joint speeds ``dq_abs``."""
        m = self.meas
        w = self._sm()[m] * dq_abs
        poly = np.where(w <= MEAS_ZERO_SPEED, MEAS_A0 + MEAS_A1 * w + MEAS_A2 * w * w, 0.0)
        return np.clip(np.minimum(poly, MEAS_PLATEAU), 0.0, None) * self.tm[m] * self.kstr[m]

    @staticmethod
    def _meas_comp_limits(dq, sm, tm, kstr, pb, pf, bemf=True):
        """(tau_min, tau_max) of the v4 leg law at signed joint speeds ``dq`` (actuator side; NET = actuator - passive).
        Driving NET torque = the P50 quadratic (plateau 38.71 x tm, w = sm |dq|, zero at 24.3), point-mirrored for reverse
        speed. Past the zero-torque speed: bemf -> forced braking along 69.9 (1 - w / 24.3) (floored at -plateau); mirrored
        -> 0. Braking (torque against motion): bemf -> the full actuator current limit A at every speed; mirrored -> the
        driving curve minus the passive loss. A = actuator-side plateau = 38.71 tm kstr + pf + pb x half the corner speed
        (motor_model.compensate_passive's flat top). Passive p = pb |dq| + pf is added when driving (the sim subtracts it)."""
        dq = np.asarray(dq, dtype=np.float64)
        a = np.abs(dq)
        w = sm * a
        quad = MEAS_A0 + MEAS_A1 * w + MEAS_A2 * w * w
        inside = w <= MEAS_ZERO_SPEED
        drive = np.where(inside, np.clip(np.minimum(quad, MEAS_PLATEAU), 0.0, None),
                         np.maximum(BEMF_STALL * (1.0 - w / MEAS_ZERO_SPEED), -MEAS_PLATEAU) if bemf else 0.0) * tm * kstr
        p = pb * a + pf
        A = MEAS_PLATEAU * tm * kstr + pf + pb * 0.5 * MEAS_CORNER / sm
        a_fwd = np.minimum(drive + p, A)                   # max torque along the motion (negative = forced braking)
        a_brk = A if bemf else np.clip(np.clip(drive, 0.0, None) - p, 0.0, None)   # max torque against the motion
        a_brk = np.broadcast_to(a_brk, a.shape).astype(np.float64)
        still = a < 1e-6
        a_st = np.minimum(MEAS_PLATEAU * tm * kstr + pf, A)
        fwd = dq >= 0
        hi = np.where(still, a_st, np.where(fwd, a_fwd, a_brk))
        lo = np.where(still, -a_st, np.where(fwd, -a_brk, -a_fwd))
        return lo, hi

    def _bemf_limits(self, dq, sm, tm, kstr):
        """(tau_min, tau_max) of the back-EMF law at signed joint speeds ``dq``."""
        w = sm * np.abs(dq)
        poly = np.where(w <= MEAS_ZERO_SPEED, MEAS_A0 + MEAS_A1 * w + MEAS_A2 * w * w,
                        BEMF_STALL * (1.0 - w / MEAS_ZERO_SPEED))
        # below the zero-torque speed the fit is >= 0 (the clip only trims its 0.1 N.m tail); beyond, it is forced braking
        poly = np.where(w <= MEAS_ZERO_SPEED, np.maximum(poly, 0.0), poly)
        full = MEAS_PLATEAU * tm * kstr
        h = np.clip(poly * tm * kstr, -full, full)
        fwd = dq >= 0
        return np.where(fwd, -full, -h), np.where(fwd, h, full)

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        hi = self.effort.copy()
        lo = -self.effort.copy()
        if self.any_dc:
            a = self.active & ~self.meas
            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])
            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])
            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
        if self.meas.any():
            m = self.meas
            dm = dq[m]
            if self.meas_comp:
                lo[m], hi[m] = self._meas_comp_limits(dm, self._sm()[m], self.tm[m], self.kstr[m], self.pb[m], self.pf[m],
                                                      self.bemf)
            elif self.bemf:
                lo[m], hi[m] = self._bemf_limits(dm, self._sm()[m], self.tm[m], self.kstr[m])
            else:
                mag = self._meas_mag(np.abs(dm))
                # motoring AND braking follow the curve (braking = mirror of the motoring data, no braking data yet)
                hi[m] = mag
                lo[m] = -mag
        return lo, hi

    def envelope(self, i: int, v):
        """(bottom, top) torque envelope of joint ``i`` over joint speeds ``v`` (for the plots)."""
        v = np.asarray(v, dtype=np.float64)
        if self.meas[i]:
            if self.meas_comp:
                return self._meas_comp_limits(v, self._sm()[i], self.tm[i], self.kstr[i], self.pb[i], self.pf[i], self.bemf)
            if self.bemf:
                return self._bemf_limits(v, self._sm()[i], self.tm[i], self.kstr[i])
            w = self._sm()[i] * np.abs(v)
            poly = np.where(w <= MEAS_ZERO_SPEED, MEAS_A0 + MEAS_A1 * w + MEAS_A2 * w * w, 0.0)
            mag = np.clip(np.minimum(poly, MEAS_PLATEAU), 0.0, None) * self.tm[i] * self.kstr[i]
            return -mag, mag
        vc = float(self.v_corner[i])
        vcl = np.clip(v, -vc, vc)
        sat, v_nl, eff = float(self.sat[i]), float(self.v_nl[i]), float(self.effort[i])
        return np.maximum(sat * (-1 - vcl / v_nl), -eff), np.minimum(sat * (1 - vcl / v_nl), eff)

    def enable_v5(self, derate: str | None, sag: bool, dt: float) -> list[str]:
        """v5 eval physics (docs/V5_PLAN.md 2.1, 2.8): derate + battery sag, same models as mdp/hw.py at nominal
        parameters. Call once after apply_to_mujoco / perturbations. Returns log lines."""
        import os
        self.dt = float(dt)
        n = len(self.names)
        self.is_wheel = np.array(["wheel" in jn for jn in self.names])
        self.is_calf = np.array(["calf" in jn for jn in self.names])
        out = []
        mode = derate if derate is not None else (os.environ.get("XT_EVAL_DERATE", "off").strip().lower() or "off")
        mode = {"cold": "cool"}.get(mode, mode)
        self.d5 = None
        if mode in ("cool", "warm", "hot"):
            from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hwm
            mm = _hw_mm()
            kt = np.array([_hwm._joint_kt(mm.HW_LEG_NOLOAD / (2.0 if c else 1.0), mm.HW_V_REF) if not w
                           else _hwm._joint_kt(45.0) for w, c in zip(self.is_wheel, self.is_calf)])
            r = np.where(self.is_wheel, _hwm.R_PP_WHEEL, _hwm.R_PP_LEG)
            pk = np.where(np.isfinite(self.effort), self.effort, 1.0)
            t_amb, t_k1 = 27.5, 85.0                       # middle of training's 15-40 / 75-95 C ranges
            h = {"cool": 0.07, "warm": 0.5, "hot": 0.85}[mode]
            self.d5 = dict(pk=pk, kcu=1.5 * (r / 2.0) / kt ** 2, C=np.where(self.is_wheel, 450.0, 425.0), R=2.0, c_v=0.15,
                           alpha=0.0039, t_amb=t_amb, t_k1=t_k1, knee_k=15.0, floor=np.full(n, 0.325),
                           T=np.full(n, t_amb + h * (t_k1 - t_amb)), on_f=np.full(n, float(os.environ.get("XT_EVAL_FAST_ON", "0.725"))),
                           ramp=0.10, rel=0.05,
                           tau_f=2.0, t2f=np.zeros(n), latch=np.zeros(n, bool), f=np.ones(n), speed=0.0)
            out.append(f"v5 thermal model, {mode} start ({h:.2f} of ambient->knee: {self.d5['T'][0]:.1f} C), knee {t_k1} C, "
                       f"C 425 J/K, R 2 K/W")
        do_sag = bool(sag) if sag is not None else sag_default()
        self.sag = None
        if do_sag:
            from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hwm
            mm = _hw_mm()
            kt = np.array([_hwm._joint_kt(mm.HW_LEG_NOLOAD / (2.0 if c else 1.0), mm.HW_V_REF) if not w
                           else _hwm._joint_kt(45.0) for w, c in zip(self.is_wheel, self.is_calf)])
            r = np.where(self.is_wheel, _hwm.R_PP_WHEEL, _hwm.R_PP_LEG)
            self.sag = dict(voc=float(os.environ.get("XT_EVAL_VOC", "25.2")), r_int=0.06, kcu=1.5 * (r / 2.0) / kt ** 2,
                            i_bus=0.0, v=float(os.environ.get("XT_EVAL_VOC", "25.2")), vnl0=self.v_nl.copy(),
                            vref=np.where(self.is_wheel, 25.2, mm.HW_V_REF), p_idle=40.0)
            out.append(f"v5 battery sag: V_oc {self.sag['voc']:.1f} V, R_int 0.06 Ohm")
        return out

    def clip(self, tau_desired, dq):
        """Apply the torque-speed limit. Returns (tau_applied, tau_min, tau_max)."""
        sg = getattr(self, "sag", None)
        if sg is not None:   # speed axis follows the sagged bus (capped at the curve's own reference)
            self.v_nl = sg["vnl0"] * np.minimum(sg["v"] / sg["vref"], 1.0)
        lo, hi = self.limits(dq)
        d5 = getattr(self, "d5", None)
        if d5 is not None:
            lo, hi = lo * d5["f"], hi * d5["f"]
        tau = np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi)
        dt = getattr(self, "dt", 0.0005)
        if d5 is not None:
            w_ = np.asarray(dq, dtype=np.float64)
            p_heat = d5["kcu"] * tau * tau * (1.0 + d5["alpha"] * (d5["T"] - 25.0)) + 0.2 * np.abs(w_)
            p_cool = (d5["T"] - d5["t_amb"]) * (1.0 + d5["c_v"] * d5["speed"]) / d5["R"]
            d5["T"] = d5["T"] + dt * (p_heat - p_cool) / d5["C"]
            af = min(1.0, dt / d5["tau_f"])
            d5["t2f"] = (1 - af) * d5["t2f"] + af * tau * tau
            xf = np.sqrt(d5["t2f"]) / d5["pk"] - (d5["on_f"] - d5["rel"] * d5["latch"])
            f_fast = np.clip(1.0 - xf / d5["ramp"] * (1.0 - d5["floor"]), 0.0, None)
            f_th = 1.0 - (1.0 - d5["floor"]) * np.clip((d5["T"] - d5["t_k1"]) / d5["knee_k"], 0.0, 1.0)
            d5["f"] = np.maximum(np.minimum(np.minimum(f_fast, f_th), 1.0), d5["floor"])
            d5["latch"] = xf > 0.0
            d5["fmin"] = np.minimum(d5.get("fmin", np.ones_like(d5["f"])), d5["f"])
            d5["tmax"] = np.maximum(d5.get("tmax", d5["T"].copy()), d5["T"])
        if sg is not None:
            w = np.asarray(dq, dtype=np.float64)
            p = float(np.abs(tau * w).sum() + (sg["kcu"] * tau * tau).sum() + sg["p_idle"])
            a = min(1.0, dt / 0.1)
            sg["i_bus"] = (1 - a) * sg["i_bus"] + a * p / max(sg["v"], 18.0)
            sg["v"] = max(sg["voc"] - sg["i_bus"] * sg["r_int"], 18.0)
            sg.setdefault("log", []).append((sg["v"], sg["i_bus"], p))   # per physics step, for v5_state's window stats
        return tau, lo, hi

    def v5_state(self) -> dict:
        """Derate factors and bus voltage for metrics (None when disabled)."""
        d5, sg = getattr(self, "d5", None), getattr(self, "sag", None)
        fm = d5.get("fmin", d5["f"]) if d5 is not None else None
        return {"T_max": float(d5.get("tmax", d5["T"]).max()) if d5 is not None else None,
                "T_end": float(d5["T"].max()) if d5 is not None else None,
                "derate_min": float(fm.min()) if d5 is not None else None,
                "derate_joint": self.names[int(np.argmin(fm))] if d5 is not None else None,
                "v_bus": sg["v"] if sg is not None else None,
                **self._sag_window_stats()}

    def _sag_window_stats(self) -> dict:
        """Battery over the steady window (t >= XT_EVAL_STEADY_T, default 6 s; whole run if shorter): bus voltage mean /
        min, pack current mean / max, electrical power mean / max. scripts/v5/dash_probe.py reads these."""
        sg = getattr(self, "sag", None)
        if sg is None or not sg.get("log"):
            return {}
        arr = np.asarray(sg["log"], dtype=np.float64)
        k = int(float(os.environ.get("XT_EVAL_STEADY_T", "6.0")) / max(getattr(self, "dt", 0.0005), 1e-6))
        w = arr[k:] if k < len(arr) - 10 else arr
        return {"v_bus_mean": float(w[:, 0].mean()), "v_bus_min": float(w[:, 0].min()),
                "i_bus_mean": float(w[:, 1].mean()), "i_bus_max": float(w[:, 1].max()),
                "p_elec_mean": float(w[:, 2].mean()), "p_elec_max": float(w[:, 2].max()),
                "steady_t": float(os.environ.get("XT_EVAL_STEADY_T", "6.0"))}

    def describe(self) -> str:
        if not self.any_dc:
            return ("[INFO] Actuator model: ideal PD (flat effort cap), "
                    "no torque-speed droop.")
        srcs = sorted({s for s in self.source if s != "none"})
        shape = ("TRAPEZOID, flat to k=%.3f x no-load" % self.motor_k) if self.motor_curve == "trapezoid" else \
            ("HARDWARE envelope v3 (legs %.1f N.m flat to k=%.3f, no-load x%.4f @ 27.5 V; wheel corner %.3f assumed)"
             % (40.0 * _hw_mm().HW_PEAK_SCALE, self.motor_k, _hw_mm().HW_NOLOAD_SCALE, _hw_mm().WHEEL_CORNER_FRAC)) \
            if self.motor_curve == "hardware" else "linear"
        if motor_model_preset() == "v4":
            shape = "MOTOR MODEL v4 (merged): " + model_label()
        elif self.leg_curve != "motor-curve":
            shape += f"; LEGS OVERRIDDEN by --leg-motor-curve {self.leg_curve}"
        lines = [f"[INFO] Actuator model: DC motor torque-speed curve, {shape} "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]
        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (round(float(self.effort[i]), 3), round(float(self.sat[i]), 3),
                   round(float(self.v_nl[i]), 4), self.source[i])
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if np.isfinite(sat):
                v_corner = (MEAS_CORNER * v_nl / MEAS_ZERO_SPEED if src == "measured"
                            else v_nl * (1.0 + eff / sat))
                flat = (f"  flat_to={v_nl * (1.0 - eff / sat):5.2f} rad/s"
                        if sat > eff + 1e-9 and src != "measured" else "")
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s{flat}  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)


def _load_motor_model():
    """Import dhav1w motor_model without pulling in mjlab when running standalone MuJoCo."""
    try:
        from xterra_loco.mjlab.assets.dhav1w import motor_model as _mm
        return _mm
    except ModuleNotFoundError:
        import importlib.util
        mm_path = Path(__file__).resolve().parent.parent / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "motor_model.py"
        spec = importlib.util.spec_from_file_location("_flash_motor_model", mm_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
