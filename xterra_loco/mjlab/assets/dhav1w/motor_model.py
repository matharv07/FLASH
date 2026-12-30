"""DHAV-Hy (dhav1w) motor model: a trapezoidal torque-speed estimate on top of the repo's DC law.

WHY
---
`dhav1w_constants.py` sets ``saturation_effort == effort_limit`` on every joint. Under mjlab's
``dc_motor_clip`` this is a pure triangle: drive torque starts falling the moment the joint moves
(``tau_max = tau_peak * (1 - w / w_nl)``) and there is no constant-torque region. A real FOC-driven
BLDC holds its peak (current-limited) torque up to a base speed, then falls as back-EMF eats the
bus voltage: a trapezium. Intel from xTerra (Nov 2026): the DHAV-Hy curve "looks like a trapezium,
and at peak torque the omega can be up to 30-35 % of the max omega".

CURRENT BEST FIT (Nov 22 2026, v3): xTerra torque-sensor P50 fit, supersedes the Nov 19 v2 envelope
------------------------------------------------------------------------------------------------------
xTerra's torque-speed sweep of the G = 10 leg actuator, torque sensor on the joint side, all 12 leg units pooled,
fitted at the per-speed median (P50):
- plateau (flat top) F = 38.7 N.m up to the corner 9.9 rad/s, then a straight line to zero torque at
  24.3 rad/s (the no-load speed). Corner k = 9.9 / 24.3 = 0.407, S = F / (1 - k) = 65.3 N.m.
- bus: xTerra's comparison physics model is drawn at 27.5 V (motor 4 N.m peak = 40 N.m joint); the sweep is read
  as taken on that 27.5 V bus (HW_V_REF). Training scales the leg no-load speed by V_bus / 27.5.
- negative speed: xTerra mirror the P50 line (assumed, not measured). mjlab's dc_motor_clip is point-symmetric,
  so tau_min(w) = -tau_max(-w) reproduces that mirror exactly; the regenerative quadrants keep the full -F.
- calf: the same actuator through the x2 knee transmission: 77.4 N.m, flat to 4.95 rad/s, no-load 12.15 rad/s.
- the data cloud around the P50 line (unit-to-unit spread + sensor noise) is covered by the corner band
  0.37-0.45 and the existing strength / no-load-speed randomisation in mdp/hw.py.
- vs the repo law (40 / 19.03 linear): peak -3 % (x0.9675), no-load +28 % (x1.2768, at 27.5 V), and much more
  mid / high-speed torque: thigh 33.1 vs 14.8 N.m at 12 rad/s, calf 44.6 vs 12.7 N.m at 8 rad/s, calf still
  28.3 N.m at 9.52 rad/s (repo: 0).
- vs v2 (Nov 19: 34.3 N.m flat to 11.7, no-load 20.0, k 0.585): +13 % peak, +22 % no-load, earlier corner; v3 is
  stronger at every speed except 11.5-12.0 rad/s, where the two cross (v2 ahead by < 0.5 N.m).
- the wheel (QDD A2 hub, 14 N.m stall, 45 rad/s no-load unchanged): no envelope data. Corner assumed k = 0.585,
  band 0.45-0.65 (WHEEL_CORNER_FRAC), from three constraints:
    * rated point 3 N.m at 360 rpm (37.7 rad/s) @ 24 V must lie inside the envelope -> k >= ~0.44
      (the repo linear law gives 1.7 N.m there, k = 0.35 only 2.6-3.5);
    * 500 W electrical peak: mechanical peak 14 x k x 45 rad/s = 370 W at k = 0.585 (~74 % efficiency, plausible)
      vs 242 W at k = 0.35 (~48 %, implausible);
    * (v2 only) the leg motors' then-measured k = 0.585; the v3 leg fit has k = 0.407, so this third argument no
      longer holds, but the first two still put the wheel corner at >= ~0.44. Kept at 0.585 until wheel data arrives.
  The free-spin balance at 40 rad/s is kept by re-deriving the wheel joint damping for the chosen k.
- still open: confirm the sweep bus voltage (27.5 V inferred), whether the calf transmission ratio varies over the
  knee stroke, thermal / continuous rating, the wheel envelope.
Use: ``HW_SPECS`` / ``HW_*`` constants below; training ``mdp/hw.py`` (hardware model in most envs, the repo
model in a share of envs for the organisers' sims); sim2sim / benchmark use it by DEFAULT since 2026-11-23
(``XT_MOTOR_CURVE=linear`` for the repo law).

WHAT IS KNOWN (source -> value)
-------------------------------
- `dhav1w_constants.py` / README (main @ 346a09d): hip & thigh 40 N.m peak, no-load 19.0315 rad/s;
  knee = same motor + 2:1 -> 80 N.m, 9.5157 rad/s; leg gear 10:1 (GEAR_RATIO); wheel 14 N.m stall,
  45 rad/s no-load (zero-torque intercept), 40 rad/s reachable free-spin; armature 0.013841 (legs) /
  0.01 (wheel); leg PD kp 40 kd 1; wheel kd 0.5; MJCF joint damping 0.1 legs / 0.03388889 wheel,
  frictionloss 0.2 everywhere.
- xterrarobotics.com/dhav-hy (Nov 2026): hip/thigh 40 N.m, knee 80 N.m, FOC at the joint;
  battery Li-ion 7S4P, 25.2 V nominal / 29.4 V max, 20 Ah (~504 Wh), BMS 100 A, 80 A peak.
- User (Nov 2026): the leg gearbox is 10:1; the wheel hubs are xTerra QDD A2 (published 12 N.m peak,
  360 rpm @ 24 V, 10-24 V, 500 W peak, 20 A max, 550 g) and the real wheel stall torque is 14 N.m
  (the 12 N.m figure is a published cap). 360 rpm @ 24 V = 37.7 rad/s -> 39.6 rad/s at 25.2 V,
  46.2 rad/s at 29.4 V, consistent with the repo's 40 reachable / 45 no-load.
- The URDF's leg velocity 6.8 rad/s / wheel 73 rad/s are WRONG per xTerra and are not used anywhere.

SUPERSEDED BEST FIT (Nov 18 2026, legs and wheel): corner k = 0.35, credible band 0.30-0.40
--------------------------------------------------------------------
Evidence for where the flat top ends, as a fraction of no-load speed:
  a. xTerra intel: "at peak torque omega can be up to 30-35 % of max omega"  -> 0.30-0.35, upper end 0.35.
  b. xTerra: the motor model "would not matter" because their own gearbox and its constraints set the
     output curve -> the output envelope is gearbox-limited, which pulls the corner below the bare
     motor's (losses that grow with speed).
  c. Physics, FOC voltage-ellipse with a bare T-Motor U8 II-class motor (R ~0.32 Ohm phase-phase at
     ~72 rpm/V): 0.52 at 25.2 V, 0.44 at 23 V sag, BEFORE gearbox losses -> 0.35 after them is
     plausible; 0.30 needs heavy losses.
  d. The (wrong-as-a-velocity-limit) URDF value 6.8 rad/s is 0.357 of the 19.03 rad/s hip/thigh no-load,
     i.e. it looks like the speed at peak torque. Circumstantial, but it lands on 0.35.
  e. QDD A2 wheel (reseller: rated 3 N.m at 360 rpm @ 24 V): our wheel envelope must reach that point.
     It does only if 45 rad/s is quoted near 24-25 V (impossible if quoted at 29.4 V full charge), and
     k = 0.35 gives 2.6-3.5 N.m there -> supports k ~0.35 and speeds quoted near nominal voltage.
  f. QDD A2 published 500 W peak power vs our wheel's 242 W peak shaft power at k = 0.35: ~50 %
     efficiency at the max-power point, which is what a DC motor does there.
So k = 0.35 is the best point estimate; 0.30-0.40 covers the remaining doubt.

WHAT IS ASSUMED (flag these when showing the curves)
----------------------------------------------------
1. The endpoints (peak torque, no-load speed) are the repo values; only the shape between changes.
2. Corner at k = 0.35 of no-load speed (see BEST FIT). In the mjlab law this is exactly
   ``saturation_effort = effort_limit / (1 - k)``: no new physics code. The sloped side is straight;
   the physics model bows it slightly outward, gearbox losses pull it back, so straight is fair.
3. The repo no-load speeds are quoted at the 25.2 V nominal bus (evidence e says "near nominal").
   No-load and base speed scale with bus voltage; peak torque does not (current / gearbox limit).
   So battery state of charge moves the sloped edge: x1.17 at 29.4 V, x0.83 at 21.0 V (3.0 V/cell, assumed).
4. Braking quadrants (II/IV) keep mjlab's law: full -effort_limit available, as now.
5. Motor-side KV / Kt below are back-of-envelope (ideal BLDC), not datasheet values.
6. The MJCF passive joint damping (0.1) and friction (0.2) stay on top; if xTerra's curve is already
   net of gearbox losses this double-counts ~0.9 N.m (2 %) at the thigh corner. Negligible.

USE
---
``python scripts/plot_motor_model.py`` draws the curves. In training, ``XT_MOTOR_CURVE=trapezoid``
switches the physics to this envelope through a startup event
(``mdp/motor_curve.py``) WITHOUT touching the actuator cfgs, so ``deploy.yaml`` and every benchmark
keep the organisers' linear model. Default is off.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from . import dhav1w_constants as C

# --- battery (xterrarobotics.com/dhav-hy) -----------------------------------------------------
BATTERY = {
    "chemistry": "Li-ion 7S4P",
    "v_full": 29.4,      # 4.2 V/cell
    "v_nominal": 25.2,   # 3.6 V/cell, published "~25.2 VDC nominal"
    "v_cutoff": 21.0,    # 3.0 V/cell: ASSUMED, not published
    "capacity_ah": 20.0,
    "energy_wh": 504.0,
    "bms_continuous_a": 100.0,
    "peak_a": 80.0,      # published "80 A peak charge/discharge"
}
V_SPEC = BATTERY["v_nominal"]  # bus voltage the repo's no-load speeds are assumed to be quoted at

# --- trapezium shape (xTerra intel) --------------------------------------------------------------
CORNER_FRAC = 0.35            # wheel (and the superseded leg estimate)
CORNER_FRAC_BAND = (0.30, 0.40)

# --- hardware leg envelope (Nov 22 2026, v3), see CURRENT BEST FIT ----------------------------
HW_LEG_PEAK = 38.7            # N.m, hip / thigh flat top, P50 torque-sensor fit (calf x2 = 77.4)
HW_LEG_CORNER_SPEED = 9.9     # rad/s, flat top ends (calf 4.95)
HW_LEG_NOLOAD = 24.3          # rad/s, zero-torque intercept at HW_V_REF (calf 12.15)
HW_V_REF = 27.5               # V, bus the sweep was taken at; leg no-load scales with V_bus / HW_V_REF
HW_CORNER_FRAC = HW_LEG_CORNER_SPEED / HW_LEG_NOLOAD    # 0.407
HW_CORNER_BAND = (0.37, 0.45)
HW_PEAK_SCALE = HW_LEG_PEAK / C.EFFORT_HIP              # 0.9675 x the repo peak (legs)
HW_NOLOAD_SCALE = HW_LEG_NOLOAD / C.HIP_NO_LOAD_SPEED   # 1.2768 x the repo no-load speed (legs, at HW_V_REF)
# superseded v2 (Nov 19 2026) leg envelope, kept for comparisons only
V2_LEG_PEAK, V2_LEG_NOLOAD, V2_CORNER_FRAC = 34.3, 20.0, 0.585
if os.environ.get("XT_LEG_MODEL", "").strip().lower() == "v2":
    # eval-only comparison (user 2026-12-02 "motor model 2.0"): the Nov 19 v2 leg envelope (34.3 N.m flat to 11.7 rad/s,
    # no-load 20.0 rad/s at HW_V_REF, k 0.585) in place of the v3 fit; wheels unchanged (pair with XT_WHEEL_LOSS=freespin
    # for the pre-v3.1 wheel damping). Never set in training.
    HW_LEG_PEAK, HW_LEG_NOLOAD, HW_CORNER_FRAC = V2_LEG_PEAK, V2_LEG_NOLOAD, V2_CORNER_FRAC
    HW_LEG_CORNER_SPEED = V2_CORNER_FRAC * V2_LEG_NOLOAD
    HW_PEAK_SCALE = HW_LEG_PEAK / C.EFFORT_HIP
    HW_NOLOAD_SCALE = HW_LEG_NOLOAD / C.HIP_NO_LOAD_SPEED
WHEEL_CORNER_FRAC = float(os.environ.get("XT_WHEEL_CORNER_OVERRIDE", "") or 0.585)   # eval override (0 = first-commit linear wheel); QDD A2 wheel: assumption (rated point, peak power, leg analogy), see CURRENT BEST FIT
WHEEL_CORNER_BAND = (0.45, 0.65)
# --- v3.1 (2026-11-24): wheel LOSSES (docs/MOTOR_MODEL_V3.md section 8, docs/V5_PLAN.md 2.1b) ----------------
# v3 derived the wheel joint damping from an in-air free spin of 40 rad/s (sat (1 - 40/45) = frictionloss + d 40), which
# with the k 0.585 envelope invents d = 0.0887 (3.5 N.m at 40 rad/s) and rolls the robot at only 3.17-3.25 m/s. But
# 40 rad/s / 3.44 m/s is xTerra's ROLLING (loaded) measurement. v3.1 sets the damping directly instead: 0.045 puts the
# pure-rolling top speed at 3.43-3.51 m/s (deploy wheel PD kd 0.5, targets clipped at 45) across surfaces, i.e. on the
# measurement; the band 0.025-0.065 brackets it. The repo-law share of envs keeps the starter kit's own derivation.
WHEEL_LOSS_MODEL = "v3.1"     # "freespin" = v3 behaviour (damping from the 40 rad/s free-spin balance)
WHEEL_DAMPING = 0.045         # N.m.s/rad, joint side, hardware envs (v3.1)
WHEEL_DAMPING_BAND = (0.025, 0.065)
# Rolling resistance with condim-6 wheel contacts (XT_EVAL_CONTACTS=1): v3.1 sets the wheel geom's rolling friction
# per env from the surface's Crr (rolling length = Crr x r) instead of adding Crr to the joint frictionloss on top of
# the contact model's own rolling friction (the v3 double count). A share of envs keeps the organisers' eval XML value.
WHEEL_ORGANISER_ROLLING = 0.01      # m, dhav1w.xml wheel geom friction[2] (Crr ~0.12)
WHEEL_ORGANISER_CONTACT_FRAC = 0.30


def wheel_loss_model() -> str:
    """'v3.1' (default) or 'freespin' (v3). Environment override: XT_WHEEL_LOSS=freespin|v3.1."""
    import os
    m = (os.environ.get("XT_WHEEL_LOSS", "") or WHEEL_LOSS_MODEL).strip().lower()
    if m in ("v3", "freespin", "free_spin", "0", "off"):
        return "freespin"
    if m in ("v3.1", "v31", "1", "on"):
        return "v3.1"
    raise ValueError(f"XT_WHEEL_LOSS={m!r}: expected v3.1 | freespin")


@dataclass(frozen=True)
class MotorSpec:
    """One actuator group, JOINT-side (the space mjlab clips in)."""

    name: str
    joints: str             # regex over joint names
    peak_torque: float      # N.m, flat cap (= effort_limit)
    no_load_speed: float    # rad/s at V_SPEC, zero-torque intercept (= velocity_limit)
    gear_ratio: float | None  # joint / motor rotor; None if unknown
    armature: float
    kp: float
    kd: float
    joint_damping: float    # MJCF passive damping
    frictionloss: float
    reachable_speed: float | None = None  # wheel: free-spin balance speed
    source: str = ""

    # mjlab parameters --------------------------------------------------------------------------
    def saturation_effort(self, k: float = CORNER_FRAC) -> float:
        """Stall-line intercept that puts the corner at k * no_load (k = 0 -> today's triangle)."""
        return self.peak_torque / (1.0 - k)

    def corner_speed(self, k: float = CORNER_FRAC, v_bus: float = V_SPEC) -> float:
        return k * self.no_load_speed * v_bus / V_SPEC

    def envelope(self, omega, k: float = CORNER_FRAC, v_bus: float = V_SPEC, strength: float = 1.0):
        """(tau_min, tau_max) at joint speed omega, bit-for-bit mjlab ``dc_motor_clip`` with
        sat = peak / (1 - k), velocity_limit scaled by v_bus / V_SPEC, both torques by strength."""
        w = np.asarray(omega, dtype=np.float64)
        eff = self.peak_torque * strength
        sat = self.saturation_effort(k) * strength
        vnl = self.no_load_speed * v_bus / V_SPEC
        v_lim = vnl * (1.0 + eff / sat)
        vc = np.clip(w, -v_lim, v_lim)
        hi = np.minimum(sat * (1.0 - vc / vnl), eff)
        lo = np.maximum(sat * (-1.0 - vc / vnl), -eff)
        return lo, hi

    def peak_power(self, k: float = CORNER_FRAC, v_bus: float = V_SPEC) -> tuple[float, float]:
        """(max positive mechanical power W, speed where it occurs rad/s) on the drive edge."""
        vnl = self.no_load_speed * v_bus / V_SPEC
        sat = self.saturation_effort(k)
        wc = k * vnl
        w_star = max(vnl / 2.0, wc)  # sat*w*(1-w/vnl) peaks at vnl/2 unless that is on the flat top
        return float(sat * w_star * (1.0 - w_star / vnl) if w_star > wc else self.peak_torque * wc), w_star

    # motor side (rough) --------------------------------------------------------------------------
    def motor_side(self, v_bus: float = V_SPEC) -> dict | None:
        if not self.gear_ratio:
            return None
        tau_m = self.peak_torque / self.gear_ratio
        w_m = self.no_load_speed * self.gear_ratio * v_bus / V_SPEC
        rpm = w_m * 60.0 / (2.0 * math.pi)
        kv = rpm / v_bus                       # rpm / V
        kt = 60.0 / (2.0 * math.pi * kv)       # N.m / A, ideal BLDC
        return {"peak_torque_nm": tau_m, "no_load_rpm": rpm, "kv_rpm_per_v": kv,
                "kt_nm_per_a": kt, "peak_current_a": tau_m / kt}


HIP = MotorSpec("hip (abduction)", r".*_hip_joint", C.EFFORT_HIP, C.HIP_NO_LOAD_SPEED, C.GEAR_RATIO,
                C.ARMATURE_LEG, C.STIFFNESS_HIP, C.DAMPING_HIP, 0.1, 0.2,
                source="repo constants; 10:1 confirmed by user")
THIGH = MotorSpec("thigh", r".*_thigh_joint", C.EFFORT_HIP, C.HIP_NO_LOAD_SPEED, C.GEAR_RATIO,
                  C.ARMATURE_LEG, C.STIFFNESS_HIP, C.DAMPING_HIP, 0.1, 0.2,
                  source="repo constants; 10:1 confirmed by user")
CALF = MotorSpec("calf (knee)", r".*_calf_joint", C.EFFORT_KNEE, C.KNEE_NO_LOAD_SPEED,
                 C.GEAR_RATIO * C.KNEE_REDUCTION, C.ARMATURE_LEG, C.STIFFNESS_KNEE, C.DAMPING_KNEE,
                 0.1, 0.2, source="same motor as hip/thigh + 2:1 after it")
WHEEL = MotorSpec("wheel (QDD A2 hub)", r".*_wheel_joint", C.EFFORT_WHEEL, C.WHEEL_NO_LOAD_SPEED, None,
                  C.ARMATURE_WHEEL, 0.0, C.WHEEL_DAMPING, C.WHEEL_JOINT_DAMPING,
                  C.WHEEL_JOINT_FRICTIONLOSS, reachable_speed=C.WHEEL_MAX_SPEED,
                  source="repo constants; QDD A2 per user, 14 N.m real stall")
SPECS = {"hip": HIP, "thigh": THIGH, "calf": CALF, "wheel": WHEEL}

HIP_HW = MotorSpec("hip (hardware envelope)", r".*_hip_joint", HW_LEG_PEAK, HW_LEG_NOLOAD, C.GEAR_RATIO,
                   C.ARMATURE_LEG, C.STIFFNESS_HIP, C.DAMPING_HIP, 0.1, 0.2, source="xTerra torque-sensor P50 fit, Nov 22")
THIGH_HW = MotorSpec("thigh (hardware envelope)", r".*_thigh_joint", HW_LEG_PEAK, HW_LEG_NOLOAD, C.GEAR_RATIO,
                     C.ARMATURE_LEG, C.STIFFNESS_HIP, C.DAMPING_HIP, 0.1, 0.2, source="xTerra torque-sensor P50 fit, Nov 22")
CALF_HW = MotorSpec("calf (hardware envelope, x2 transmission)", r".*_calf_joint", 2.0 * HW_LEG_PEAK,
                    HW_LEG_NOLOAD / 2.0, C.GEAR_RATIO * 2.0, C.ARMATURE_LEG, C.STIFFNESS_KNEE, C.DAMPING_KNEE,
                    0.1, 0.2, source="xTerra torque-sensor P50 fit, Nov 22")
# corner per spec: legs HW_CORNER_FRAC (measured), wheel WHEEL_CORNER_FRAC (assumed).
# NOTE: HW_SPECS leg no-load speeds are at HW_V_REF (27.5 V), the wheel's at V_SPEC (25.2 V). MotorSpec.envelope
# scales by v_bus / V_SPEC, so use hw_envelope() below for a bus voltage other than a group's own reference.
HW_SPECS = {"hip": HIP_HW, "thigh": THIGH_HW, "calf": CALF_HW, "wheel": WHEEL}
HW_CORNERS = {"hip": HW_CORNER_FRAC, "thigh": HW_CORNER_FRAC, "calf": HW_CORNER_FRAC, "wheel": WHEEL_CORNER_FRAC}
HW_V_REFS = {"hip": HW_V_REF, "thigh": HW_V_REF, "calf": HW_V_REF, "wheel": V_SPEC}


# The torque sensor sits on the joint side, so the fit is NET output torque: gearbox and bearing losses are already
# inside it. The MJCF adds passive leg damping b = 0.1 N.m.s/rad and frictionloss f = 0.2 N.m on the same joints, so
# using the fit as the actuator law would count those losses twice (net zero-torque speed 23.3 instead of 24.3 rad/s,
# -2.2 N.m at 20 rad/s). HW_COMPENSATE_PASSIVE raises the actuator law by the passive loss so that
# actuator - b w - f reproduces the fit: slope edge exact, flat top within +-b k w_nl / 2 (+-0.5 N.m, 1.3 %).
HW_COMPENSATE_PASSIVE = True


def compensate_passive(F, S, vnl, b, f, k):
    """Actuator-side (effort_limit, saturation_effort, velocity_limit) whose output minus the MJCF passive loss
    (b w + f) equals the net envelope (F, S, vnl, corner k). Works on floats, numpy arrays and torch tensors.
      slope:    S (1 - w / vnl) + b w + f  = S_a (1 - w / vnl_a)  ->  S_a = S + f,  vnl_a = S_a / (S / vnl - b)
      flat top: F + f + b k vnl / 2  (exact at mid-flat; within b k vnl / 2 at w = 0 and at the corner)"""
    s_a = S + f
    return F + f + 0.5 * b * k * vnl, s_a, s_a / (S / vnl - b)


def limits_for(curve: str | None = None) -> dict:
    """{'hip'|'thigh'|'calf'|'wheel': (no-load speed rad/s, peak torque N.m)} for analysis / audit tools.
    curve: 'hardware' (v3 fit, legs at the 27.5 V reference) or 'linear' (repo law); None reads XT_MOTOR_CURVE
    (default 'hardware' since 2026-11-23, like scripts/_actuator.py). The retired 'trapezoid' maps to 'hardware'."""
    import os
    c = (curve or os.environ.get("XT_MOTOR_CURVE", "hardware")).strip().lower() or "hardware"
    if c in ("hardware", "trapezoid"):
        return {k: (HW_SPECS[k].no_load_speed, HW_SPECS[k].peak_torque) for k in ("hip", "thigh", "calf", "wheel")}
    return {k: (SPECS[k].no_load_speed, SPECS[k].peak_torque) for k in ("hip", "thigh", "calf", "wheel")}


def net_noload(act):
    """An mjlab actuator's live NET no-load speed (where output minus the MJCF passive loss reaches zero). With
    HW_COMPENSATE_PASSIVE the actuator-side ``velocity_limit_motor`` sits ~4 % above it; mdp/hw.py and mdp/motor_curve.py
    record the ratio as ``act.xt_noload_scale``. Use this, not velocity_limit_motor, for speed limits and metrics."""
    s = getattr(act, "xt_noload_scale", None)
    return act.velocity_limit_motor if s is None else act.velocity_limit_motor * s


def hw_envelope(key: str, omega, v_bus: float | None = None, k: float | None = None, strength: float = 1.0):
    """(tau_min, tau_max) of the CURRENT BEST FIT for one joint group at joint speed omega and bus voltage v_bus
    (default: the group's own reference bus, i.e. the measured curve)."""
    spec, vref = HW_SPECS[key], HW_V_REFS[key]
    v = vref if v_bus is None else v_bus
    return spec.envelope(omega, HW_CORNERS[key] if k is None else k, v_bus=v * V_SPEC / vref, strength=strength)


def wheel_joint_damping(k: float = CORNER_FRAC, free_spin: float = C.WHEEL_MAX_SPEED,
                        strength: float = 1.0, speed_scale: float = 1.0) -> float:
    """Passive wheel damping that keeps the free-spin balance at `free_spin` rad/s under the
    trapezium (same derivation as dhav1w_constants.WHEEL_JOINT_DAMPING, with sat = peak / (1 - k)):
        sat * (1 - W / v_nl) = frictionloss + damping * W
    k = 0 reproduces the repo's 0.03388889."""
    sat = WHEEL.saturation_effort(k) * strength
    vnl = WHEEL.no_load_speed * speed_scale
    return (sat * (1.0 - free_spin / vnl) - WHEEL.frictionloss) / free_spin


def dc_cfgs(k: float = CORNER_FRAC):
    """mjlab DcMotorActuatorCfg replacements (hip+thigh, knee, wheel) with the trapezium.
    Only for offline use / a full swap: a cfg swap also changes what deploy.yaml records."""
    from dataclasses import replace

    return tuple(replace(cfg, saturation_effort=cfg.effort_limit / (1.0 - k))
                 for cfg in (C.DHAV1W_HIP_ACTUATOR_CFG, C.DHAV1W_KNEE_ACTUATOR_CFG,
                             C.DHAV1W_WHEEL_ACTUATOR_CFG))


def summary(k: float = CORNER_FRAC) -> str:
    lines = [f"DHAV-Hy motor model, corner k = {k:.3f} (band {CORNER_FRAC_BAND}), bus {V_SPEC} V"]
    for key, s in SPECS.items():
        p_lin, _ = s.peak_power(0.0)
        p_trap, w_p = s.peak_power(k)
        lines.append(
            f"  {key:6s} peak {s.peak_torque:5.1f} N.m  no-load {s.no_load_speed:6.3f} rad/s  "
            f"sat {s.saturation_effort(0):5.1f} -> {s.saturation_effort(k):6.1f}  "
            f"flat to {s.corner_speed(k):5.2f} rad/s  peak power {p_lin:4.0f} -> {p_trap:4.0f} W")
        m = s.motor_side()
        if m:
            lines.append(f"         motor side: {m['peak_torque_nm']:.2f} N.m, {m['no_load_rpm']:.0f} rpm, "
                         f"KV~{m['kv_rpm_per_v']:.0f} rpm/V, Kt~{m['kt_nm_per_a']:.3f} N.m/A, "
                         f"I_peak~{m['peak_current_a']:.0f} A (ideal)")
    lines.append(f"  wheel damping for 40 rad/s free spin: {wheel_joint_damping(0.0):.5f} -> "
                 f"{wheel_joint_damping(k):.5f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())


# --- physics cross-check: FOC voltage-ellipse model from T-Motor analogues ---------------------
# xTerra has not published R / L / Kt. xTerra puts ITS OWN gearbox on a T-Motor motor, so the best
# analogue is a bare T-Motor motor, not a complete CubeMars AK actuator. Phase-phase resistance
# rescaled to the leg motor's ~72 rpm/V (R, L ~ 1/KV^2 for one stator):
#   T-Motor U8 II  KV85 225 mOhm, KV100 170 mOhm (retailer data)       -> ~320 mOhm   [primary]
#   CubeMars AK10-9 V2.0 KV100 65.5 mOhm, KV60 195 mOhm / 181 uH          -> ~130 mOhm, ~125 uH
# An ideal gearbox does not move the corner fraction; gearbox losses (speed-dependent friction) and
# battery sag pull it lower than this model shows. Pole pairs and inductance are ASSUMED.
FOC_ANALOGUES = {
    "u8ii_bare": {"source": "T-Motor U8 II KV85/KV100 rescaled to KV 72 + xTerra gearbox",
                  "r_phase_phase_ohm": 0.320, "l_phase_phase_h": 125e-6, "pole_pairs": 21},
    "ak10_9": {"source": "CubeMars AK10-9 V2.0 KV60/KV100 rescaled to KV 72",
               "r_phase_phase_ohm": 0.130, "l_phase_phase_h": 125e-6, "pole_pairs": 21},
}
LEG_FOC_ANALOGUE = {**FOC_ANALOGUES["u8ii_bare"], "modulation": 0.95}


def foc_envelope(omega_joint, spec: MotorSpec = THIGH, v_bus: float = V_SPEC,
                 r_pp: float | None = None, l_pp: float | None = None, pole_pairs: int | None = None,
                 modulation: float | None = None):
    """Max DRIVE torque (joint side) of a surface-PM motor under FOC with i_d = 0 (no field
    weakening): (R i + Ke w)^2 + (L p w i)^2 <= Vph^2, torque = min(peak, Kt i).
    Ke is fixed by the repo no-load speed at V_SPEC, Kt = 1.5 Ke (amplitude-invariant dq), so the
    endpoints match the repo exactly; only R, L and pole pairs shape the curve between them."""
    p = LEG_FOC_ANALOGUE
    r = (r_pp if r_pp is not None else p["r_phase_phase_ohm"]) / 2.0
    lph = (l_pp if l_pp is not None else p["l_phase_phase_h"]) / 2.0
    pp = pole_pairs if pole_pairs is not None else p["pole_pairs"]
    mod = modulation if modulation is not None else p["modulation"]
    g = spec.gear_ratio
    w_nl_m = spec.no_load_speed * g
    ke = mod * V_SPEC / math.sqrt(3.0) / w_nl_m            # motor constant, from the spec bus
    kt = 1.5 * ke
    i_pk = spec.peak_torque / g / kt
    vph = mod * v_bus / math.sqrt(3.0)
    w = np.abs(np.asarray(omega_joint, dtype=np.float64)) * g
    a = r * r + (lph * pp * w) ** 2
    b = 2.0 * r * ke * w
    c = (ke * w) ** 2 - vph * vph
    disc = np.clip(b * b - 4.0 * a * c, 0.0, None)
    i = np.clip((-b + np.sqrt(disc)) / (2.0 * a), 0.0, i_pk)
    return kt * i * g


def foc_corner_frac(spec: MotorSpec = THIGH, v_bus: float = V_SPEC, **kw) -> float:
    """Speed where the FOC model leaves the flat top, as a fraction of the nominal no-load speed."""
    w = np.linspace(0.0, spec.no_load_speed * 1.3, 20001)
    t = foc_envelope(w, spec, v_bus, **kw)
    return float(w[np.argmax(t < spec.peak_torque * 0.999)] / spec.no_load_speed)
