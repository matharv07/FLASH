"""v4 "P2F robust" fix stage (docs/V4_P2F_ROBUST.md): warm start from chain E's eval-cluster P2DMid model_1999.

Task ``xTerra-Mjlab-Velocity-V4P2FRobust-Dhav1w`` = chain E's P2E builder + ``hw_overrides`` (same XT_HW_* env as the
chain's P2E stage; launcher scripts/v4/train_p2f_robust.sh) + the v4 changes below. The obs / action contract is the
parent's (no new actor or critic terms), so the warm start loads strictly and check_contract.py passes.

Every v4 number lives in ``V4`` below, not in environment variables (the G1 flaw).
"""
from __future__ import annotations

import copy
import dataclasses
import os

from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import HfPerlinNoiseTerrainCfg, HfPyramidSlopedTerrainCfg, HfWaveTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import v4

from . import apex_p2_env_cfg as _vp2
from .env_cfgs import AXLE_SITES

_V4 = "xterra_loco.mjlab.tasks.velocity.mdp.v4"

V4 = {
    # speed curriculum: warm start from P2DMid (hand-off cap 5.7-5.8); the dash command is 6.0-6.5
    "x_start": 5.6, "x_max": 6.5, "promote_rel_err": 0.20, "demote_rel_err": 0.30,
    "transient_steps": 125,                    # 2.5 s of launch excluded from the gate (chain E: 0)
    # command lanes
    "rel_atcap_envs": 0.30, "atcap_band_frac": 0.20, "atcap_straight_frac": 0.5, "atcap_yaw_max": 0.30,
    "vy_at_speed": 0.3, "vy_taper_vx": 4.0,    # strafe tapers to 0.3 m/s from 4 m/s forward
    "yaw_in_forward_range": (0.02, 0.40), "yaw_in_forward_frac": 0.6,   # pilot corrections at every forward speed
    "mid_switch_frac": 0.2, "mid_switch_s": (3.0, 8.0), "resampling_s": (12.0, 20.0),
    "episode_length_s": 20.0,                  # > a 100 m dash from standing (~17.5 s)
    "pose_rel_default": 0.6,                   # nominal pose for 60 % of envs (PS has no pose control)
    # hard limits as EXPONENTIAL BARRIERS (v4.1, v4._barrier): free below the reserve onset r0, 1 /s per joint at the limit,
    # e-fold every w beyond it, capped per joint. (r0, r_lim, w, cap) per quantity; weight -1 on each term (docs 2.1).
    "barrier_speed": (0.95, 1.0, 0.03, 10.0),     # |w| / live no-load: reserve 0.95 (headroom gate d), cap at ~1.063
    "barrier_torque": (0.90, 1.0, 0.05, 5.0),     # PD request / available torque: reserve 0.90 (gate b), cap at ~1.08
    "barrier_thermal": (0.50, 0.55, 0.05, 3.0),   # rms / peak: reserve 0.50 (gate a), limit = derate onset 0.55
    "barrier_power_w": 1650.0,                    # battery-side W (BMS 80 A peak at ~24 V = ~1.9 kW; GAIT_IDEAS_V3 11.3)
    "target_range_w": -3.0, "wheel_soft": 45.0,   # joint stops stay quadratic (-1 -> -3); wheel soft 40 -> 45 (40 was ours)
    "limit_ramp_f0": 0.25, "limit_ramp_iters": 400,
    # self-collision: the w4 contact recipe (chain E had -1 / -1 / 50 N)
    "selfcol_w": -10.0, "selfprox_w": -5.0, "selfprox_margin": 0.035, "selfcol_term_n": 20.0, "selfcol_term_iter": 50,
    # yaw band (symmetric), terrain-relative height, traction, launch
    "yaw_band": (0.85, 1.15, 0.03), "yaw_inplace_window_s": 0.5,   # in place: judge the 0.5 s mean rate (stick-slip)
    "base_height_w": -10.0, "base_height_max_err": 0.15,
    # gait (GAIT_IDEAS_V3): Hound diagonal-pair reward (phase-locks the pairs; P2DMid's 0.06 rear lag gives 14.6 deg yaw rocking)
    # and the rear stroke centre (R4: rear axle mean x behind -0.07 m drives the rear calf past no-load)
    "diag_gait_w": 0.3, "rear_centre_w": -0.3, "rear_centre_x_min": -0.08,
    # speed-deficit penalties halved (chain E: -12 / -4): at a 1 m/s deficit they summed to ~ -23 /s, drove the at-cap shaping
    # sum negative on 78 % of steps (v4 smoke 6) and the positive-only clip then zeroed every clipped term there, the speed
    # terms included; smaller penalties keep more sprint states unclipped, so the speed pull actually acts (docs 2.5)
    "under_speed_w": -6.0, "speed_band_w": -2.0,
    # command box = the organisers' 41-command sanity check (vy +-1.5, wz +-2.0); the grip cap / vy taper bound them at speed
    "vy_range": 1.5, "wz_range": 2.0, "vx_back": 2.0,
    "rough_progress_w": 2.0, "stance_slip_w": -0.5, "stance_slip_thr": 0.15, "rise_bonus_w": 1.0,
    "launch_grace_s": 2.0,                     # forward_speed_band / under_speed skip the first 2 s of a command
    # surface: grass share, dew, friction (mu ranges assumed; see v4.surface_reset)
    "grass_frac": 0.5, "wet_frac": 0.5, "surface_interval_s": (2.0, 5.0),
    # hardware layer
    "v_scale_max": 1.0, "wheel_free_spin_range": (40.0, 45.0),
    "max_init_terrain_level": 4,
    # gait-variant hooks (None / 0 = off; see VARIANTS)
    "thigh_stride_w": None, "flight_w": 0.0, "touchdown_vel_w": 0.0,
    "terrain_shares": {"flat": 0.08, "field": 0.12, "field_rough": 0.08, "pitch": 0.12, "waves": 0.06, "blocks": 0.20,
                       "curbs_down": 0.10, "curbs_up": 0.10, "slope_up": 0.07, "slope_down": 0.07},
}

# Scratch-chain overrides (hardware-first, 2026-11-21; docs/V4_P2F_ROBUST.md 8.5). Not used by the P2F fine-tune.
#  * reference wheel plan: the reference rolls the stance wheels at v_roll / r from v_roll up (Stride on: min(v_cmd, v_roll)).
#    Chain E's v_roll 3.0 = 34.9 rad/s sits past the wheel's net-push zero on this controller (wheel PD kd 0.5: 33.6 rad/s
#    at target 40, 37.9 at 45; NEXT_RUN_PLAN 3.5 CORRECTION), and on a weak / sagged / grass wheel it is a brake. 2.5 m/s =
#    29 rad/s: nominal net push +5.2 N.m (target 45), still positive on the weakest DR wheel and with grass Crr, and the
#    operating point chain E's policies chose on their own at the dash (GAIT_IDEAS R2 / G6). The clamp 33 rad/s (G6: "about
#    33 at moderate speed on nominal robots") only binds on the outer wheel in turns. Every stride-gated term uses the same
#    v_roll so the regularisers fade with the reference stride.
#  * dew pitch: grass 70 % of envs, 60 % of those dew-wet (42 % wet, 28 % dry grass, 30 % hard), wet mu down to 0.25.
#  * traction first: stance slip -1.0 (base / robust were -0.5; stroke / roll already -1.0).
#  * leg speed reserve onset 0.95 -> 0.90 x live no-load (TARGET_METRICS 4.2 aim; past no-load the motor is back-driven:
#    regen / driver-trip risk on hardware we cannot test): cost 0.15 /s per joint at 0.95, 1 /s at 1.0, cap at ~1.07
#  * pushes to 300 N from P2C (spec 250 N inside the distribution; see the push block below)
#  * attitude-estimator bias: +-1.5 deg constant per episode on the actor's gravity input (v4.gravity_biased)
SCRATCH = {"att_bias_rad": 0.026, "push_max_n": 300.0, "barrier_speed": (0.90, 1.0, 0.03, 10.0), "ref_v_roll": 2.5, "ref_wheel_max": 33.0, "grass_frac": 0.7, "wet_frac": 0.6, "mu_wet_grass": (0.25, 0.55),
           "stance_slip_w": -1.0}

# Gait variants: same network, contract and warm start; only gait shaping / terrain differ, so the four runs answer
# "which gait recipe" on separate machines (docs/V4_P2F_ROBUST.md section 7). Each entry overrides V4 keys.
VARIANTS = {
    # v4.1 as documented: flying trot, rear-thigh drive (now on the real rear thighs), mild stroke centring
    "base": {},
    # GAIT_IDEAS_V3 G1 / G4 geometry: centre the rear stroke hard (R4), lock the diagonal pairs, low-loss touchdown;
    # no thigh-speed drive (speed must come from placement, not sweep rate)
    "stroke": {"rear_centre_w": -1.0, "rear_centre_x_min": -0.07, "diag_gait_w": 0.6, "thigh_stride_w": 0.0,
               "stance_slip_w": -1.0, "touchdown_vel_w": -0.3},
    # wheel-led "rolling trot": keep wheels on the ground (penalise all-wheels-airborne flight; chain E duty 0.29-0.40),
    # traction first (slip), no thigh-speed drive. Expected: lower CoT / jitter, maybe less top speed
    "roll": {"thigh_stride_w": 0.0, "flight_w": -1.0, "stance_slip_w": -1.0, "touchdown_vel_w": -0.3, "diag_gait_w": 0.3},
    # robustness-first: base gait on a harder mix (stepped 52 %, slopes 13 %, smooth 35 %), higher start level;
    # for the hidden sim eval (blocks / curbs / harsh robot falls)
    "robust": {"max_init_terrain_level": 5,
               "terrain_shares": {"flat": 0.05, "field": 0.08, "field_rough": 0.07, "pitch": 0.10, "waves": 0.05,
                                  "blocks": 0.26, "curbs_down": 0.13, "curbs_up": 0.13, "slope_up": 0.065,
                                  "slope_down": 0.065}},
}

# Terms ramped by v4.limit_ramp. POS_EXEMPT (documentation; the launcher passes the same list as XT_HW_POS_EXEMPT) are
# added outside the positive-only clip so they act in every state; their sum is floored at XT_HW_POS_EXEMPT_FLOOR (40 /s)
# as a pathological-state safety net and the death penalty is -2000 (-40 per death), above the discounted cost of the
# sustained limit violations the warm-started policy starts with (P2C collapse guard; docs/V4_P2F_ROBUST.md 3.2).
LIMIT_TERMS = ("barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power", "target_beyond_range",
               "self_collisions", "self_proximity")
POS_EXEMPT = ("termination", "yaw_undershoot", "self_collisions", "self_proximity", "self_clearance", "torque_slew",
              "target_beyond_range", "barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power",
              "joint_pos_soft_limit")


def _v4_terrain(base_gen, shares: dict):
    """P2C mix (flat / field / field_rough / blocks / curbs) + a football pitch (long-wavelength relief up to 13 cm, the
    `scene_bench_field` scale), waves and 12 deg slopes. Shares: smooth dash ground 46 %, stepped 40 %, slopes 14 %."""
    gen = copy.deepcopy(base_gen)
    st = dict(gen.sub_terrains)
    st["pitch"] = HfPerlinNoiseTerrainCfg(proportion=shares["pitch"], height_range=(0.0, 0.13), octaves=3, persistence=0.4,
                                          lacunarity=2.0, scale=20.0, horizontal_scale=0.2, resolution=0.2,
                                          border_width=0.4)
    st["waves"] = HfWaveTerrainCfg(proportion=shares["waves"], amplitude_range=(0.02, 0.08), num_waves=4, border_width=0.25)
    import math
    tan12 = math.tan(math.radians(12.0))
    st["slope_up"] = HfPyramidSlopedTerrainCfg(proportion=shares["slope_up"], slope_range=(0.0, tan12), platform_width=2.0,
                                               inverted=True, border_width=0.25)
    st["slope_down"] = HfPyramidSlopedTerrainCfg(proportion=shares["slope_down"], slope_range=(0.0, tan12), platform_width=2.0,
                                                 inverted=False, border_width=0.25)
    for k in ("flat", "field", "field_rough", "blocks", "curbs_down", "curbs_up"):
        st[k].proportion = shares[k]
    assert abs(sum(shares.values()) - 1.0) < 1e-6, shares
    gen.sub_terrains = st
    gen.curriculum = True
    return gen


def _gate(term: RewardTermCfg, keep: str) -> None:
    """Wrap a reward term in v4.smooth_gated (SceneEntityCfg params stay top level for the manager)."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "keep": keep, **ents}
    term.func = v4.smooth_gated


def _steady(term: RewardTermCfg, grace_s: float) -> None:
    """Wrap a reward term in v4.steady_gated (launch grace after the episode start / a command resample)."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "command_name": "twist",
                   "grace_s": grace_s, **ents}
    term.func = v4.steady_gated


# ---------------------------------------------------------------------------------------------------------------------------
# Stage schedule. The v4 changes apply to the FROM-SCRATCH chain (scripts/v4/chain_scratch_v4.sh: v3 -> S3 -> Stride -> P2S
# -> P2B -> P2C -> P2DMid -> P2E, each stage warm-started from the previous one) through hw_overrides(v4_stage=...), and to
# the single warm-start fine-tune task (stage "P2F", below) unchanged. Each block of changes switches on at the first stage
# where it makes sense for a policy trained from random init (docs/V4_P2F_ROBUST.md section 8):
#   * hard-limit barriers, joint / wheel limits, DR fixes, terrain promotion on survival, the yaw band, the smooth-ground
#     speed gate, the transient filter: every stage (legality from iteration 0; kept through IRRL imitation via keep_terms)
#   * gait shaping and the gait variant (diag pairs, rear stroke centring, flight / touchdown / thigh drive): from Stride,
#     where the gait forms (suppressed by the imitation phase until relaxation, like every non-mimic term)
#   * the full contact recipe: from P2S (the gait exists; chain E's P2S is where the self-collision termination starts)
#   * command lanes / command box / speed gate / launch + traction terms: from P2B (the chain's first speed + control stage)
#   * the v4 terrain mix (robust variant: its harder mix), the smooth-ground gate on the dash terms, rough_progress,
#     grass / dew surfaces, the harder start level, 20 s episodes, the 6.5 m/s cap: from P2C. Measured stage terrains
#     (scripts/v4/audit_stages.py): v3 / S3 flat-rough-perlin-bumps-slopes, Stride / P2S / P2B smooth only (flat / field /
#     field_rough, where the gait and the speed are built), blocks / curbs only from P2C; the mix extends P2C's.
# ---------------------------------------------------------------------------------------------------------------------------
STAGE_ORDER = ("v3", "S3", "Stride", "P2S", "P2B", "P2C", "P2D", "P2DMid", "P2E", "P2F")
SCRATCH_FROM = {"gait": "Stride", "contact_full": "P2S", "speed": "P2B", "terrain_mix": "P2C", "surface": "P2C"}
# self-collision termination threshold (N) per stage: 50 -> 20 -> 10 over P2B..P2E (NEXT_RUN_PLAN 5.2 #1); P2F = fine-tune
SELFCOL_TERM_N = {"P2S": 50.0, "P2B": 50.0, "P2C": 20.0, "P2D": 20.0, "P2DMid": 20.0, "P2E": 10.0, "P2F": 20.0}
# contact cost while the gait forms (v3 / S3 / Stride): a full -10 froze Scratch-6 R1 standing in Stride (hw_chain_scratch
# header), so the w4 weight comes in at 0.3 x until P2S
EARLY_SELFCOL_W = -3.0
SAFETY_KEEP = ("barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power", "target_beyond_range",
               "joint_pos_soft_limit", "self_collisions", "self_proximity", "torque_slew", "termination")


def _at(stage: str, first: str) -> bool:
    return STAGE_ORDER.index(stage) >= STAGE_ORDER.index(first)


def apply_v4(cfg, stage: str, variant: str = "base", play: bool = False):
    """Apply the v4 changes to a chain stage's env cfg (after hw_overrides). stage "P2F" = the warm-start fine-tune."""
    ft = stage == "P2F"
    V = {**V4, **({} if ft else SCRATCH), **VARIANTS[variant]}
    if not ft and os.environ.get("XT_V4_HWFIRST", "1") == "0":   # A/B: the pre-hardware-first scratch v4 (2026-11-21 am)
        V = {**V4, **VARIANTS[variant], "ref_v_roll": 3.0, "ref_wheel_max": 40.0, "att_bias_rad": 0.0, "push_max_n": 250.0}
    for k, ev in (("ref_v_roll", "XT_V4_REF_VROLL"), ("ref_wheel_max", "XT_V4_REF_WMAX"), ("grass_frac", "XT_V4_GRASS"),
                  ("wet_frac", "XT_V4_WET"), ("stance_slip_w", "XT_V4_SLIP_W")):   # A/B overrides (scratch only)
        if not ft and os.environ.get(ev, "").strip():
            V[k] = float(os.environ[ev])
    on = {k: (ft or _at(stage, f)) for k, f in SCRATCH_FROM.items()}
    ctl = 1.0 if ft else min(float(os.environ.get("XT_HW_CONTROL", "0") or 0), 1.0)

    if on["terrain_mix"]:
        base_gen = cfg.scene.terrain.terrain_generator
        need = ("flat", "field", "field_rough", "blocks", "curbs_down", "curbs_up")
        if base_gen is not None and all(k in base_gen.sub_terrains for k in need):
            gen = _v4_terrain(base_gen, V["terrain_shares"])
            if play:
                gen.num_rows, gen.num_cols = 5, len(gen.sub_terrains)
            cfg.scene.terrain.terrain_generator = gen
        else:
            raise RuntimeError(f"[v4] stage {stage}: terrain generator lacks {need}; cannot apply the v4 terrain mix")
    if play:
        return cfg
    if on["surface"]:
        cfg.scene.terrain.max_init_terrain_level = V["max_init_terrain_level"]
        cfg.episode_length_s = V["episode_length_s"]
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)

    # ---- hard limits: exponential barriers (free inside the reserve, steep past the limit), every stage ----
    for old in ("over_no_load", "infeasible_torque", "thermal_overload"):   # replaced by the barriers (no double counting)
        R.pop(old, None)
    for k, fn in (("barrier_speed", v4.barrier_speed), ("barrier_torque", v4.barrier_torque),
                  ("barrier_thermal", v4.barrier_thermal)):
        r0, rl, w, cap = V[k]
        R[k] = RewardTermCfg(func=fn, weight=-1.0, params={"r0": r0, "r_lim": rl, "w": w, "cap": cap})
    R["barrier_power"] = RewardTermCfg(func=v4.barrier_power, weight=-1.0, params={"p_lim": V["barrier_power_w"]})
    if "target_beyond_range" in R:
        R["target_beyond_range"].weight = V["target_range_w"]
        R["target_beyond_range"].params = {**R["target_beyond_range"].params, "wheel_soft": V["wheel_soft"]}
    if "wheel_overspeed_contact" in R:
        R["wheel_overspeed_contact"].params = {**R["wheel_overspeed_contact"].params, "limit": V["wheel_soft"]}
    # The reference's wheel plan: the fine-tune moved it to the new soft target limit (45) for consistency, harmless there
    # (the mimic is faded at the dash). In the scratch chain the gait is IMITATED from this reference (v3 / Stride, mimic
    # 2.0 -> 0.25-0.5), and a grounded wheel has ~zero net torque at 40-45 rad/s (GAIT_IDEAS R2: free spin 40-45), so a plan
    # that hands the 3.4-3.9 m/s band to the wheels teaches a wheel that cannot push: keep chain E's 40 there.
    def _set_ref(t, **kv):   # set keys at the top level and inside a wrapper's inner_params, where present
        p = dict(t.params)
        for k, v in kv.items():
            if k in p:
                p[k] = v
        ip = p.get("inner_params")
        if isinstance(ip, dict):
            p["inner_params"] = {**ip, **{k: v for k, v in kv.items() if k in ip}}
        t.params = p
    if ft:
        if "trot_roll_mimic" in R:
            _set_ref(R["trot_roll_mimic"], wheel_speed_limit=V["wheel_soft"])
    else:
        for t in R.values():                 # every stride-gated term: same v_roll as the reference
            _set_ref(t, v_roll=V["ref_v_roll"])
        if "trot_roll_mimic" in R:
            _set_ref(R["trot_roll_mimic"], wheel_speed_limit=V["ref_wheel_max"])

    # ---- death penalty in the soft-contact stages (v3 / S3 / Stride) ----
    # hw_overrides adds `termination` only with the self-collision termination (P2S on), so in chain E dying was free in
    # v3 / S3 / Stride, whose shaping already ran net-negative at the end of v3 (-0.12 /s, 5.6 falls / it; chain E eval-cluster log).
    # v4 adds hard-limit costs from iteration 0, which would make falling the cheapest exit while the gait forms (the P2C
    # collapse mechanism). The chain's -100 (XT_HW_TERM_PENALTY) = -2 per death outweighs a ~2 s (gamma 0.99) horizon of
    # living at up to -1 /s. Kept through the imitation phase (SAFETY_KEEP).
    pen = float(os.environ.get("XT_HW_TERM_PENALTY", "-100") or 0)
    if "termination" not in R and pen != 0.0:
        R["termination"] = RewardTermCfg(func=_vp2.mjlab_mdp.is_terminated, weight=pen, params={})

    # ---- self-collision: w4 contact recipe (0.3 x while the gait forms), termination tightened by stage ----
    if "self_collisions" in R:
        R["self_collisions"].weight = V["selfcol_w"] if on["contact_full"] else EARLY_SELFCOL_W
    if "self_proximity" in R and on["contact_full"]:
        R["self_proximity"].weight = V["selfprox_w"]
        R["self_proximity"].params = {**R["self_proximity"].params, "margin": V["selfprox_margin"]}
    if "self_collision" in cfg.terminations and stage in SELFCOL_TERM_N:
        t = cfg.terminations["self_collision"]
        # grace: the stage's own (P2S: 100, the first stage with the termination) or v4's 50, whichever is longer
        t.params = {**t.params, "force_threshold": SELFCOL_TERM_N[stage],
                    "start_iter": max(int(t.params.get("start_iter", 0)), V["selfcol_term_iter"])}

    # ---- yaw: symmetric band (the one-sided undershoot term made over-turning free); exists from P2B (XT_HW_CONTROL) ----
    if "yaw_undershoot" in R:
        lo, hi, tol = V["yaw_band"]
        w_ = R["yaw_undershoot"].weight
        R["yaw_undershoot"].func = v4.yaw_ratio_band
        R["yaw_undershoot"].params = {"command_name": "twist", "lo": lo, "hi": hi, "abs_tol": tol, "min_cmd": 0.01,
                                      "inplace_window_s": V["yaw_inplace_window_s"]}
        R["yaw_undershoot"].weight = w_

    # ---- terrain-aware speed incentives: dash terms on smooth ground (flat + pitch + waves), free pace on steps ----
    if "under_speed" in R:
        R["under_speed"].params = {**R["under_speed"].params, "sensor_name": None}   # its own 3 cm gate off (v4 gate below)
    for k, wk in (("forward_speed_band", "speed_band_w"), ("under_speed", "under_speed_w")):
        if k in R:
            R[k].weight = V4[wk] * (ctl if ctl > 0 else 1.0)   # the chain scales the control terms (P2B 0.5, P2C+ 1.0)
            _steady(R[k], V["launch_grace_s"])
    if on["terrain_mix"]:   # dash terms on smooth ground only, where stepped ground exists (P2C on)
        for k in ("forward_speed_band", "track_lin_vel_x_lin", "under_speed"):
            if k in R:
                _gate(R[k], "smooth")
    if "thigh_stride" in R:
        R["thigh_stride"].func = v4.thigh_stride_safe
        R["thigh_stride"].params = {"command_name": "twist", "v_from": R["thigh_stride"].params.get("v_from", 5.2),
                                    "axle_cfg": axles}
    for k, t in R.items():   # stride fade (wave2.fast_faded, flat_only): fade on the v4 smooth gate
        if getattr(t.func, "__name__", "") == "fast_faded":
            t.params = {**t.params, "gate": f"{_V4}:terrain_smooth"}
    if "swing_clearance" in R:   # lift over lips only where there are lips
        _gate(R["swing_clearance"], "rough")
    if on["terrain_mix"]:
        R["rough_progress"] = RewardTermCfg(func=v4.rough_progress_v4, weight=V["rough_progress_w"],
                                            params={"command_name": "twist"})

    # ---- posture (every stage: terrain-relative height), traction + launch (from P2B), gait (from Stride) ----
    if "base_height" in R and "base_pose" in cfg.commands:
        w_bh = V["base_height_w"] if on["surface"] else R["base_height"].weight
        R["base_height"] = RewardTermCfg(func=v4.base_height_terrain, weight=w_bh,
                                         params={"command_name": "base_pose", "max_error": V["base_height_max_err"],
                                                 "axle_cfg": axles})
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa
    from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
    if on["speed"]:
        R["stance_slip"] = RewardTermCfg(func=v4.stance_slip, weight=V["stance_slip_w"],
                                         params={"command_name": "twist", "thr": V["stance_slip_thr"]})
        R["rise_bonus"] = RewardTermCfg(func=pa.step_response_rise_bonus, weight=V["rise_bonus_w"],
                                        params={"command_name": "twist", "window_s": 3.0, "change_thresh": 0.5})
    if on["gait"]:
        R["diag_gait"] = RewardTermCfg(func=s6.symmetric_diagonal_gait, weight=V["diag_gait_w"],
                                       params={"command_name": "twist", "vx_min": 3.0, "vx_full": 4.0})
        R["rear_stroke_centre"] = RewardTermCfg(func=v4.rear_stroke_centre, weight=V["rear_centre_w"], params={
            "command_name": "twist", "x_min": V["rear_centre_x_min"],
            "leg_cfg": SceneEntityCfg("robot", body_names=("RL_thigh_link", "RR_thigh_link"),
                                      site_names=("RL_axle", "RR_axle"))})
        if V["flight_w"] != 0.0:
            R["flight"] = RewardTermCfg(func=pa.all_wheels_airborne, weight=V["flight_w"], params={
                "sensor_name": "wheels_ground_contact", "command_name": "twist", "grace": 0.02})
        if V["touchdown_vel_w"] != 0.0:
            R["touchdown_vel"] = RewardTermCfg(func=s6.touchdown_velocity, weight=V["touchdown_vel_w"],
                                               params={"asset_cfg": SceneEntityCfg("robot", body_names=tuple(
                                                   f"{l}_wheel" for l in ("FL", "FR", "RL", "RR")))})
    if V["thigh_stride_w"] is not None and "thigh_stride" in R:   # variant: stroke / roll drop the thigh-speed drive
        if V["thigh_stride_w"] == 0.0:
            R.pop("thigh_stride")
        else:
            R["thigh_stride"].weight = V["thigh_stride_w"]

    # ---- commands ----
    tw = cfg.commands["twist"]
    if hasattr(tw, "transient_steps"):
        tw.transient_steps = V["transient_steps"]
    if on["speed"]:
        tw.rel_atcap_envs, tw.atcap_band_frac = V["rel_atcap_envs"], V["atcap_band_frac"]
        tw.atcap_straight_frac, tw.atcap_yaw_max = V["atcap_straight_frac"], V["atcap_yaw_max"]
        tw.vy_at_speed, tw.vy_taper_vx = V["vy_at_speed"], V["vy_taper_vx"]
        tw.yaw_in_forward_range, tw.yaw_in_forward_frac = V["yaw_in_forward_range"], V["yaw_in_forward_frac"]
        tw.mid_switch_frac, tw.mid_switch_s = V["mid_switch_frac"], V["mid_switch_s"]
        tw.resampling_time_range = V["resampling_s"]
        if "base_pose" in cfg.commands:
            cfg.commands["base_pose"].rel_default_envs = V["pose_rel_default"]
        tw.ranges.lin_vel_y = (-V["vy_range"], V["vy_range"])
        tw.ranges.ang_vel_z = (-V["wz_range"], V["wz_range"])
        tw.yaw_in_place_range = (tw.yaw_in_place_range[0], V["wz_range"])
        tw.ranges.lin_vel_x = (-V["vx_back"], tw.ranges.lin_vel_x[1])

    # ---- sim2real: attitude-estimator bias on the actor's gravity input (scratch chain, every stage) ----
    if not ft and V["att_bias_rad"] > 0 and "actor" in cfg.observations:
        pg = cfg.observations["actor"].terms.get("projected_gravity")
        if pg is not None:
            pg.func = v4.gravity_biased              # params unchanged (deploy.yaml / check_contract compare them)
            v4.GRAVITY_BIAS_MAX_RAD = float(V["att_bias_rad"])

    # ---- events: payload and encoder bias per episode (every stage); grass / dew surface model (from P2C) ----
    if "base_inertia" in cfg.events:   # v4.payload_reset: random nominal share (the stock event pins the batch's first 20 %)
        cfg.events["base_inertia"] = dataclasses.replace(cfg.events["base_inertia"], func=v4.payload_reset, mode="reset",
                                                         interval_range_s=None, is_global_time=False)
    if "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"] = dataclasses.replace(cfg.events["encoder_bias"], mode="reset")
    if on["surface"]:
        for k in ("foot_friction_interval", "ground_patches"):
            cfg.events.pop(k, None)
        surf = {"grass_frac": V["grass_frac"], "wet_frac": V["wet_frac"]}
        if "mu_wet_grass" in V:
            surf["mu_wet_grass"] = tuple(V["mu_wet_grass"])
        cfg.events["surface_reset"] = EventTermCfg(mode="reset", func=v4.surface_reset, params=dict(surf))   # after hw_reset
        cfg.events["surface_interval"] = EventTermCfg(mode="interval", interval_range_s=V["surface_interval_s"],
                                                      func=v4.surface_interval, params=dict(surf))
    # pushes: the PS spec is 250 N lateral x 0.1 s (25 N.s, ~1.1 m/s on 22.9 kg); train to 300 N from P2C so the spec push
    # sits inside the distribution, not at its edge. Not 500 N: on dew (mu ~0.3) friction resists only ~67 N, so the push
    # becomes a slide either way, and on grippy ground 500 N x 0.36 m is ~4 x the tipping moment: the policy would learn a
    # braced wide / low posture that costs dash stability. Stride-P2B keep their 80-150 N while the gait forms.
    if not ft and on["surface"] and "push_impulse" in cfg.events:
        pp = cfg.events["push_impulse"].params
        cfg.events["push_impulse"].params = {**pp, "force_range": (float(pp["force_range"][0]), V["push_max_n"])}
    if "hw_reset" in cfg.events:
        hp = {"wheel_free_spin_range": V["wheel_free_spin_range"]}
        if on["surface"]:
            hp["grass_frac"] = V["grass_frac"]
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, **hp}
    if "hw_step" in cfg.events:
        cfg.events["hw_step"].params = {**cfg.events["hw_step"].params, "v_scale_max": V["v_scale_max"]}

    # ---- curricula ----
    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=v4.terrain_levels_robust, params={"command_name": "twist"})
    if "speed_levels" in cfg.curriculum:
        sl = cfg.curriculum["speed_levels"]
        if ft:   # warm start from P2DMid: the cap starts where the parent handed off
            sl.params = {**sl.params, "x_start": V["x_start"], "x_max": V["x_max"], "start_iter": 0,
                         "x_back_max": V["vx_back"], "promote_rel_err": V["promote_rel_err"],
                         "demote_rel_err": V["demote_rel_err"]}
            tw.ranges.lin_vel_x = (-V["vx_back"], V["x_start"])
        else:    # scratch chain: each stage keeps its own cap start / schedule; v4 gate from P2B, 6.5 m/s top from P2C
            p = dict(sl.params)
            if on["speed"]:
                p.update(x_back_max=V["vx_back"], promote_rel_err=V["promote_rel_err"], demote_rel_err=V["demote_rel_err"])
            if on["surface"] and "x_max" in p:
                p["x_max"] = min(float(p["x_max"]), V["x_max"])
            sl.params = p
    # XT_V4_IMIT_BARRIERS=0 (A/B option): the barriers are NOT kept through IRRL imitation; they enter with the relaxation
    # like every other non-mimic term (no limit_ramp then: it would capture the 1e-6-scaled imitation weights). Default 1.
    imit_bar = os.environ.get("XT_V4_IMIT_BARRIERS", "1") != "0"
    # limit ramp: only where a policy meets the barriers for the first time (the first scratch stage, or the fine-tune)
    if ft or (stage == "v3" and imit_bar):
        cfg.curriculum["limit_ramp"] = CurriculumTermCfg(func=v4.limit_ramp, params={
            "terms": tuple(t for t in LIMIT_TERMS if t in R), "f0": V["limit_ramp_f0"],
            "ramp_iters": V["limit_ramp_iters"], "steps_per_iter": _vp2.STEPS_PER_ITER})
    # IRRL imitation phases scale every non-mimic term by 1e-6: keep the hardware / safety terms at full weight there
    # (NEXT_RUN_PLAN 11.2 #8; also required for limit_ramp, which captures the weights reward_phases set on its first call)
    if "reward_phases" in cfg.curriculum:
        pr = cfg.curriculum["reward_phases"].params
        safe = SAFETY_KEEP if imit_bar else tuple(k for k in SAFETY_KEEP if not k.startswith("barrier_"))
        keep = tuple(dict.fromkeys(tuple(pr.get("keep_terms", ())) + tuple(k for k in safe if k in R)))
        cfg.curriculum["reward_phases"].params = {**pr, "keep_terms": keep}
        if "limit_ramp" in cfg.curriculum:   # must run after reward_phases (dict order = call order)
            cfg.curriculum["limit_ramp"] = cfg.curriculum.pop("limit_ramp")
    cfg.curriculum["v4_monitor"] = CurriculumTermCfg(func=v4.v4_monitor, params={"command_name": "twist"})
    print(f"[v4] stage={stage} variant={variant} blocks={ {k: v for k, v in on.items()} } control={ctl:g} "
          f"selfcol_term_n={SELFCOL_TERM_N.get(stage, '-')} rewards={len(R)}", flush=True)
    return cfg


def dhav1w_v4_p2f_robust_env_cfg(play: bool = False, variant: str = "base"):
    """The warm-start fine-tune task (stage "P2F"): chain E's P2E builder + hw_overrides + every v4 change at once."""
    cfg = _vp2.hw_overrides(_vp2.dhav1w_plan_a_p2e_env_cfg(play=play), play=play)
    return apply_v4(cfg, "P2F", variant, play=play)
