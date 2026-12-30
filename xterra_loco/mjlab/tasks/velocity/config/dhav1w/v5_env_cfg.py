"""v5 from-scratch chain (docs/V5_PLAN.md): a COPY of v4_env_cfg.py edited to the v5 spec. Applied to chain E's
stage builders by apex_p2_env_cfg.hw_overrides(v4_stage=...) when XT_V5=1 (scripts/v5/chain_scratch_v5.sh).
The v4 MDP terms are reused from mdp/v4.py; v5's own terms are in mdp/v5.py. Every v5 number lives in V5 / SCRATCH
below. Changes from v4 are marked "v5:". Placeholders (derate, weights) wait for xTerra data and the smoke runs.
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
from xterra_loco.mjlab.tasks.velocity.mdp import v5
from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw

from . import apex_p2_env_cfg as _vp2
from .env_cfgs import AXLE_SITES

_V4 = "xterra_loco.mjlab.tasks.velocity.mdp.v4"

V5 = {
    # speed curriculum: warm start from P2DMid (hand-off cap 5.7-5.8); the dash command is 6.0-6.5
    "x_start": 5.6, "x_max": 6.5,   # v5 (2026-11-24 22:30): P2E cap 6.5 = the full-battery ceiling on the measured curve (sim2sim: V_oc 29.4 -> 6.49, 25.2 -> 6.04); 7.0 asked for speed no battery delivers (docs/SIM2REAL.md)
    "promote_rel_err": 0.20, "demote_rel_err": 0.30,
    "stride_stage_cap": 4.5,  # v5: Stride / P2S cap (the stride-required band shrank with the v3.1 wheel, docs 2.11)
    "transient_steps": 150,                    # 2.5 s of launch excluded from the gate (chain E: 0)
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
    "barrier_torque": (1.0, 1.1, 0.05, 5.0), "barrier_torque_w": -0.2,   # v5: saturation allowed (the meet)     # PD request / available torque: reserve 0.90 (gate b), cap at ~1.08
    "barrier_thermal": (0.50, 0.55, 0.05, 3.0),   # rms / peak: reserve 0.50 (gate a), limit = derate onset 0.55
    "barrier_power_w": 1650.0,                    # battery-side W (BMS 80 A peak at ~24 V = ~1.9 kW; GAIT_IDEAS_V3 11.3)
    "target_range_w": -3.0, "wheel_soft": 45.0,   # joint stops stay quadratic (-1 -> -3); wheel soft 40 -> 45 (40 was ours)
    "limit_ramp_f0": 0.25, "limit_ramp_iters": 400,
    # self-collision: the w4 contact recipe (chain E had -1 / -1 / 50 N)
    "selfcol_w": -10.0, "selfprox_w": -5.0, "selfprox_margin": 0.05, "selfcol_term_n": 20.0, "selfcol_term_iter": 50,
    # yaw band (symmetric), terrain-relative height, traction, launch
    # 2026-11-25: abs_tol 0.03 -> 0.015: at a 0.1 rad/s command 0.03 allowed 130 % (benchmark band 80-120 %)
    "yaw_band": (0.85, 1.15, 0.015), "yaw_inplace_window_s": 0.5,   # in place: judge the 0.5 s mean rate (stick-slip)
    "base_height_w": -10.0, "base_height_max_err": 0.15, "base_height_band": 0.02,
    "base_height_lin_k": 1.0,   # 2026-11-24: x -10 = 0.1 /s per cm beyond the band (5 cm low at 5 m/s -> ~0.31 /s); docs/SIM2REAL.md 3.5
    "hip_zero_lin_k": 0.5,      # 2026-11-24: x -2 per rad beyond 0.03 per hip (0.09 rad on all four -> ~0.27 /s)
    # gait (GAIT_IDEAS_V3): Hound diagonal-pair reward (phase-locks the pairs; P2DMid's 0.06 rear lag gives 14.6 deg yaw rocking)
    # and the rear stroke centre (R4: rear axle mean x behind -0.07 m drives the rear calf past no-load)
    "diag_gait_w": 0.3, "rear_centre_w": -0.3, "rear_centre_x_min": -0.08,
    # speed-deficit penalties halved (chain E: -12 / -4): at a 1 m/s deficit they summed to ~ -23 /s, drove the at-cap shaping
    # sum negative on 78 % of steps (v4 smoke 6) and the positive-only clip then zeroed every clipped term there, the speed
    # terms included; smaller penalties keep more sprint states unclipped, so the speed pull actually acts (docs 2.5)
    "under_speed_w": -12.0, "speed_band_w": -4.0,   # v5: chain E values, outside the clip (exempt set)
    # command box = the organisers' 41-command sanity check (vy +-1.5, wz +-2.0); the grip cap / vy taper bound them at speed
    "vy_range": 1.5, "wz_range": 2.0, "vx_back": 2.0,
    "rough_progress_w": 2.0,
    # v5 additions (docs/V5_PLAN.md 2.2-2.10); weights are starting points for the smoke runs
    "hip_zero_w": -2.0, "roll_pose_w": -2.0, "roll_quiet_w": -0.02, "front_axle_w": -100.0, "height_osc_w": -1.0,
    "yaw_still_w": -2.0, "idle_leg_dash_w": -2.0, "action_rate_w": -0.30, "smoothness_w": -0.25,
    "roll_v_full": 2.4, "roll_v_zero": 2.9,   # fallback window (hard ground) when no ground sample; was 2.5/3.3, then 2.0/2.8
    "roll_adaptive": True,                     # per-env window from its rolling resistance (v5._roll_fade; docs 10)
    "band_lin_k": 0.5, "band_lin_tol_rel": 0.03, "band_lin_vmax": 4.0,   # forward_speed_band linear term below 4 m/s
                                                     # (= thermal_horizon v_dash: dash speeds keep the derate trade-off)
    "wheel_overspeed_onset": 42.0, "mimic_gate_margin": 0.3, "mimic_final_hold": 0.5, "mimic_s_max_dash": 0.40,
    "derate": {"wheel": True}, "thermal_w": -2.0, "thermal_h_run": 20.0,   # one 20 s horizon at every speed (= h_dash; docs 10)
    "thermal_lead_k": 3.0,   # K before the knee the cost starts (was 10): a 100 m dash heats a winding 1-2 K (docs 10)
    "thermal_conv_speed": "achieved",   # convection speed in the reward's prediction (2026-11-26; was the command; docs 2.1c, 10)
    "launch_overshoot_w": -2.0, "launch_pitch_w": -5.0, "rear_axle_w": -50.0, "leg_power_w": -0.02, "ecot_w": -0.05, "ecot_w_p2e": -0.05,   # v5: no P2E doubling (a late pull toward slower gaits)
    "stand_hold_w": -1.0, "lateral_roll_w": -5.0,
    "torque_jerk_w": -1.0e-4, "impact_w": -0.05, "imitation_smooth_scale": 0.3,
    "rel_lateral_envs": 0.15, "unclamped_turn_p2b": 0.10, "unclamped_turn_p2c": 0.20, "rel_brake_envs": 0.15, "brake_vmin": 3.0, "demote_windows": 3,
    "stride_atcap_envs": 0.40, "stride_atcap_band": 0.27,   # Stride / P2S: at-cap lane covers 3.3-4.5 m/s
    # 2026-11-25 (docs/V5_PLAN.md 10): rolling-gait terms faded under sideways commands (v5.lateral_scaled, k = share kept
    # at |vy cmd| >= 0.3). Reward-landscape matrix: under P2S's rewards standing still out-scored chain E's strafe
    # (2.97 vs 2.77 /step; trot_roll_mimic -0.26, wheel_air_dwell -0.14, action_rate -0.33 against the strafe), and A's
    # P2S policy stood still for every vy command. Every stage; XT_V5_LATGATE=0 restores the old weights (A/B only).
    "lat_fade": {"trot_roll_mimic": 0.0, "wheel_air_dwell": 0.0, "action_rate": 0.5},
    "lateral_lane_from": "S3",   # the sideways lane from S3 (where chain E learnt to strafe), not P2S
    # 2026-11-25 (yaw controllability): the in-place yaw lane and the symmetric yaw band from S3 instead of P2B. v5 P2S
    # turned 1 / 5 / 45 % of 0.1 / 0.2 / 0.3 rad/s in place (a dead zone), the old A3 P2C (lane + band from P2B) still
    # 21 / 47 / 68 %; chain E P2DMid 32 / 33 / 62 % (docs/V5_PLAN.md 10). S3-P2S: 15 % of envs, log-uniform 0.05-1.0
    # rad/s, 20 % of them crawling (0.1-1 m/s); P2B / P2C+ keep their 20 / 40 % and 0.015-2.0.
    "yaw_inplace_from": "S3", "yaw_inplace_early": 0.15, "yaw_inplace_early_range": (0.05, 1.0),
    # 2026-11-26: P2B+ in-place lane narrowed 0.015-2.0 -> 0.05-1.0 rad/s (log-uniform): ~3x the samples at 0.1-0.3 rad/s,
    # where every run turns 30-70 % (fast yaw is already 94-99 %); the lane's share (20 / 40 %) is unchanged (docs 10)
    "yaw_inplace_late_range": (0.05, 1.0),
    "yaw_band_w_early": -5.0,    # = P2B's weight; P2C+ -10
    # the band judges the 0.5 s mean yaw rate at EVERY speed (was: in place only, |vx| < 0.3). At speed the stride weaves
    # the yaw rate +-0.2 rad/s, so the instantaneous ratio charged an accurate 0.2 rad/s correction (chain E, 95 % of the
    # command on the mean) as much as a short one (v5, 65 %): -2.1 / step each, no gradient toward accuracy (P2S matrix,
    # 2026-11-25). The benchmark and a pilot judge the mean rate.
    "yaw_band_window_vx": 1.0e9,
    # tried 2026-11-25 and NOT used: keeping sideways / yaw tracking at full weight through Stride's imitation phase. It
    # protects the strafe (+0.47 over standing) but pays an idle robot +2.1 for perfect vy / wz stillness, so standing
    # beat rolling at a 3.5 m/s command during imitation (2.14 vs 1.98; without it rolling wins, +0.35 vs +0.01). The
    # probe showed yaw back within 200 iterations of the task terms returning (A Stride 600: 0.97 at 1.0 rad/s).
    "imitation_keep_tracking": (),
    # XT_V5_STRAFE2=1 (2026-11-25 14:40, run C relaunch at Stride; docs/V5_PLAN.md 10). A's Stride imitation erased the S3
    # strafe and it never returned (P2S vy 0.00 at every probe), and the P2B-P2E matrix had standing out-score chain E's
    # strafe by 0.3-0.7 / step (self_proximity -0.5..-0.7 the largest term). Three edits, all under stepping commands only:
    #  * keep: these tracking terms stay x1 through imitation in stepping envs (v5.stepping_kept; rolling envs unchanged)
    #  * fade: self_proximity x0.5 under stepping commands (self_collisions termination + self_clearance unchanged)
    #  * boost: sideways tracking x2 at |vy cmd| >= 0.3 (lateral only). Projected margins (strafe over standing): P2B
    #    +1.21, P2C +1.81, P2DMid +0.80, P2E +1.02 (were -0.27 / ok / -0.71 / -0.37).
    "strafe2_keep": ("track_lin_vel_x", "track_lin_vel_x_lin", "track_lin_vel_y", "track_lin_vel_y_lin",
                     "track_ang_vel_z", "track_ang_vel_z_lin", "yaw_undershoot"),
    "strafe2_fade": {"self_proximity": 0.5},
    "strafe2_boost": {"track_lin_vel_y": 2.0, "track_lin_vel_y_lin": 2.0},
    "mu_split": (0.15, 1.30), "split_frac": 0.10,
    "stagger_shares": {"P2S": {"blocks": 0.07, "curbs_down": 0.04, "curbs_up": 0.04},
                       "P2B": {"blocks": 0.13, "curbs_down": 0.06, "curbs_up": 0.06}},
    "stagger_start_level": {"P2S": 0, "P2B": 1}, "stance_slip_w": -0.5, "stance_slip_thr": 0.15, "rise_bonus_w": 1.0,
    "launch_grace_s": 2.0,                     # forward_speed_band / under_speed skip the first 2 s of a command
    # ---- v6 fixes (2026-11-26, docs/V5_ISSUES.md "Chain audit" R1-R7); XT_V6=0 restores v5 for A/B ----
    "v6_step_v": 3.0, "v6_step_progress_w": 3.0, "v6_step_deficit_w": -4.0,      # R1: progress pays on stepped ground
    "v6_speed_band": True,                                                       # R4: symmetric band, no 0.15 free zone
    "v6_launch_grace_s": 0.5, "v6_vref_a_range": (3.5, 4.5),                      # R5: launch shaped (was 2.0 s, 2-3 m/s2)
    "v6_inplace_drift_w": -6.0,   # x2 (calibration: pivot over skid +0.6 -> +1.1 /step at 1 rad/s)                                                  # R7: no skid-drift in in-place turns
    "v6_wheel_gap_w": -1.0, "v6_wheel_gap_onset": 0.24,                          # R3: front-rear wheel clearance
    "v6_selfcol_term_n": 50.0,                                                   # R3: termination at 50 N every stage (was 20 / 10)
    "v6_p2e_x_start": 4.7,                                                       # R6: P2E keeps P2DMid's command mix (was 5.5)
    # R7b: under STEPPING commands (sideways, in-place yaw) the legs must be cheap enough to step round the pivot: A paid
    # smoothness x1.8, torque_slew, hip_zero and self_proximity x5 against chain E and turned by skid-steering. Straight
    # driving keeps every term at full weight (hips at zero there, the meet).
    "v6_step_fade": {"hip_zero": 0.0, "smoothness": 0.5, "torque_slew": 0.5, "self_proximity": 0.5},
    "v6_inplace_wheel_spin_w": -0.6,
    # body rocking (2026-11-26): A rolls 1.0-1.6 deg SD at 3.5-5 m/s against chain E's 0.4-0.6 (narrower stance under
    # hip_zero, same ang_vel_xy -0.1 as chain E); raise the body-rate cost
    "v6_ang_vel_xy_w": -0.3,
    # small yaw is a deadband (user, 2026-11-26): in-place turns are trained from 0.3 rad/s up, not 0.05
    "v6_yaw_inplace_range": (0.3, 2.0),
    # stance (user, 2026-11-26): nominal (hips at zero) when rolling / low speed, wider at higher speed for roll stability.
    # hip_zero full <= 3.0 m/s, off >= 4.0; stance_width ramps in over 3.0-4.0 to fronts >= 0.08, rears >= 0.05 rad
    # outward (fronts wider than rears offsets same-side wheels laterally: fewer wheel-on-wheel contacts)
    "v6_hip_zero_fade": (3.0, 4.0),
    # symmetric widening for roll stability (user, 2026-11-26). A front / rear split does NOT separate the coplanar
    # same-side wheels: a MuJoCo scan gave ~1 mm more clearance at 0.12 rad and the rear wheel then meets the front calf
    # (docs/V5_ISSUES.md 9b), so the stance is symmetric and the wheel gap is handled by the stroke bounds below
    # weights checked on A P2DMid in the P2C env (2026-11-26): scale 0.05 / weight -1 gave -16.9 per step at the dash
    # (A's rear hips sit slightly inward), which would swamp everything; scale 0.10 / weight -0.5 is ~ -2 per step
    "v6_stance": {"front_min": 0.06, "rear_min": 0.06, "scale": 0.10, "sym_w": 1.0, "vx_min": 3.0, "vx_full": 4.0},
    "v6_stance_w": -0.5,
    # same-side wheel gap (docs/V5_ISSUES.md 9b): grounded-wheel workspace bounds (gap >= 0.338 m with both wheels down,
    # was a 0.26 m minimum = 9 cm from contact in the dash trot) and the rear stroke centre allowed back to -0.10 m
    # (v5 -0.07 pulled the rear wheels 4-5 cm towards the fronts against chain E's -0.12)
    "v6_stance_ws": {"front_min": -0.06, "rear_max": 0.05, "scale": 0.03}, "v6_stance_ws_w": -0.5,   # A P2DMid: -2.7 per step at the dash at -1.0
    "v6_rear_centre_x_min": -0.10,
    # ---- v6 revision 2 (2026-11-27, docs/V5_ISSUES.md "Issue register" 1-4, V6_CHANGES 2b N1-N21) ----
    # These supersede v6 #3 / #4 / #5 / #8 / #11 / #15 above where they overlap (the register wins).
    # RC1 / N1: one same-side wheel clearance term (replaces wheel_gap -1): margin 3 cm slow -> 5 cm at the dash
    "v6_clear": {"margin_slow": 0.03, "margin_dash": 0.05, "v_slow": 2.0, "v_dash": 4.0, "scale": 0.02}, "v6_clear_w": -10.0,   # x5 (calibration 2026-11-27)
    # N10 / N15 (3h PA1): front stroke centre forward (+3 cm, mirror of rear_stroke_centre) and the rear bound relaxed
    # past A's -0.14 (it outweighed the clearance terms ~4x at the dash and pulled the rear wheels into the fronts)
    "v6_front_centre_x_min": 0.03, "v6_rear_centre_x_min2": -0.15,
    # RC2 / N2 / N16: action_rate, smoothness, torque_slew, roll_quiet on the policy's MEAN action; leg std floor 0.35
    # from P2S (chain script) as the backstop
    "v6_mean_action": ("action_rate", "smoothness"),
    # 2026-11-27 calibration: on the MEAN action the smoothness stack no longer taxes exploration, so it can price the
    # deployed jitter properly. x2 on action_rate / smoothness / torque_slew: chain E's dash jitter (leg action rate
    # 11.2 against A's 3.6) costs 0.33 m/s of dash speed instead of 0.15; every landscape ordering holds (strafe over
    # A's stand-still +0.33, the thinnest)
    "v6_smooth_mult": 2.0,
    # N3 / N20 (register 2, PA10): ONE launch reference, 3 m/s^2 fixed (not drawn per episode), 15 m/s^3, no grace
    "v6_vref_a": 3.0, "v6_vref_jerk": 15.0, "v6_launch_grace_s2": 0.0,
    # N4 (A4): forward probes up to the deploy maximum, judged against cap + probe_abs ("your fastest")
    "v6_overcap_frac": 0.3, "v6_vx_cmd_max": 8.0, "v6_overcap_margin": 0.5,
    # N9 (user: hips still at speed): hip hold at a speed-scheduled stance (0 <= 3 m/s -> 0.06 rad outward by 4 m/s)
    # plus a hip-speed cost from 2.5 m/s; replaces #15 (hip_zero faded off at the dash) and stance_width
    "v6_hip_hold": {"tol": 0.02, "lin_k": 0.5, "width": 0.06, "v0": 3.0, "v1": 4.0}, "v6_hip_still_w": -0.4,
    "v6_hip_hold_w": -6.0,   # x3 of hip_zero's -2 (calibration: chain E's splay at 1.5 m/s cost only 0.2-0.3 /step over A)
    # B4 (register 2): stepping fade with self_proximity at 0.2x (the pivot's same-side pairs); hip hold off in place
    "v6_step_fade2": {"hip_zero": 0.0, "smoothness": 0.5, "torque_slew": 0.5, "self_proximity": 0.2},
    # N11: forward jerk above the launch reference's own 15 m/s^3; N12: wheel targets beyond 42 rad/s (mean action)
    "v6_long_jerk_w": -0.2,
    # F3 items 2-3 (2026-11-27): no speed dip while the reference is ahead; grounded wheels past 34 rad/s above 3 m/s
    "v6_no_stall_w": -1.0, "v6_wheel_speed_w": -1.5, "v6_wheel_speed_onset": 34.0,
    "v6_wheel_target_w": -0.2, "v6_wheel_target_limit": 42.0,   # wheel-speed weight calibrated: A pinned wheels ~3 /step, chain E 0.1-0.4
    # N14 (G0): ride height >= 0.40 m on stepped ground; N19 (PA4): clip binding costs twice as much
    "v6_ride_height": {"h_min": 0.40, "h_dash": 0.38, "v0": 3.5, "v1": 4.0, "scale": 0.03}, "v6_ride_height_w": -3.0,   # x3 (calibration: chain E dash 0.334 m costs 0.33 m/s)
    "v6_target_range_w": -6.0,
    # N13: stepped-level floor by stage (ramped in over the stage's first 600 iterations)
    "v6_stepped_floor": {"P2C": 5, "P2DMid": 7, "P2E": 7}, "v6_stepped_floor_ramp": 600,
    # N17 (PA3): the speed cap certifies on steady-state samples only (launch reference at the command)
    "v6_band_steady_vref": True,
    # N18 (PA5): moving starts, joint offsets, more mid-episode command changes
    "v6_moving_frac": 0.25, "v6_joint_offset": 0.1, "v6_mid_switch_frac": 0.3, "v6_mid_switch_s": (4.0, 8.0),
    # N7 (G0): narrow height command (ride 0.38-0.47 m), pose lane below 2 m/s only
    "v6_pose_height": (-0.06, 0.03), "v6_pose_zero_above_vx": 2.0,
    # N8 (F3c 5): kp / kd +-25 % and no-load +-12.5 % at width 1 (+-20 % / +-10 % at width 0.8); missed control steps
    "v6_kp": (0.75, 1.25), "v6_kd": (0.75, 1.25), "v6_speed_spread": (0.875, 1.125),
    "v6_missed_p_max": 0.20, "v6_missed_share": 0.5,
    # surface: grass share, dew, friction (mu ranges assumed; see v4.surface_reset)
    "grass_frac": 0.5, "wet_frac": 0.5, "surface_interval_s": (2.0, 5.0),
    # hardware layer
    "v_scale_max": 1.0, "wheel_free_spin_range": (40.0, 45.0),
    "max_init_terrain_level": 2,   # v5: stepped tiles start easy at P2C (4 in v4)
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
SCRATCH = {"att_bias_rad": 0.026, "push_max_n": 300.0, "ref_v_roll": 3.0, "ref_wheel_max": 40.0,   # v5: v3.1 wheel (2.11)
            "grass_frac": 0.7, "wet_frac": 0.6, "mu_wet_grass": (0.25, 0.55),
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


def _vref_wrap(term: RewardTermCfg) -> None:
    """v5: evaluate a speed term against the ramped reference (v5.vref_wrapped) instead of the raw step command."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "command_name": "twist",
                   **ents}
    term.func = v5.vref_wrapped


def _steady(term: RewardTermCfg, grace_s: float) -> None:
    """Wrap a reward term in v4.steady_gated (launch grace after the episode start / a command resample)."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "command_name": "twist",
                   "grace_s": grace_s, **ents}
    term.func = v4.steady_gated


def _smooth_sampled() -> bool:
    """XT_V8 (default XT_V8_SMOOTH_SAMPLED=1): action_rate / smoothness are charged on the SAMPLED action, as in v3 and
    v5, with v3's weights (-0.28 / -0.14). A reward on the noise-free mean (v6 / v7) does not depend on the action taken,
    so PPO could barely learn from it. v3's weights because the noise cost grows with the weight: at v6's x2 weights it
    would dominate, and v3's leg noise fell healthily (0.73 -> 0.47) at these. The leg std floor 0.35 stops v5's collapse."""
    return os.environ.get("XT_V8", "0") == "1" and os.environ.get("XT_V8_SMOOTH_SAMPLED", "1") == "1"


def _wrap(term: RewardTermCfg, func, extra: dict) -> None:
    """Wrap a reward term in a v5 wrapper taking (inner, inner_params, command_name, **extra); entities stay top level."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "command_name": "twist",
                   **extra, **ents}
    term.func = func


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
SCRATCH_FROM = {"gait": "Stride", "contact_full": "P2S", "speed": "P2B", "terrain_mix": "P2C", "surface": "P2C",
                "grass": "P2B"}   # v5: grass / dew surfaces one stage before the stepped terrain (v4 switched all on at P2C)
# self-collision termination threshold (N) per stage: 50 -> 20 -> 10 over P2B..P2E (NEXT_RUN_PLAN 5.2 #1); P2F = fine-tune
SELFCOL_TERM_N = {"P2S": 50.0, "P2B": 50.0, "P2C": 20.0, "P2D": 20.0, "P2DMid": 20.0, "P2E": 10.0, "P2F": 20.0}
# contact cost while the gait forms (v3 / S3 / Stride): a full -10 froze Scratch-6 R1 standing in Stride (hw_chain_scratch
# header), so the w4 weight comes in at 0.3 x until P2S
EARLY_SELFCOL_W = -3.0
SAFETY_KEEP = ("base_height", "hip_zero", "yaw_still", "launch_pitch", "barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power", "target_beyond_range",
               "joint_pos_soft_limit", "self_collisions", "self_proximity", "torque_slew", "termination",
               "wheel_clearance", "hip_still", "ride_height_floor",   # v6 rev 2: kept through imitation too
               "calf_clearance")


# W3 arm (docs/V6_PLAN_2026-11-27.md): XT_V6_WEIGHTS=strong doubles the calibrated clearance / hip / jerk / stroke weights
V6_STRONG = {"v6_clear_w": -10.0, "v6_hip_hold_w": -10.0,   # clearance kept at the calibrated -10: at -20 the arm tucked its front legs (2026-11-27) "v6_hip_still_w": -0.8, "v6_long_jerk_w": -0.4,
             "rear_centre_w": -0.6, "v6_smooth_mult": 3.0}


def v6_critic_on() -> bool:
    """critic_v6 group present (must match plan_a_rl_cfg._critic_groups): XT_V5=1, XT_V6=1, XT_V6_CRITIC != 0."""
    return (os.environ.get("XT_V5", "0") == "1" and os.environ.get("XT_V6", "1") == "1"
            and os.environ.get("XT_V6_CRITIC", "1") != "0")


def _add_critic_v6(cfg) -> None:
    """N21 (3h PA11): reward-internal states for the critic, own group after recon / critic_v5. Added to play configs
    too, so a runner built on either has the group its critic_groups name."""
    if v6_critic_on() and "critic" in cfg.observations and "critic_v6" not in cfg.observations:
        from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
        cfg.observations["critic_v6"] = ObservationGroupCfg(
            terms={"v6_state": ObservationTermCfg(func=v5.critic_v6_state, params={"command_name": "twist"})},
            concatenate_terms=True, enable_corruption=False)


# chain E's final reward set (its training log's "Active Reward Terms" table, v3chainE_naaam P2E)
V3E_TERMS = (
    "action_rate", "ang_vel_xy", "base_height", "cost_of_transport",
    "directional_progress", "electrical_cot", "flat_orientation", "forward_speed_band",
    "ground_reaction_force_moving", "heading_integral", "infeasible_torque", "joint_deviation_hip",
    "joint_pos_penalty", "joint_pos_soft_limit", "joint_torques", "lateral_drift_at_speed",
    "lin_vel_z", "no_command_motion", "off_direction", "over_no_load",
    "relative_yaw", "self_clearance", "self_collisions", "self_proximity",
    "smoothness", "soft_landing", "speed_retention_in_turns", "stance_width",
    "stand_still", "swing_clearance", "target_beyond_range", "termination",
    "thermal_overload", "thigh_stride", "torque_slew", "track_ang_vel_z",
    "track_ang_vel_z_lin", "track_avg_lin_vel_xy", "track_lin_vel_x", "track_lin_vel_x_lin",
    "track_lin_vel_y", "track_lin_vel_y_lin", "trot_roll_mimic", "under_speed",
    "wheel_action_rate", "wheel_action_smoothness", "wheel_air_dwell", "wheel_contact_cycles",
    "wheel_overspeed_contact", "yaw_drift_window", "yaw_rate_straight", "yaw_undershoot",
)
# kept whatever v3 had: the hardware / motor-limit and contact terms (weights unchanged) and the terms for v3's three
# measured faults (jerky launch, low ride height, self-collision), hip hold (splay) and the wheel-limit terms
V8_V3EDIT_KEEP = (
    "termination", "barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power", "target_beyond_range",
    "joint_pos_soft_limit", "torque_slew", "wheel_target_clip", "grounded_wheel_speed", "ecot_v5",
    "self_collisions", "self_proximity", "self_clearance", "wheel_clearance", "calf_clearance",
    "ride_height_floor", "base_height", "hip_zero", "long_jerk", "no_stall", "launch_pitch", "v8_launch_pitch",
)
# v3's own weights where later versions raised them (the smoothness stack; the direct actor losses act in every arm)
V8_V3EDIT_WEIGHTS = {"ang_vel_xy": -0.1, "action_rate": -0.28, "smoothness": -0.14}


def apply_v8_v3edit(cfg):
    """XT_V8_V3EDIT=1 (docs/V8_PLAN.md), applied AFTER apply_v5: the environment (randomisation, motor derate, surfaces,
    terrain, 20 s episodes, motor barriers, commands) stays exactly the other v8 arms'; only the reward SET changes to
    chain E's, plus V8_V3EDIT_KEEP. Arm D against arm A therefore differs in the reward set alone."""
    R = cfg.rewards
    keep = set(V3E_TERMS) | set(V8_V3EDIT_KEEP)
    dropped = sorted(k for k in R if k not in keep)
    for k in dropped:
        R.pop(k)
    for k, w in V8_V3EDIT_WEIGHTS.items():
        if k in R:
            R[k].weight = w
    for k in ("limit_ramp",):   # a curriculum that names a dropped reward term would fail
        c = cfg.curriculum.get(k)
        if c is not None and "terms" in c.params:
            c.params = {**c.params, "terms": tuple(t for t in c.params["terms"] if t in R)}
    if os.environ.get("XT_V8_V3EDIT_QUIET", "0") != "1":
        print(f"[v8] v3edit: {len(R)} reward terms (chain E's set + hardware + fixes); dropped {len(dropped)}: {dropped}")
        os.environ["XT_V8_V3EDIT_QUIET"] = "1"
    return cfg


def _at(stage: str, first: str) -> bool:
    return STAGE_ORDER.index(stage) >= STAGE_ORDER.index(first)


def apply_v5(cfg, stage: str, variant: str = "base", play: bool = False):
    """Apply the v4 changes to a chain stage's env cfg (after hw_overrides). stage "P2F" = the warm-start fine-tune."""
    ft = stage == "P2F"
    strafe2 = os.environ.get("XT_V5_STRAFE2", "0") == "1" and not ft   # run C relaunch 2026-11-25 (V5 strafe2_* notes)
    V = {**V5, **({} if ft else SCRATCH), **VARIANTS[variant]}
    V6 = os.environ.get("XT_V6", "1") == "1" and not ft   # 2026-11-26 chain-audit fixes (docs/V5_ISSUES.md); XT_V6=0 = v5
    if V6 and os.environ.get("XT_V6_WEIGHTS", "") == "strong":
        V.update(V6_STRONG)
    for k, ev in (("v6_ride_height_w", "XT_V6_RIDE_W"), ("v6_clear_w", "XT_V6_CLEAR_W")):   # per-arm overrides
        if V6 and os.environ.get(ev, "").strip():
            V[k] = float(os.environ[ev])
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
        _add_critic_v6(cfg)
        return cfg
    # v5: stepped terrain brought in by stage (v4 switched it on all at once at P2C: falls x3-4, self-collisions x2.5-3,
    # sideways tracking lost). P2S / P2B builders have no stepped tiles: copy P2C's block / curb definitions in.
    stagger = V["stagger_shares"].get(stage)
    if stagger and cfg.scene.terrain.terrain_generator is not None:
        gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
        p2c = _vp2.dhav1w_plan_a_p2c_env_cfg(play=False).scene.terrain.terrain_generator
        st = dict(gen.sub_terrains)
        tot = sum(s.proportion for s in st.values())
        scale = (1.0 - sum(stagger.values())) / max(tot, 1e-6)
        for s in st.values():
            s.proportion = s.proportion * scale
        for k, share in stagger.items():
            c = copy.deepcopy(p2c.sub_terrains[k])
            c.proportion = share
            st[k] = c
        gen.sub_terrains = st
        gen.curriculum = True
        cfg.scene.terrain.terrain_generator = gen
        if not play:
            cfg.scene.terrain.max_init_terrain_level = V["stagger_start_level"][stage]
    stepped = on["terrain_mix"] or bool(stagger)
    if play:
        _add_critic_v6(cfg)
        return cfg
    if _at(stage, "P2B"):   # v5: 20 s episodes from P2B (harmless on their own in v4)
        cfg.episode_length_s = V["episode_length_s"]
    if on["surface"]:
        cfg.scene.terrain.max_init_terrain_level = V["max_init_terrain_level"]
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)

    # ---- hard limits: exponential barriers (free inside the reserve, steep past the limit), every stage ----
    for old in ("over_no_load", "infeasible_torque", "thermal_overload"):   # replaced by the barriers (no double counting)
        R.pop(old, None)
    for k, fn in (("barrier_speed", v4.barrier_speed), ("barrier_torque", v4.barrier_torque)):
        r0, rl, w, cap = V[k]
        R[k] = RewardTermCfg(func=fn, weight=V.get(k + "_w", -1.0), params={"r0": r0, "r_lim": rl, "w": w, "cap": cap})
    # v5: heat barrier on the two-integrator derate state (hw.DERATE_V5), onset per env
    if os.environ.get("XT_V5_DERATE", "1") != "0":
        # Toyota-style predicted-temperature reward, finite horizon at the dash (docs 2.1c); key kept for the safety lists
        R["barrier_thermal"] = RewardTermCfg(func=v5.thermal_horizon, weight=V["thermal_w"],
                                             params={"command_name": "twist", "h_run": V["thermal_h_run"],
                                                     "lead_k": V["thermal_lead_k"],
                                                     "conv_speed": V.get("thermal_conv_speed", "achieved") if V6
                                                     else "commanded"})   # v5 / A used the command (V6_CHANGES 1)
    else:   # ablation run C: v3's mild derate (3 s EMA, floor 0.7) with v4's thermal barrier
        r0, rl, w, cap = V["barrier_thermal"]
        R["barrier_thermal"] = RewardTermCfg(func=v4.barrier_thermal, weight=-1.0, params={"r0": r0, "r_lim": rl, "w": w, "cap": cap})
    R["barrier_power"] = RewardTermCfg(func=v4.barrier_power, weight=-1.0, params={"p_lim": V["barrier_power_w"]})
    if "target_beyond_range" in R:
        R["target_beyond_range"].weight = V["target_range_w"]
        R["target_beyond_range"].params = {**R["target_beyond_range"].params, "wheel_soft": V["wheel_soft"]}
    if "wheel_overspeed_contact" in R:
        R["wheel_overspeed_contact"].params = {**R["wheel_overspeed_contact"].params, "limit": V["wheel_overspeed_onset"]}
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
            _set_ref(R["trot_roll_mimic"], wheel_speed_limit=V["ref_wheel_max"], gate_margin=V["mimic_gate_margin"])
            if _at(stage, "P2DMid"):   # v5: longer reference stroke at the dash instead of fading the mimic out
                _set_ref(R["trot_roll_mimic"], s_max=V["mimic_s_max_dash"])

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
        t.params = {**t.params, "force_threshold": max(SELFCOL_TERM_N[stage], V["v6_selfcol_term_n"]) if V6 else SELFCOL_TERM_N[stage],
                    "start_iter": max(int(t.params.get("start_iter", 0)), V["selfcol_term_iter"])}

    # ---- yaw: symmetric band (the one-sided undershoot term made over-turning free); exists from P2B (XT_HW_CONTROL),
    # v5 2026-11-25: added from S3 (yaw_inplace_from) at P2B's weight, so in-place / small yaw is judged from the start ----
    if "yaw_undershoot" not in R and not ft and _at(stage, V["yaw_inplace_from"]):
        R["yaw_undershoot"] = RewardTermCfg(func=v4.yaw_ratio_band, weight=V["yaw_band_w_early"], params={})
    if "yaw_undershoot" in R:
        lo, hi, tol = V["yaw_band"]
        w_ = R["yaw_undershoot"].weight
        R["yaw_undershoot"].func = v4.yaw_ratio_band
        R["yaw_undershoot"].params = {"command_name": "twist", "lo": lo, "hi": hi, "abs_tol": tol, "min_cmd": 0.01,
                                      "inplace_window_s": V["yaw_inplace_window_s"], "inplace_vx": V["yaw_band_window_vx"]}
        R["yaw_undershoot"].weight = w_

    # ---- terrain-aware speed incentives: dash terms on smooth ground (flat + pitch + waves), free pace on steps ----
    if "under_speed" in R:
        R["under_speed"].params = {**R["under_speed"].params, "sensor_name": None}   # its own 3 cm gate off (v4 gate below)
    if "forward_speed_band" in R:   # v5: relative band below the dash (docs 10, 2026-11-24)
        if V6 and V["v6_speed_band"]:   # R4: symmetric, both directions from 0.3 m/s, 0.05 free zone, linear at every speed
            R["forward_speed_band"].func = v5.speed_band_v6
            R["forward_speed_band"].params = {"command_name": "twist"}
        else:
            R["forward_speed_band"].params = {**R["forward_speed_band"].params, "lin_k": V["band_lin_k"],
                                              "lin_tol_rel": V["band_lin_tol_rel"], "lin_vmax": V["band_lin_vmax"]}
    grace = V["v6_launch_grace_s2"] if V6 else V["launch_grace_s"]   # R5 -> N3: no grace, one reference from step 1
    for k, wk in (("forward_speed_band", "speed_band_w"), ("under_speed", "under_speed_w")):
        if k in R:
            R[k].weight = V5[wk] * (ctl if ctl > 0 else 1.0)   # the chain scales the control terms (P2B 0.5, P2C+ 1.0)
            _steady(R[k], grace)
    if stepped:   # dash terms on smooth ground only, where stepped ground exists (v5: from P2S)
        for k in ("forward_speed_band", "track_lin_vel_x_lin", "under_speed"):
            if k in R:
                _gate(R[k], "smooth")
    if "thigh_stride" in R:
        R["thigh_stride"].func = v4.thigh_stride_safe
        R["thigh_stride"].params = {"command_name": "twist", "v_from": R["thigh_stride"].params.get("v_from", 5.2),
                                    "axle_cfg": axles}
    for k, t in R.items():   # stride fade (wave2.fast_faded, flat_only): fade on the v4 smooth gate
        if getattr(t.func, "__name__", "") == "fast_faded":
            # v5: no dash fade of the mimic or the smoothness terms (docs 2.6); the wrapper stays for the smooth gate
            t.params = {**t.params, "gate": f"{_V4}:terrain_smooth", "keep": 1.0}
    for k, wk in (("action_rate", "action_rate_w"), ("smoothness", "smoothness_w")):
        if k in R:
            R[k].weight = V[wk]
            if _smooth_sampled():
                R[k].weight = V8_V3EDIT_WEIGHTS[k]
    if "swing_clearance" in R:   # lift over lips only where there are lips
        _gate(R["swing_clearance"], "rough")
    if stepped:
        R["rough_progress"] = RewardTermCfg(func=v4.rough_progress_v4, weight=V["rough_progress_w"],
                                            params={"command_name": "twist"})
        if V6:   # R1: linear progress and a deficit against min(cmd, v_step) on stepped ground (stopping is never free)
            R["step_progress"] = RewardTermCfg(func=v5.step_progress, weight=V["v6_step_progress_w"],
                                               params={"command_name": "twist", "v_step": V["v6_step_v"]})
            R["step_deficit"] = RewardTermCfg(func=v5.step_deficit, weight=V["v6_step_deficit_w"] * (ctl if ctl > 0 else 1.0),
                                              params={"command_name": "twist", "v_step": V["v6_step_v"]})
            _steady(R["step_deficit"], grace)
    if V6:   # R7 in-place drift and wheel spin (every stage); RC1 wheel clearance (every stage)
        R["inplace_drift"] = RewardTermCfg(func=v5.inplace_drift, weight=V["v6_inplace_drift_w"], params={"command_name": "twist"})
        R["inplace_wheel_spin"] = RewardTermCfg(func=v5.inplace_wheel_spin, weight=V["v6_inplace_wheel_spin_w"],
                                                params={"command_name": "twist"})
        # RC1 / N1 (register 2): one clearance term with a speed-scheduled margin replaces wheel_gap (-0.03 per step at
        # A's worst gap). stance_workspace (#5) is REJECTED (cuts the stance stroke, costs the pivot 0.41 per step).
        R["wheel_clearance"] = RewardTermCfg(func=v5.wheel_clearance, weight=V["v6_clear_w"],
                                             params={"command_name": "twist", **V["v6_clear"]})
        # N11 forward surge, N12 wheel targets past the deliverable speed (both on every stage)
        R["long_jerk"] = RewardTermCfg(func=v5.long_jerk, weight=V["v6_long_jerk_w"], params={"j_free": V["v6_vref_jerk"]})
        R["no_stall"] = RewardTermCfg(func=v5.no_stall, weight=V["v6_no_stall_w"], params={"command_name": "twist"})
        R["grounded_wheel_speed"] = RewardTermCfg(func=v5.grounded_wheel_speed, weight=V["v6_wheel_speed_w"],
                                                  params={"command_name": "twist", "onset": V["v6_wheel_speed_onset"]})
        R["wheel_target_clip"] = RewardTermCfg(func=v5.wheel_target_clip, weight=V["v6_wheel_target_w"],
                                               params={"limit": V["v6_wheel_target_limit"]})
        # N14 / C4 / G0: ride height >= 0.40 m (stepped ground, below 3.5 m/s), easing to 0.38 m for the smooth dash
        R["ride_height_floor"] = RewardTermCfg(func=v5.ride_height_floor, weight=V["v6_ride_height_w"],
                                               params={"command_name": "twist", **V["v6_ride_height"], "axle_cfg": axles})
        if "target_beyond_range" in R:   # N19 (PA4): clip binding grew 0.09 -> 0.26 of forward steps over the chain
            R["target_beyond_range"].weight = V["v6_target_range_w"]
        if "torque_slew" in R:   # RC2 / N2: slew of the torque the MEAN action would have produced
            R["torque_slew"].func = v5.torque_slew_mean

    # ---- v7 (docs/V7_PLAN.md, XT_V7=1): calf clearance, speed progress, splay, launch height ----
    V7 = V6 and os.environ.get("XT_V7", "0") == "1"
    if V7:
        R["calf_clearance"] = RewardTermCfg(func=v5.calf_clearance,
                                            weight=float(os.environ.get("XT_V7_CALF_W", "-5.0")),
                                            params={"margin": 0.05, "scale": 0.02})
        if os.environ.get("XT_HW_POS_REWARD", "0") == "1" and float(os.environ.get("XT_V7_PROGRESS", "20")) > 0:
            R["speed_progress"] = RewardTermCfg(func=v5.speed_progress, weight=float(os.environ.get("XT_V7_PROGRESS", "20")),
                                                params={"command_name": "twist"})
        if "ride_height_floor" in R:
            R["ride_height_floor"].params = {**R["ride_height_floor"].params, "launch_s": 2.0}
        _wm = os.environ.get("XT_V7_WHEEL_MARGIN", "")   # experiment arm: same-side wheel warning starts earlier (0.05 default)
        if _wm and "wheel_clearance" in R:
            R["wheel_clearance"].params = {**R["wheel_clearance"].params, "margin_dash": float(_wm),
                                           "margin_slow": min(float(_wm), R["wheel_clearance"].params["margin_slow"] + 0.01)}
        if "hip_zero" in R and "lin_k" in R["hip_zero"].params:
            R["hip_zero"].params = {**R["hip_zero"].params, "lin_k": float(os.environ.get("XT_V7_HIP_LIN_K", "5.0"))}

    # ---- v5: speed terms track the ramped reference (launch / braking / grip-limited turns, docs 2.6) ----
    for k in ("forward_speed_band", "under_speed", "track_lin_vel_x_lin", "track_lin_vel_x", "speed_progress"):
        if k in R:
            _vref_wrap(R[k])
            if V6:   # N3 / N20: one fixed reference (3 m/s^2, 15 m/s^3) for every launch; N4: over-cap = "your fastest"
                a_ = float(V["v6_vref_a"])
                R[k].params = {**R[k].params, "a_range": (a_, a_), "jerk": float(V["v6_vref_jerk"]),
                               "overcap_margin": float(V["v6_overcap_margin"]), "vx_phys_max": float(V["x_max"])}
    if "electrical_cot" in R:   # v5: replaced by ecot_v5 (braking work counted, gated on tracking)
        R.pop("electrical_cot")
    # v5: terms kept only where the parent (chain E P2DMid) measurably has the problem (docs 2.12); stand_hold,
    # height_osc, lateral_roll, launch_overshoot, torque_jerk, rear_axle_under_hip and leg_power_dash were removed
    # (no measured problem, or they would fight the stride); the eval gates still check those behaviours.
    R["launch_pitch"] = RewardTermCfg(func=v5.launch_pitch, weight=V["launch_pitch_w"], params={"command_name": "twist"})
    if os.environ.get("XT_V8", "0") == "1":
        R["v8_launch_pitch"] = RewardTermCfg(func=v5.v8_launch_pitch, weight=float(os.environ.get("XT_V8_PITCH_W", "-200")),
                                             params={"command_name": "twist"})

    if on["gait"]:
        R["impact_force"] = RewardTermCfg(func=v5.impact_force, weight=V["impact_w"], params={"k": 4.0})   # > 1 BW per wheel
    if on["speed"]:
        R["ecot_v5"] = RewardTermCfg(func=v5.ecot_v5, weight=V["ecot_w_p2e"] if _at(stage, "P2E") else V["ecot_w"],
                                     params={"command_name": "twist"})

    if stage in ("v3", "S3", "Stride"):   # v5: smoothness acts while the gait forms, at 0.3 x (kept through imitation)
        for k in ("action_rate", "smoothness"):
            if k in R:
                R[k].weight = R[k].weight * V["imitation_smooth_scale"]

    # ---- posture (every stage: terrain-relative height), traction + launch (from P2B), gait (from Stride) ----
    if "base_height" in R and "base_pose" in cfg.commands:
        R["base_height"] = RewardTermCfg(func=v5.base_height_band, weight=V["base_height_w"],   # v5: every stage
                                         params={"command_name": "base_pose", "max_error": V["base_height_max_err"],
                                                 "band": V["base_height_band"], "axle_cfg": axles,
                                                 "lin_k": V["base_height_lin_k"]})
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa
    from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
    if on["speed"]:
        R["stance_slip"] = RewardTermCfg(func=v4.stance_slip, weight=V["stance_slip_w"],
                                         params={"command_name": "twist", "thr": V["stance_slip_thr"]})
        # v5: no rise bonus (it paid for closing a step fast: the violent launch, docs 2.6)
        R["idle_leg_dash"] = RewardTermCfg(func=v5.idle_leg_dash, weight=V["idle_leg_dash_w"], params={"command_name": "twist"})
    # ---- v5: posture, rolling first, heading (every stage) ----
    R["hip_zero"] = RewardTermCfg(func=v5.hip_zero, weight=V["hip_zero_w"], params={"command_name": "twist",
                                                                                    "lin_k": V["hip_zero_lin_k"]})
    if V6:   # N9 (register 3b, user: hips still at speed). The key stays "hip_zero" so the safety / clip-exempt lists
        # keep applying; the function is the hip HOLD at the speed-scheduled stance (0 rad <= 3 m/s, 0.06 rad outward by
        # 4 m/s), which also gives the symmetric stance width, so stance_width is dropped. hip_still prices hip motion.
        R["hip_zero"] = RewardTermCfg(func=v5.hip_hold, weight=V["v6_hip_hold_w"],
                                      params={"command_name": "twist", **V["v6_hip_hold"]})
        R.pop("stance_width", None)
        R["hip_still"] = RewardTermCfg(func=v5.hip_still, weight=V["v6_hip_still_w"], params={"command_name": "twist"})
    R["roll_pose"] = RewardTermCfg(func=v5.roll_pose, weight=V["roll_pose_w"], params={
        "command_name": "twist", "v_full": V["roll_v_full"], "v_zero": V["roll_v_zero"], "adaptive": V["roll_adaptive"]})
    R["roll_quiet"] = RewardTermCfg(func=v5.roll_quiet_mean if V6 else v5.roll_quiet, weight=V["roll_quiet_w"], params={
        "command_name": "twist", "v_full": V["roll_v_full"], "v_zero": V["roll_v_zero"], "adaptive": V["roll_adaptive"]})
    R["front_axle_ahead"] = RewardTermCfg(func=v5.front_axle_ahead, weight=V["front_axle_w"], params={   # rolling only
        "axle_cfg": axles, "hip_cfg": SceneEntityCfg("robot", body_names=("FL_thigh_link", "FR_thigh_link")),
        "command_name": "twist", "v_full": V["roll_v_full"], "v_zero": V["roll_v_zero"], "adaptive": V["roll_adaptive"]})
    R["yaw_still"] = RewardTermCfg(func=v5.yaw_still, weight=V["yaw_still_w"], params={"command_name": "twist"})
    # heading_hold removed: chain E's heading_integral / yaw_drift_window already hold heading (docs 2.13)
    if on["gait"]:
        R["diag_gait"] = RewardTermCfg(func=s6.symmetric_diagonal_gait, weight=V["diag_gait_w"],
                                       params={"command_name": "twist", "vx_min": 3.0, "vx_full": 4.0})
        R["rear_stroke_centre"] = RewardTermCfg(func=v4.rear_stroke_centre, weight=V["rear_centre_w"], params={
            "command_name": "twist", "x_min": V["v6_rear_centre_x_min2"] if V6 else V["rear_centre_x_min"],
            "leg_cfg": SceneEntityCfg("robot", body_names=("RL_thigh_link", "RR_thigh_link"),
                                      site_names=("RL_axle", "RR_axle"))})
        if V6:   # N10: the front stroke centre forward at the dash (mirror of rear_stroke_centre)
            R["front_stroke_centre"] = RewardTermCfg(func=v5.front_stroke_centre, weight=V["rear_centre_w"], params={
                "command_name": "twist", "x_min": V["v6_front_centre_x_min"],
                "leg_cfg": SceneEntityCfg("robot", body_names=("FL_thigh_link", "FR_thigh_link"),
                                          site_names=("FL_axle", "FR_axle"))})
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
        if hasattr(tw, "atcap_yaw_logu"):   # 2026-11-25: small top-speed corrections trained (log-uniform 0.03-0.3)
            tw.atcap_yaw_logu = True
        tw.vy_at_speed, tw.vy_taper_vx = V["vy_at_speed"], V["vy_taper_vx"]
        if os.environ.get("XT_V8", "0") == "1":   # no deploy-side taper to lean on (xTerra owns the controller)
            tw.vy_at_speed = float(os.environ.get("XT_V8_VY_AT_SPEED", "0.6"))
        tw.yaw_in_forward_range, tw.yaw_in_forward_frac = V["yaw_in_forward_range"], V["yaw_in_forward_frac"]
        tw.mid_switch_frac, tw.mid_switch_s = V["mid_switch_frac"], V["mid_switch_s"]
        tw.resampling_time_range = V["resampling_s"]
        if "base_pose" in cfg.commands:
            cfg.commands["base_pose"].rel_default_envs = V["pose_rel_default"]
        tw.ranges.lin_vel_y = (-V["vy_range"], V["vy_range"])
        tw.ranges.ang_vel_z = (-V["wz_range"], V["wz_range"])
        tw.yaw_in_place_range = (tw.yaw_in_place_range[0], V["wz_range"])
        tw.ranges.lin_vel_x = (-V["vx_back"], tw.ranges.lin_vel_x[1])
        tw.rel_lateral_envs, tw.rel_brake_envs, tw.brake_vmin = V["rel_lateral_envs"], V["rel_brake_envs"], V["brake_vmin"]
        tw.rel_unclamped_turn_envs = V["unclamped_turn_p2c"] if _at(stage, "P2C") else V["unclamped_turn_p2b"]
        if V6:   # N4 over-cap forward probes, N17 steady-state certification, N18 more command changes at speed
            tw.overcap_frac, tw.overcap_vx_max = V["v6_overcap_frac"], V["v6_vx_cmd_max"]
            tw.band_steady_vref = bool(V["v6_band_steady_vref"])
            tw.mid_switch_frac, tw.mid_switch_s = V["v6_mid_switch_frac"], tuple(V["v6_mid_switch_s"])
    if not ft and _at(stage, V["lateral_lane_from"]) and not on["speed"] and hasattr(tw, "rel_lateral_envs"):
        # v5 (2026-11-25): the sideways lane from S3 (V lateral_lane_from; was P2S, before that P2B). Chain E discovered strafing in S3 on plain commands; v5
        # discovered it slowly (training ratio 0.07 -> 0.19 over S3) and Stride's imitation phase (task rewards off for
        # ~400 iterations) erodes it, so P2S gets explicit sideways commands for 1500 iterations before P2B (docs 10)
        tw.rel_lateral_envs = V["rel_lateral_envs"]
    if (not ft and _at(stage, V["yaw_inplace_from"]) and not on["speed"] and hasattr(tw, "rel_yaw_in_place_envs")
            and float(getattr(tw, "rel_yaw_in_place_envs", 0.0) or 0.0) == 0.0):
        tw.rel_yaw_in_place_envs = V["yaw_inplace_early"]
        tw.yaw_in_place_range = V["yaw_inplace_early_range"]
        tw.yaw_in_place_crawl_frac = 0.2
    if V6 and not ft and _at(stage, "P2B") and hasattr(tw, "yaw_in_place_range") and V.get("yaw_inplace_late_range"):
        tw.yaw_in_place_range = tuple(V["yaw_inplace_late_range"])
    if V6 and not ft and hasattr(tw, "yaw_in_place_range"):   # small yaw = deadband: in-place lane from 0.3 rad/s
        tw.yaw_in_place_range = tuple(V["v6_yaw_inplace_range"])
        if _at(stage, V["yaw_inplace_from"]) and hasattr(tw, "yaw_in_place_crawl_frac"):
            tw.yaw_in_place_crawl_frac = 0.2
    if V6 and not ft and "base_pose" in cfg.commands:   # N7 (G0): narrow height command, pose lane at low speed only
        bp = cfg.commands["base_pose"]
        bp.ranges.height = tuple(V["v6_pose_height"])
        bp.zero_above_vx = float(V["v6_pose_zero_above_vx"])
    if V6 and "ang_vel_xy" in R:   # body rocking: raise the roll / pitch rate cost
        R["ang_vel_xy"].weight = V["v6_ang_vel_xy_w"]
    if stage in ("Stride", "P2S") and hasattr(tw, "rel_atcap_envs"):   # v5: weight the stride-required band 3.3-4.5
        tw.rel_atcap_envs, tw.atcap_band_frac = V["stride_atcap_envs"], V["stride_atcap_band"]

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
    if on["grass"]:   # v5: from P2B (v4: P2C)
        for k in ("foot_friction_interval", "ground_patches"):
            cfg.events.pop(k, None)
        surf = {"grass_frac": V["grass_frac"], "wet_frac": V["wet_frac"], "mu_split": tuple(V["mu_split"]),
                "split_frac": V["split_frac"]}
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
        if V6:   # 2026-11-27 (Mehul: kicks on the wheels while moving): one random wheel, 80-200 N, every 4-8 s, from P2C
            wk = cfg.events["push_impulse"]
            cfg.events["v6_wheel_kick"] = dataclasses.replace(wk, func=v5.wheel_kick_impulse, params={
                **wk.params, "force_range": (80.0, 200.0), "cooldown_s": (4.0, 8.0),
                "asset_cfg": SceneEntityCfg("robot", body_names=("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"))})
    if "hw_reset" in cfg.events:
        hp = {"wheel_free_spin_range": V["wheel_free_spin_range"]}
        if os.environ.get("XT_V5_DERATE", "1") != "0":   # v5: two-integrator derate (XT_V5_DERATE=0: v3's mild one)
            hp["derate_v5"] = dict(V["derate"])
        if on["grass"]:
            hp["grass_frac"] = V["grass_frac"]
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, **hp}
    if "hw_step" in cfg.events:
        cfg.events["hw_step"].params = {**cfg.events["hw_step"].params, "v_scale_max": V["v_scale_max"]}
    if V6 and not ft:
        if "hw_reset" in cfg.events:   # N8 (F3c 5): widen kp / kd and the no-load spread (scaled by the stage width)
            cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, "kp": tuple(V["v6_kp"]),
                                             "kd": tuple(V["v6_kd"]), "speed_spread": tuple(V["v6_speed_spread"])}
        if "reset_robot_joints" in cfg.events:   # N18: joint offsets at reset (every episode began at the exact default)
            o = float(V["v6_joint_offset"])
            cfg.events["reset_robot_joints"].params = {**cfg.events["reset_robot_joints"].params, "position_range": (-o, o)}
        if on["speed"]:   # N18 moving starts; N8 missed control steps (from P2B, where speed and control train)
            cfg.events["v6_moving_start"] = EventTermCfg(mode="step", func=v5.moving_start,
                                                         params={"frac": V["v6_moving_frac"]})
            cfg.events["v6_missed_steps"] = EventTermCfg(mode="reset", func=v5.missed_step_reset, params={
                "p_max": V["v6_missed_p_max"], "share": V["v6_missed_share"]})

    # ---- curricula ----
    if "terrain_levels" in cfg.curriculum:
        tl = {"command_name": "twist"}
        if V6:   # R2: demote on falls only; N13: stepped-level floor by stage
            tl.update(v_step=V["v6_step_v"], steps_per_iter=_vp2.STEPS_PER_ITER,
                      floor_ramp_iters=int(V["v6_stepped_floor_ramp"]))
            if stage in V["v6_stepped_floor"]:
                tl["stepped_floor"] = int(V["v6_stepped_floor"][stage])
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=v5.terrain_levels_v6 if V6 else v4.terrain_levels_robust, params=tl)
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
                p.update(x_back_max=V["vx_back"], promote_rel_err=V["promote_rel_err"], demote_rel_err=V["demote_rel_err"],
                         demote_windows=V["demote_windows"])
            if stage == "P2E" and "x_max" in p:
                # v5: the 7.0 top in P2E only. Until 2026-11-24 21:00 this keyed on on["surface"] (P2C on), so P2C's 5.0 and
                # P2DMid's 6.5 became 7.0: A3 / C pushed P2C to 5.8 m/s at 22-25 % at-cap error under terrain + pushes +
                # clip, and A3's late P2C checkpoints collapsed (cmd 4.06 -> 3.2, cmd 5.8 -> 3.15; docs/V5_PLAN.md 10)
                p["x_max"] = V["x_max"]
                if V6 and "x_start" in p:   # R6: keep P2DMid's command mix (was 5.5: obstacles met mid-stride at high cmd)
                    p["x_start"] = min(float(p["x_start"]), V["v6_p2e_x_start"])
            if stage in ("Stride", "P2S") and "x_max" in p:
                p["x_max"] = max(float(p["x_max"]), V["stride_stage_cap"])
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
    if "reward_phases" in cfg.curriculum and _at(stage, "P2DMid") and not ft:
        # v5: chain E's P2D builder halves the mimic (0.5 -> 0.25) exactly where the v4 collapse formed
        # (V4_FAILURE_ANALYSIS 7.2 B); hold the P2C weight through P2DMid / P2E
        cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params,
                                                  "mimic_final": V["mimic_final_hold"]}
    if "reward_phases" in cfg.curriculum:
        pr = cfg.curriculum["reward_phases"].params
        safe = SAFETY_KEEP if imit_bar else tuple(k for k in SAFETY_KEEP if not k.startswith("barrier_"))
        extra = ("action_rate", "smoothness") if stage in ("v3", "S3", "Stride") else ()
        # 2026-11-25: sideways and yaw tracking stay at full weight through the imitation phase. With every task term
        # at 1e-6 and a trot-roll reference that has no stepping in it, Stride's 400 imitation iterations erased the S3
        # strafe and in-place yaw (A Stride it 400: vy 0.00 at 0.5, wz 0.07 at 1.0 in place; S3 0.47 / 0.84-0.91).
        # Forward tracking stays off so the stride is imitated freely (vy = 0 and the reference's own yaw on those envs).
        extra = extra + tuple(V["imitation_keep_tracking"])
        if strafe2:   # masked keep: x1 in stepping envs, the task scale elsewhere (v5.stepping_kept)
            for k in V["strafe2_keep"]:
                if k in R and k not in extra:
                    _wrap(R[k], v5.stepping_kept, {})
                    extra = extra + (k,)
        keep = tuple(dict.fromkeys(tuple(pr.get("keep_terms", ())) + tuple(k for k in safe + extra if k in R)))
        cfg.curriculum["reward_phases"].params = {**pr, "keep_terms": keep}
        if "limit_ramp" in cfg.curriculum:   # must run after reward_phases (dict order = call order)
            cfg.curriculum["limit_ramp"] = cfg.curriculum.pop("limit_ramp")
    # ---- v5 (2026-11-25): rolling-gait terms fade under sideways commands (after every other wrapper / weight edit) ----
    if os.environ.get("XT_V5_LATGATE", "1") != "0" and not ft:
        fades = [(k, v, False) for k, v in V["lat_fade"].items()]
        if strafe2:   # v6's calibrated stepping fade takes precedence over strafe2's for the same term
            fades += [(k, v, False) for k, v in V["strafe2_fade"].items() if not (V6 and k in V["v6_step_fade2"])]
            fades += [(k, v, True) for k, v in V["strafe2_boost"].items()]
        if V6:   # R7b: legs cheap under stepping commands (sideways and in-place yaw); one fade per term
            have = {k for k, _, lo in fades if not lo}
            fades += [(k, v, False) for k, v in V["v6_step_fade2"].items() if k not in have]
        for k, k_lat, lat_only in fades:
            if k in R:
                _wrap(R[k], v5.lateral_scaled, {"k_lat": float(k_lat), "lateral_only": lat_only})
    if V6:   # RC2 / N2: action_rate and smoothness on the MEAN action (outermost wrapper; the sample still executes)
        for k in V["v6_mean_action"]:
            if k in R:
                if not _smooth_sampled():
                    _wrap(R[k], v5.mean_action_wrapped, {})
        for k in ("action_rate", "smoothness", "torque_slew"):   # calibrated multiplier (V5["v6_smooth_mult"])
            if k in R:
                R[k].weight = R[k].weight * float(V["v6_smooth_mult"])
        cfg.curriculum["v6_monitor"] = CurriculumTermCfg(func=v5.v6_monitor, params={"command_name": "twist"})
    cfg.curriculum["v4_monitor"] = CurriculumTermCfg(func=v4.v4_monitor, params={"command_name": "twist"})
    cfg.curriculum["v5_monitor"] = CurriculumTermCfg(func=v5.v5_monitor, params={"command_name": "twist"})
    if "critic" in cfg.observations:   # v5: the value function sees the heat state (actor unchanged: no such sensor)
        from mjlab.managers.observation_manager import ObservationTermCfg
        cfg.observations["critic"].terms["derate_state"] = ObservationTermCfg(func=_hw.derate_state)
        if os.environ.get("XT_V5_PRIV2", "0") == "1":   # +9-D: wheel mu, effective Crr, wheel damping (docs 10)
            # its own group, appended after recon in the critic input (plan_a_rl_cfg._critic_groups): inserting it into
            # "critic" would shift recon's 115 columns and misalign a warm-started first layer
            from mjlab.managers.observation_manager import ObservationGroupCfg
            cfg.observations["critic_v5"] = ObservationGroupCfg(
                terms={"hw_priv_v5": ObservationTermCfg(func=_hw.hw_privileged_v5)},
                concatenate_terms=True, enable_corruption=False)
    _add_critic_v6(cfg)
    print(f"[v5] stage={stage} variant={variant} blocks={ {k: v for k, v in on.items()} } control={ctl:g} "
          f"selfcol_term_n={SELFCOL_TERM_N.get(stage, '-')} rewards={len(R)}", flush=True)
    return cfg
