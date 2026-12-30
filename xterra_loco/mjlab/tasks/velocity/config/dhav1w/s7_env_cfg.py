"""S7 Environment Configurations (docs/REVERSED_CURRICULA_PLAN.md).

Defines environments for the Reversed Curricula Pipeline (Stages A through F):
  * Stage A: Stride at low wheel authority (lambda = 0.3, u_cap: 0.8 -> 2.5, fwd cap 1.9 -> 3.6 m/s)
  * Stage B: Wheel authority ramp (lambda: 0.3 -> 1.0, u_cap = 2.5 fixed, fwd cap 3.6 -> 5.8 m/s)
  * Stage C: Full command box & control (lambda = 1.0, 41-test box, yaw +-2.0, strafe +-1.5)
  * Stage D: Robustness (actuator DR, delays, pushes 250 N, blocks/curbs <= 10 cm, slopes <= 10 deg)
  * Stage E: Top speed sprint (u_cap: 2.5 -> 3.4, fwd cap 5.8 -> 7.0 m/s)
  * Stage F: Lock and grow (hard terrain mix, 22 % flat sprint reserve)
"""

from __future__ import annotations

import copy
import math
import os
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import TerrainGeneratorCfg
import mjlab.envs.mdp as mjlab_mdp

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import apex_p2_env_cfg as p2
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa
from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
from xterra_loco.mjlab.tasks.velocity.mdp import s7_tracker, s7_curriculums, s7_rewards

S7_STAGES = ("A", "B", "C", "D", "E", "F")
S7_VARIANTS = ("main", "rewards_only", "joint4", "a3", "p1", "rs", "rs4")


def s7_is_rs(variant: str) -> bool:
    """Roll-then-stride Stage A recipe: variants rs / rs4, or S7_A_RECIPE=rs with any other variant."""
    return variant in ("rs", "rs4") or os.environ.get("S7_A_RECIPE", "") == "rs"

# Action scales (Section 6)
S7_ACTION_SCALES = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.50,
    ".*_calf_joint": 0.25,
}
S7_WHEEL_ACTION_SCALE = 5.0

_ROBOT = SceneEntityCfg("robot")
_LEGS = ("FL", "FR", "RL", "RR")
_WHEEL_BODIES = SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in _LEGS))
_WHEEL_JOINTS = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))
_LEG_JOINTS = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
_HIP_CALF = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_calf_joint"))
_THIGH = SceneEntityCfg("robot", joint_names=(".*_thigh_joint",))


def _configure_s7_actions(cfg: ManagerBasedRlEnvCfg) -> None:
    """Apply S7 action scales to leg position and wheel velocity terms."""
    for leg in _LEGS:
        pos_term = cfg.actions.get(f"Pos_{leg}")
        if pos_term is not None:
            pos_term.scale = S7_ACTION_SCALES
        vel_term = cfg.actions.get(f"Vel_{leg}")
        if vel_term is not None:
            vel_term.scale = S7_WHEEL_ACTION_SCALE


def _add_push(cfg: ManagerBasedRlEnvCfg, force_range: tuple[float, float], play: bool) -> None:
    """Lateral push impulse (0.1 s). Ramped across stages: 80-150 N in D, 150-250 N in E-F, because a
    policy that never saw pushes collapsed when 250 N pushes arrived at once (rudraksh omni_a)."""
    if play:
        return
    cfg.events["push_impulse"] = EventTermCfg(
        func=pa.lateral_push_impulse,
        mode="step",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "force_range": force_range,
            "torque_range": (0.0, 0.0),
            "duration_s": (0.1, 0.1),
            "cooldown_s": (3.0, 6.0),
        },
    )


def _configure_s7_base_rewards(cfg: ManagerBasedRlEnvCfg, stage: str, variant: str, play: bool = False) -> None:
    """Setup standard stability, fall penalty, self-collision, and motor limits."""
    R = RewardTermCfg

    # Remove legacy rolling terms that penalize feet in the air or stride cycles
    cfg.rewards.pop("wheel_air_dwell", None)
    cfg.rewards.pop("wheel_contact_cycles", None)
    cfg.events.pop("push_robot", None)
    cfg.events.pop("push_impulse", None)

    # Explicit fall / termination penalty (-500), single critic, no alive bonus
    cfg.rewards["termination"] = R(func=mjlab_mdp.is_terminated, weight=-500.0, params={})

    # Self-collision: active from iteration 0 (Stage A)
    # Ramp proximity from 0.3 to 1.0 over Stage A (first 1000 it)
    ramp_iters = 1000 if stage == "A" else 0
    rf = 0.3 if stage == "A" else 1.0
    cfg.rewards["self_proximity"] = R(
        func=s6.self_proximity_penalty,
        weight=-1.0,
        params={"steps_per_iter": 24, "ramp_from": rf, "ramp_to": 1.0, "ramp_iters": ramp_iters},
    )

    # In Stage D, E, F: Hard self-contact termination > 50 N
    p2._s6_eval_contacts(cfg)
    terminate_on_collision = stage in ("D", "E", "F")
    p2._s6_self_collision(cfg, terminate=terminate_on_collision)

    # Motor constraints & jitter
    cfg.rewards["infeasible_torque"] = R(func=s6.infeasible_torque, weight=-0.01, params={})
    cfg.rewards["over_no_load"] = R(func=s6.over_no_load_speed, weight=-0.01, params={"onset": 0.95})
    cfg.rewards["leg_torque_slew"] = R(
        func=s6.leg_torque_slew,
        weight=-0.005,
        params={"threshold": 1000.0, "scale": 250.0, "asset_cfg": _HIP_CALF},
    )
    cfg.rewards["thigh_torque_slew"] = R(
        func=s6.leg_torque_slew,
        weight=-0.005,
        params={"threshold": 4000.0, "scale": 250.0, "asset_cfg": _THIGH, "state_key": "_xt_prev_thigh_tau"},
    )

    # Smoothness (never scaled up in speed stages)
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = -0.08
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = -0.04

    # Energy: Planar Cost of Transport
    cfg.rewards["cost_of_transport"] = R(func=s6.cost_of_transport_planar, weight=-0.1, params={})

    # Hound landing loads & clearance
    cfg.rewards["touchdown_vel"] = R(
        func=s6.touchdown_velocity,
        weight=-0.3,
        params={"asset_cfg": _WHEEL_BODIES},
    )
    cfg.rewards["swing_clearance"] = R(
        func=s6.swing_clearance,
        weight=-20.0,
        params={"command_name": "twist", "target": 0.06, "vx_min": 1.0, "asset_cfg": _WHEEL_BODIES},
    )

    # New S7 safety & motor terms
    cfg.rewards["calf_speed_hinge"] = R(func=s7_rewards.calf_speed_hinge, weight=-1.0, params={"onset": 0.60})
    cfg.rewards["stance_wheel_slip"] = R(func=s7_rewards.stance_wheel_slip, weight=-0.1, params={})
    # Stepping driver (stride regime only): the term that made legs step in the rudraksh legs-first runs.
    rs_a = stage in ("A", "B") and s7_is_rs(variant)      # stride_air_time weight
    rs_gate = stage in ("A", "B", "C", "D", "E") and s7_is_rs(variant)   # stride-fade of rolling-era penalties
    if stage in ("A", "B", "C", "D", "E"):
        air_threshold = float(os.environ.get("S7_AIR_THRESHOLD", "0.20"))
        cfg.rewards["stride_air_time"] = R(
            func=s7_rewards.stride_air_time,
            # At weight 1.0 a perfect stride earns ~0.03 per step (4 landings x 0.15 s per 0.43 s cycle),
            # about 1.5 % of forward tracking. rs uses 3.0, the weight of the legged_gym recipe that
            # made this robot step (rudraksh ADR). Still below the plan's 5-20 % band: probe before long runs.
            weight=float(os.environ.get("S7_AIR_WEIGHT", "3.0")) if rs_a else (1.0 if stage in ("A", "B") else 0.5),
            params={"command_name": "twist", "threshold": air_threshold, "cap": 0.15},
        )

    # Optional stride-gating of rolling-era penalties (A/B testing switch)
    # The fade must stay on after Stage A: B-E build their rewards from the same base, and without it
    # action_rate / smoothness / joint_pos_penalty / soft_landing / lin_vel_z return to full weight the
    # moment Stage B starts, on a stride that was learned with them faded.
    if os.environ.get("S7_STRIDE_GATED", "0") == "1" or rs_gate:
        stride_gated_terms = {
            "joint_pos_penalty": 0.2,
            "action_rate": 0.3,
            "smoothness": 0.3,
            "soft_landing": 0.3,
            "lin_vel_z": 0.5,
        }
        for name, keep in stride_gated_terms.items():
            r = cfg.rewards.get(name)
            if r is not None:
                inner_params = dict(r.params)
                asset_cfg = inner_params.pop("asset_cfg", None)
                cfg.rewards[name] = R(
                    func=pa.stride_gated,
                    weight=r.weight,
                    params={
                        "inner": f"{r.func.__module__}:{r.func.__name__}",
                        "inner_params": inner_params,
                        "command_name": "twist",
                        "v_roll": 1.1137,
                        "freq": 2.5,
                        # fade = (v_cmd - v_roll) * beta / freq / s_max. 0.5 gave only 32 % of the fade at
                        # the Stage A launch cap (u = 0.8); 0.2 completes it at u = 1.0.
                        "s_max": float(os.environ.get("S7_STRIDE_SMAX", "0.2" if rs_gate else "0.5")),
                        "beta": 0.5,
                        "keep": keep,
                        "asset_cfg": asset_cfg,
                    },
                )


def dhav1w_s7_env_cfg(
    stage: str = "A",
    variant: str = "main",
    play: bool = False,
    history_len: int = 10,
) -> ManagerBasedRlEnvCfg:
    """Master environment builder for S7 stages (A through F)."""
    assert stage in S7_STAGES, f"Unknown S7 stage {stage!r}"
    assert variant in S7_VARIANTS, f"Unknown S7 variant {variant!r}"

    # Base configuration: 10-step history stacked
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    cfg.observations["actor"].history_length = history_len
    cfg.observations["recon"] = p2._recon_group()
    for term in cfg.observations["recon"].terms.values():
        term.clip = (-100.0, 100.0)

    # Initial terrain: flat + field <= 3 cm (STRIDE_TERRAIN_CFG)
    cfg.scene.terrain.terrain_generator = copy.deepcopy(p2.STRIDE_TERRAIN_CFG)
    cfg.scene.terrain.max_init_terrain_level = p2.STRIDE_TERRAIN_CFG.num_rows - 1 if play else 0

    _configure_s7_actions(cfg)
    _configure_s7_base_rewards(cfg, stage, variant, play=play)

    R = RewardTermCfg
    C = CurriculumTermCfg
    twist = cfg.commands["twist"]
    twist.transient_steps = 100

    # -------------------------------------------------------------
    # STAGE A: Stride at low wheel authority (lambda = 0.3)
    # -------------------------------------------------------------
    if stage == "A":
        # Initial command cap: forward 1.9 -> 3.6 m/s (u_cap 0.8 -> 2.5)
        vx_min = float(os.environ.get("S7_CMD_X_MIN", "-1.5"))
        twist.ranges.lin_vel_x = (vx_min, 1.9)
        twist.ranges.lin_vel_y = (-0.5, 0.5)
        twist.ranges.ang_vel_z = (-1.0, 1.0)
        twist.rel_standing_envs = 0.15

        # Mimic reward: weight 1.0, schedule re-keyed on sweep u
        is_a3 = (variant in ("a3", "p1")) or (os.environ.get("S7_VARIANT_A3", "0") == "1")
        is_rs = s7_is_rs(variant)
        gate_speed = 0.3 if is_a3 else float(os.environ.get("S7_GATE_SPEED", "1.4137"))
        gate_margin_val = None if (is_a3 or os.environ.get("S7_GATE_MARGIN_NONE", "0") == "1") else 1.2
        cfg.rewards["thigh_stride_mimic"] = R(
            func=s7_rewards.s7_thigh_stride_mimic,
            # rs: the phase schedule halves mimic terms after relaxation, so 2.0 lands on the plan's 1.0
            weight=2.0 if is_rs else 1.0,
            params={
                "command_name": "twist",
                "leg_cfg": _LEG_JOINTS,
                "wheel_cfg": _WHEEL_JOINTS,
                "key_on_u": True,
                "gate_speed": gate_speed,
                "gate_margin": gate_margin_val,
            },
        )
        if is_a3 or os.environ.get("S7_ROLLING_MIMIC", "0") == "1":
            # Enable phase-free rolling reference for commands above 0.3 m/s
            cfg.rewards["rolling_mimic"] = R(
                func=pa.rolling_mimic,
                weight=2.0 if is_a3 else float(os.environ.get("S7_ROLLING_WEIGHT", "2.0")),
                params={
                    "command_name": "twist",
                    "leg_cfg": _LEG_JOINTS,
                    "wheel_cfg": _WHEEL_JOINTS,
                    "wheel_radius": 0.086,
                    # S7_ROLLING_CLIP=1: clamp the wheel reference to the Stage A wheel clip (lambda 0.3 * 45).
                    # Without it a 1.9 m/s command asks for 22 rad/s, which the 13.5 rad/s clip can never reach.
                    "wheel_speed_limit": 0.3 * 45.0 if os.environ.get("S7_ROLLING_CLIP", "0") == "1" else 40.0,
                },
            )
        if is_rs:
            # Rolling reference V3 learns from, paid only up to v_roll + 0.3 (= the stride mimic's gate),
            # wheel target clamped to the wheel clip. Replaces the ungated a3 term.
            cfg.rewards["rolling_mimic"] = R(
                func=s7_rewards.s7_rolling_mimic,
                weight=2.0,
                params={"command_name": "twist", "leg_cfg": _LEG_JOINTS, "wheel_cfg": _WHEEL_JOINTS},
            )
        cfg.rewards["diag_gait"] = R(
            func=s6.symmetric_diagonal_gait,
            weight=0.3,
            params={"command_name": "twist", "vx_min": 1.4, "vx_full": 2.2},
        )
        cfg.rewards["weakest_leg_span"] = R(
            func=s7_rewards.weakest_leg_span,
            weight=0.5,
            params={"command_name": "twist"},
        )

        # Curricula for Stage A:
        # 1. wheel_authority holds lambda = 0.3 and updates action clips
        # 2. s7_u_cap_curriculum ramps u_cap from 0.8 to 2.5
        # Diagnostic switches (defaults reproduce the original Stage A):
        #   S7_U_START    leg-sweep cap at launch; -0.1 keeps every forward command inside the rolling
        #                 envelope (fwd cap = v_roll(0.3) + u = 1.01 m/s)
        #   S7_X_BACK_MAX backward command limit. The curricula rewrite lin_vel_x on every call, so
        #                 S7_CMD_X_MIN above only holds until the first curriculum step; this one sticks.
        u_start = float(os.environ.get("S7_U_START", "0.8"))
        x_back = float(os.environ.get("S7_X_BACK_MAX", "1.5"))
        # rs: phase 1 (it < open_iter) rolls inside the wheel envelope under pure imitation, as V3 does;
        # then u_cap opens to u_start and the stride is demanded with the task rewards live.
        rs_imit = int(os.environ.get("S7_IMITATION_ITERS", "300"))
        rs_relax = int(os.environ.get("S7_RELAX_ITERS", "200"))
        rs_open = int(os.environ.get("S7_U_OPEN_ITER", str(rs_imit + rs_relax // 2))) if is_rs else 0
        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={"command_name": "twist", "stage": "A", "lambda_start": 0.3, "lambda_max": 0.3,
                    "u_cap": -0.1 if is_rs else u_start, "x_back_max": x_back},
        )
        cfg.curriculum["u_cap_schedule"] = C(
            func=s7_curriculums.s7_u_cap_curriculum,
            params={"command_name": "twist", "u_start": u_start, "u_max": 2.5, "u_step": 0.1, "x_back_max": x_back,
                    "open_iter": rs_open, "u_hold": -0.1,
                    # rs: span needed to promote = min(base + slope * u, 0.6). The original 0.35 + 0.15 u
                    # asks 0.47 rad at u = 0.8; S7R-1 tracked the 1.9 m/s cap at rel_err 0.10 with ~0.25 rad
                    # quick steps and could never promote. 0.10 + 0.17 u lets the speed demand grow
                    # (0.24 at 0.8, 0.36 at 1.5, 0.53 at 2.5); higher u cannot be met with short strokes.
                    "span_base": float(os.environ.get("S7_SPAN_BASE", "0.10" if is_rs else "0.35")),
                    "span_slope": float(os.environ.get("S7_SPAN_SLOPE", "0.17" if is_rs else "0.15"))},
        )
        if is_rs:
            cfg.curriculum["reward_phases"] = C(
                func=pa.reward_phase_schedule,
                params={
                    "mimic_terms": ("rolling_mimic", "thigh_stride_mimic"),
                    "imitation_iters": rs_imit,
                    "relax_iters": rs_relax,
                    "mimic_final": float(os.environ.get("S7_MIMIC_FINAL", "0.5")),
                    "steps_per_iter": 24,
                    # Only the terms that are ~0 for a careful policy stay on. The a3 list also kept
                    # action_rate / smoothness / CoT, which outweighed the mimic 4:1 to 10:1.
                    "keep_terms": ("termination", "self_proximity", "self_collisions"),
                },
            )
        if not is_rs and (is_a3 or os.environ.get("S7_REWARD_PHASES", "0") == "1"):
            mimic_terms = ("rolling_mimic", "thigh_stride_mimic") if "rolling_mimic" in cfg.rewards else ("thigh_stride_mimic",)
            cfg.curriculum["reward_phases"] = C(
                func=pa.reward_phase_schedule,
                params={
                    "mimic_terms": mimic_terms,
                    "imitation_iters": int(os.environ.get("S7_IMITATION_ITERS", "150")),
                    "relax_iters": int(os.environ.get("S7_RELAX_ITERS", "200")),
                    "mimic_final": float(os.environ.get("S7_MIMIC_FINAL", "0.5")),
                    "steps_per_iter": 24,
                    # S7_KEEP_TERMS (comma list) overrides which terms stay at full weight during the
                    # imitation phase. V3, which learns to roll, keeps none.
                    "keep_terms": tuple(t for t in os.environ["S7_KEEP_TERMS"].split(",") if t)
                    if "S7_KEEP_TERMS" in os.environ
                    else (
                        "lin_vel_z",
                        "ang_vel_xy",
                        "flat_orientation",
                        "base_height",
                        "termination",
                        "self_proximity",
                        "action_rate",
                        "smoothness",
                        "cost_of_transport",
                    ),
                },
            )

    # -------------------------------------------------------------
    # STAGE B: Wheel authority ramp (lambda: 0.3 -> 1.0)
    # -------------------------------------------------------------
    elif stage == "B":
        twist.ranges.lin_vel_x = (-1.5, 3.6)
        twist.ranges.lin_vel_y = (-0.5, 0.5)
        twist.ranges.ang_vel_z = (-1.0, 1.0)

        # Rewards: mimic continues at weight 1.0 (or 0 for rewards_only variant)
        mimic_weight = 0.0 if variant == "rewards_only" else 1.0
        if mimic_weight > 0.0:
            cfg.rewards["thigh_stride_mimic"] = R(
                func=s7_rewards.s7_thigh_stride_mimic,
                weight=mimic_weight,
                params={"command_name": "twist", "leg_cfg": _LEG_JOINTS, "wheel_cfg": _WHEEL_JOINTS, "key_on_u": True},
            )
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3, params={"command_name": "twist"})
        cfg.rewards["weakest_leg_span"] = R(func=s7_rewards.weakest_leg_span, weight=0.5, params={"command_name": "twist"})
        cfg.rewards["touchdown_rim_match"] = R(func=s7_rewards.touchdown_rim_match, weight=-0.5, params={})

        # Curricula: wheel_authority promotes lambda 0.3 -> 1.0 (+0.05 per promotion, hold 50 it)
        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={
                "command_name": "twist",
                "stage": "B",
                "lambda_start": 0.3,
                "lambda_max": 1.0,
                "lambda_step": 0.05,
                "hold_iters": 50,
                "promote_rel_err": float(os.environ.get("S7_B_PROMOTE", "0.25")),
                # The plan asks for 90 % of the Stage A pick's rear span; the Stage A audit passes at
                # 0.40 rad, so a fixed 0.7 can pin lambda at 0.3 for the whole stage. Set
                # S7_B_REAR_SPAN_MIN to 0.9 x the audited rear span of the A pick.
                "rear_span_min": float(os.environ.get("S7_B_REAR_SPAN_MIN", "0.7")),
                "u_cap": 2.5,
            },
        )

    # -------------------------------------------------------------
    # STAGE C: Full command box & control
    # -------------------------------------------------------------
    elif stage == "C":
        # Full 41-test command battery
        twist.ranges.lin_vel_x = (-1.5, 5.8)
        twist.ranges.lin_vel_y = (-1.5, 1.5)
        twist.ranges.ang_vel_z = (-2.0, 2.0)
        twist.rel_yaw_in_place_envs = 0.12
        twist.yaw_in_place_range = (0.05, 2.0)
        twist.rel_lowspeed_envs = 0.10
        twist.rel_flat_sprint_reserve = 0.20
        twist.log_uniform_speed = True
        twist.log_uniform_frac = 0.30
        twist.max_lat_acc = 4.5
        twist.clamp_heading_lat_acc = True
        twist.vy_at_speed = 0.5
        twist.vy_taper_vx = 4.0
        twist.mid_switch_frac = 0.25

        # Dense linear yaw and lateral tracking from P2A
        cfg.rewards["track_ang_vel_z_lin"] = R(func=pa.track_ang_vel_z_lin, weight=1.0, params={"command_name": "twist", "scale": 1.5})
        cfg.rewards["track_lin_vel_y_lin"] = R(func=xr.track_lin_vel_y_lin, weight=1.0, params={"command_name": "twist", "scale": 1.0})
        cfg.rewards["heading_integral"] = R(func=s6.heading_integral_window, weight=-3.0, params={"command_name": "twist"})
        cfg.rewards["step_response_rise_bonus"] = R(func=pa.step_response_rise_bonus, weight=1.0, params={"command_name": "twist"})

        # Reference faded to 0.5
        mimic_weight = 0.0 if variant == "rewards_only" else 0.5
        if mimic_weight > 0.0:
            cfg.rewards["thigh_stride_mimic"] = R(
                func=s7_rewards.s7_thigh_stride_mimic,
                weight=mimic_weight,
                params={"command_name": "twist", "leg_cfg": _LEG_JOINTS, "wheel_cfg": _WHEEL_JOINTS, "key_on_u": True},
            )
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3, params={"command_name": "twist"})
        cfg.rewards["weakest_leg_span"] = R(func=s7_rewards.weakest_leg_span, weight=0.5, params={"command_name": "twist"})
        cfg.rewards["touchdown_rim_match"] = R(func=s7_rewards.touchdown_rim_match, weight=-0.5, params={})

        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={"command_name": "twist", "stage": "C", "lambda_start": 1.0, "lambda_max": 1.0, "u_cap": 2.5},
        )

    # -------------------------------------------------------------
    # STAGE D: Robustness & DR
    # -------------------------------------------------------------
    elif stage == "D":
        twist.ranges.lin_vel_x = (-1.5, 5.8)
        twist.ranges.lin_vel_y = (-1.5, 1.5)
        twist.ranges.ang_vel_z = (-2.0, 2.0)
        twist.max_lat_acc = 4.5
        twist.vy_at_speed = 0.5
        twist.vy_taper_vx = 4.0
        twist.rel_flat_sprint_reserve = 0.20

        # Enable actuator DR, observation delays, wheel command delays
        p2._s6_robust(cfg)
        _add_push(cfg, (80.0, 150.0), play)

        # Rough terrain: blocks/curbs up to 10 cm, slopes <= 10 deg
        cfg.scene.terrain.terrain_generator = p2._s6_p2c_terrain(cfg.scene.terrain.terrain_generator)
        cfg.rewards["rough_progress"] = R(func=s6.rough_progress, weight=1.5, params={"command_name": "twist"})

        # Rewards continue from Stage C
        mimic_weight = 0.0 if variant == "rewards_only" else 0.5
        if mimic_weight > 0.0:
            cfg.rewards["thigh_stride_mimic"] = R(
                func=s7_rewards.s7_thigh_stride_mimic,
                weight=mimic_weight,
                params={"command_name": "twist", "leg_cfg": _LEG_JOINTS, "wheel_cfg": _WHEEL_JOINTS, "key_on_u": True},
            )
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3, params={"command_name": "twist"})
        cfg.rewards["weakest_leg_span"] = R(func=s7_rewards.weakest_leg_span, weight=0.5, params={"command_name": "twist"})
        cfg.rewards["touchdown_rim_match"] = R(func=s7_rewards.touchdown_rim_match, weight=-0.5, params={})

        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={"command_name": "twist", "stage": "D", "lambda_start": 1.0, "lambda_max": 1.0, "u_cap": 2.5},
        )

    # -------------------------------------------------------------
    # STAGE E: Top Speed Sprint (u_cap: 2.5 -> 3.4, fwd cap 5.8 -> 7.0 m/s)
    # -------------------------------------------------------------
    elif stage == "E":
        twist.ranges.lin_vel_x = (-1.5, 5.8)
        twist.rel_flat_sprint_reserve = 0.25

        p2._s6_robust(cfg)
        _add_push(cfg, (150.0, 250.0), play)

        # Scale forward tracking reward x1.5 at high commands
        if "track_lin_vel_x" in cfg.rewards:
            cfg.rewards["track_lin_vel_x"].weight = 1.5

        # Mimic decays to 0 above 6.2 m/s
        mimic_weight = 0.0 if variant == "rewards_only" else 0.5
        if mimic_weight > 0.0:
            cfg.rewards["thigh_stride_mimic"] = R(
                func=s7_rewards.s7_thigh_stride_mimic,
                weight=mimic_weight,
                params={
                    "command_name": "twist",
                    "leg_cfg": _LEG_JOINTS,
                    "wheel_cfg": _WHEEL_JOINTS,
                    "key_on_u": True,
                    "v_ref_max": 6.2,
                },
            )
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3, params={"command_name": "twist"})
        cfg.rewards["weakest_leg_span"] = R(func=s7_rewards.weakest_leg_span, weight=0.5, params={"command_name": "twist"})
        cfg.rewards["touchdown_rim_match"] = R(func=s7_rewards.touchdown_rim_match, weight=-0.5, params={})

        # Curricula: u_cap schedule 2.5 -> 3.7
        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={"command_name": "twist", "stage": "E", "lambda_start": 1.0, "lambda_max": 1.0, "u_cap": 2.5},
        )
        cfg.curriculum["u_cap_schedule"] = C(
            func=s7_curriculums.s7_u_cap_curriculum,
            params={"command_name": "twist", "u_start": 2.5, "u_max": 3.7, "u_step": 0.1,
                    # 0.20 is the gate that pinned P2-D (0.22-0.24) and the thigh runs (0.27-0.31).
                    "promote_rel_err": float(os.environ.get("S7_E_PROMOTE", "0.20")),
                    "demote_rel_err": float(os.environ.get("S7_E_DEMOTE", "0.35"))},
        )

    # -------------------------------------------------------------
    # STAGE F: Lock & Grow (Hard terrain, frozen sprint speed)
    # -------------------------------------------------------------
    elif stage == "F":
        # Terrain: Hard terrain mix with 22 % flat sprint reserve
        cfg.scene.terrain.terrain_generator = p2._s6_hard_terrain(cfg.scene.terrain.terrain_generator, flat_share=0.22)
        p2._s6_robust(cfg)
        _add_push(cfg, (150.0, 250.0), play)
        p2._s6_flat_label_group(cfg)

        twist.rel_flat_sprint_reserve = 0.22
        # Start cap dynamically carried from Stage E
        twist.ranges.lin_vel_x = (-1.5, 7.0)

        cfg.rewards["rough_progress"] = R(func=s6.rough_progress, weight=1.5, params={"command_name": "twist"})
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3, params={"command_name": "twist"})
        cfg.rewards["touchdown_rim_match"] = R(func=s7_rewards.touchdown_rim_match, weight=-0.5, params={})

        cfg.curriculum["wheel_authority"] = C(
            func=s7_curriculums.wheel_authority,
            params={"command_name": "twist", "stage": "F", "lambda_start": 1.0, "lambda_max": 1.0, "u_cap": 3.7},
        )

    return cfg


# Convenience factory helpers per stage
def dhav1w_s7_A_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="A", variant=variant, play=play)

def dhav1w_s7_B_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="B", variant=variant, play=play)

def dhav1w_s7_C_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="C", variant=variant, play=play)

def dhav1w_s7_D_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="D", variant=variant, play=play)

def dhav1w_s7_E_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="E", variant=variant, play=play)

def dhav1w_s7_F_env_cfg(variant: str = "main", play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_s7_env_cfg(stage="F", variant=variant, play=play)

