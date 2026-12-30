"""Plan A env (``xTerra-Mjlab-Velocity-PlanA-Dhav1w``) -- see PLAN_A.md section 3.

Built on ``phase1_highspeed`` (same 60-D frame, same action contract) with:

* actor history 6 -> 20 frames (term-major ordering unchanged),
* a training-only ``recon`` obs group (SWAQ next-step target, also fed to the critic),
* IRRL phase-free rolling mimic + CoT + self-clearance rewards, scheduled by
  ``reward_phase_schedule`` (imitation -> relaxation),
* tracking-gated speed curriculum decoupled from terrain (cap 1.0 -> 3.4 m/s),
* spec terrain: flat / rough <=6 cm / Perlin <=10 cm / bumps <=12 cm / slopes <=15 deg,
  no 2 m drop,
* spec DR: payload -1..+10 kg with COM +-7 cm xy / -3..+14 cm z, wheel mu 0.25..1.25,
  250 N x 0.1 s force impulses, 60 deg orientation termination.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    BoxRandomSpreadTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

# ---- knobs (single source; rl cfg imports STEPS_PER_ITER) --------------------
import os
ACTOR_HISTORY = int(os.environ.get("XT_ACTOR_HISTORY", "10"))
STEPS_PER_ITER = 24
IMITATION_ITERS = 400
RELAX_ITERS = 200
MIMIC_FINAL = 0.3          # IRRL relaxation keeps w_m = 0.3
SPEED_START = 1.0
SPEED_MAX = 3.4            # 40 rad/s x 0.086 m wheel ceiling (README section 5)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in ("FL", "FR", "RL", "RR"))

_TILE_M = 24.0
_SLOPE_TAN = math.tan(math.radians(15.0))

PLAN_A_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(_TILE_M, _TILE_M),
    border_width=50.0,
    num_rows=20,
    num_cols=10,  # inert in curriculum mode: one column per sub-terrain
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.30),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.20,
            noise_range=(0.005, 0.06),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        "perlin": HfPerlinNoiseTerrainCfg(
            proportion=0.15,
            height_range=(0.0, 0.10),
            octaves=4,
            persistence=0.3,
            lacunarity=2.0,
            scale=10.0,
            horizontal_scale=0.2,
            resolution=0.2,
            border_width=0.4,
        ),
        # Spec obstacles: discrete bumps/pits up to 12 cm (> wheel radius 8.6 cm,
        # so the top rows cannot be rolled over -- they force the legs).
        "bumps": HfDiscreteObstaclesTerrainCfg(
            proportion=0.25,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=(0.02, 0.12),
            num_obstacles=160,
            platform_width=3.0,
            horizontal_scale=0.2,
            border_width=0.4,
        ),
        "slope": HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
    },
)


def _recon_group() -> ObservationGroupCfg:
    """SWAQ target y (115-D). Order is documented in PLAN_A.md 3.3."""
    T = ObservationTermCfg
    all_joints = SceneEntityCfg("robot")
    return ObservationGroupCfg(
        terms={
            "base_lin_vel": T(func=mjlab_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
            # noise-free current frame (same terms/scales as the actor frame)
            "command": T(func=mjlab_mdp.generated_commands, params={"command_name": "twist"}),
            "base_ang_vel": T(func=mjlab_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}, scale=0.25),
            "projected_gravity": T(func=mjlab_mdp.projected_gravity),
            "joint_pos": T(func=xo.joint_pos_rel_without_wheel, params={"asset_cfg": all_joints}),
            "joint_vel": T(func=mjlab_mdp.joint_vel_rel, scale=0.05),
            "actions": T(func=mjlab_mdp.last_action),
            "pose_commands": T(func=mjlab_mdp.generated_commands, params={"command_name": "base_pose"}),
            # privileged physics
            "wheel_contact": T(func=mjlab_mdp.foot_contact, params={"sensor_name": "wheels_ground_contact"}),
            "wheel_terrain": T(
                func=pa.wheel_terrain_patch,
                params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES)},
            ),
            "payload": T(func=xo.payload_system_privileged),
            "wheel_friction": T(
                func=pa.wheel_friction,
                params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def dhav1w_plan_a_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    # ---- observations ----
    cfg.observations["actor"].history_length = ACTOR_HISTORY
    cfg.observations["recon"] = _recon_group()
    for term in cfg.observations["recon"].terms.values():
        term.clip = (-100.0, 100.0)

    # ---- terrain ----
    import copy

    gen = copy.deepcopy(PLAN_A_TERRAIN_CFG)
    if play:
        gen.num_rows, gen.num_cols, gen.border_width = 5, 5, 10.0
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0

    # ---- terminations: hardware safety trips at 70 deg; train with margin ----
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
    )

    # ---- rewards: IRRL r_m + CoT + self-clearance on top of the wheel-aware set ----
    R = RewardTermCfg
    cfg.rewards["rolling_mimic"] = R(
        func=pa.rolling_mimic,
        weight=2.0,
        params={
            "command_name": "twist",
            "leg_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
        },
    )
    cfg.rewards["cost_of_transport"] = R(
        func=pa.cost_of_transport,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["self_clearance"] = R(
        func=pa.self_clearance,
        weight=-200.0,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES)},
    )
    # Tracking kernels must stay alive at the top of the speed box
    # (phase1_highspeed note): std_max proportional to the final cap.
    for name, std_max in (("track_lin_vel_x", 0.4 * SPEED_MAX), ("track_avg_lin_vel_xy", 0.27 * SPEED_MAX)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params = {**r.params, "std_max": std_max}
    prog = cfg.rewards.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "max_progress_rate": SPEED_MAX}

    if play:
        return cfg

    # ---- domain randomization (PDF "Operating Conditions") ----
    bi = cfg.events["base_inertia"]
    bi.params = {
        **bi.params,
        "t1_range": (-0.07, 0.07),
        "t2_range": (-0.07, 0.07),
        "t3_range": (-0.03, 0.14),
    }
    ff = cfg.events["foot_friction"]
    ff.params = {**ff.params, "ranges": (0.25, 1.25)}
    cfg.events.pop("push_robot", None)
    cfg.events["push_impulse"] = EventTermCfg(
        func=pa.lateral_push_impulse,
        mode="step",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            # 150..250 N lateral (+-40% of 250 N longitudinal), 0.1 s, every 3-6 s.
            "force_range": (150.0, 250.0),
            "torque_range": (0.0, 0.0),
            "duration_s": (0.1, 0.1),
            "cooldown_s": (3.0, 6.0),
        },
    )

    # ---- curricula ----
    cfg.curriculum.pop("speed_levels", None)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=pa.speed_by_tracking,
        params={
            "command_name": "twist",
            "x_start": SPEED_START,
            "x_max": SPEED_MAX,
            "start_iter": IMITATION_ITERS,
            "steps_per_iter": STEPS_PER_ITER,
        },
    )
    cfg.curriculum["reward_phases"] = CurriculumTermCfg(
        func=pa.reward_phase_schedule,
        params={
            "mimic_terms": ("rolling_mimic",),
            "imitation_iters": IMITATION_ITERS,
            "relax_iters": RELAX_ITERS,
            "mimic_final": MIMIC_FINAL,
            "steps_per_iter": STEPS_PER_ITER,
        },
    )
    cfg.commands["twist"].ranges.lin_vel_x = (-SPEED_START, SPEED_START)
    return cfg


# ======================================================================
# Plan A v3 (PLAN_A.md section 4): trot-roll past the wheel limit
# ======================================================================
SPEED_MAX_V3 = 4.5
V_ROLL = 3.0          # trot-roll stroke grows above this commanded speed
TROT_FREQ = 2.0


def dhav1w_plan_a_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import PAYLOAD_ALPHA_RANGE

    cfg = dhav1w_plan_a_env_cfg(play=play)

    # ---- rewards ----
    R = RewardTermCfg
    cfg.rewards.pop("rolling_mimic", None)
    cfg.rewards["trot_roll_mimic"] = R(
        func=pa.trot_roll_mimic,
        weight=2.0,
        params={
            "command_name": "twist",
            "leg_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            "v_roll": V_ROLL,
            "freq": TROT_FREQ,
        },
    )
    cfg.rewards["wheel_overspeed_contact"] = R(
        func=pa.wheel_overspeed_contact,
        weight=-0.02,
        params={"wheel_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    cfg.rewards["cost_of_transport"].weight = -0.1  # priority = top speed
    for name, std_max in (("track_lin_vel_x", 0.4 * SPEED_MAX_V3), ("track_avg_lin_vel_xy", 0.27 * SPEED_MAX_V3)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params = {**r.params, "std_max": std_max}
    prog = cfg.rewards.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "max_progress_rate": SPEED_MAX_V3}

    if play:
        return cfg

    # ---- whole-robot COM payload DR ----
    bi = cfg.events["base_inertia"]
    bi.func = pa.pseudo_inertia_whole_com
    bi.params = {
        "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
        "alpha_range": PAYLOAD_ALPHA_RANGE,
        "robot_com_xy": 0.07,
        "robot_com_z": (-0.03, 0.14),
        "payload_ref_kg": 10.0,
        "zero_frac": 0.2,
    }

    # ---- commands: dash-like episodes + probe lane above the cap ----
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (14.0, 14.0)  # one command per episode, standing start
    twist.rel_probe_envs = 0.10
    twist.probe_abs = 0.3

    # ---- curricula ----
    cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "x_max": SPEED_MAX_V3}
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "mimic_terms": ("trot_roll_mimic",),
    }

    # P2 diagnostic switch: test V3 with wheel velocity clipped at lambda = 0.3 (13.5 rad/s)
    if os.environ.get("V3_WHEEL_LAMBDA_03", "0") == "1":
        clip_val = 0.3 * 45.0  # 13.5 rad/s
        wheel_terms = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")
        for w_name in wheel_terms:
            if w_name in cfg.actions:
                cfg.actions[w_name].clip = {".*_wheel_joint": (-clip_val, clip_val)}
        if "trot_roll_mimic" in cfg.rewards:
            cfg.rewards["trot_roll_mimic"].params["wheel_speed_limit"] = clip_val

    return cfg


# ======================================================================
# Plan A v3 continuation (PLAN_A.md 5.2, RUNS.md): warm start from v3 model_1200
#   v3 model_1200 has finished stages I (imitation) and II (relaxation).
#   III: terrain + speed, cap held at 3.3 m/s (rolling ceiling ~3.1)
#   IV : cap 4.5 m/s, trot-roll reference above 3.0 m/s, probe lane
# The reward set is v3's, unchanged. Fixes are only the ones against v3's collapse
# (PLAN_A.md 5.1): reachable cap in III, std bounds (PPO cfg), NaN guard, terrain bounds.
# ======================================================================
V3_STAGES = ("3", "4")
V3_STAGE_CAP = {"3": 3.3, "4": SPEED_MAX_V3}
V3_STAGE_X_START = {"3": 3.0, "4": 3.3}


def dhav1w_plan_a_v3_stage_env_cfg(stage: str = "3", play: bool = False, straight: bool = False) -> ManagerBasedRlEnvCfg:
    """straight=True: forward lane (35 %) never heading-controlled + |yaw rate| penalty
    there (RUNS.md S3-straight). The finished S3 run used straight=False."""
    from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

    assert stage in V3_STAGES, f"v3 continuation stage must be one of {V3_STAGES}"
    cfg = dhav1w_plan_a_v3_env_cfg(play=play)
    cap = V3_STAGE_CAP[stage]
    trot_on = stage == "4"

    # Stage III asks for nothing above the rolling range: reference = pure rolling up to the cap.
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {**tm.params, "v_roll": V_ROLL if trot_on else cap}
    for name, std_max in (("track_lin_vel_x", 0.4 * cap), ("track_avg_lin_vel_xy", 0.27 * cap)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params = {**r.params, "std_max": std_max}
    cfg.rewards["directional_progress"].params = {**cfg.rewards["directional_progress"].params, "max_progress_rate": cap}

    # NaN guard (one diverged MuJoCo-Warp world killed v3) + terrain bounds.
    cfg.terminations["nonfinite_state"] = TerminationTermCfg(func=pa.nonfinite_state, params={})
    cfg.terminations["out_of_terrain_bounds"] = make_velocity_env_cfg().terminations["out_of_terrain_bounds"]

    if straight:
        cfg.rewards["yaw_rate_straight"] = RewardTermCfg(
            func=pa.yaw_rate_straight_l1, weight=-1.0, params={"command_name": "twist"}
        )

    if play:
        return cfg

    twist = cfg.commands["twist"]
    if straight:
        twist.forward_no_heading = True
        twist.rel_forward_envs = 0.35
    twist.rel_probe_envs = 0.10 if trot_on else 0.0
    x0 = V3_STAGE_X_START[stage]
    # Warm-started: already relaxed (mimic 0.3), no restart at 1 m/s / terrain level 0.
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params, "imitation_iters": 0, "relax_iters": 0,
    }
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params, "x_max": cap, "x_start": x0, "start_iter": 0,
    }
    twist.ranges.lin_vel_x = (-min(x0, 1.5), x0)
    cfg.scene.terrain.max_init_terrain_level = 5
    return cfg


# ======================================================================
# v3-Stride (RUNS.md): learn the stride-roll gait on flat / field-like ground only.
#   Reference = scripts/gait/stride_feasibility.py best point (S 0.30 m, f 1.75 Hz,
#   stance 45 %, lift 4 cm plateau; scripted 4.14 m/s on flat vs 3.09 rolling).
#   Warm start from v3-S3 model_1999 (relaxed rolling policy). Short imitation phase,
#   then relaxation to mimic x0.5. Moderate pushes; payload DR kept.
# ======================================================================
# gate_margin 1.2: near-rolling reference from a standstill, FULL 0.30 m stroke once the base
# is at ~3 m/s (0.4 capped the stroke at ~0.10 m during imitation -> run 1 never strided).
STRIDE = {"v_roll": 3.0, "freq": 1.75, "s_max": 0.30, "beta": 0.45, "gate_margin": 1.2}
STRIDE_LIFT = 0.04
STRIDE_CAP = 4.2          # scripted ceiling 4.14-4.28 m/s; nothing above is reachable
STRIDE_X_START = 4.2      # = STRIDE_CAP: fixed cap from iteration 0, no speed curriculum
STRIDE_IMITATION_ITERS = 400
STRIDE_RELAX_ITERS = 200
# Warm-started IRRL: stability terms stay on during imitation (S3's balance is the asset).
STRIDE_KEEP_TERMS = ("flat_orientation", "base_height", "ang_vel_xy", "lin_vel_z", "self_clearance")
STRIDE_MIMIC_FINAL = 0.5
# reward term -> share KEPT at full stride (rolling-era penalties a stride must pay)
STRIDE_GATED = {
    "wheel_air_dwell": 0.0,
    "wheel_contact_cycles": 0.0,
    "joint_pos_penalty": 0.2,
    "action_rate": 0.3,
    "smoothness": 0.3,
    "soft_landing": 0.3,
    "lin_vel_z": 0.5,
}

STRIDE_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(_TILE_M, _TILE_M),
    border_width=50.0,
    num_rows=10,
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.40),
        # worn pitch: clumps / ruts up to 3 cm
        "field_rough": HfRandomUniformTerrainCfg(
            proportion=0.30,
            noise_range=(0.005, 0.03),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        # football-field undulation up to 6 cm
        "field": HfPerlinNoiseTerrainCfg(
            proportion=0.30,
            height_range=(0.0, 0.06),
            octaves=4,
            persistence=0.3,
            lacunarity=2.0,
            scale=10.0,
            horizontal_scale=0.2,
            resolution=0.2,
            border_width=0.4,
        ),
    },
)


def dhav1w_plan_a_v3_stride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    import copy

    cfg = dhav1w_plan_a_v3_stage_env_cfg("4", play=play)

    # ---- terrain: flat / field only ----
    gen = copy.deepcopy(STRIDE_TERRAIN_CFG)
    if play:
        gen.num_rows, gen.num_cols, gen.border_width = 5, 5, 10.0
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 3

    # ---- reference: the scripted stride-roll gait ----
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {**tm.params, **STRIDE, "lift": STRIDE_LIFT, "lift_full_s": 0.05, "lift_shape": "plateau"}
    for name, std_max in (("track_lin_vel_x", 0.4 * STRIDE_CAP), ("track_avg_lin_vel_xy", 0.27 * STRIDE_CAP)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params = {**r.params, "std_max": std_max}
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": STRIDE_CAP,
    }

    # ---- fade rolling-era penalties with the reference stride ----
    for name, keep in STRIDE_GATED.items():
        r = cfg.rewards.get(name)
        if r is None:
            continue
        inner_params = dict(r.params)
        asset_cfg = inner_params.pop("asset_cfg", None)
        cfg.rewards[name] = RewardTermCfg(
            func=pa.stride_gated,
            weight=r.weight,
            params={
                "inner": f"{r.func.__module__}:{r.func.__name__}",
                "inner_params": inner_params,
                "command_name": "twist",
                **STRIDE,
                "keep": keep,
                "asset_cfg": asset_cfg,
            },
        )

    if play:
        return cfg

    # ---- moderate DR first (full spec pushes come back in the next stage) ----
    cfg.events["push_impulse"].params = {**cfg.events["push_impulse"].params, "force_range": (80.0, 150.0)}
    cfg.events["base_inertia"].params = {**cfg.events["base_inertia"].params, "zero_frac": 0.4}

    # ---- commands: a fat lane in the stride band ----
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.40
    twist.atcap_band_frac = 0.20
    twist.rel_probe_envs = 0.0   # nothing above 4.2 is reachable
    twist.ranges.lin_vel_x = (-1.5, STRIDE_X_START)

    # ---- curricula: short imitation of the stride, then relax ----
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "imitation_iters": STRIDE_IMITATION_ITERS,
        "relax_iters": STRIDE_RELAX_ITERS,
        "mimic_final": STRIDE_MIMIC_FINAL,
        "keep_terms": STRIDE_KEEP_TERMS,
    }
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": STRIDE_X_START,
        "x_max": STRIDE_CAP,
        "start_iter": STRIDE_IMITATION_ITERS,
    }
    return cfg


# ======================================================================
# Pipeline 2, stage A (RUNS.md "P2-A"): CONTROLS on top of the stride policy.
#   Warm start from v3-Stride run 2 model_1200 (stride-roll, 100 m in 26.6 s).
#   README battery on that model: lateral vy -> 0, in-place yaw dead zone at |wz| <= 0.5,
#   pose commands ignored, speed overshoot at 3.0-3.3 (3.3 -> 3.66). Causes and fixes:
#   * pose: joint_pos_penalty (x3 standing), stand_still and the mimic all pulled to the
#     DEFAULT stance -> all three now pull to the IK pose of the commanded (h, pitch, roll);
#     base_height -5 -> -10.
#   * yaw / lateral: exp kernels (std <= 0.25) give ~0 reward for a 0.45 error -> linear
#     yaw term added, lateral linear term 0.3 -> 1.0 (scale 2.5 -> 1.0); wheel airtime and
#     the pose penalty relax for lateral / yaw commands (they need stepping);
#     yaw range +-1.0 -> +-1.5 (Pipeline 1 fell at -2.0).
#   * overshoot: x kernel k 0.4 -> 0.25, std_max 1.68 -> 0.8.
# ======================================================================
P2A_YAW_RANGE = 1.5
P2A_AGILITY = {"vy_ref": 0.5, "wz_ref": 1.0}


def dhav1w_plan_a_p2a_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_v3_stride_env_cfg(play=play)
    R = RewardTermCfg
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)

    # ---- pose: everything that pulled to the default stance pulls to the pose command ----
    cfg.rewards["trot_roll_mimic"].params = {**cfg.rewards["trot_roll_mimic"].params, "pose_command_name": "base_pose"}
    jp = cfg.rewards["joint_pos_penalty"]  # stride_gated wrapper
    jp.params = {
        **jp.params,
        "inner": "xterra_loco.mjlab.tasks.velocity.mdp.plan_a:joint_pos_penalty_pose",
        "inner_params": {**jp.params["inner_params"], "pose_command_name": "base_pose", "agility_relax": 0.7, **P2A_AGILITY},
    }
    ss = cfg.rewards["stand_still"]
    cfg.rewards["stand_still"] = R(
        func=pa.stand_still_pose,
        weight=ss.weight,
        params={"command_name": "twist", "asset_cfg": legs, "pose_command_name": "base_pose"},
    )
    cfg.rewards["base_height"].weight = -10.0

    # ---- yaw and lateral: dense linear terms, relax stepping penalties ----
    cfg.rewards["track_ang_vel_z_lin"] = R(func=pa.track_ang_vel_z_lin, weight=1.0, params={"command_name": "twist", "scale": 1.5})
    yl = cfg.rewards["track_lin_vel_y_lin"]
    yl.weight = 1.0
    yl.params = {**yl.params, "scale": 1.0}
    wd = cfg.rewards["wheel_air_dwell"]  # stride_gated wrapper
    wd.params = {**wd.params, "inner_params": {**wd.params["inner_params"], "relax_max": 1.0, **P2A_AGILITY}}

    # ---- forward overshoot: tighter x kernel ----
    tx = cfg.rewards["track_lin_vel_x"]
    tx.params = {**tx.params, "k": 0.25, "std_max": 0.8}

    twist = cfg.commands["twist"]
    twist.ranges.ang_vel_z = (-P2A_YAW_RANGE, P2A_YAW_RANGE)
    if play:
        return cfg

    # ---- commands: more control-heavy samples (fewer dash envs, fewer heading envs) ----
    twist.rel_atcap_envs = 0.25
    twist.rel_heading_envs = 0.3
    twist.rel_standing_envs = 0.2

    # ---- already relaxed (warm start): no imitation phase ----
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params, "imitation_iters": 0, "relax_iters": 0,
    }
    return cfg


# ======================================================================
# Pipeline 2, stride-more experiment (RUNS.md "P2-S"), parallel to P2-A.
#   Learned gait (stride2 m1200): thigh swing 0.25-0.33 rad at 2.7-3.0 Hz, wheels at 38 rad/s;
#   reference: 0.70-0.89 rad at 1.75 Hz, wheels 34.9. After relaxation (mimic x0.5) nothing
#   pulls toward the full stroke, and the mimic still paid a still-legged pose ~0.28 of full.
#   * progress_gate: in the stride band the mimic pays only for moving along the cycle
#   * band_boost 1.0: mimic x(1 + S/s_max), i.e. x0.5 below 3 m/s -> x1.0 at full stride
#   Everything else as stride run 2 (no control changes; those are P2-A).
# ======================================================================
def dhav1w_plan_a_p2s_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_v3_stride_env_cfg(play=play)
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {**tm.params, "progress_gate": True, "band_boost": 1.0}
    if play:
        return cfg
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params, "imitation_iters": 0, "relax_iters": 0,
    }
    return cfg


# ======================================================================
# Pipeline 2, merged (RUNS.md "P2-B", not launched yet): P2-A controls + P2-S stride-more
#   mimic, to be warm-started from the better of the two once both are evaluated.
# ======================================================================
P2B_CAP_START = 4.2      # P2-S trained cap; its measured ceiling ~4.0 m/s
P2B_CAP_MAX = 5.0        # pushed by the tracking-gated curriculum only if it keeps tracking


def dhav1w_plan_a_p2_merged_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """P2-B: P2-A controls + P2-S stride-more mimic, warm-started from P2-S model_1499,
    plus a speed push: the command cap climbs 4.2 -> 5.0 in 0.1 steps, only while the at-cap
    tracking error stays < 15 % (it falls back to 4.2 if not), with a 10 % probe lane at cap+0.3.
    The P2-S config capped both the commands AND directional_progress at 4.2, so nothing
    paid for going faster; P2-S degraded above cmd 4.5 (out of distribution)."""
    cfg = dhav1w_plan_a_p2a_env_cfg(play=play)
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {**tm.params, "progress_gate": True, "band_boost": 1.0}

    # speed push: rewards must keep paying above 4.2
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2B_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2B_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2B_CAP_MAX)
        return cfg

    twist = cfg.commands["twist"]
    twist.rel_probe_envs = 0.10
    twist.probe_abs = 0.3
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2B_CAP_START, "x_max": P2B_CAP_MAX, "start_iter": 0, "step": 0.1,
    }
    twist.ranges.lin_vel_x = (-1.5, P2B_CAP_START)
    return cfg


# ======================================================================
# Pipeline 2, stage C (RUNS.md "P2-C"): stride-speed obstacles + full operating conditions,
#   warm-started from P2-B model_1400 (fell on sharp 10 cm blocks at >= 4 m/s: a wheel snags an
#   edge, the heading is knocked 11-17 deg, then it spins and rolls; P2-B only saw smooth relief).
#   * Terrain: real box geoms (vertical edges; an hfield would ramp a 10 cm block over one cell)
#     -- scattered blocks up to 12.5 cm and curb ladders up/down to 12 cm -- plus flat/field.
#   * Variable friction: per-wheel mu in [0.2, 1.3], re-drawn at reset and every 2-5 s
#     (split-mu patches). Wheel geoms have priority 1, so their friction is the contact's.
#   * Full spec pushes 150-250 N x 0.1 s; 80 % of envs carry the payload COM DR.
#   * Speed curriculum continues 4.5 -> 5.0 (P2-B stopped at 4.5).
# ======================================================================
P2C_CAP_START = 4.5
P2C_CAP_MAX = 5.0


def _p2c_terrain(base_gen: TerrainGeneratorCfg) -> TerrainGeneratorCfg:
    import copy

    gen = copy.deepcopy(base_gen)
    st = gen.sub_terrains
    sub = {
        "flat": st["flat"], "field": st["field"], "field_rough": st["field_rough"],
        # eval blocks: 0.2-0.9 m footprint, random yaw, ~0.68 / m^2 -> ~390 per 24 m tile
        "blocks": BoxRandomSpreadTerrainCfg(
            proportion=0.30, num_boxes=400, box_width_range=(0.2, 0.9),
            box_length_range=(0.2, 0.9), box_height_range=(0.05, 0.125),
            box_yaw_range=(0.0, 360.0), platform_width=2.0, border_width=0.25,
        ),
        "curbs_down": BoxPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.02, 0.12), step_width=1.5, platform_width=3.0,
        ),
        "curbs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.02, 0.12), step_width=1.5, platform_width=3.0,
        ),
    }
    for k, prop in (("flat", 0.15), ("field", 0.15), ("field_rough", 0.10)):
        sub[k].proportion = prop
    gen.sub_terrains = sub
    gen.curriculum = True
    return gen


def dhav1w_plan_a_p2c_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2_merged_env_cfg(play=play)
    gen = _p2c_terrain(cfg.scene.terrain.terrain_generator)
    if play:
        gen.num_rows, gen.num_cols = 5, 6
    cfg.scene.terrain.terrain_generator = gen


    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2C_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2C_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2C_CAP_MAX)
        return cfg

    ff = cfg.events["foot_friction"]
    ff.mode = "reset"
    ff.params = {**ff.params, "ranges": (0.2, 1.3), "shared_random": False}
    cfg.events["foot_friction_interval"] = EventTermCfg(
        mode="interval", interval_range_s=(2.0, 5.0), func=ff.func, params=dict(ff.params),
    )
    cfg.events["push_impulse"].params = {
        **cfg.events["push_impulse"].params, "force_range": (150.0, 250.0),
    }
    cfg.events["base_inertia"].params = {**cfg.events["base_inertia"].params, "zero_frac": 0.2}
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2C_CAP_START, "x_max": P2C_CAP_MAX, "start_iter": 0, "step": 0.1,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2C_CAP_START)
    return cfg


# ======================================================================
# Ablation "P2-C-nobb": P2-C with trot_roll_mimic band_boost 1.0 -> 0.0, nothing else.
#   Hypothesis (issues/RL_SCHEMA_FLAWS_AND_DIAGNOSTICS.md, Flaw 3): at full stride the mimic
#   pays up to 2.0 x (1 + S/s_max) while the leg smoothness penalty is -0.04 x 0.3, so the
#   mimic, not the stride gating, drives the leg chatter (torque rate 41).
#   Expected trade-off: a smaller stride and lower top speed. Compare against a CONTROL run
#   (unchanged P2-C, same warm start, same iterations), not against model_1800 itself.
# ======================================================================
def dhav1w_plan_a_p2c_nobb_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2c_env_cfg(play=play)
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {**tm.params, "band_boost": 0.0}
    return cfg


def dhav1w_plan_a_p2c_smooth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Ablation C: P2-C NoBB + Smoothness (-0.20 ungated) + Clamped Joint Acc."""
    cfg = dhav1w_plan_a_p2c_nobb_env_cfg(play=play)
    sm = cfg.rewards["smoothness"]
    sm.weight = -0.20
    sm.params["keep"] = 1.0
    ar = cfg.rewards["action_rate"]
    ar.weight = -0.25
    ar.params["keep"] = 0.5
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    cfg.rewards["joint_acc"] = RewardTermCfg(
        func=gpr.joint_acc_l2_clamped,
        weight=-5.0e-7,
        params={"asset_cfg": legs, "max_joint_acc": 80.0},
    )
    return cfg


# ======================================================================
# Pipeline 2, stage D ("P2-D"): Fast Warm-Start Champion (>5.8 m/s, Cap 6.0).
#   Track A, Arm 1 (Apex-proven geometry):
#   - Kinematics: v_roll=3.20, f=2.40 Hz, s_max=0.42m, beta=0.40, lift=0.025m (v_sat=5.72 m/s).
#   - mimic_final=0.25 (keeps anti-stall and obstacle behavior intact, avoids reference overfit).
#   - Fixed speed cap at 6.0 m/s with 15% probe lane reaching 6.0 m/s.
#   - Standing start targets (10% envs), transient_steps=50.
#   - Stride-gated smoothness (-0.18, keep=0.50) & action_rate (-0.22, keep=0.50).
#   - Anti-stall limb lifting reflex: lift_limb_face (0.60) & stall_relax (0.8).
#
#   Track A, Arm 2 (The 6.0 m/s Bet):
#   - Kinematics: v_roll=3.20, f=2.50 Hz, s_max=0.46m, beta=0.40, lift=0.025m (v_sat=6.075 m/s).
#   - Offline checked: peak dq knee=13.7 rad/s, thigh=12.2 rad/s, calf limits within [-2.8, -0.86].
# ======================================================================
P2D_CAP_FIXED = 6.00
STRIDE_P2D = {
    "v_roll": 3.20,
    "freq": 2.40,
    "s_max": 0.42,
    "beta": 0.40,
    "gate_margin": 1.5,
}

STRIDE_P2D_ARM2 = {
    "v_roll": 3.20,
    "freq": 2.50,
    "s_max": 0.46,
    "beta": 0.40,
    "gate_margin": 1.5,
}


def dhav1w_plan_a_p2d_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    """Track A Arm 1: S=0.40, f=2.35, beta=0.40, mimic_final=0.5, fixed cap 5.6."""
    cfg = dhav1w_plan_a_stage1_aligned_env_cfg(play=play)

    # 1. Configurable history length (defaults to 20 for model_349/model_200 compatibility)
    h_target = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "20"))
    cfg.observations["actor"].history_length = h_target
    cfg.episode_length_s = 22.0

    # 2. Update kinematic stride reference to 5.55+ m/s
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params.update({
        **STRIDE_P2D,
        "lift": 0.025,
        "band_boost": 0.0,
        "progress_gate": True,
    })
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_P2D)

    # 3. Anti-stall reflex for obstacle clearance
    wd = cfg.rewards.get("wheel_air_dwell")
    if wd is not None and "inner_params" in wd.params:
        wd.params["inner_params"]["stall_relax"] = 0.8
        wd.params["inner_params"]["stall_velocity_threshold"] = 0.5
        wd.params["inner_params"]["stall_relax_hold"] = 0.4

    legs_axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    cfg.rewards["lift_limb_face"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=0.60,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": legs_axles,
            "command_name": "twist",
            "command_threshold": 0.15,
            "projected_velocity_threshold": 0.50,
            "horizontal_force_threshold": 10.0,
            "horizontal_ratio": 1.0,
            "max_lift_rate": 0.6,
        },
    )

    # 4. Smoothness: keep stride-gated at 0.50 so 2.35 Hz swing is uninhibited
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = -0.18
        cfg.rewards["smoothness"].params["keep"] = 0.50
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = -0.22
        cfg.rewards["action_rate"].params["keep"] = 0.50

    # 5. Speed tracking & progress rewards scaled to 6.0 m/s
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params,
        "max_progress_rate": P2D_CAP_FIXED,
    }
    for name, std_max in (("track_lin_vel_x", 1.80), ("track_avg_lin_vel_xy", 1.80)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params["std_max"] = std_max
            r.params["k"] = 0.30

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2D_CAP_FIXED)
        return cfg

    # 6. Command distribution: fixed cap at 6.0 m/s, 15% probe reaching 6.0 m/s, 10% standing starts
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.40
    twist.atcap_band_frac = 0.20
    twist.rel_standing_envs = 0.10
    twist.rel_heading_envs = 0.15
    twist.rel_probe_envs = 0.15
    twist.probe_abs = 0.40
    twist.transient_steps = 50
    twist.ranges.lin_vel_x = (-1.5, P2D_CAP_FIXED)

    # 7. Mimic final kept at 0.25 (349 winning recipe, preserves obstacle robustness)
    if "reward_phases" in cfg.curriculum:
        cfg.curriculum["reward_phases"].params.update({
            "imitation_iters": 0,
            "relax_iters": 0,
            "mimic_final": 0.25,
        })

    # Fixed speed cap at 5.6 m/s (no ladder stall)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params.update({
            "x_start": P2D_CAP_FIXED,
            "x_max": P2D_CAP_FIXED,
            "start_iter": 0,
            "step": 0.0,
        })
    return cfg


def dhav1w_plan_a_p2d_arm2_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    """Track A Arm 2: S=0.46, f=2.50, beta=0.40, lift=0.025m (v_sat=6.075 m/s), mimic_final=0.25."""
    cfg = dhav1w_plan_a_p2d_env_cfg(play=play, history_len=history_len)

    tm = cfg.rewards["trot_roll_mimic"]
    tm.params.update({
        **STRIDE_P2D_ARM2,
        "lift": 0.025,
        "band_boost": 0.0,
        "progress_gate": True,
    })
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_P2D_ARM2)
    return cfg


# ======================================================================
# Pipeline 2, stage E ("P2-E"): P2-D + stuck-state terms + hard-payload oversampling.
#   Motivation (sim2sim, model_799): with 10 kg + COM z +14 cm on 10 cm blocks the policy
#   either hovers on three wheels (seed 0) or spins and inverts (seed 1); the same load or
#   COM shift alone is fine. Only ~1.3 % of training envs saw >=9 kg with COM z >= +12 cm.
#   Changes vs P2-D (nothing else; the 0.16 speed gate is already in P2-D):
#     1. stuck_state (-1.0) and stuck_airborne (-2.0): silent for 1.5 s of stall, then ramp.
#     2. 15 % of payload envs forced to the heaviest alpha bin with COM z in the top 30 %.
# ======================================================================
def dhav1w_plan_a_p2e_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2d_env_cfg(play=play)
    if play:
        return cfg

    stuck = {
        "command_name": "twist",
        "command_threshold": 0.5,
        "vel_threshold": 0.1,
        "onset_s": 1.5,
        "ramp_s": 1.0,
    }
    cfg.rewards["stuck_state"] = RewardTermCfg(
        func=pa.stuck_state_penalty, weight=-1.0, params=dict(stuck)
    )
    cfg.rewards["stuck_airborne"] = RewardTermCfg(
        func=pa.stuck_airborne_wheel_penalty,
        weight=-2.0,
        params={"sensor_name": "wheels_ground_contact", **stuck},
    )

    bi = cfg.events["base_inertia"]
    bi.params = {**bi.params, "hard_frac": 0.15, "hard_z_min_frac": 0.7}
    return cfg


# ======================================================================
# Pipeline 2, Stage F1 ("P2-F1"): Stage 1 Smoothness Fine-Tune from final.pt
#   - Base: P2-C NoBB (stride table, terrain, payload randomisation, commands untouched)
#   - Smoothness: -0.20 ungated (keep=1.0) [or rampable], action_rate -0.25 (keep=0.5)
#   - Clamped joint acceleration: -5.0e-7, max 80 rad/s^2
#   - Fixed speed cap: cap_start == cap_max == 4.7 (matches final.pt trained cap, no speed drift)
# ======================================================================
P2F_CAP_FIXED = 4.7


def dhav1w_plan_a_p2f1_env_cfg(play: bool = False, ramp_penalties: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2c_nobb_env_cfg(play=play)

    # 1. Smoothness penalties
    sm = cfg.rewards["smoothness"]
    sm.weight = -0.10 if ramp_penalties else -0.20
    sm.params["keep"] = 1.0

    ar = cfg.rewards["action_rate"]
    ar.weight = -0.15 if ramp_penalties else -0.25
    ar.params["keep"] = 0.5

    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    cfg.rewards["joint_acc"] = RewardTermCfg(
        func=gpr.joint_acc_l2_clamped,
        weight=-5.0e-7,
        params={"asset_cfg": legs, "max_joint_acc": 80.0},
    )

    if play:
        return cfg

    # 2. Fixed speed cap at 4.7 (no promotion or speed expansion during fine-tuning)
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2F_CAP_FIXED,
        "x_max": P2F_CAP_FIXED,
        "start_iter": 0,
        "step": 0.0,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2F_CAP_FIXED)
    return cfg


# ======================================================================
# Pipeline 2, Stage F1-Cap5 ("P2-F1-Cap5"): Comparison Arm with fixed cap at 5.0
#   - Identical to P2-F1, but fixed cap is 5.0 (probe lane at 5.3)
# ======================================================================
def dhav1w_plan_a_p2f1_cap5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f1_env_cfg(play=play, ramp_penalties=False)
    if play:
        return cfg

    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": 5.0,
        "x_max": 5.0,
        "start_iter": 0,
        "step": 0.0,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, 5.0)
    return cfg


# ======================================================================
# Pipeline 2, Stage F2 ("P2-F2"): Stage 2 Targeted Stuck Fix from best P2-F1
#   - Inherits all P2-F1 settings (smoothness, fixed cap, P2-C distributions)
#   - Adds stuck_state (-0.5) and stuck_airborne (-1.0) without hard_frac oversampling
# ======================================================================
def dhav1w_plan_a_p2f2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f1_env_cfg(play=play, ramp_penalties=False)
    if play:
        return cfg

    stuck = {
        "command_name": "twist",
        "command_threshold": 0.5,
        "vel_threshold": 0.1,
        "onset_s": 1.5,
        "ramp_s": 1.0,
    }
    cfg.rewards["stuck_state"] = RewardTermCfg(
        func=pa.stuck_state_penalty, weight=-0.5, params=dict(stuck)
    )
    cfg.rewards["stuck_airborne"] = RewardTermCfg(
        func=pa.stuck_airborne_wheel_penalty,
        weight=-1.0,
        params={"sensor_name": "wheels_ground_contact", **stuck},
    )
    return cfg


# ======================================================================
# Pipeline 2, Stage F-Speed ("P2-F-Speed"): Option B Kinematic Stride Expansion (>5.0 m/s)
#   - Warm start from EC2 model_100.pt (7/7 clean sweep champion)
#   - Kinematic Stride Expansion:
#       * Stroke S_max: 0.30 m -> 0.36 m (fore-aft sweep by thigh)
#       * Frequency f: 1.75 Hz -> 2.1 Hz
#       * Shallow Lift: 0.04 m -> 0.025 m (keeps calf knee velocity <= 6.5 rad/s, under 9.52 limit)
#       * Zero band_boost (0.0): eliminates 170x torque chatter incentive
#       * Kinematic Ceiling: 3.44 m/s (roll) + 1.68 m/s (stride) = 5.12 m/s top speed
#   - Sprint Lane Command Allocation:
#       * 45% of envs at full sprint [4.8, 5.2] m/s band
#       * 1.5s startup acceleration grace period (transient_steps = 75)
#   - Smoothness Guards (Tuned Sweet Spot):
#       * smoothness: -0.10 (ungated)
#       * action_rate: -0.15 (keep = 0.5)
#       * clamped joint_acc: -5e-7 (max 80 rad/s^2)
# ======================================================================
P2F_SPEED_CAP_MAX = 5.2
STRIDE_P2F_SPEED = {
    "v_roll": 3.20,
    "freq": 2.1,
    "s_max": 0.36,
    "beta": 0.45,
    "gate_margin": 1.2,
}


def dhav1w_plan_a_p2f_speed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2c_nobb_env_cfg(play=play)

    # 1. Kinematic Stride Expansion & Shallow Lift
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params = {
        **tm.params,
        **STRIDE_P2F_SPEED,
        "lift": 0.025,
        "band_boost": 0.0,
        "progress_gate": True,
    }

    # Update all stride-gated terms with the expanded stride kinematics
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_P2F_SPEED)

    # 2. Smoothness guards: sweet spot between motor chatter suppression and leg swing agility
    sm = cfg.rewards["smoothness"]
    sm.weight = -0.10
    sm.params["keep"] = 1.0

    ar = cfg.rewards["action_rate"]
    ar.weight = -0.15
    ar.params["keep"] = 0.5

    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    cfg.rewards["joint_acc"] = RewardTermCfg(
        func=gpr.joint_acc_l2_clamped,
        weight=-5.0e-7,
        params={"asset_cfg": legs, "max_joint_acc": 80.0},
    )

    # 3. Speed progress rewards aligned with 5.2 m/s ceiling
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params,
        "max_progress_rate": P2F_SPEED_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2F_SPEED_CAP_MAX}

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2F_SPEED_CAP_MAX)
        return cfg

    # 4. Sprint Lane command allocation (45% of envs at full sprint)
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.45
    twist.atcap_band_frac = 0.15
    twist.transient_steps = 75
    twist.ranges.lin_vel_x = (-1.5, P2F_SPEED_CAP_MAX)

    # 5. Speed curriculum starting at 5.0 and stepping to 5.2
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": 5.0,
        "x_max": P2F_SPEED_CAP_MAX,
        "start_iter": 0,
        "step": 0.05,
        "promote_rel_err": 0.16,
    }
    return cfg


# ======================================================================
# Pipeline 2, Stage 1 Aligned Sprint-530 ("P2-Stage1-Sprint530"):
#   - Kinematic Reference Aligned to 5.30 m/s:
#       * v_roll: 3.20 m/s (omega = 37.2 rad/s, safe 0.96 N*m margin below no-load)
#       * freq: 2.25 Hz (peak thigh velocity 6.08 rad/s << 19.03 limit)
#       * s_max: 0.39 m (thigh swing +-0.43 rad, within range)
#       * beta: 0.42 (leg speed contribution 2.09 m/s -> v_sat = 5.30 m/s)
#       * shallow lift 0.025 m (knee velocity <= 6.5 rad/s < 9.52 limit)
#   - Tracking Kernel Widened:
#       * track_lin_vel_x std_max: 1.35 (maintains positive pull across 4.0 -> 5.35 m/s)
#       * track_avg_lin_vel_xy std_max: 1.35
#   - Smoothness Preserved via Stride-Gating:
#       * smoothness: -0.18 with keep=0.60 (100% active at standstill/curbs/blocks; 60% at full stride)
#       * action_rate: -0.22 with keep=0.50
#       * clamped joint_acc: -5e-7 (max 80 rad/s^2)
#   - Mimic Leash Relaxed:
#       * mimic_final: 0.25 (cuts leash strength in half)
#   - Speed Curriculum:
#       * x_start: 5.0 -> x_max: 5.35 m/s, step: 0.05, promote_rel_err: 0.20
# ======================================================================
P2_STAGE1_CAP_MAX = 5.35
STRIDE_STAGE1_ALIGNED = {
    "v_roll": 3.20,
    "freq": 2.25,
    "s_max": 0.39,
    "beta": 0.42,
    "gate_margin": 1.2,
}


def dhav1w_plan_a_stage1_aligned_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f1_cap5_env_cfg(play=play)

    # 1. Update stride-roll reference kinematics
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params.update({
        **STRIDE_STAGE1_ALIGNED,
        "lift": 0.025,
        "band_boost": 0.0,
        "progress_gate": True,
    })

    # Update all stride-gated terms with the aligned kinematics
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_STAGE1_ALIGNED)

    # 2. Smoothness regularizers: stride-gated to avoid choking the 2.25 Hz swing
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = -0.18
        cfg.rewards["smoothness"].params["keep"] = 0.60
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = -0.22
        cfg.rewards["action_rate"].params["keep"] = 0.50

    # 3. Widen velocity tracking kernel to maintain acceleration pull
    for term_name in ("track_lin_vel_x", "track_avg_lin_vel_xy"):
        term = cfg.rewards.get(term_name)
        if term is not None:
            term.params["std_max"] = 1.35

    # 4. Speed progress reward aligned with 5.35 m/s ceiling
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params,
        "max_progress_rate": P2_STAGE1_CAP_MAX,
    }

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2_STAGE1_CAP_MAX)
        return cfg

    # 5. Explicitly set mimic_final = 0.25 (model_100 inherited 0.50)
    if "reward_phases" in cfg.curriculum:
        cfg.curriculum["reward_phases"].params["mimic_final"] = 0.25

    # 6. Speed curriculum starting at 5.0 and stepping to 5.35
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": 5.0,
        "x_max": P2_STAGE1_CAP_MAX,
        "start_iter": 0,
        "step": 0.05,
        "promote_rel_err": 0.20,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2_STAGE1_CAP_MAX)
    return cfg


# ======================================================================
# Pipeline 2, Stage 2 Champion ("P2-Stage2-Champion"):
#   - Warm start from model_200.pt (Peak Sprint Champion)
#   - Pushing speed ceiling: 5.0 -> 5.50 m/s with aggressive curriculum step (+0.08)
#   - Kinematics expanded to match 5.50 m/s (v_roll=3.20, f=2.35 Hz, s_max=0.40m, beta=0.40)
#   - Anti-Stall Reflex: lift_limb_on_face_contact (0.60) on obstacle face contact
#   - Configurable History Length H (defaults to 20 for model_200 compatibility)
# ======================================================================
P2_STAGE2_CAP_MAX = 5.50
STRIDE_STAGE2_55M = {
    "v_roll": 3.20,
    "freq": 2.35,
    "s_max": 0.40,
    "beta": 0.40,
    "gate_margin": 1.5,
}


def dhav1w_plan_a_stage2_champion_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_stage1_aligned_env_cfg(play=play)

    # Set history length: model_200 is an H=20 policy
    h_target = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "20"))
    cfg.observations["actor"].history_length = h_target

    # 1. Update kinematics reference to support 5.50 m/s
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params.update({
        **STRIDE_STAGE2_55M,
        "lift": 0.028,
        "band_boost": 0.0,
        "progress_gate": True,
    })
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_STAGE2_55M)

    # 2. Anti-stall limb lifting reflex on obstacle contact
    wd = cfg.rewards.get("wheel_air_dwell")
    if wd is not None and "inner_params" in wd.params:
        wd.params["inner_params"]["stall_relax"] = 0.8
        wd.params["inner_params"]["stall_velocity_threshold"] = 0.5
        wd.params["inner_params"]["stall_relax_hold"] = 0.4

    legs_axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    cfg.rewards["lift_limb_face"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=0.60,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": legs_axles,
            "command_name": "twist",
            "command_threshold": 0.15,
            "projected_velocity_threshold": 0.50,
            "horizontal_force_threshold": 10.0,
            "horizontal_ratio": 1.0,
            "max_lift_rate": 0.6,
        },
    )

    # 3. Maintain physical stability penalties with slight room for high-speed stride
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = -0.15
        cfg.rewards["smoothness"].params["keep"] = 0.50
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = -0.18
        cfg.rewards["action_rate"].params["keep"] = 0.45

    # 4. Speed progress and tracking kernels scaled for 5.50 m/s
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params,
        "max_progress_rate": P2_STAGE2_CAP_MAX,
    }
    for name, std_max in (("track_lin_vel_x", 1.6), ("track_avg_lin_vel_xy", 1.6)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params["std_max"] = std_max

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2_STAGE2_CAP_MAX)
        return cfg

    # 5. Aggressive speed curriculum stepping: 5.0 -> 5.50 m/s, step = 0.08
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params.update({
            "x_start": 5.0,
            "x_max": P2_STAGE2_CAP_MAX,
            "start_iter": 0,
            "step": 0.08,
            "promote_rel_err": 0.22,
        })

    # 6. Standing-start acceleration grace (transient steps 50 = 1.0s)
    if hasattr(cfg.commands["twist"], "transient_steps"):
        cfg.commands["twist"].transient_steps = 50

    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2_STAGE2_CAP_MAX)
    return cfg


# ======================================================================
# Plan A v3 Scratch 6M ("PlanAScratch6M"):
#   - Train from scratch targeting high-speed stride-roll up to 5.65 m/s.
#   - Built on the stage1_aligned foundation with dense forward velocity reward (track_lin_vel_x_lin).
#   - imitation_iters=0: Task rewards (tracking, progress, balance) are 100% ACTIVE from step 0,
#     preventing the policy from freezing into a zero-action local minimum.
#   - Speed curriculum starts at 2.5 m/s (where robot balances and rolls reliably) and steps to 5.65 m/s.
#   - Safe motor limits: wheels <= 37.2 rad/s (< 40 max), knee <= 6.8 rad/s (< 9.52 max).
#   - Protected Flat Sprint Reserve: 75% flat/field corridor with max_init_terrain_level = 0.
#   - Anti-Stall Limb Lift Reflex: lift_limb_face (0.60) and stall_relax (0.8) on obstacle contact.
# ======================================================================
SCRATCH_6M_CAP = 6.00
STRIDE_SCRATCH_6M = {
    "v_roll": 3.20,
    "freq": 2.40,
    "s_max": 0.42,
    "beta": 0.40,
    "gate_margin": 1.5,
}


def _scratch6m_terrain(base_gen: TerrainGeneratorCfg) -> TerrainGeneratorCfg:
    import copy

    gen = copy.deepcopy(base_gen)
    st = gen.sub_terrains
    sub = {
        "flat": st["flat"],
        "field": st["field"],
        "field_rough": st["field_rough"],
        "blocks": BoxRandomSpreadTerrainCfg(
            proportion=0.10,
            num_boxes=300,
            box_width_range=(0.2, 0.9),
            box_length_range=(0.2, 0.9),
            box_height_range=(0.04, 0.10),
            box_yaw_range=(0.0, 360.0),
            platform_width=2.0,
            border_width=0.25,
        ),
        "curbs_down": BoxPyramidStairsTerrainCfg(
            proportion=0.025,
            step_height_range=(0.02, 0.10),
            step_width=1.5,
            platform_width=3.0,
        ),
        "curbs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.025,
            step_height_range=(0.02, 0.10),
            step_width=1.5,
            platform_width=3.0,
        ),
    }
    sub["flat"].proportion = 0.50
    sub["field"].proportion = 0.25
    sub["field_rough"].proportion = 0.10
    gen.sub_terrains = sub
    gen.curriculum = True
    return gen


def dhav1w_plan_a_scratch6m_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_stage1_aligned_env_cfg(play=play)

    # 1. Configurable history length (defaults to 10 for fd_mlp scratch)
    h_target = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "10"))
    cfg.observations["actor"].history_length = h_target

    # 2. Terrain with protected flat sprint reserve (50% flat, 25% field)
    cfg.scene.terrain.terrain_generator = _scratch6m_terrain(cfg.scene.terrain.terrain_generator)
    if not play:
        cfg.scene.terrain.max_init_terrain_level = 0

    # 3. Kinematic reference aligned with 5.55+ m/s saturation ceiling
    tm = cfg.rewards["trot_roll_mimic"]
    tm.params.update({
        **STRIDE_SCRATCH_6M,
        "lift": 0.025,
        "progress_gate": True,
        "band_boost": 0.0,
    })

    # Update all stride-gated terms with the 6m reference
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE_SCRATCH_6M)

    # 4. Anti-stall reflex for obstacle clearance
    wd = cfg.rewards.get("wheel_air_dwell")
    if wd is not None and "inner_params" in wd.params:
        wd.params["inner_params"]["stall_relax"] = 0.8
        wd.params["inner_params"]["stall_velocity_threshold"] = 0.5
        wd.params["inner_params"]["stall_relax_hold"] = 0.4

    legs_axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    cfg.rewards["lift_limb_face"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=0.60,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": legs_axles,
            "command_name": "twist",
            "command_threshold": 0.15,
            "projected_velocity_threshold": 0.50,
            "horizontal_force_threshold": 10.0,
            "horizontal_ratio": 1.0,
            "max_lift_rate": 0.6,
        },
    )

    # 5. Smoothness regularizers (stride-gated so high-speed leg swing is rewarded)
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = -0.15
        cfg.rewards["smoothness"].params["keep"] = 0.50
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = -0.18
        cfg.rewards["action_rate"].params["keep"] = 0.45

    # 6. Physical wheel overspeed contact: matches motor limit (40.0 rad/s, weight -0.02)
    if "wheel_overspeed_contact" in cfg.rewards:
        cfg.rewards["wheel_overspeed_contact"].weight = -0.02
        cfg.rewards["wheel_overspeed_contact"].params["limit"] = 40.0

    # 7. Tracking kernels scaled for 5.65 m/s
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params,
        "max_progress_rate": SCRATCH_6M_CAP,
    }
    for name, std_max in (("track_lin_vel_x", 1.80), ("track_avg_lin_vel_xy", 1.80)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params["std_max"] = std_max
            r.params["k"] = 0.30

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, SCRATCH_6M_CAP)
        return cfg

    # 8. Command allocation (40% sprint lane, 15% probe lane, launch transient discount)
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.40
    twist.atcap_band_frac = 0.20
    twist.rel_probe_envs = 0.15
    twist.probe_abs = 0.40
    twist.rel_heading_envs = 0.25
    twist.rel_standing_envs = 0.10
    twist.transient_steps = 50
    twist.ranges.lin_vel_x = (-1.5, SCRATCH_6M_CAP)
    twist.ranges.ang_vel_z = (-1.5, 1.5)

    # 9. IRRL phase schedule: imitation_iters=0, mimic_final=0.50 (v3-Stride winning recipe)
    if "reward_phases" in cfg.curriculum:
        cfg.curriculum["reward_phases"].params.update({
            "imitation_iters": 0,
            "relax_iters": 0,
            "mimic_final": 0.50,
        })

    # 10. Speed ladder starting at 4.2 m/s climbing to 6.0 m/s as stride is discovered
    # (starts at 4.2 to apply stride pressure from iter 0; rolling-only error ~26% blocks promotion until striding emerges)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params.update({
            "x_start": 4.20,
            "x_max": 6.00,
            "start_iter": 0,
            "step": 0.10,
            "promote_rel_err": 0.22,
            "demote_rel_err": 0.40,
        })
    return cfg

