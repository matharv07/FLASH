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

import os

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
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

# ---- knobs (single source; rl cfg imports STEPS_PER_ITER) --------------------
ACTOR_HISTORY = int(os.environ.get("XT_ACTOR_HISTORY", "20"))  # 20 = his MLP; set 10 for the fd_mlp chain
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
# Pipeline 2, stage D (RUNS.md "P2-D"): the speed ceiling of the stride-roll strategy.
#   Warm start from P2-C model_1800 (submitted). Everything from P2-C stays: obstacles,
#   per-wheel variable friction, 150-250 N pushes, payload DR, controls. Only speed changes:
#   * cap 4.7 -> up to 6.5 (far above reach: the curriculum finds the ceiling, not this number);
#     progress / tracking rewards keep paying up to 6.5.
#   * promotion gate 0.15 -> 0.20 relative at-cap error (P2-C stalled at 0.16-0.17), demote 0.40.
#   * probe lane 10 % at cap+0.3 -> 15 % at cap+0.5.
#   * yaw drift: forward-lane envs not heading-controlled + a heading-change-over-2-s penalty.
#   * stride mimic x0.5 -> x0.25: its reference stroke saturates at 4.17 m/s, so above that
#     it can only pull the gait back.
#   At 4.7 m/s the knee already runs at 8.9-9.3 of its 9.52 rad/s limit (15 % of ticks
#   above 90 %), the wheels at 40 of 45 rad/s, so the headroom may be small.
# ======================================================================
P2D_CAP_START = 4.7
P2D_CAP_MAX = 6.5


def dhav1w_plan_a_p2d_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2c_env_cfg(play=play)
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2D_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2D_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2D_CAP_MAX)
        return cfg

    twist = cfg.commands["twist"]
    twist.rel_probe_envs = 0.15
    twist.probe_abs = 0.5
    # Heading drift without an operator (measured on model_1800: 4.6 deg/s at 2-3 m/s, up to
    # 15 m sideways per 100 m at 5 m/s): forward-lane envs are no longer heading-controlled
    # (their yaw command is exactly 0, as in the evaluator) and are penalised on the heading
    # change over the last 2 s, which sees a small constant bias that a rate penalty cannot.
    twist.forward_no_heading = True
    cfg.rewards["yaw_drift_window"] = RewardTermCfg(
        func=pa.yaw_drift_window_l1, weight=-3.0,
        params={"command_name": "twist", "window_s": 2.0},
    )
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2D_CAP_START, "x_max": P2D_CAP_MAX, "start_iter": 0, "step": 0.1,
        "promote_rel_err": 0.20, "demote_rel_err": 0.40,
    }
    twist.ranges.lin_vel_x = (-1.5, P2D_CAP_START)
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "mimic_final": 0.5 * cfg.curriculum["reward_phases"].params["mimic_final"],
    }
    return cfg


# ----------------------------------------------------------------------
# P2-E: open the speed ceiling further (long run, warm start from P2-D model_1400 = submission/).
# P2-D's cap reached 5.5 at it 260 and held there for 1700 iterations with at-cap relative error
# 0.22-0.236, just above its 0.20 promotion gate. Everything else is P2-D (obstacles, per-wheel mu,
# pushes, payload DR, controls, yaw_drift_window). Changes: cap starts at 5.5, may rise to 8.0;
# promotion gate 0.20 -> 0.25, demotion 0.40 -> 0.45; progress/tracking rewards pay up to 8.0.
# ----------------------------------------------------------------------
P2E_CAP_START = 5.5
P2E_CAP_MAX = 8.0


def dhav1w_plan_a_p2e_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2d_env_cfg(play=play)
    cfg.rewards["base_height"].weight = -2.0
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2E_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2E_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2E_CAP_MAX)
        return cfg
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2E_CAP_START, "x_max": P2E_CAP_MAX,
        "promote_rel_err": 0.25, "demote_rel_err": 0.45,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2E_CAP_START)
    return cfg



# ----------------------------------------------------------------------
# P2-F: P2-E recipe continued from P2-E model_5000 (submission/final.pt), aimed at unlocking
# 5.9+ m/s with less leg chatter at the same speed.
#   * cap starts at 5.8 (m5000 real peak 5.87), may rise to 6.5; gates as P2-E (0.25 / 0.45).
#   * stride mimic 0.25 -> 0.10: the learned flying trot (~3.5 Hz, ~19 % duty) is far from the
#     reference (1.75 Hz, 45 %), and the reference saturates at 4.17 m/s, so above it the mimic
#     can only pull the gait back toward a slower one.
#   * bounded jitter term: joint_acc_l2_clamped (max 80 rad/s^2, weight -5e-7, <= ~0.04/step)
#     so it cannot dominate the speed reward.
# ----------------------------------------------------------------------
P2F_CAP_START = 5.8
P2F_CAP_MAX = 6.5


def dhav1w_plan_a_p2f_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr

    cfg = dhav1w_plan_a_p2e_env_cfg(play=play)
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2F_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2F_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2F_CAP_MAX)
        return cfg
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2F_CAP_START, "x_max": P2F_CAP_MAX,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2F_CAP_START)
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params, "mimic_final": 0.10,
    }
    cfg.rewards["joint_acc"] = RewardTermCfg(
        func=gpr.joint_acc_l2_clamped,
        weight=-5.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES), "max_joint_acc": 80.0},
    )
    # Hardware cap: calf no-load speed is 9.516 rad/s. m5000 exceeds it on 6.7 % of steady steps
    # (max 10.4 rad/s, p99 10.1). Quadratic penalty above 97 % of it, clamped so it stays small.
    cfg.rewards["calf_overspeed"] = RewardTermCfg(
        func=gpr.joint_vel_limits,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
                "vel_limit": 9.516, "soft_ratio": 0.97, "max_violation": 2.0},
    )
    return cfg


# ----------------------------------------------------------------------
# P2-F-Smooth: P2-F (cap 5.8 -> 6.5, mimic 0.10, clamped joint_acc, calf overspeed) from m5000, plus
#   * action_rate and smoothness penalties ramped to SMOOTH_MULT x his weights (his -0.08/-0.04 at
#     keep 0.3 -> -0.16/-0.08 base) between iterations 200 and 1200. Deliberately NOT our -0.18/-0.15
#     (3.4x / 6.3x his): that range correlated with the 5.0 m/s plateau. Tighten later if speed holds.
#   * thigh/hip torque soft limit above 90 % of 40 N.m (m5000 touches the cap on 0.3 % of steps).
# Measured on m5000 (cmd 6.0): calf speed >9.52 rad/s on 6.7 % of steps (max 109 %), wheel torque
# 4.8/14, hip speed 20 %, thigh speed 57 %.
# ----------------------------------------------------------------------
SMOOTH_MULT = 2.0
SMOOTH_RAMP_START = 200
SMOOTH_RAMP_ITERS = 1000


def dhav1w_plan_a_p2f_smooth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f_env_cfg(play=play)
    if play:
        return cfg
    cfg.rewards["thigh_hip_torque_soft"] = RewardTermCfg(
        func=pa.joint_torque_soft_limit,
        weight=-0.002,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint")),
                "torque_limit": 40.0, "soft_ratio": 0.9, "max_violation": 10.0},
    )
    ramp = {n: (1.0, SMOOTH_MULT, SMOOTH_RAMP_START, SMOOTH_RAMP_ITERS) for n in ("action_rate", "smoothness")}
    cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params, "ramp_terms": ramp}
    return cfg


# ----------------------------------------------------------------------
# A/B variants (2026-11-07). P2-F-Smooth slid from 18.5 s to 20.4 s while ActRate halved, with four
# changes at once (ramp x2, calf penalty, torque penalty, joint_acc). These isolate them, both from
# a P2-F-Smooth checkpoint:
#   P2FSmoothOnly : ramp action_rate/smoothness x1.3 ONLY (no joint_acc, calf, torque terms)
#   P2FLimits     : joint_acc + calf overspeed + thigh/hip torque, NO penalty ramp
# and, for the from-scratch chain, P2-D with the user's penalty weights (reference gait stays his):
#   P2DOurs       : action_rate -0.18 keep 0.45, smoothness -0.15 keep 0.5 (his: -0.08/-0.04 keep 0.3)
# ----------------------------------------------------------------------
def dhav1w_plan_a_p2f_smooth_only_env_cfg(play: bool = False, mult: float = 1.3) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f_env_cfg(play=play)
    if play:
        return cfg
    cfg.rewards.pop("joint_acc", None)
    cfg.rewards.pop("calf_overspeed", None)
    ramp = {n: (1.0, mult, SMOOTH_RAMP_START, SMOOTH_RAMP_ITERS) for n in ("action_rate", "smoothness")}
    cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params, "ramp_terms": ramp}
    return cfg


def dhav1w_plan_a_p2f_limits_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2f_smooth_env_cfg(play=play)
    if not play:
        cfg.curriculum["reward_phases"].params = {
            k: v for k, v in cfg.curriculum["reward_phases"].params.items() if k != "ramp_terms"}
    return cfg


def _p2d_with_penalties(play: bool, ar: tuple, sm: tuple) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2d_env_cfg(play=play)
    for name, (w, keep) in {"action_rate": ar, "smoothness": sm}.items():
        r = cfg.rewards[name]  # stride_gated wrapper
        r.weight = w
        r.params = {**r.params, "keep": keep}
    return cfg


def dhav1w_plan_a_p2d_ours_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The user's full penalties (effective at full stride -0.081 / -0.075; his -0.024 / -0.012)."""
    return _p2d_with_penalties(play, (-0.18, 0.45), (-0.15, 0.5))


def dhav1w_plan_a_p2d_mid_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Between his and the user's: keep stays his 0.3 (so the stride keeps its freedom at speed);
    effective at full stride action_rate -0.036 (1.5x his), smoothness -0.024 (2x his)."""
    return _p2d_with_penalties(play, (-0.12, 0.3), (-0.08, 0.3))


# ----------------------------------------------------------------------
# P2-G: Apex P2-D/E speed recipe applied to OUR model_349 (stage-2 champion, MLP H=20,
# flat peak ~5.0 m/s). Everything is P2-D (obstacle boxes, per-wheel mu 0.2-1.3, 150-250 N pushes,
# payload DR, controls, yaw_drift_window, stride-gated smoothness/action_rate keep 0.3) except:
#   * cap ladder starts at 5.0 (349's ceiling) and may rise to 6.5; promote 0.25 / demote 0.45
#     (P2-E gates); progress/tracking rewards pay up to 6.5; 15 % probe lane at cap + 0.5.
#   * stride mimic 0.10: 349 was trained on a different reference (f 2.35 / S 0.40), and the
#     P2-D reference saturates at 4.17 m/s, so above that it can only pull the gait back.
# ----------------------------------------------------------------------
P2G_CAP_START = 5.0
P2G_CAP_MAX = 6.5


def dhav1w_plan_a_p2g_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_p2d_env_cfg(play=play)
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": P2G_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * P2G_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2G_CAP_MAX)
        return cfg
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": P2G_CAP_START, "x_max": P2G_CAP_MAX,
        "promote_rel_err": 0.25, "demote_rel_err": 0.45,
    }
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, P2G_CAP_START)
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params, "mimic_final": 0.10,
    }
    return cfg


# ----------------------------------------------------------------------
# P2-S6: Apex whole chain (v3 imitation -> S3 terrain -> Stride -> P2-B controls/speed push
# -> P2-C obstacles/friction/pushes -> P2-D/E ladder) merged into ONE scratch run for an
# FD-MLP H=10 actor. Built on his P2-D config (controls, stride-gated penalties, box terrain,
# per-wheel mu, 150-250 N pushes, yaw_drift_window), with the scratch curriculum of his v3 and
# Stride stages:
#   * it 0-400   imitation of the stride-roll reference (stability terms stay ON);
#   * it 400-600 relaxation to mimic x0.25 (his stride2 learned the stride only AFTER relaxation,
#                once the task reward paid for speed above the 3.1 m/s rolling limit);
#   * from it 600 the tracking-gated ladder 3.4 -> 6.5 (gates 0.25 / 0.45): it stalls near ~4 while
#     the policy only rolls, so the at-cap band keeps asking for speed rolling cannot give -- the
#     same pressure that made stride2 emerge (his fixed cap 4.2).
#   * terrain starts at level 0 (curriculum); 35 % at-cap lane (stride2 used 40 %).
# Lessons built in: gate_margin 1.2 (0.4 never strided); imitation weight halved once speed is
# the goal; no wheel-wheel same-side collision (self_clearance stays); NaN guard + std clamps
# come from the runner/PPO cfg.
# ----------------------------------------------------------------------
S6_X_START = 3.4
S6_CAP_MAX = 6.5
S6_IMITATION_ITERS = 400
S6_RELAX_ITERS = 200


def dhav1w_plan_a_s6_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    import os

    cfg = dhav1w_plan_a_p2d_env_cfg(play=play)
    h = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "10"))
    cfg.observations["actor"].history_length = h
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": S6_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * S6_CAP_MAX}
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, S6_CAP_MAX)
        return cfg
    cfg.scene.terrain.max_init_terrain_level = 0
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.35
    twist.ranges.lin_vel_x = (-1.5, S6_X_START)
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "imitation_iters": S6_IMITATION_ITERS, "relax_iters": S6_RELAX_ITERS,
        "mimic_final": 0.25,
        # from scratch (his v3 run): nothing is kept during imitation; keep_terms were only for
        # warm-started stages that already had balance.
        "keep_terms": (),
    }
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": S6_X_START, "x_max": S6_CAP_MAX, "start_iter": S6_IMITATION_ITERS + S6_RELAX_ITERS,
        "step": 0.1, "promote_rel_err": 0.25, "demote_rel_err": 0.45,
    }
    return cfg


# ----------------------------------------------------------------------
# P2-S6-old: the SAME merged scratch curriculum as S6, but with OUR model_349 reward structure
# (smoothness -0.15 keep 0.5, action_rate -0.18 keep 0.45, lift_limb_face 0.6, stall relax)
# with HIS saturating reference gait (see below). Its checkpoints were smoother but stalled at ~5.0 m/s
# (warm-started runs with these penalties never moved the peak), so this arm tests whether the
# smooth structure learned from scratch reaches a different gait and speed.
# ----------------------------------------------------------------------
def dhav1w_plan_a_s6old_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    import os
    from .plan_a_env_cfg import dhav1w_plan_a_stage2_champion_env_cfg as _champ

    h = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "10"))
    cfg = _champ(play=play, history_len=h)
    # Reference gait: HIS (saturates at v = 3.0 + 0.30*1.75/0.45 = 4.17 m/s), not model_349's
    # (f 2.35 / S 0.40 / beta 0.40, saturates at 5.55 and keeps pulling toward a slower pattern
    # all the way up). Keeps your penalties / lift_limb_face / stall reflex; penalty gating uses
    # the same saturating geometry so it is fully applied by 4.17 like his chain.
    ref = dhav1w_plan_a_p2d_env_cfg(play=play).rewards["trot_roll_mimic"].params
    cfg.rewards["trot_roll_mimic"].params = dict(ref)
    for term in cfg.rewards.values():
        if getattr(term, "func", None) == pa.stride_gated:
            term.params.update(STRIDE)
    for name, std_max in (("track_lin_vel_x", 0.4 * S6_CAP_MAX), ("track_avg_lin_vel_xy", 0.27 * S6_CAP_MAX)):
        r = cfg.rewards.get(name)
        if r is not None:
            r.params = {**r.params, "std_max": std_max}
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": S6_CAP_MAX,
    }
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, S6_CAP_MAX)
        return cfg
    cfg.scene.terrain.max_init_terrain_level = 0
    twist = cfg.commands["twist"]
    twist.rel_atcap_envs = 0.35
    twist.ranges.lin_vel_x = (-1.5, S6_X_START)
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "imitation_iters": S6_IMITATION_ITERS, "relax_iters": S6_RELAX_ITERS,
        "mimic_final": 0.25, "keep_terms": (),
    }
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": S6_X_START, "x_max": S6_CAP_MAX, "start_iter": S6_IMITATION_ITERS + S6_RELAX_ITERS,
        "step": 0.1, "promote_rel_err": 0.25, "demote_rel_err": 0.45,
    }
    return cfg


# ----------------------------------------------------------------------
# Branch A: Limits Only (Clean Branch A)
# Warmstart from 2200 (P2-E model_2200).
# Changes:
#   * Speed cap: starts at 5.8 m/s, max 6.5 m/s (mimic_final = 0.10).
#   * Base penalties held at 2200's saved values: action_rate -0.08, smoothness -0.04 (keep 0.3).
#   * NO ramp in the primary run (unramped).
#   * Calf overspeed onset: 85 % of 9.516 rad/s (8.089 rad/s), weight -0.20, clamped.
#   * Thigh & Hip torque soft limit: 90 % of 40 N.m (36.0 N.m), weight -0.005.
#   * Wheel overspeed term: 90 % of 45.0 rad/s (40.5 rad/s), weight -0.05.
#   * Clamped joint_acc: max 80 rad/s^2, weight -5e-7.
#   * Sensor delay randomisation: delay_min_lag=0, delay_max_lag=1 (0–20 ms lag)
#     applied on actor observation group to eliminate phase lag distribution shift.
# ----------------------------------------------------------------------
BRANCH_CAP_MAX = 6.5

def dhav1w_plan_a_branch_a_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr

    cfg = dhav1w_plan_a_p2f_smooth_env_cfg(play=play)
    h = history_len if history_len is not None else int(os.environ.get("XT_ACTOR_HISTORY", "10"))
    cfg.observations["actor"].history_length = h

    # Speed cap up to 6.5 m/s (progress pays up to 6.5)
    cfg.rewards["directional_progress"].params = {
        **cfg.rewards["directional_progress"].params, "max_progress_rate": BRANCH_CAP_MAX,
    }
    r = cfg.rewards.get("track_avg_lin_vel_xy")
    if r is not None:
        r.params = {**r.params, "std_max": 0.27 * BRANCH_CAP_MAX}

    # Hold penalties at 2200's effective saved values: action_rate -0.08, smoothness -0.04 (keep 0.3)
    for name, (w, keep) in {"action_rate": (-0.08, 0.3), "smoothness": (-0.04, 0.3)}.items():
        rw = cfg.rewards[name]
        rw.weight = w
        rw.params = {**rw.params, "keep": keep}

    # 1. Calf overspeed onset: 85% instead of 97%, weight -0.2
    cfg.rewards["calf_overspeed"] = RewardTermCfg(
        func=gpr.joint_vel_limits,
        weight=-0.20,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
                "vel_limit": 9.516, "soft_ratio": 0.85, "max_violation": 2.0},
    )

    # 2. Thigh & Hip torque soft limit
    cfg.rewards["thigh_hip_torque_soft"] = RewardTermCfg(
        func=pa.joint_torque_soft_limit,
        weight=-0.005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint")),
                "torque_limit": 40.0, "soft_ratio": 0.90, "max_violation": 10.0},
    )

    # 3. Wheel overspeed term (at 90% of 45 rad/s = 40.5 rad/s)
    cfg.rewards["wheel_overspeed"] = RewardTermCfg(
        func=gpr.joint_vel_limits,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
                "vel_limit": 45.0, "soft_ratio": 0.90, "max_violation": 5.0},
    )

    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, BRANCH_CAP_MAX)
        return cfg

    # Speed cap curriculum up to 6.5 m/s
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params,
            "x_start": 5.8, "x_max": BRANCH_CAP_MAX,
        }

    # Branch A is limits-only: remove penalty ramp
    cfg.curriculum["reward_phases"].params = {
        k: v for k, v in cfg.curriculum["reward_phases"].params.items() if k != "ramp_terms"
    }

    # 5. Observation delay randomisation (0–20 ms / 0–1 policy steps)
    actor_terms = cfg.observations["actor"].terms
    for term_name in ("joint_pos", "joint_vel", "base_ang_vel", "projected_gravity"):
        if term_name in actor_terms:
            t_cfg = actor_terms[term_name]
            t_cfg.delay_min_lag = 0
            t_cfg.delay_max_lag = 1
            t_cfg.delay_per_env = True
            t_cfg.delay_hold_prob = 0.10

    return cfg


# ----------------------------------------------------------------------
# Branch A2: Limits + Leg Torque Slew (dtau) Hinge
# Targets the p99 slew tail (> 6000 N.m/s) without disturbing normal periodic stroke.
# ----------------------------------------------------------------------
def dhav1w_plan_a_branch_a_dtau_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr

    cfg = dhav1w_plan_a_branch_a_env_cfg(play=play, history_len=history_len)
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    cfg.rewards["leg_torque_slew_hinge"] = RewardTermCfg(
        func=gpr.joint_torque_rate_hinge,
        weight=-5.0e-8,
        params={"asset_cfg": legs, "slew_threshold": 6000.0},
    )
    return cfg


# ----------------------------------------------------------------------
# Branch B: Limits + Leg Torque Slew + Mild Smoothness Ramp x1.3
# ----------------------------------------------------------------------
def dhav1w_plan_a_branch_b_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_branch_a_dtau_env_cfg(play=play, history_len=history_len)
    if not play:
        ramp = {n: (1.0, 1.3, 200, 1000) for n in ("action_rate", "smoothness")}
        cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params, "ramp_terms": ramp}
    return cfg


# ----------------------------------------------------------------------
# Branch C: Controllability & Turning Specialization (Expert 3 active)
# Inherits Branch A limits, torque slew term, speed cap 6.5 m/s, and delay robustness.
# Changes:
#   * Injects direct small-to-moderate yaw commands into the forward lane (0.05–0.35 rad/s)
#     WITHOUT enabling the heading controller (heading_target stays inactive).
#   * Physically grounded speed retention curve (expected ratio decays smoothly with turn curvature).
#   * Paired with XT_FREEZE_EXPERT_1_2=1 (freezes encoder, e1, e2, and obs_normalizer).
# ----------------------------------------------------------------------
def dhav1w_plan_a_branch_c_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_branch_a_dtau_env_cfg(play=play, history_len=history_len)

    # 1. Forward lane yaw injection: direct yaw commands without closed-loop heading takeover
    twist = cfg.commands["twist"]
    twist.forward_no_heading = True
    twist.yaw_in_forward_range = (0.05, 0.35)
    twist.yaw_in_forward_frac = 0.5   # other half stay straight (vx, 0, 0): keeps the dash covered

    # 2. Dense linear yaw tracking reward
    cfg.rewards["track_ang_vel_z_lin"] = RewardTermCfg(
        func=pa.track_ang_vel_z_lin,
        weight=1.5,
        params={"command_name": "twist", "scale": 1.0},
    )

    # 3. Realistic speed retention during turns
    cfg.rewards["speed_retention_in_turns"] = RewardTermCfg(
        func=pa.speed_retention_in_turns,
        weight=1.0,
        params={"command_name": "twist", "min_yaw_cmd": 0.05, "min_retention_ratio": 0.50},
    )

    # 4. Moderate yaw drift penalty so policy is permitted to turn when commanded
    if "yaw_drift_window" in cfg.rewards:
        cfg.rewards["yaw_drift_window"].weight = -0.5

    return cfg


# ----------------------------------------------------------------------
# Branch C2: Complete Controllability & Precision Steering Environment
#   - Command sampler: fewer standing envs (0.05), yaw in forward lane scaled by 3/v,
#     standing/low-speed yaw lane (0.15) with no heading overwrite, log-uniform speed.
#   - Ranges: lin_vel_x (-1.5, 6.5), curriculum start at 6.0 m/s, probe lane at 7.0 m/s.
#   - Tight relative tracking: std_rel=0.05, std_floor=0.05, replacing track_lin_vel_x.
#   - Stand-still gated strictly on ||cmd|| < 0.05.
#   - Signed yaw overshoot, lateral drift, and world-frame base bounce with hinge at 0.35.
#   - Step response rise bonus replacing duplicate fast-while-below bonus.
# ----------------------------------------------------------------------
def dhav1w_plan_a_branch_c2_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_branch_a_dtau_env_cfg(play=play, history_len=history_len)

    # 1. Command Sampler Refinements
    twist = cfg.commands["twist"]
    twist.forward_no_heading = True
    twist.ranges.lin_vel_x = (-1.5, 6.5)
    twist.yaw_in_forward_range = (0.05, 1.20)
    twist.max_lat_acc = 4.5          # |wz| <= 4.5 / vx (~0.46 g): commands stay physically feasible at speed
    twist.yaw_in_forward_frac = 0.60  # 60% get yaw; 40% stay pure straight (vx,0,0): feeds the sprint anchor
    twist.rel_standing_envs = 0.05    # cut standing envs from 0.20 -> 0.05
    twist.rel_atcap_envs = 0.30       # 30% pinned near 6.0 - 6.5 m/s
    twist.rel_yaw_in_place_envs = 0.15 # direct in-place / low-speed yaw without heading override
    twist.yaw_in_place_range = (0.03, 1.5)   # log-uniform: covers the +-0.05-0.3 rad/s dead band
    twist.yaw_in_place_crawl_frac = 0.3
    twist.log_uniform_frac = 0.5
    twist.log_uniform_speed = True
    twist.log_speed_min = 0.2
    twist.rel_probe_envs = 0.10       # probe lane reaches up to 7.0 m/s
    twist.probe_gain = 1.15

    # 2. Tight Relative Tracking Kernel (REPLACES old flat-exp and average kernels)
    cfg.rewards.pop("track_lin_vel_x", None)
    cfg.rewards.pop("track_avg_lin_vel_xy", None)
    cfg.rewards["relative_tracking_x"] = RewardTermCfg(
        func=pa.relative_tracking_kernel,
        weight=2.5,
        params={"command_name": "twist", "std_rel": 0.05, "std_floor": 0.05,
                "loose_rel": 0.30, "loose_floor": 0.50, "loose_mix": 0.4},
    )

    # 3. Dense Yaw Tracking + Signed Yaw Error Penalty
    cfg.rewards["track_ang_vel_z_lin"] = RewardTermCfg(
        func=pa.track_ang_vel_z_lin,
        weight=2.0,
        params={"command_name": "twist", "scale": 1.0},
    )
    cfg.rewards["yaw_overshoot"] = RewardTermCfg(
        func=pa.yaw_overshoot_penalty,
        weight=-2.0,
        params={"command_name": "twist"},
    )

    # 4. Realistic Speed Retention in Turns
    cfg.rewards["speed_retention_in_turns"] = RewardTermCfg(
        func=pa.speed_retention_in_turns,
        weight=1.5,
        params={"command_name": "twist", "min_yaw_cmd": 0.05, "min_retention_ratio": 0.50},
    )

    # 5. Stability & Anti-Bounce Terms
    cfg.rewards["lateral_drift_at_speed"] = RewardTermCfg(
        func=pa.lateral_drift_at_speed_penalty,
        weight=-1.5,
        params={"command_name": "twist"},
    )
    # World-frame vertical velocity with hinge at baseline 2200 trot-roll level (0.35 m/s)
    cfg.rewards["base_bounce"] = RewardTermCfg(
        func=pa.base_bounce_penalty,
        weight=-1.0,
        params={"bounce_threshold": 0.35},
    )
    # Step response rise bonus (progression toward 90% rise)
    cfg.rewards["step_response_rise_bonus"] = RewardTermCfg(
        func=pa.step_response_rise_bonus,
        weight=0.8,
        params={"command_name": "twist"},
    )

    # 6. Stand-still: keep the original pose-command reward but only for a near-zero command
    #    (|cmd_xy| + |cmd_wz| < 0.05), so a 0.1 m/s or 0.1 rad/s command is never "standing".
    ss = cfg.rewards["stand_still"]
    ss.params = {**ss.params, "command_threshold": 0.05}

    # 7. Clean up duplicate wheel overspeed and conflicting yaw drift window penalty
    cfg.rewards.pop("wheel_overspeed", None)
    cfg.rewards.pop("yaw_drift_window", None)

    # 8. Speed curriculum starting at 6.0 m/s
    if not play and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params,
            "x_start": 6.0,
            "x_max": 6.5,
        }

    return cfg



# ======================================================================
# Branch D: extreme terrain (D1) and fall recovery (D2), on top of C2.
#   Terrain  : stairs up/down 8-20 cm, random + open stairs, slopes to 30 deg, 20-50 cm drop-offs,
#              stepping-stone gaps / pits, narrow beams, tilted slabs, waves, plus the spec blocks and
#              curbs and a share of flat so cruising is not forgotten. Row difficulty is the
#              terrain-level curriculum (promotion by distance walked).
#   Speed    : command cap starts at 3 m/s (obstacles at sprint speed are not the goal here).
#   Landing  : calf torque soft limit (90 % of 80 N.m), the impact-spike proxy for drops.
#   D2 adds  : tipped / upside-down starts (15 % of envs), orientation + base-contact terminations
#              suspended for 8 s for those envs, and upright / standing-bonus rewards.
# ======================================================================
def _branch_d_terrain(base_gen: TerrainGeneratorCfg) -> TerrainGeneratorCfg:
    import copy

    from mjlab.terrains import (
        BoxNarrowBeamsTerrainCfg,
        BoxOpenStairsTerrainCfg,
        BoxRandomStairsTerrainCfg,
        BoxSteppingStonesTerrainCfg,
        BoxTiltedGridTerrainCfg,
        HfWaveTerrainCfg,
    )

    gen = copy.deepcopy(base_gen)
    st = gen.sub_terrains
    slope_tan = math.tan(math.radians(30.0))
    sub = {
        "flat": st["flat"], "field_rough": st["field_rough"],
        "blocks": BoxRandomSpreadTerrainCfg(
            proportion=0.12, num_boxes=400, box_width_range=(0.2, 0.9),
            box_length_range=(0.2, 0.9), box_height_range=(0.05, 0.125),
            box_yaw_range=(0.0, 360.0), platform_width=2.0, border_width=0.25,
        ),
        "curbs_down": BoxPyramidStairsTerrainCfg(
            proportion=0.06, step_height_range=(0.02, 0.12), step_width=1.5, platform_width=3.0,
        ),
        "curbs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.06, step_height_range=(0.02, 0.12), step_width=1.5, platform_width=3.0,
        ),
        "stairs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.10, step_height_range=(0.08, 0.20), step_width=0.35, platform_width=2.0,
        ),
        "stairs_down": BoxPyramidStairsTerrainCfg(
            proportion=0.10, step_height_range=(0.08, 0.20), step_width=0.35, platform_width=2.0,
        ),
        "random_stairs": BoxRandomStairsTerrainCfg(
            proportion=0.06, step_width=0.8, step_height_range=(0.08, 0.25), platform_width=2.0,
        ),
        "open_stairs": BoxOpenStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.08, 0.20), step_width_range=(0.4, 0.8), platform_width=2.0,
        ),
        "slope": HfPyramidSlopedTerrainCfg(
            proportion=0.06, slope_range=(0.0, slope_tan), platform_width=3.0, horizontal_scale=0.2,
        ),
        "slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.04, slope_range=(0.0, slope_tan), platform_width=3.0, inverted=True, horizontal_scale=0.2,
        ),
        "drops": BoxPyramidStairsTerrainCfg(      # successive 20-50 cm drop-offs outward from the start
            proportion=0.06, step_height_range=(0.20, 0.50), step_width=1.5, platform_width=3.0,
        ),
        "gaps": BoxSteppingStonesTerrainCfg(      # stones with 0.15-0.45 m gaps over a 2 m deep pit
            proportion=0.05, stone_size_range=(0.5, 0.9), stone_distance_range=(0.15, 0.45),
            stone_height=0.2, platform_width=2.0, floor_depth=2.0,
        ),
        "beams": BoxNarrowBeamsTerrainCfg(
            proportion=0.03, beam_width_range=(0.25, 0.45), beam_height=0.2, platform_width=2.0,
        ),
        "tilted": BoxTiltedGridTerrainCfg(
            proportion=0.04, grid_width=1.0, tilt_range_deg=15.0, height_range=0.1, platform_width=2.0,
        ),
        "waves": HfWaveTerrainCfg(
            proportion=0.04, amplitude_range=(0.02, 0.15), num_waves=4, horizontal_scale=0.1,
        ),
    }
    sub["flat"].proportion = 0.09
    sub["field_rough"].proportion = 0.04
    gen.sub_terrains = sub
    gen.curriculum = True
    return gen


def dhav1w_plan_a_branch_d1_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_wave5_env_cfg(play=play, history_len=history_len)
    gen = _branch_d_terrain(cfg.scene.terrain.terrain_generator)
    if play:
        gen.num_rows, gen.num_cols = 5, 8
    t_size = float(os.environ.get("XT_TERRAIN_SIZE", "12.0"))
    gen.size = (t_size, t_size)
    stair_min = float(os.environ.get("XT_STAIR_MIN", "0.08"))
    stair_max = float(os.environ.get("XT_STAIR_MAX", "0.20"))
    if "stairs_up" in gen.sub_terrains:
        gen.sub_terrains["stairs_up"].step_height_range = (stair_min, stair_max)
    if "stairs_down" in gen.sub_terrains:
        gen.sub_terrains["stairs_down"].step_height_range = (stair_min, stair_max)
    cfg.scene.terrain.terrain_generator = gen
    max_init_t = int(os.environ.get("W5_MAX_INIT_TERRAIN", "9"))
    cfg.scene.terrain.max_init_terrain_level = min(max_init_t, gen.num_rows - 1)

    # Landing / impact proxy: calf torque near the 80 N.m limit.
    cfg.rewards["calf_torque_soft"] = RewardTermCfg(
        func=pa.joint_torque_soft_limit,
        weight=-0.005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
                "torque_limit": 80.0, "soft_ratio": 0.90, "max_violation": 20.0},
    )

    # Knee / limb lift on vertical face contact (stairs / curbs / blocks)
    face_lift_w = float(os.environ.get("XT_FACE_LIFT_W", "0.0"))
    if face_lift_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as g2_r
        cfg.rewards["lift_limb_on_face_contact"] = RewardTermCfg(
            func=g2_r.lift_limb_on_face_contact,
            weight=face_lift_w,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": SceneEntityCfg("robot", site_names=("FL", "FR", "RL", "RR")),
                "command_name": "twist",
                "horizontal_force_threshold": 10.0,
                "horizontal_ratio": 1.0,
                "max_lift_rate": 0.8,
            },
        )
    if not play and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "x_start": 3.0, "x_max": 6.0,
        }
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, 3.0)
        cfg.commands["twist"].rel_probe_envs = 0.0
    return cfg


def dhav1w_plan_a_branch_d2_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import recovery as rec

    cfg = dhav1w_plan_a_branch_d1_env_cfg(play=play, history_len=history_len)
    if play:
        return cfg
    window = 8.0
    cfg.events["reset_tipped"] = EventTermCfg(
        func=rec.reset_tipped_pose, mode="reset",
        params={"frac": 0.15, "z_drop": 0.35, "inverted_share": 0.3},
    )
    for name in ("fell_over", "base_contact"):
        t = cfg.terminations.get(name)
        if t is not None:
            cfg.terminations[name] = TerminationTermCfg(
                func=rec.masked_termination,
                params={"inner": t.func, "inner_params": dict(t.params or {}), "window_s": window},
            )
    cfg.rewards["recovery_upright"] = RewardTermCfg(func=rec.recovery_upright, weight=3.0, params={"window_s": window})
    cfg.rewards["recovery_standing"] = RewardTermCfg(func=rec.recovery_standing_bonus, weight=2.0, params={"window_s": window})
    return cfg



# ======================================================================
# Scratch-6 (docs/SCRATCH_6MS_PLAN.md v3, docs/GAIT_AND_MOTOR_ANALYSIS.md)
#
# Stage 1 = our v3 -> S3 -> Stride -> P2S -> P2B -> P2C -> P2DMid -> P2E speed chain with, in every
# stage: eval-XML wheel contacts (condim 6, torsional/rolling friction, impratio 100), robot
# self-collision ON + self-contact penalty, dense self-proximity penalty (ramped in over
# v3..Stride), motor-model terms (infeasible torque, over-no-load hinge), leg torque-slew hinge,
# heading-integral window. From P2C: actuator DR incl. no-load speed, wheel delay, actor obs delay,
# self-contact termination, mid-episode command switches.
# Variants (one per run family):
#   base  : IRRL-only high-speed shaping (R1, the gait control run)
#   hound : + Hound-style gait shaping from P2S (diagonal support, touchdown vz, swing clearance)
#   flick : hound + long hind stroke reward from P2DMid (exploration run)
#   hard  : hound + the hard-terrain mix from P2C (R4, joint 4-expert run)
# Stage 2 (lock-and-grow; R1..R3, R5) = P2E + full hard-terrain set, flat-gated tracking + rough
# progress (may slow on rough ground), flat sprint reserve, flat label for anchor/routing.
# ======================================================================
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6  # noqa: E402

S6_STAGES = ("v3", "S3", "Stride", "P2S", "P2B", "P2C", "P2DMid", "P2E")
S6_VARIANTS = ("base", "hound", "flick", "hard", "thigh", "thighref", "thigh25")
_S6_IDX = {s: i for i, s in enumerate(S6_STAGES)}
S6_PROX_RAMP = {"v3": (0.0, 0.25, 1200), "S3": (0.25, 0.6, 2000), "Stride": (0.6, 1.0, 1200)}
# Thigh-led variants (docs/THIGH_LED_GAIT.md). "thighref" = new reference only; "thigh" = reference
# + thigh action scale 0.5 + thigh reversals not taxed + wheel overload penalty + stride-friendly
# clearance terms; "thigh25" = "thigh" with the original 0.25 thigh action scale, so it can warm start
# from checkpoints trained with it (R4 v3).
S6_THIGH_VARIANTS = ("thigh", "thighref", "thigh25")
S6_THIGH_FULL = ("thigh", "thigh25")
# Self-proximity reaches full weight only at P2B, after the stride exists (R1 froze standing in
# Stride with the ramp at 0.6 -> 1.0 there).
S6_PROX_RAMP_THIGH = {"v3": (0.0, 0.1, 1200), "S3": (0.1, 0.2, 2000), "Stride": (0.2, 0.3, 1200),
                      "P2S": (0.3, 1.0, 1000)}
# Reference from P2S on (docs/THIGH_LED_GAIT.md, scripts/gait/check_thigh_ref.py): thigh-led stride,
# stance on a constant-leg-length arc about EACH leg's hip (rear legs too: the 2026-11-11 version
# centred it on the wheel, which made the rear knee do the stroke), f 1.75 -> 2.3 Hz between 4.2 and
# 5.6 m/s, stroke <= 0.22 m, stance = the longest (36 % ... 16 %) that still reaches the speed, stroke
# centres splayed 4 cm, 6 cm swing lift, wheels carry 3.3-3.4 m/s. Grows up to 6.2 m/s (thigh swing-back
# within ~1 N.m of the 40 N.m torque-speed curve, wheel gap >= 5.8 cm, calf <= 36 % no-load), stops there.
S6_THIGH_REF = {"v_roll": 3.3, "f_lo": 1.75, "f_hi": 3.5, "beta_lo": 0.36, "beta_hi": 0.16, "n_beta": 6,
                "v_flo": 4.2, "v_fhi": 5.6, "v_ref_max": 6.5, "s_max": 0.22, "splay": 0.04, "lift": 0.06, "lift_full_s": 0.05,
                "lift_shape": "thigh", "gate_margin": 1.2, "progress_gate": True, "band_boost": 1.0}
S6_THIGH_ACTION_SCALE = 0.5      # was 0.25: full thigh torque (40 N.m at kp 40) needs a 2-unit action, not 4
S6_THIGH_SLEW_THRESHOLD = 4000.0  # N.m/s at the 20 ms step: a full 80 N.m thigh reversal in one step is free
S6_STAGE2_MAX_SLOPE_DEG = 25.0    # Stage-2 slope tiles (thigh variants): custom arenas reach 17-28 deg
S6_LAUNCH_TERMS = ("action_rate", "smoothness", "leg_torque_slew", "thigh_torque_slew",
                   "wheel_action_rate", "wheel_action_smoothness")
S6_THIGH_P2E_CAP = (5.0, 6.5)      # P2E forward-command cap for thigh variants: start, max (train up to 6.5 so 5.5-6.0 m/s is inside the envelope)
S6_WHEEL_OVERLOAD_N = 450.0       # per wheel, ~2x body weight; the old gait lands at 650 N (2.9x)
S6_FLAT_TOL = 0.03
S6_V3_CAP = 3.0           # v3 forward-command cap (wheel limit ~3.3-3.4 m/s; see _s6_common)
# Entity cfgs must be passed in params (the managers resolve only those, not function defaults).
_S6_WHEEL_BODIES = SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in ("FL", "FR", "RL", "RR")))
_S6_LEG_JOINTS = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
_S6_HIP_CALF = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_calf_joint"))
_S6_THIGH = SceneEntityCfg("robot", joint_names=(".*_thigh_joint",))
_S6_HIND = SceneEntityCfg("robot", body_names=("RL_hip_link", "RR_hip_link", "RL_wheel", "RR_wheel"), preserve_order=True)


def _s6_builder(stage: str):
    return {
        "v3": dhav1w_plan_a_v3_env_cfg,
        "S3": lambda play=False: dhav1w_plan_a_v3_stage_env_cfg("3", play=play),
        "Stride": dhav1w_plan_a_v3_stride_env_cfg,
        "P2S": dhav1w_plan_a_p2s_env_cfg,
        "P2B": dhav1w_plan_a_p2_merged_env_cfg,
        "P2C": dhav1w_plan_a_p2c_env_cfg,
        "P2DMid": dhav1w_plan_a_p2d_mid_env_cfg,
        "P2E": dhav1w_plan_a_p2e_env_cfg,
    }[stage]


def _s6_eval_contacts(cfg: ManagerBasedRlEnvCfg) -> None:
    """Wheel contacts as in the evaluation XML: condim 6, torsional 0.02, rolling 0.01, impratio
    100 (training default: condim 3, impratio 10 -> in-place turning breakaway ~2x off). Torsional /
    rolling friction randomised per wheel; sliding mu keeps each stage's own randomisation."""
    import dataclasses

    from mjlab.envs.mdp import dr

    robot = cfg.scene.entities["robot"]
    wheel = "^[FR][LR]_wheel_collision$"
    cols = []
    for col in robot.collisions:
        condim = dict(col.condim) if isinstance(col.condim, dict) else {".*_collision": col.condim}
        fric = dict(col.friction) if isinstance(col.friction, dict) else {}
        condim = {wheel: 6, **{k: v for k, v in condim.items() if k != wheel}}
        mu = fric.get(wheel, (0.6,))[0]
        fric = {wheel: (mu, 0.02, 0.01), **{k: v for k, v in fric.items() if k != wheel}}
        cols.append(dataclasses.replace(col, condim=condim, friction=fric))
    robot.collisions = tuple(cols)
    cfg.sim.mujoco.impratio = 100.0
    if "foot_friction" not in cfg.events:
        return
    wheel_cfg = cfg.events["foot_friction"].params["asset_cfg"]
    for name, axis, rng in (("wheel_torsional_friction", 1, (0.01, 0.03)),
                            ("wheel_rolling_friction", 2, (0.005, 0.015))):
        cfg.events[name] = EventTermCfg(
            mode="reset", func=dr.geom_friction,
            params={"asset_cfg": wheel_cfg, "operation": "abs", "ranges": rng, "axes": [axis],
                    "shared_random": False},
        )


def _s6_self_collision(cfg: ManagerBasedRlEnvCfg, terminate: bool) -> None:
    """Robot-robot contact ON (eval XML: contype 1 / conaffinity 1) + base-subtree self-contact
    sensor + substep-count penalty; termination on > 50 N when ``terminate``."""
    import dataclasses

    from mjlab.sensor import ContactMatch, ContactSensorCfg

    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(dataclasses.replace(c, conaffinity=1) for c in robot.collisions)
    if not any(getattr(s, "name", None) == "self_collision" for s in (cfg.scene.sensors or ())):
        cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
        ),)
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mjlab_mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"})
    if terminate:
        cfg.terminations["self_collision"] = TerminationTermCfg(
            func=s6.self_collision_impact, params={"sensor_name": "self_collision", "force_threshold": 50.0})


def _s6_p2c_terrain(base_gen: TerrainGeneratorCfg) -> TerrainGeneratorCfg:
    """Scratch-6 P2C terrain ramp: 3-12.5 cm blocks and 2-12 cm curbs so the 5 m/s stride
    learns obstacle clearance with easy initial curriculum rows without a cliff before P2DMid."""
    import copy

    gen = copy.deepcopy(base_gen)
    st = gen.sub_terrains
    sub = {
        "flat": st["flat"], "field": st["field"], "field_rough": st["field_rough"],
        "blocks": BoxRandomSpreadTerrainCfg(
            proportion=0.30, num_boxes=400, box_width_range=(0.2, 0.9),
            box_length_range=(0.2, 0.9), box_height_range=(0.03, 0.125),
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


def _s6_delayed_wheels(cfg: ManagerBasedRlEnvCfg, max_lag: int = 4) -> None:
    import dataclasses

    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = []
    for a in art.actuators:
        if any("wheel" in t for t in a.target_names_expr):
            a = dataclasses.replace(a, delay_min_lag=0, delay_max_lag=max_lag, delay_update_period=0)
        acts.append(a)
    robot.articulation = dataclasses.replace(art, actuators=tuple(acts))


def _s6_robust(cfg: ManagerBasedRlEnvCfg) -> None:
    """P2C onward: motor DR (incl. no-load speed x0.92-1.08), wheel command delay 0-4 substeps,
    actor obs delay 0-1 control step on IMU / joint terms, 25 % mid-episode command switches."""
    cfg.events["actuator_dr"] = EventTermCfg(mode="reset", func=s6.actuator_dr, params={})
    _s6_delayed_wheels(cfg)
    for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        t = cfg.observations["actor"].terms.get(name)
        if t is not None:
            t.delay_min_lag, t.delay_max_lag = 0, 1
    twist = cfg.commands["twist"]
    twist.mid_switch_frac = 0.25
    twist.mid_switch_s = (3.0, 8.0)


def _s6_hard_terrain(base_gen: TerrainGeneratorCfg, flat_share: float = 0.22, max_slope_deg: float = 15.0) -> TerrainGeneratorCfg:
    """Hard-terrain mix (blind robot, obstacles to ~12 cm): flat sprint reserve, rough field,
    box blocks / curbs (P2C), stairs up / down, 15 deg slopes, waves, beams, small gaps / drops."""
    import copy

    from mjlab.terrains import (
        BoxInvertedPyramidStairsTerrainCfg,
        BoxNarrowBeamsTerrainCfg,
        BoxPyramidStairsTerrainCfg,
        BoxSteppingStonesTerrainCfg,
        HfPyramidSlopedTerrainCfg,
        HfWaveTerrainCfg,
    )

    gen = copy.deepcopy(base_gen)
    st = dict(gen.sub_terrains)
    tan15 = math.tan(math.radians(max_slope_deg))   # name kept; max slope of the pyramid tiles
    rest = 1.0 - flat_share
    add = {
        "stairs_up": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.07, step_height_range=(0.04, 0.12), step_width=0.35, platform_width=2.0, border_width=0.25),
        "stairs_down": BoxPyramidStairsTerrainCfg(
            proportion=0.07, step_height_range=(0.04, 0.12), step_width=0.35, platform_width=2.0, border_width=0.25),
        "slope_up": HfPyramidSlopedTerrainCfg(
            proportion=0.07, slope_range=(0.0, tan15), platform_width=2.0, inverted=True, border_width=0.25),
        "slope_down": HfPyramidSlopedTerrainCfg(
            proportion=0.07, slope_range=(0.0, tan15), platform_width=2.0, inverted=False, border_width=0.25),
        "waves": HfWaveTerrainCfg(proportion=0.05, amplitude_range=(0.02, 0.08), num_waves=4, border_width=0.25),
        "beams": BoxNarrowBeamsTerrainCfg(
            proportion=0.05, beam_width_range=(0.25, 0.45), beam_height=0.08, platform_width=2.0, border_width=0.25),
        "gaps": BoxSteppingStonesTerrainCfg(
            proportion=0.06, stone_size_range=(0.5, 0.9), stone_distance_range=(0.03, 0.10),
            stone_height=0.10, platform_width=2.0, border_width=0.25),
    }
    others = {k: v for k, v in st.items() if k != "flat"}
    for v in others.values():
        v.proportion = v.proportion * 0.36 / max(sum(o.proportion for o in others.values()), 1e-6)
    st.update(add)
    tot_rest = sum(v.proportion for k, v in st.items() if k != "flat")
    for k, v in st.items():
        v.proportion = flat_share if k == "flat" else v.proportion * rest / tot_rest
    gen.sub_terrains = st
    gen.curriculum = True
    return gen


def _s6_add_slopes(base_gen: TerrainGeneratorCfg, share: float = 0.08, max_deg: float = 10.0) -> TerrainGeneratorCfg:
    import copy

    from mjlab.terrains import HfPyramidSlopedTerrainCfg

    gen = copy.deepcopy(base_gen)
    st = dict(gen.sub_terrains)
    tan_max = math.tan(math.radians(max_deg))
    keep = 1.0 - 2 * share
    tot = sum(v.proportion for v in st.values())
    for v in st.values():
        v.proportion = v.proportion * keep / tot
    st["slope_up"] = HfPyramidSlopedTerrainCfg(proportion=share, slope_range=(0.0, tan_max), platform_width=2.0,
                                               inverted=True, border_width=0.25)
    st["slope_down"] = HfPyramidSlopedTerrainCfg(proportion=share, slope_range=(0.0, tan_max), platform_width=2.0,
                                                 inverted=False, border_width=0.25)
    gen.sub_terrains = st
    return gen


def _s6_flat_label_group(cfg: ManagerBasedRlEnvCfg) -> None:
    """Obs group "anchor": privileged flat-ground label (not a policy input). PlanAPPO reads it to
    restrict the anchor to flat ground and to label rough states for the routing loss."""
    cfg.observations["anchor"] = ObservationGroupCfg(
        terms={"flat": ObservationTermCfg(func=s6.terrain_flat, params={"sensor_name": "terrain_scan", "tol": S6_FLAT_TOL})},
        concatenate_terms=True, enable_corruption=False)


def _s6_common(cfg: ManagerBasedRlEnvCfg, stage: str, variant: str, play: bool) -> ManagerBasedRlEnvCfg:

    R = RewardTermCfg
    i = _S6_IDX[stage]
    robust = i >= _S6_IDX["P2C"]
    _s6_eval_contacts(cfg)
    _s6_self_collision(cfg, terminate=robust and not play)

    # explicit fall / self-collision termination penalty (-500 x dt 0.02 = -10 per event, about a
    # third of a good episode's return); also anchors the safety critic (PENALTY_GROUPS in PlanAPPO)
    cfg.rewards["termination"] = R(func=mjlab_mdp.is_terminated, weight=-500.0, params={})
    thigh = variant in S6_THIGH_VARIANTS
    rf, rt, ri = (S6_PROX_RAMP_THIGH if thigh else S6_PROX_RAMP).get(stage, (1.0, 1.0, 0))
    cfg.rewards["self_proximity"] = R(func=s6.self_proximity_penalty, weight=-1.0, params={
        "steps_per_iter": STEPS_PER_ITER, "ramp_from": rf, "ramp_to": rt, "ramp_iters": ri})
    # motor model + jitter
    cfg.rewards["infeasible_torque"] = R(func=s6.infeasible_torque, weight=-0.01, params={})
    cfg.rewards["over_no_load"] = R(func=s6.over_no_load_speed, weight=-0.01, params={"onset": 0.95})
    if variant in S6_THIGH_FULL:
        # thigh reversals are what sets top speed: tax only slews above a one-step full reversal
        cfg.rewards["leg_torque_slew"] = R(func=s6.leg_torque_slew, weight=-0.005, params={
            "threshold": 1000.0, "scale": 250.0, "asset_cfg": _S6_HIP_CALF})
        cfg.rewards["thigh_torque_slew"] = R(func=s6.leg_torque_slew, weight=-0.005, params={
            "threshold": S6_THIGH_SLEW_THRESHOLD, "scale": 250.0, "asset_cfg": _S6_THIGH,
            "state_key": "_xt_prev_thigh_tau"})
        if variant == "thigh":
            for leg in ("FL", "FR", "RL", "RR"):
                act = cfg.actions[f"Pos_{leg}"]
                act.scale = {**dict(act.scale), ".*_thigh_joint": S6_THIGH_ACTION_SCALE}
        # stride-friendly clearance terms (audit 2026-11-11): self_clearance kept front/rear axles
        # >= 22 cm apart (4.8 cm rim gap), stricter than the validated self-proximity margin (2 cm)
        # and within 1.6 cm of the reference's own gap at 6.3 m/s; joint_pos_penalty (deviation from
        # the default pose) kept 20 % at full stride, charging the thigh swing itself.
        if "self_clearance" in cfg.rewards:
            cfg.rewards["self_clearance"].params = {**cfg.rewards["self_clearance"].params, "min_ipsilateral": 0.19}
        jp = cfg.rewards.get("joint_pos_penalty")
        if jp is not None and getattr(jp.func, "__name__", "") == "stride_gated":
            jp.params = {**jp.params, "keep": 0.05}
    else:
        cfg.rewards["leg_torque_slew"] = R(func=s6.leg_torque_slew, weight=-0.005, params={"threshold": 1000.0, "scale": 250.0, "asset_cfg": _S6_LEG_JOINTS})
    # efficiency: CoT on planar speed, as the 41-test evaluator computes it (same weight as before)
    if "cost_of_transport" in cfg.rewards:
        cfg.rewards["cost_of_transport"] = R(func=s6.cost_of_transport_planar,
                                             weight=cfg.rewards["cost_of_transport"].weight, params={})
    # controllability over the evaluator's whole command box, from P2B (controls integration) on:
    # strafe +-1.5 m/s and yaw +-2.0 rad/s (41-test battery; the chain trained +-1.0 / +-1.5), a
    # log-uniform in-place / crawl yaw lane down to 0.05 rad/s, a low-speed lane and log-uniform
    # forward speeds so 0.2-2 m/s stays as dense as 3-6 m/s when the cap reaches 6+.
    if i >= _S6_IDX["P2B"]:
        tw = cfg.commands["twist"]
        tw.ranges.lin_vel_y = (-1.5, 1.5)
        tw.ranges.ang_vel_z = (-2.0, 2.0)
        tw.rel_yaw_in_place_envs = 0.12
        tw.yaw_in_place_range = (0.05, 2.0)
        tw.rel_lowspeed_envs = 0.10
        tw.log_uniform_speed = True
        tw.log_uniform_frac = 0.3
        tw.max_lat_acc = 4.5
        tw.clamp_heading_lat_acc = True
        tw.vy_at_speed = 0.5            # +-1.5 m/s strafe at standstill, +-0.5 from 4 m/s
        tw.vy_taper_vx = 4.0
        tw.rel_flat_sprint_reserve = 0.20   # dedicated straight sprints at the cap to prevent stride erosion
    if i >= _S6_IDX["P2DMid"]:
        cfg.commands["twist"].rel_flat_sprint_reserve = 0.20
    # control
    cfg.rewards["heading_integral"] = R(func=s6.heading_integral_window, weight=-1.0,
                                        params={"command_name": "twist", "tau_s": 2.0})
    if variant in S6_THIGH_VARIANTS:
        # 2026-11-12 audit of T1/T2/T4 (P2S-P2E): 1.8-18 m sideways drift in a 15 s straight dash
        # (P2-E: 0.26 m) -> heading discipline x3 and more straight sprints at the cap.
        cfg.rewards["heading_integral"].weight = -3.0
        # a 2 s leaky window saw only ~0.04 rad of a 0.02 rad/s bias; 5 s sees the slow open-loop drift
        cfg.rewards["heading_integral"].params = {**cfg.rewards["heading_integral"].params, "tau_s": 5.0}
        if stage == "P2DMid":
            # P2DMid raised action_rate x1.5 / smoothness x2 exactly where speed must grow; no run got
            # faster there and T2 lost its stride late in it (P2E is back at -0.08 / -0.04 anyway).
            for n, w in (("action_rate", -0.08), ("smoothness", -0.04)):
                if n in cfg.rewards:
                    cfg.rewards[n].weight = w
        if i >= _S6_IDX["P2DMid"] and "reward_phases" in cfg.curriculum:
            # the thigh-led reference keeps pulling the right gait up to 6.2 m/s (the old one saturated
            # at 4.17 and only pulled back, hence its 0.25): keep it at 0.5 through P2E / Stage 2
            cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params, "mimic_final": 0.05}
        if i >= _S6_IDX["P2S"]:
            # time to speed (old runs 2.6-4.1 s to 5 m/s, P2-E 2.3 s): pay for closing in on a new forward
            # command within 4 s, and relax the smoothness / slew / wheel-rate penalties to 20 % for the
            # first 1 s of a launch from (near) standstill
            cfg.rewards["step_response_rise_bonus"] = R(func=pa.step_response_rise_bonus, weight=1.0,
                                                        params={"command_name": "twist", "window_s": 4.0, "change_thresh": 0.5})
            for n in S6_LAUNCH_TERMS:
                t = cfg.rewards.get(n)
                if t is None:
                    continue
                prm = dict(t.params or {})
                acfg = prm.pop("asset_cfg", None)
                cfg.rewards[n] = R(func=s6.launch_relaxed, weight=t.weight, params={
                    "inner": t.func, "inner_params": prm, "window_s": 1.0, "keep": 0.2, "asset_cfg": acfg})
        if i >= _S6_IDX["P2B"]:
            cfg.commands["twist"].rel_flat_sprint_reserve = 0.20
        # The speed cap only rose while the at-cap tracking error was < promote_rel_err.
        # In P2C, keep promote 0.25 / demote 0.40 to prevent rolling policies from promoting.
        # In P2DMid, keep promote 0.35 / demote 0.45 (proven by model_1600).
        sl = cfg.curriculum.get("speed_levels")
        if sl is not None and i >= _S6_IDX["P2C"]:
            p_err = 0.25 if stage == "P2C" else 0.35
            d_err = 0.40 if stage == "P2C" else 0.45
            upd = {"promote_rel_err": p_err, "demote_rel_err": d_err}
            if stage == "P2E":
                # Isolate transient filtering and P2E curriculum adjustments strictly to P2E.
                # Earlier stages (P2B, P2C, P2DMid) remain completely unchanged.
                cfg.commands["twist"].transient_steps = 150
                p2e_start = float(os.environ.get("S6_P2E_START", S6_THIGH_P2E_CAP[0]))
                p2e_max = float(os.environ.get("S6_P2E_MAX", S6_THIGH_P2E_CAP[1]))
                p2e_min = float(os.environ.get("S6_P2E_MIN", 4.5))
                # With transient_steps=150 filtering startup/resample acceleration, pure steady-state
                # tracking error is evaluated. Use stricter promote gate (0.15 default) so the cap
                # does NOT climb to 6.5 when a policy only reaches 4.5 m/s (rel error ~0.21 at cap 6.5).
                p2e_promote = float(os.environ.get("S6_P2E_PROMOTE", 0.15))
                p2e_demote = float(os.environ.get("S6_P2E_DEMOTE", 0.35))
                upd.update({
                    "x_min": p2e_min,
                    "x_start": p2e_start,
                    "x_max": p2e_max,
                    "promote_rel_err": p2e_promote,
                    "demote_rel_err": p2e_demote,
                })
                cfg.commands["twist"].ranges.lin_vel_x = (cfg.commands["twist"].ranges.lin_vel_x[0], p2e_start)
                if "directional_progress" in cfg.rewards:
                    cfg.rewards["directional_progress"].params = {
                        **cfg.rewards["directional_progress"].params, "max_progress_rate": p2e_max,
                    }
                r = cfg.rewards.get("track_avg_lin_vel_xy")
                if r is not None:
                    r.params = {**r.params, "std_max": 0.27 * p2e_max}
            sl.params = {**sl.params, **upd}
    # gait shaping
    if variant in ("hound", "flick", "hard", *S6_THIGH_VARIANTS) and i >= _S6_IDX["P2S"]:
        cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3,
                                     params={"command_name": "twist", "vx_min": 3.0, "vx_full": 4.0})
        cfg.rewards["touchdown_vel"] = R(func=s6.touchdown_velocity, weight=-0.3, params={"asset_cfg": _S6_WHEEL_BODIES})
        cfg.rewards["swing_clearance"] = R(func=s6.swing_clearance, weight=-20.0,
                                           params={"command_name": "twist", "target": 0.06, "asset_cfg": _S6_WHEEL_BODIES})
    if thigh and i >= _S6_IDX["P2S"]:
        # thigh-led reference replaces the 1.75 Hz one (same term name: critic group and mimic
        # relaxation schedule unchanged)
        old = cfg.rewards["trot_roll_mimic"]
        keep = {k: old.params[k] for k in ("command_name", "leg_cfg", "wheel_cfg", "wheel_radius",
                                           "pose_command_name") if k in old.params}
        cfg.rewards["trot_roll_mimic"] = R(func=s6.thigh_stride_mimic, weight=old.weight,
                                           params={**keep, **S6_THIGH_REF})
    if variant in S6_THIGH_FULL and i >= _S6_IDX["P2S"]:
        # longer stance instead of hopping: price wheel loads above ~2x body weight
        cfg.rewards["wheel_overload"] = R(func=xr.ground_reaction_force_when_moving, weight=-2.0e-5, params={
            "sensor_name": "wheels_ground_contact", "reference_force": S6_WHEEL_OVERLOAD_N, "max_excess": 400.0})
    if variant == "flick" and i >= _S6_IDX["P2DMid"]:
        cfg.rewards["hind_stroke"] = R(func=s6.hind_stroke, weight=0.5,
                                       params={"command_name": "twist", "vx_min": 4.0, "asset_cfg": _S6_HIND})
    if play:
        return cfg
    if stage == "v3":
        # v3 is the rolling stage. Both R4 v3 runs collapsed to standing at it ~1120, right after the
        # speed curriculum reached 3.3-3.4 m/s = the wheel limit (40 rad/s x 0.086 m): commands no
        # policy could meet by rolling. Keep v3 below it; striding starts in Stride.
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "x_max": S6_V3_CAP}
    if stage == "P2C":
        cfg.scene.terrain.terrain_generator = _s6_p2c_terrain(cfg.scene.terrain.terrain_generator)
    if robust:
        _s6_robust(cfg)
        # High-speed motor envelope (THIGH_LED_GAIT.md: the thigh swing-back margin is ~+1-4 N.m at
        # 6.0-6.3 m/s, so a 0.75 strength draw or a 0.92 no-load draw makes the stride infeasible there).
        # Opt-in per run: XT_S6_LEG_STRENGTH_LO=0.88 XT_S6_LEG_SPEED_LO=0.95
        if i >= _S6_IDX["P2DMid"] and "actuator_dr" in cfg.events:
            prm = dict(cfg.events["actuator_dr"].params or {})
            if os.environ.get("XT_S6_LEG_STRENGTH_LO"):
                prm["leg_strength"] = (float(os.environ["XT_S6_LEG_STRENGTH_LO"]), 1.05)
            if os.environ.get("XT_S6_LEG_SPEED_LO"):
                prm["leg_speed"] = (float(os.environ["XT_S6_LEG_SPEED_LO"]), 1.08)
            cfg.events["actuator_dr"].params = prm
    if variant == "hard" and robust:
        cfg.scene.terrain.terrain_generator = _s6_hard_terrain(cfg.scene.terrain.terrain_generator, flat_share=0.30)
        _s6_flat_label_group(cfg)
    if variant in S6_THIGH_VARIANTS and robust:
        # nothing between Stride and Stage 2 had a slope, and Stage 2 locks the speed experts; P2-I needed
        # slopes for the long 15 deg hill. Gentle pyramids (to 10 deg, 8 % up + 8 % down) from P2C.
        cfg.scene.terrain.terrain_generator = _s6_add_slopes(cfg.scene.terrain.terrain_generator)
    return cfg


def dhav1w_plan_a_s6_stage1_env_cfg(stage: str, variant: str = "hound", play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = _s6_builder(stage)(play=play)
    return _s6_common(cfg, stage, variant, play)


S6_STAGE2_CAP = (6.0, 7.0)


def dhav1w_plan_a_s6_stage2_env_cfg(variant: str = "hound", play: bool = False) -> ManagerBasedRlEnvCfg:
    """Lock-and-grow stage: P2E physics + every Stage-1 fix + the full hard-terrain set. Tracking
    terms count on flat ground only; on rough ground ``rough_progress`` pays for any speed in
    [0.4 cmd, cmd + 0.5], so the robot may slow down on stairs / blocks. 22 % flat sprints."""
    cfg = dhav1w_plan_a_s6_stage1_env_cfg("P2E", variant=variant, play=play)
    gen = _s6_hard_terrain(cfg.scene.terrain.terrain_generator, flat_share=0.22,
                           max_slope_deg=S6_STAGE2_MAX_SLOPE_DEG if variant in S6_THIGH_VARIANTS else 15.0)
    if play:
        gen.num_rows, gen.num_cols = 5, 8
    cfg.scene.terrain.terrain_generator = gen
    R = RewardTermCfg
    for name in ("track_lin_vel_x", "track_lin_vel_x_lin", "directional_progress"):
        r = cfg.rewards.get(name)
        if r is not None:
            cfg.rewards[name] = R(func=s6.terrain_gated, weight=r.weight, params={
                "inner": r.func, "inner_params": dict(r.params or {}), "keep": "flat", "tol": S6_FLAT_TOL})
    cfg.rewards["rough_progress"] = R(func=s6.rough_progress, weight=1.5,
                                      params={"command_name": "twist", "tol": S6_FLAT_TOL})
    _s6_flat_label_group(cfg)
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, S6_STAGE2_CAP[1])
        return cfg
    cfg.commands["twist"].rel_flat_sprint_reserve = 0.22
    cfg.commands["twist"].ranges.lin_vel_x = (-1.5, S6_STAGE2_CAP[0])
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params, "x_start": S6_STAGE2_CAP[0], "x_max": S6_STAGE2_CAP[1]}
    return cfg


# ======================================================================
# Wave 1 (docs/PLAN_WAVE1_2026-11-15.md): one env for every wave-1 arm (2moelock and 669 parents).
# Base = Branch C2 (P2C terrain with 3-12.5 cm blocks / 2-12 cm curbs, 150-250 N x 0.1 s shoves,
# 10 kg payload with CoM offset, per-wheel friction, obs delay, calf / thigh limit terms, C2 command
# lanes: at-cap sprint, in-place yaw, log-uniform envelope, standing, 7 m/s probe). Adds:
#   * hardware-legal action clips: wheel velocity targets +-XT_WHEEL_CLIP (40), leg position targets
#     inside the joint ranges (XT_LEG_CLIP=1). They are written to deploy.yaml, so sim2sim and the
#     robot apply the same clip.
#   * self-collision: robot-robot contact on, soft penalty + self_proximity from iteration 0,
#     > 50 N termination from XT_SELFCOL_TERM_ITER (100), termination penalty.
#   * motor derate DR (no-load speed 0.85-1.02, strength 0.8-1.02) -> favours gaits with headroom.
#   * flight penalty (all four wheels off the ground while moving) + Hound diagonal-gait reward and
#     touchdown-velocity penalty: trot-roll, no bound, softer landings.
#   * motor realism: 95 % over-no-load hinge + infeasible-torque penalty replace Branch A's 85 % calf
#     hinge and the thigh torque soft limit (both cost speed); 2200's action_rate / smoothness kept, no ramp.
#   * 25 % mid-episode command switches (stop / re-launch / turn), 5 % 15 deg slopes, speed
#     curriculum promotes at < 0.35 relative error.
# Every episode starts from standing with the sampled command applied at t=0, so the at-cap lane
# is a full-stick standing launch on randomised per-wheel friction.
# Knobs read at import: XT_ACTOR_HISTORY (10 for 2moelock, 20 for 669), XT_SPEED_MAX (6.5 / 6.8).
# ======================================================================
WAVE1_JOINT_RANGES = {
    ".*_hip_joint": (-0.8378, 0.8378),
    ".*_thigh_joint": (-1.7169, 2.5758),
    ".*_calf_joint": (-2.80, -0.86),
}


def _apply_motor_curve(cfg: ManagerBasedRlEnvCfg) -> None:
    """XT_MOTOR_CURVE=trapezoid -> startup event mdp/motor_curve.trapezoid_motor_curve: the static v3 leg envelope
    (motor_model.py CURRENT BEST FIT; no battery / DR layer). XT_MOTOR_CURVE=hardware -> the full mdp/hw.py layer.
    XT_MOTOR_K_LO / XT_MOTOR_K_HI (default motor_model.HW_CORNER_BAND, 0.37 / 0.45): leg corner band.
    XT_MOTOR_LINEAR_FRAC (0.0): share of envs kept on the linear (eval) curve.
    XT_MOTOR_WHEELS (1): also reshape the wheel curve (passive damping re-derived for 40 rad/s)."""
    mode = os.environ.get("XT_MOTOR_CURVE", "linear").lower()
    if os.environ.get("XT_EVAL_CONTACTS", "0") == "1":
        _s6_eval_contacts(cfg)       # wheel condim 6, (mu, 0.02, 0.01), impratio 100, per-wheel DR
    if mode in ("", "0", "linear", "off"):
        return
    if mode == "hardware":
        # Motor model (motor_model.py CURRENT BEST FIT, v3) + battery sag + actuator DR via mdp/hw.py, no grass.
        #   XT_HW_WIDTH (0.5): randomisation width 0..1 around nominal; XT_ECOT_W (0): electrical CoT weight;
        #   XT_INFEASIBLE_W (0): PD-request-beyond-envelope penalty weight (scratch6.infeasible_torque).
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as _s6
        for k in ("actuator_dr", "motor_curve"):
            cfg.events.pop(k, None)
        if _hw._rolling_contacts():   # v3.1: hw.resample_ground owns the wheel rolling friction (per surface)
            cfg.events.pop("wheel_rolling_friction", None)
        cfg.events["hw_reset"] = EventTermCfg(mode="reset", func=_hw.hw_reset, params={
            "grass_frac": float(os.environ.get("XT_HW_GRASS", "0") or 0),
            "width_override": float(os.environ.get("XT_HW_WIDTH", "0.5"))})
        if float(os.environ.get("XT_HW_GRASS", "0") or 0) > 0:
            cfg.events["ground_patches"] = EventTermCfg(mode="interval", interval_range_s=(2.0, 5.0),
                                                        func=_hw.resample_ground,
                                                        params={"grass_frac": float(os.environ["XT_HW_GRASS"])})
        cfg.events["hw_step"] = EventTermCfg(mode="step", func=_hw.hw_step, params={})
        ecot = float(os.environ.get("XT_ECOT_W", "0") or 0)
        if ecot != 0.0:
            cfg.rewards["electrical_cot"] = RewardTermCfg(func=_hw.electrical_cot, weight=ecot,
                                                          params={"command_name": "twist"})
        inf_w = float(os.environ.get("XT_INFEASIBLE_W", "0") or 0)
        if inf_w != 0.0:
            cfg.rewards["infeasible_torque"] = RewardTermCfg(func=_s6.infeasible_torque, weight=inf_w, params={})
        return
    if mode != "trapezoid":
        raise ValueError(f"XT_MOTOR_CURVE={mode!r}: expected linear | trapezoid | hardware")
    from xterra_loco.mjlab.assets.dhav1w import motor_model as _mm
    from xterra_loco.mjlab.tasks.velocity.mdp import motor_curve as mc
    cfg.events["motor_curve"] = EventTermCfg(mode="startup", func=mc.trapezoid_motor_curve, params={
        "corner_frac": (float(os.environ.get("XT_MOTOR_K_LO", str(_mm.HW_CORNER_BAND[0]))),
                        float(os.environ.get("XT_MOTOR_K_HI", str(_mm.HW_CORNER_BAND[1])))),
        "linear_frac": float(os.environ.get("XT_MOTOR_LINEAR_FRAC", "0.0")),
        "wheels": os.environ.get("XT_MOTOR_WHEELS", "1") == "1"})


def dhav1w_plan_a_wave1_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_plan_a_branch_c2_env_cfg(play=play, history_len=history_len)
    R = RewardTermCfg
    speed_max = float(os.environ.get("XT_SPEED_MAX", "6.5"))
    wheel_clip = float(os.environ.get("XT_WHEEL_CLIP", "40"))
    leg_clip = os.environ.get("XT_LEG_CLIP", "1")   # 1 | 0 | thigh (thigh targets only)
    term_iter = int(os.environ.get("XT_SELFCOL_TERM_ITER", "100"))

    # 1. hardware-legal action clips (processed target = raw * scale + default, then clamped)
    for name, act in cfg.actions.items():
        if name.startswith("Vel_"):
            act.clip = {".*_wheel_joint": (-wheel_clip, wheel_clip)}
        elif name.startswith("Pos_") and leg_clip in ("thigh_calf", "calf_thigh", "tc"):
            act.clip = {
                ".*_thigh_joint": WAVE1_JOINT_RANGES[".*_thigh_joint"],
                ".*_calf_joint": WAVE1_JOINT_RANGES[".*_calf_joint"],
            }
        elif name.startswith("Pos_") and leg_clip == "1":
            act.clip = dict(WAVE1_JOINT_RANGES)
        elif name.startswith("Pos_") and leg_clip == "thigh":
            act.clip = {".*_thigh_joint": WAVE1_JOINT_RANGES[".*_thigh_joint"]}
    if "trot_roll_mimic" in cfg.rewards:
        cfg.rewards["trot_roll_mimic"].params = {**cfg.rewards["trot_roll_mimic"].params,
                                                 "wheel_speed_limit": wheel_clip}

    # 2. self-collision (contact on, sensor, soft cost now, termination later)
    _s6_self_collision(cfg, terminate=False)
    cfg.rewards["self_proximity"] = R(func=s6.self_proximity_penalty, weight=-1.5, params={
        "steps_per_iter": STEPS_PER_ITER, "ramp_from": 0.5, "ramp_to": 1.0, "ramp_iters": term_iter})
    if not play:
        cfg.terminations["self_collision"] = TerminationTermCfg(
            func=pa.self_collision_impact_after,
            params={"sensor_name": "self_collision", "force_threshold": 50.0,
                    "start_iter": term_iter, "steps_per_iter": STEPS_PER_ITER})
    # falls and (later) self-collisions cost about a third of a good episode
    cfg.rewards["termination"] = R(func=mjlab_mdp.is_terminated, weight=-200.0, params={})

    # 3. motor derate DR: battery sag / thermal on no-load speed and torque
    cfg.events["actuator_dr"] = EventTermCfg(mode="reset", func=s6.actuator_dr, params={
        "leg_strength": (0.80, 1.02), "leg_speed": (0.85, 1.02),
        "wheel_strength": (0.85, 1.02), "wheel_speed": (0.90, 1.02)})
    # 3b. opt-in trapezoidal motor curve (training physics only; deploy.yaml keeps the linear model).
    #     Default off: XT_MOTOR_CURVE unset / "linear" leaves the env exactly as before.
    _apply_motor_curve(cfg)

    # 4. trot-roll, not bound: penalise all-wheels-off flight; Hound's diagonal-gait reward and
    #    touchdown-velocity penalty (GAIT_AND_MOTOR_ANALYSIS.md section 3: spread torque over four legs,
    #    cut the 2.9 BW landings)
    cfg.rewards["flight"] = R(func=pa.all_wheels_airborne, weight=-1.0, params={
        "sensor_name": "wheels_ground_contact", "command_name": "twist", "grace": 0.02})
    cfg.rewards["diag_gait"] = R(func=s6.symmetric_diagonal_gait, weight=0.3,
                                 params={"command_name": "twist", "vx_min": 3.0, "vx_full": 4.0})
    cfg.rewards["touchdown_vel"] = R(func=s6.touchdown_velocity, weight=-0.3,
                                     params={"asset_cfg": _S6_WHEEL_BODIES})

    # 4b. motor realism without the terms that cost speed before (RESULTS_LOG 2.4, GAIT_AND_MOTOR 2):
    #   * Branch A's calf over-speed hinge at 85 % onset cost speed -> replaced by the 95 % over-no-load
    #     hinge (calf, thigh, wheels; 100 % of no-load costs 25 per joint) and the infeasible-torque
    #     penalty (PD torque the torque-speed region cannot deliver: the leg-target overdrive trick).
    #   * thigh/hip 36 N.m soft limit removed: the thigh is the joint with headroom (thigh-led stride).
    #   * action_rate -0.08 / smoothness -0.04 stay at 2200's saved values, no ramp (Branch B and
    #     P2-F-Smooth ramps cost 0.3-0.4 m/s without lowering torque slew); the 6000 N.m/s leg
    #     torque-slew hinge from A2 stays.
    cfg.rewards.pop("calf_overspeed", None)
    cfg.rewards.pop("thigh_hip_torque_soft", None)
    cfg.rewards["over_no_load"] = R(func=s6.over_no_load_speed, weight=-0.01, params={"onset": 0.95})
    cfg.rewards["infeasible_torque"] = R(func=s6.infeasible_torque, weight=-0.01, params={})

    # 5. controllability: mid-episode command switches, top speed
    twist = cfg.commands["twist"]
    twist.mid_switch_frac = 0.25
    twist.mid_switch_s = (3.0, 8.0)
    twist.ranges.lin_vel_x = (-1.5, speed_max)

    # 6. terrain: C2 mix + 5 % up / 5 % down slopes to 15 deg
    cfg.scene.terrain.terrain_generator = _s6_add_slopes(
        cfg.scene.terrain.terrain_generator, share=0.05, max_deg=15.0)

    # no reward cap below the trained top speed: progress paid up to speed_max (C2: 6.5)
    dp = cfg.rewards.get("directional_progress")
    if dp is not None:
        dp.params = {**dp.params, "max_progress_rate": speed_max}
    # stride-friendly clearance (THIGH_LED_GAIT section 6): the front/rear axle limit 0.22 -> 0.19 m
    # (= self-proximity's 2 cm rim margin; real self-contact is simulated and terminated now)
    if "self_clearance" in cfg.rewards:
        cfg.rewards["self_clearance"].params = {**cfg.rewards["self_clearance"].params, "min_ipsilateral": 0.19}

    # speed curriculum: promote at < 0.35 relative error (at 0.25 the Scratch-6 runs never got past
    # 5.5, THIGH_LED_GAIT.md section 7 #3), so 6.0+ commands keep being sampled
    speed_start = float(os.environ.get("XT_SPEED_START", str(min(6.0, speed_max))))
    if not play and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "x_start": speed_start, "x_max": speed_max,
            "promote_rel_err": 0.35, "demote_rel_err": 0.45}
    # wave 2 knobs (terrain share / motor derate); clips and self-collision above stay wave-1's own
    return hw_overrides(cfg, play=play, clips=False, selfcol=False)


# ======================================================================
# Wave 2 (docs/PLAN_WAVE1_2026-11-15.md section 6): the 2moelock legal fine-tune. Wave 1 minus what
# 2moelock never trained with and what serves no goal, plus one speed term:
#   * motor derate DR off by default (2moelock / 2200 never had it; XT_HW_MOTOR_DR still applies)
#   * flight / diag_gait / touchdown_vel removed (gait shaping; not needed for falls, self-contact
#     or speed, and every extra objective moves the policy away from its parent)
#   * under_speed -1.5 x max(0, cmd - v) for cmd > 5.5 on FLAT ground only (669's SpeedPush term):
#     the legal clip costs 2moelock ~0.4 m/s at iteration 0 and the tight relative-tracking kernel
#     (std 5 %) is nearly flat 16 % below the command, so nothing else pulls the speed back
#   * self_clearance ipsilateral axle limit back to 0.22 m (2moelock's own; wave 1's 0.19 was for
#     669's stride): front-rear wheel contact is 2moelock's most common self-collision (86 runs)
#   * relative_yaw +1.5: yaw kernel scaled by |cmd| (small turns were ignored: 0-2 % in place)
# Terrain stays (87 of 2moelock's 93 colliding runs were on rough ground: contact cannot be trained
# out on flat). Short runs, pick by benchmark.
# ======================================================================
def dhav1w_plan_a_wave2_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2

    cfg = dhav1w_plan_a_wave1_env_cfg(play=play, history_len=history_len)
    if "XT_HW_MOTOR_DR" not in os.environ:   # wave-2 default: no derate (set keep / sym to override)
        cfg.events.pop("actuator_dr", None)
    for name in ("flight", "diag_gait", "touchdown_vel"):
        cfg.rewards.pop(name, None)
    cfg.rewards["under_speed"] = RewardTermCfg(func=w2.under_speed, weight=-1.5, params={
        "command_name": "twist", "v_from": 5.5, "tol": S6_FLAT_TOL})
    if "self_clearance" in cfg.rewards:
        cfg.rewards["self_clearance"].params = {**cfg.rewards["self_clearance"].params, "min_ipsilateral": 0.22}
    # controllability: relative yaw kernel (wave2.relative_yaw_tracking) on top of C2's linear term,
    # so a 0.1-0.3 rad/s pilot correction pays as much as a 1.5 rad/s turn (C2's lanes stay as they are)
    cfg.rewards["relative_yaw"] = RewardTermCfg(func=w2.relative_yaw_tracking, weight=1.5,
                                                params={"command_name": "twist"})
    return cfg


def _fade_stride_limiters(cfg: ManagerBasedRlEnvCfg, v0: float = 5.0, v1: float = 5.8) -> None:
    """At dash commands (ramp v0 -> v1) fade out what holds the stride back: the trot-roll mimic (its
    reference stroke is short) to 0, the leg action-rate / smoothness / pose penalties to half. Flat
    ground only: on blocks / curbs / slopes the full regularisers stay (terrain falls)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2

    def fade(name: str, keep: float) -> None:
        t = cfg.rewards.get(name)
        if t is None or t.func is w2.fast_faded:
            return
        p = dict(t.params)
        ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
        t.params = {"inner": f"{t.func.__module__}:{t.func.__name__}", "inner_params": p,
                    "command_name": "twist", "v0": v0, "v1": v1, "keep": keep,
                    "flat_only": True, "flat_tol": S6_FLAT_TOL, **ents}
        t.func = w2.fast_faded

    fade("trot_roll_mimic", 0.0)
    fade_keep = float(os.environ.get("W5_FADE_KEEP", "0.5"))
    for name in ("action_rate", "smoothness", "joint_pos_penalty"):
        fade(name, fade_keep)


# ======================================================================
# Wave 3: stride push from a wave-2 checkpoint (WARM_START=<w2_lock-e23 model_50.pt>).
# Legal wheels give 40 rad/s x 0.086 m = 3.44 m/s of rim speed; the other ~2 m/s of the dash is leg sweep,
# and cruise falls with calf saturation in every fine-tune (669-e34 47 -> 29 %, lock-e23 46 -> 36 %).
# Wave 2 plus, at dash commands on flat ground only (blocks / curbs / rough keep wave 2's incentives):
#   * flat_thigh_stride_drive +W3_THIGH_W (2.0): rear-thigh sweep speed for cmd > 5.2 (669 SpeedPushFlat3)
#   * trot_roll_mimic and the stride-gated leg regularisers (action_rate, smoothness, joint_pos_penalty)
#     fade to 0 / 0.5 between cmd 5.0 and 5.8: the mimic's 3 m/s reference (s_max 0.3) caps stride length
#   * under_speed -1.5 -> -3.0, track_lin_vel_x_lin 0.3 -> 1.5 at scale 6.5 (669 flat: 2-3)
#   * infeasible_torque removed: the motor model already clips leg torque to the torque-speed curve, so
#     the term only taxed legs that run on their (legal) bound. over_no_load (95 % hinge) stays.
# Termination, self-collision (from iteration 0), relative yaw, payload, shoves and terrain stay wave 2's.
# ======================================================================
def dhav1w_plan_a_wave3_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2

    cfg = dhav1w_plan_a_wave2_env_cfg(play=play, history_len=history_len)
    R = RewardTermCfg
    speed_max = float(os.environ.get("XT_SPEED_MAX", "6.5"))
    v0, v1 = 5.0, 5.8

    cfg.rewards["thigh_stride"] = R(func=w2.flat_thigh_stride_drive,
                                    weight=float(os.environ.get("W3_THIGH_W", "2.0")),
                                    params={"command_name": "twist", "tol": S6_FLAT_TOL})
    cfg.rewards["under_speed"].weight = -3.0
    t = cfg.rewards.get("track_lin_vel_x_lin")
    if t is not None:
        t.weight = 1.5
        t.params = {**t.params, "scale": speed_max}
    if float(os.environ.get("XT_INFEASIBLE_W", "0") or 0) == 0.0:   # kept when the realism hook asked for it
        cfg.rewards.pop("infeasible_torque", None)

    _fade_stride_limiters(cfg, v0, v1)

    # warm start already trained with the self-collision termination: on from iteration 0
    if not play and "self_collision" in cfg.terminations:
        cfg.terminations["self_collision"].params = {**cfg.terminations["self_collision"].params, "start_iter": 0}
    return cfg


def dhav1w_plan_a_wave4_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    """Wave 4: Aggressive self-collision suppression towards < 10 rollouts.
    Warm starts from best of Wave 3.
      * self_clearance min_ipsilateral 0.25 (front calf vs rear wheel), min_lateral 0.18 (cross-calf)
      * self_proximity margin 0.035 m (3.5 cm repulsive cushion), weight -5.0
      * self_collisions direct contact cost weight -10.0
      * self_collision termination force threshold 10.0 N from iteration 0
    """
    cfg = dhav1w_plan_a_wave3_env_cfg(play=play, history_len=history_len)

    # 1. Stricter clearance on lateral (cross-calf) and ipsilateral (front-calf vs rear-wheel)
    min_ipsilateral = float(os.environ.get("W4_MIN_IPSILATERAL", "0.25"))
    min_lateral = float(os.environ.get("W4_MIN_LATERAL", "0.18"))
    clearance_w = float(os.environ.get("W4_CLEARANCE_W", "-300.0"))
    if "self_clearance" in cfg.rewards:
        cfg.rewards["self_clearance"].weight = clearance_w
        cfg.rewards["self_clearance"].params = {
            **cfg.rewards["self_clearance"].params,
            "min_ipsilateral": min_ipsilateral,
            "min_lateral": min_lateral,
        }

    # 2. Stronger link proximity margin (3.5 cm) and weight
    prox_margin = float(os.environ.get("W4_PROX_MARGIN", "0.035"))
    prox_w = float(os.environ.get("W4_PROX_W", "-5.0"))
    if "self_proximity" in cfg.rewards:
        cfg.rewards["self_proximity"].weight = prox_w
        cfg.rewards["self_proximity"].params = {
            **cfg.rewards["self_proximity"].params,
            "margin": prox_margin,
            "ramp_iters": 0,
            "ramp_from": 1.0,
            "ramp_to": 1.0,
        }

    # 3. Direct self-contact cost
    if "self_collisions" in cfg.rewards:
        cfg.rewards["self_collisions"].weight = float(os.environ.get("W4_SELFCOL_W", "-10.0"))

    # 4. Termination on contact > 10 N from iteration 0
    term_force = float(os.environ.get("W4_TERM_FORCE", "10.0"))
    if not play and "self_collision" in cfg.terminations:
        cfg.terminations["self_collision"].params = {
            **cfg.terminations["self_collision"].params,
            "start_iter": 0,
            "force_threshold": term_force,
        }

    # 5. Controllability & yaw tracking at all speeds
    yaw_w = float(os.environ.get("W4_YAW_W", "2.5"))
    if "relative_yaw" in cfg.rewards:
        cfg.rewards["relative_yaw"].weight = yaw_w

    # 6. Chassis leveling & standing pose symmetry (fix forward-left tilt)
    flat_ori_w = float(os.environ.get("W4_FLAT_ORI_W", "-5.0"))
    if "flat_orientation" in cfg.rewards:
        cfg.rewards["flat_orientation"].weight = flat_ori_w

    stand_pose_w = float(os.environ.get("W4_STAND_POSE_W", "-5.0"))
    if "stand_still" in cfg.rewards:
        cfg.rewards["stand_still"].weight = stand_pose_w

    return cfg

def dhav1w_plan_a_wave5_env_cfg(play: bool = False, history_len: int | None = None) -> ManagerBasedRlEnvCfg:
    """Wave 5: Audit-proven convergence run targeting Gold / Silver Pareto Frontier.
    Warm starts from P2E@2600 or p2e_wave5_m125.
    Directly addresses:
      1. Terrain falls on 10 cm blocks and curb ladder:
         - W5_MAX_INIT_TERRAIN (default 9): initializes across all 10 terrain rows so robots
           train directly on 10-12 cm blocks and curbs from iteration 0.
         - W5_BLOCKS_PROP, W5_CURBS_PROP: configurable terrain proportions.
      2. Deployability guards:
         - W5_ACTION_RATE_W (default -0.15) & W5_SMOOTHNESS_W (default -0.08) to keep leg_ar <= 11.5.
         - W5_COT_W (default -0.20) to penalize high power and drive down Cost of Transport.
      3. Standing pose tilt & roll wobble:
         - W5_STAND_POSE_W = -10.0 (preserves 0.1° standing symmetry).
         - W5_FLAT_ORI_W = -3.5 (levels chassis roll).
      4. Balanced clearance:
         - W5_CLEARANCE_W = -600.0, W5_MIN_IPSILATERAL = 0.28, W5_MIN_LATERAL = 0.20 (4 self-col record).
      5. Controllability & yaw tracking:
         - W5_YAW_W = 4.0, W5_YAW_OVERSHOOT_W = -0.5, std_floor = 0.05 (maintains C=0.69 yaw curve).
    """
    cfg = dhav1w_plan_a_wave4_env_cfg(play=play, history_len=history_len)

    # 1. Action rate & smoothness guards (prevent leg_ar chatter and tripping on obstacles)
    if "action_rate" in cfg.rewards:
        cfg.rewards["action_rate"].weight = float(os.environ.get("W5_ACTION_RATE_W", "-0.28"))
    if "smoothness" in cfg.rewards:
        cfg.rewards["smoothness"].weight = float(os.environ.get("W5_SMOOTHNESS_W", "-0.14"))

    # 2. Balanced self-clearance & wide stance (curb stability under 200 N shoves)
    min_ipsilateral = float(os.environ.get("W5_MIN_IPSILATERAL", "0.28"))
    min_lateral = float(os.environ.get("W5_MIN_LATERAL", "0.20"))
    clearance_w = float(os.environ.get("W5_CLEARANCE_W", "-600.0"))
    if "self_clearance" in cfg.rewards:
        cfg.rewards["self_clearance"].weight = clearance_w
        cfg.rewards["self_clearance"].params = {
            **cfg.rewards["self_clearance"].params,
            "min_ipsilateral": min_ipsilateral,
            "min_lateral": min_lateral,
        }

    # 3. Standing pose symmetry (< 6.0° official pass limit) & chassis roll leveling
    stand_pose_w = float(os.environ.get("W5_STAND_POSE_W", "-10.0"))
    stand_cmd_thresh = float(os.environ.get("W5_STAND_CMD_THRESH", "0.01"))
    if "stand_still" in cfg.rewards:
        cfg.rewards["stand_still"].weight = stand_pose_w
        cfg.rewards["stand_still"].params = {
            **cfg.rewards["stand_still"].params,
            "command_threshold": stand_cmd_thresh,
            "velocity_threshold": 0.05,
        }
    if "joint_pos_penalty" in cfg.rewards:
        jp = cfg.rewards["joint_pos_penalty"]
        curr = jp.params
        while isinstance(curr, dict):
            if "command_threshold" in curr:
                curr["command_threshold"] = stand_cmd_thresh
            if "velocity_threshold" in curr:
                curr["velocity_threshold"] = 0.05
            if "inner_params" in curr and isinstance(curr["inner_params"], dict):
                curr = curr["inner_params"]
            else:
                break

    flat_ori_w = float(os.environ.get("W5_FLAT_ORI_W", "-3.5"))
    if "flat_orientation" in cfg.rewards:
        cfg.rewards["flat_orientation"].weight = flat_ori_w

    # 4. In-place yaw deadband elimination (< 0.3 rad/s) & controllability
    yaw_w = float(os.environ.get("W5_YAW_W", "4.0"))
    if "relative_yaw" in cfg.rewards:
        cfg.rewards["relative_yaw"].weight = yaw_w
        cfg.rewards["relative_yaw"].params = {
            **cfg.rewards["relative_yaw"].params,
            "std_floor": float(os.environ.get("W5_YAW_STD_FLOOR", "0.02")),
            "loose_floor": float(os.environ.get("W5_YAW_LOOSE_FLOOR", "0.04")),
        }

    yaw_overshoot_w = float(os.environ.get("W5_YAW_OVERSHOOT_W", "-0.1"))
    if "yaw_overshoot" in cfg.rewards:
        cfg.rewards["yaw_overshoot"].weight = yaw_overshoot_w

    yaw_undershoot_w = float(os.environ.get("W5_YAW_UNDERSHOOT_W", "0.0"))
    if yaw_undershoot_w != 0.0:
        cfg.rewards["yaw_undershoot"] = RewardTermCfg(
            func=pa.yaw_undershoot_penalty,
            weight=yaw_undershoot_w,
            params={
                "command_name": "twist",
                "min_ratio": float(os.environ.get("W5_YAW_UNDERSHOOT_RATIO", "0.85")),
                "min_cmd": float(os.environ.get("W5_YAW_UNDERSHOOT_MIN_CMD", "0.01")),
            },
        )

    speed_ret_w = float(os.environ.get("W5_SPEED_RETENTION_W", "0.0"))
    if speed_ret_w != 0.0:
        cfg.rewards["speed_retention_in_turns"] = RewardTermCfg(
            func=pa.speed_retention_in_turns,
            weight=speed_ret_w,
            params={
                "command_name": "twist",
                "min_yaw_cmd": 0.05,
                "min_retention_ratio": float(os.environ.get("W5_MIN_RETENTION_RATIO", "0.78")),
                "decay_rate": float(os.environ.get("W5_RETENTION_DECAY", "0.45")),
            },
        )

    rel_yaw_ip = float(os.environ.get("W5_REL_YAW_IN_PLACE", "0.0"))
    if rel_yaw_ip > 0.0:
        twist = cfg.commands["twist"]
        twist.rel_yaw_in_place_envs = rel_yaw_ip
        twist.yaw_in_place_range = (0.015, 1.5)
        twist.yaw_in_place_crawl_frac = float(os.environ.get("W5_YAW_IN_PLACE_CRAWL_FRAC", "0.0"))

    inplace_drift_w = float(os.environ.get("W5_INPLACE_DRIFT_W", "0.0"))
    if inplace_drift_w != 0.0:
        cfg.rewards["inplace_linear_drift"] = RewardTermCfg(
            func=pa.inplace_linear_drift_penalty,
            weight=inplace_drift_w,
            params={"command_name": "twist"},
        )

    # 5. Cost of Transport (CoT) reduction
    cot_w = float(os.environ.get("W5_COT_W", "-0.20"))
    if "cost_of_transport" in cfg.rewards:
        cfg.rewards["cost_of_transport"].weight = cot_w

    # 6. Terrain exposure: conquer 27 falls on 10 cm blocks and curb ladder
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        tg = cfg.scene.terrain.terrain_generator
        max_init_t = int(os.environ.get("W5_MAX_INIT_TERRAIN", "9"))
        cfg.scene.terrain.max_init_terrain_level = min(max_init_t, tg.num_rows - 1)
        b_prop = float(os.environ.get("W5_BLOCKS_PROP", "0"))
        c_prop = float(os.environ.get("W5_CURBS_PROP", "0"))
        if b_prop > 0 and "blocks" in tg.sub_terrains:
            tg.sub_terrains["blocks"].proportion = b_prop
        if c_prop > 0:
            if "curbs_down" in tg.sub_terrains:
                tg.sub_terrains["curbs_down"].proportion = c_prop / 2.0
            if "curbs_up" in tg.sub_terrains:
                tg.sub_terrains["curbs_up"].proportion = c_prop / 2.0
        s_prop = float(os.environ.get("W5_STAIRS_PROP", "0"))
        if s_prop > 0:
            if "stairs_up" in tg.sub_terrains:
                tg.sub_terrains["stairs_up"].proportion = s_prop / 2.0
            if "stairs_down" in tg.sub_terrains:
                tg.sub_terrains["stairs_down"].proportion = s_prop / 2.0

    # 7. Speed tracking linearity: eliminate 0.4 m/s droop at cmd 6.0 m/s
    under_speed_w = float(os.environ.get("W5_UNDER_SPEED_W", "-6.0"))
    if "under_speed" in cfg.rewards:
        cfg.rewards["under_speed"].weight = under_speed_w
        cfg.rewards["under_speed"].params = {
            **cfg.rewards["under_speed"].params,
            "v_from": float(os.environ.get("W5_UNDER_SPEED_VFROM", "5.2")),
        }
    if "directional_progress" in cfg.rewards:
        cfg.rewards["directional_progress"].params = {
            **cfg.rewards["directional_progress"].params,
            "max_progress_rate": float(os.environ.get("XT_SPEED_MAX", "7.0")),
        }
    atcap_envs = float(os.environ.get("W5_ATCAP_ENVS", "0.0"))
    if atcap_envs > 0:
        cfg.commands["twist"].rel_atcap_envs = atcap_envs

    # 8. Swing clearance on non-flat terrain (curbs/blocks foot elevation over 10-12 cm lips)
    swing_clearance_w = float(os.environ.get("W5_SWING_CLEARANCE_W", "0.0"))
    if swing_clearance_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
        cfg.rewards["swing_clearance"] = RewardTermCfg(
            func=s6.swing_clearance,
            weight=swing_clearance_w,
            params={
                "command_name": "twist",
                "target": float(os.environ.get("W5_SWING_TARGET", "0.065")),
                "asset_cfg": _S6_WHEEL_BODIES,
            },
        )

    # 9. Linear forward velocity tracking boost
    track_lin_w = float(os.environ.get("W5_TRACK_LIN_W", "0.0"))
    if track_lin_w > 0.0:
        t = cfg.rewards.get("track_lin_vel_x_lin")
        if t is not None:
            t.weight = track_lin_w
            t.params = {**t.params, "scale": float(os.environ.get("XT_SPEED_MAX", "6.5"))}

    # 10. Roll/pitch stabilization under lateral shoves (anti-rollover on curbs/blocks)
    ang_vel_xy_w = float(os.environ.get("W5_ANG_VEL_XY_W", "0.0"))
    if ang_vel_xy_w != 0.0 and "ang_vel_xy" in cfg.rewards:
        cfg.rewards["ang_vel_xy"].weight = ang_vel_xy_w

    # 11. Relax hip abduction penalty to allow wide stance against 200 N shoves
    hip_dev_w = float(os.environ.get("W5_HIP_DEV_W", "0.0"))
    if hip_dev_w != 0.0 and "joint_deviation_hip" in cfg.rewards:
        cfg.rewards["joint_deviation_hip"].weight = hip_dev_w

    # 12. Calf motor speed hinge protection (penalizes |qdot| > onset * 9.52 rad/s)
    calf_speed_hinge_w = float(os.environ.get("W5_CALF_SPEED_HINGE_W", "0.0"))
    if calf_speed_hinge_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import s7_rewards as s7_r
        cfg.rewards["calf_speed_hinge"] = RewardTermCfg(
            func=s7_r.calf_speed_hinge,
            weight=calf_speed_hinge_w,
            params={
                "onset": float(os.environ.get("W5_CALF_SPEED_ONSET", "0.80")),
                # reference no-load speed: 9.52 (repo) by default; 12.15 = motor model v3 (docs/MOTOR_MODEL_V3.md)
                "w_nl": float(os.environ.get("W5_CALF_SPEED_WNL", "9.52")),
            },
        )

    # 13. Thigh stride drive tuning (promote thigh motion across all thighs)
    if "thigh_stride" in cfg.rewards:
        thigh_w = float(os.environ.get("W3_THIGH_W", "0.0"))
        if thigh_w != 0.0:
            cfg.rewards["thigh_stride"].weight = thigh_w
        thigh_vfrom = float(os.environ.get("W5_THIGH_VFROM", "4.8"))
        use_all_thighs = os.environ.get("W5_THIGH_ALL_JOINTS", "1") == "1"
        thigh_cfg = SceneEntityCfg("robot", joint_names=(".*_thigh_joint",)) if use_all_thighs else SceneEntityCfg("robot", joint_names=("RL_thigh_joint", "RR_thigh_joint"))
        cfg.rewards["thigh_stride"].params = {
            **cfg.rewards["thigh_stride"].params,
            "v_from": thigh_vfrom,
            "min_rear_speed": float(os.environ.get("W5_THIGH_MIN_SPEED", "2.5")),
            "max_rear_speed": 14.0,
            "thigh_cfg": thigh_cfg,
        }

    # 14. Heading integral window (suppresses open-loop yaw drift during straight dashes)
    hdg_int_w = float(os.environ.get("W5_HDG_INT_W", "0.0"))
    if hdg_int_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
        cfg.rewards["heading_integral"] = RewardTermCfg(
            func=s6.heading_integral_window,
            weight=hdg_int_w,
            params={
                "command_name": "twist",
                "tau_s": float(os.environ.get("W5_HDG_INT_TAU", "5.0")),
                "lat_acc_max": 6.0,
            },
        )

    # 15. Lateral drift at speed penalty boost
    lat_drift_w = float(os.environ.get("W5_LAT_DRIFT_W", "0.0"))
    if lat_drift_w != 0.0 and "lateral_drift_at_speed" in cfg.rewards:
        cfg.rewards["lateral_drift_at_speed"].weight = lat_drift_w

    # 16. Yaw rate penalty during straight forward locomotion
    yaw_rate_straight_w = float(os.environ.get("W5_YAW_RATE_STRAIGHT_W", "0.0"))
    if yaw_rate_straight_w != 0.0:
        cfg.rewards["yaw_rate_straight"] = RewardTermCfg(
            func=pa.yaw_rate_straight_l1,
            weight=yaw_rate_straight_w,
            params={"command_name": "twist", "vx_min": 0.3},
        )

    # 17. Yaw drift window penalty (penalizes accumulated heading change in forward lane)
    yaw_drift_win_w = float(os.environ.get("W5_YAW_DRIFT_WIN_W", "0.0"))
    if yaw_drift_win_w != 0.0:
        cfg.rewards["yaw_drift_window"] = RewardTermCfg(
            func=pa.yaw_drift_window_l1,
            weight=yaw_drift_win_w,
            params={
                "command_name": "twist",
                "window_s": float(os.environ.get("W5_YAW_DRIFT_WIN_S", "3.0")),
                "vx_min": 0.3,
            },
        )

    # 18. Quadruped stair stuck limb lift reflex & anti-burnout
    stair_reflex_w = float(os.environ.get("W5_STAIR_REFLEX_W", "0.0"))
    if stair_reflex_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
        cfg.rewards["stair_stuck_reflex"] = RewardTermCfg(
            func=s6.stair_stuck_limb_lift_reflex,
            weight=stair_reflex_w,
            params={
                "command_name": "twist",
                "pitch_incline_thresh": float(os.environ.get("W5_STAIR_PITCH_THRESH", "-0.08")),
                "stalled_vx_thresh": float(os.environ.get("W5_STAIR_STALL_VX", "0.25")),
            },
        )

    stair_burnout_w = float(os.environ.get("W5_STAIR_BURNOUT_W", "0.0"))
    if stair_burnout_w != 0.0:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
        cfg.rewards["stair_wheel_burnout"] = RewardTermCfg(
            func=s6.stair_stuck_wheel_burnout_penalty,
            weight=stair_burnout_w,
            params={
                "command_name": "twist",
                "pitch_incline_thresh": float(os.environ.get("W5_STAIR_PITCH_THRESH", "-0.08")),
                "stalled_vx_thresh": float(os.environ.get("W5_STAIR_STALL_VX", "0.25")),
            },
        )

    return cfg


# ======================================================================
# Hardware / wave-2 overrides, applied by env var to any Plan-A env (the P2E chain stages and wave 1).
# Every knob defaults to "leave the stage as it is", so registering a task through this is a no-op
# unless the launcher sets the variable. Env cfgs are built at import, so each training process
# (one chain stage) sees the values its launcher exported.
#   XT_HW_WHEEL_CLIP   ""  | float   wheel velocity target clip (+-), e.g. 40
#   XT_HW_LEG_CLIP     "0" | "1" | "thigh"   leg position targets clipped to the joint ranges (all / thigh only)
#   XT_HW_THIGH_DRIVE  float  rear-thigh sweep-speed reward weight (0 off); XT_HW_STRIDE_FADE 1: fade mimic + leg regularisers at dash cmds
#   XT_HW_SELFCOL      off | soft | term   robot-robot contact + penalties; term adds > 50 N termination
#   XT_HW_SELFCOL_TERM_ITER  100     iteration (of this stage) from which the termination is active
#   XT_HW_TERM_ITER_MIN 100 (floor for the above in term mode), XT_HW_TERM_PENALTY -100 (0 = none),
#   XT_HW_RELYAW weight of the |cmd|-scaled yaw kernel (0 = off); both also settable live in logs/hw_override.env
#   XT_HW_TERRAIN      keep | min | flat   (file logs/hw_terrain_override overrides it) min: hard tiles (blocks / curbs / slopes) get
#                      XT_HW_HARD_SHARE (0.2) of the spawns and difficulty is capped at
#                      XT_HW_TERRAIN_MAXDIFF (0.67 = 10 cm blocks on P2C); flat: no hard tiles, gentle rows only
#   XT_HW_MOTOR_DR     keep | off | sym    off removes the derate event; sym = +-5 % on strength and speed
# ======================================================================
_HW_HARD_TILES = ("blocks", "curbs_down", "curbs_up", "slope_up", "slope_down", "slope", "slope_inv", "stairs")


_HW_OVERRIDE_SEEN: set = set()


def _hw_terrain_mode() -> str:
    """Terrain mode for this stage. A file <repo>/logs/hw_terrain_override (or $XT_HW_OVERRIDE_DIR/...)
    containing keep | min | flat wins over XT_HW_TERRAIN, so a chain that is already running (its stage
    table is fixed at launch) can be switched from a shell: each stage is a fresh process and reads the
    file when it starts. Remove the file to go back to the launcher's value."""
    mode = os.environ.get("XT_HW_TERRAIN", "keep")
    d = os.environ.get("XT_HW_OVERRIDE_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            *([os.pardir] * 6), "logs")
    f = os.path.join(d, "hw_terrain_override")
    try:
        with open(f) as fh:
            v = fh.read().strip()
        if v in ("keep", "min", "flat"):
            if (mode, v) not in _HW_OVERRIDE_SEEN:   # every registered task builds its cfg at import
                _HW_OVERRIDE_SEEN.add((mode, v))
                print(f"[hw_overrides] terrain override file {os.path.normpath(f)}: {mode} -> {v}", flush=True)
            mode = v
    except OSError:
        pass
    return mode


def _hw_terrain(cfg: ManagerBasedRlEnvCfg, mode: str) -> None:
    import copy

    gen = cfg.scene.terrain.terrain_generator
    if gen is None or not gen.sub_terrains:
        return
    gen = copy.deepcopy(gen)
    hard_share = 0.0 if mode == "flat" else float(os.environ.get("XT_HW_HARD_SHARE", "0.2"))
    maxdiff = float(os.environ.get("XT_HW_TERRAIN_MAXDIFF", "0.3" if mode == "flat" else "0.67"))
    hard = {k: v for k, v in gen.sub_terrains.items() if k in _HW_HARD_TILES}
    soft = {k: v for k, v in gen.sub_terrains.items() if k not in _HW_HARD_TILES}
    if not soft:
        return
    hsum = sum(v.proportion for v in hard.values())
    ssum = sum(v.proportion for v in soft.values())
    hard_share = min(hard_share, hsum / (hsum + ssum))   # only ever lowers a stage's hard share
    for v in soft.values():
        v.proportion = v.proportion / ssum * (1.0 - hard_share)
    for v in hard.values():
        # keep a sliver so curriculum columns never see zero spawns
        v.proportion = max(v.proportion / hsum * hard_share, 1e-3) if hsum > 0 else 1e-3
    lo, hi = gen.difficulty_range
    gen.difficulty_range = (lo, min(hi, maxdiff))
    cfg.scene.terrain.terrain_generator = gen


_HW_LIVE_KEYS = ("XT_HW_TERM_PENALTY", "XT_HW_RELYAW")


def _hw_live_env() -> None:
    """KEY=VALUE lines in <repo>/logs/hw_override.env (or $XT_HW_OVERRIDE_DIR) set the whitelisted knobs
    above for the stage that is starting, so a chain that is already running can be tuned from a shell."""
    d = os.environ.get("XT_HW_OVERRIDE_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            *([os.pardir] * 6), "logs")
    try:
        with open(os.path.join(d, "hw_override.env")) as fh:
            for line in fh:
                k, _, v = line.strip().partition("=")
                if k in _HW_LIVE_KEYS and v and os.environ.get(k) != v:
                    os.environ[k] = v
                    if (k, v) not in _HW_OVERRIDE_SEEN:
                        _HW_OVERRIDE_SEEN.add((k, v))
                        print(f"[hw_overrides] override file: {k}={v}", flush=True)
    except OSError:
        pass


def hw_overrides(cfg: ManagerBasedRlEnvCfg, play: bool = False, clips: bool = True,
                 selfcol: bool = True, v4_stage: str | None = None) -> ManagerBasedRlEnvCfg:
    _hw_live_env()
    R = RewardTermCfg
    if clips:
        wc = os.environ.get("XT_HW_WHEEL_CLIP", "").strip()
        legc = os.environ.get("XT_HW_LEG_CLIP", "0")   # 0 | 1 (hip, thigh, calf) | thigh (thigh only)
        for name, act in cfg.actions.items():
            if name.startswith("Vel_") and wc:
                act.clip = {".*_wheel_joint": (-float(wc), float(wc))}
            elif name.startswith("Pos_") and legc == "soft":
                mg = float(os.environ.get("XT_HW_CLIP_MARGIN", "0.25"))
                act.clip = {k: (WAVE1_JOINT_RANGES[k][0] - mg, WAVE1_JOINT_RANGES[k][1] + mg)
                            for k in (".*_thigh_joint", ".*_calf_joint")}
                # XT_HW_CALF_FOLD_MIN (2026-11-26, docs/V5_ISSUES.md 9b): the calf's fold-side target limit. The calf's
                # collision capsule 3 reaches its own hip only past -2.88 rad (MuJoCo distance scan, every hip / thigh
                # angle); the 0.25 margin let targets reach -3.05, and impacts on blocks drove the knee into the hip
                # (35 of the P2DMid benchmark's 45 self-contact runs included calf3 <-> hip). -2.75 keeps it out.
                cfm = os.environ.get("XT_HW_CALF_FOLD_MIN", "").strip()
                if cfm:
                    lo, hi = act.clip[".*_calf_joint"]
                    act.clip[".*_calf_joint"] = (max(lo, float(cfm)), hi)
            elif name.startswith("Pos_") and legc in ("thigh_calf", "calf_thigh", "tc"):
                act.clip = {
                    ".*_thigh_joint": WAVE1_JOINT_RANGES[".*_thigh_joint"],
                    ".*_calf_joint": WAVE1_JOINT_RANGES[".*_calf_joint"],
                }
            elif name.startswith("Pos_") and legc == "1":
                act.clip = dict(WAVE1_JOINT_RANGES)
            elif name.startswith("Pos_") and legc == "thigh":
                act.clip = {".*_thigh_joint": WAVE1_JOINT_RANGES[".*_thigh_joint"]}
        if legc == "soft" and not play:
            from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hws
            from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as _s6s
            for key, func, env_w, params in (
                    ("target_beyond_range", _hws.target_beyond_range, "XT_HW_SOFTLIM_W", {}),
                    ("thermal_overload", _hws.thermal_overload, "XT_HW_THERMAL_W", {"onset": 0.5}),
                    ("over_no_load", _s6s.over_no_load_speed, "XT_HW_OVERNL_W", {"onset": 0.90}),
                    ("joint_pos_soft_limit", _hws.joint_pos_soft_limit, "XT_HW_POSLIM_W", {"soft": 0.9}),
                    ("joint_stop_hit", _hws.joint_stop_hit, "XT_HW_STOPHIT_W", {"soft": float(os.environ.get("XT_HW_STOPHIT_SOFT", "0.95"))}),
                    ("stance_width", _hws.stance_width, "XT_HW_STANCE_W", {"command_name": "twist"})):
                w = float(os.environ.get(env_w, "0") or 0)
                if w != 0.0:
                    cfg.rewards[key] = R(func=func, weight=w, params=params)
        if wc and "trot_roll_mimic" in cfg.rewards:
            # the reference plans for the soft wheel limit (40), not the outer safety bound (45)
            cfg.rewards["trot_roll_mimic"].params = {**cfg.rewards["trot_roll_mimic"].params,
                                                     "wheel_speed_limit": min(float(wc), 40.0) if legc == "soft" else float(wc)}
    sc = os.environ.get("XT_HW_SELFCOL", "off")
    if selfcol and sc in ("soft", "term"):
        term_iter = int(os.environ.get("XT_HW_SELFCOL_TERM_ITER", "100"))
        if sc == "term":
            # The > 50 N termination starts after a grace period in EVERY stage (default 100 iterations,
            # as wave 1): a warm-started policy meets obstacles / pushes with contacts it has not unlearned,
            # and from iteration 0 nearly every episode ends (P2DMid, hw_legs: 94 % of episodes, terrain
            # level stuck at 0.1, speed cap never promoted). Overrides the chain table's per-stage 0.
            term_iter = max(term_iter, int(os.environ.get("XT_HW_TERM_ITER_MIN", "100")))
        _s6_self_collision(cfg, terminate=False)
        cfg.rewards["self_proximity"] = R(func=s6.self_proximity_penalty,
                                          weight=float(os.environ.get("XT_HW_SELFPROX_W", "-1.0")), params={
            "steps_per_iter": STEPS_PER_ITER, "ramp_from": 0.5, "ramp_to": 1.0, "ramp_iters": max(term_iter, 1)})
        if sc == "term" and not play:
            cfg.terminations["self_collision"] = TerminationTermCfg(
                func=pa.self_collision_impact_after,
                params={"sensor_name": "self_collision", "force_threshold": 50.0,
                        "start_iter": term_iter, "steps_per_iter": STEPS_PER_ITER})
        # A termination with no cost is nearly free when the per-step reward is small, so nothing steers
        # away from contact (the chain's stages have none; Scratch-6 had -500, wave 1 -200 and reached 0
        # self-collisions). A healthy chain stage returns ~45 per episode (eval-cluster P2C: 44.5), the same scale
        # as wave 1, so wave 1's -200 transfers; -100 is the from-scratch hedge (a collapsed stage shows ~1-9,
        # which is where the first calibration, -40, came from). Also prices falls. 0 disables.
        pen = float(os.environ.get("XT_HW_TERM_PENALTY", "-100"))
        if sc == "term" and not play and pen != 0 and "termination" not in cfg.rewards:
            cfg.rewards["termination"] = R(func=mjlab_mdp.is_terminated, weight=pen, params={})
    # thigh motion promotion (stride speed comes from the thigh sweep: wheels give 40 x 0.086 = 3.44 m/s)
    #   XT_HW_THIGH_DRIVE  weight of the rear-thigh sweep-speed reward (flat ground, cmd > 5.2); 0 = off
    #   XT_HW_STRIDE_FADE  1: mimic / leg regularisers fade out between cmd 5.0 and 5.8
    tdw = float(os.environ.get("XT_HW_THIGH_DRIVE", "0") or 0)
    if tdw > 0 and not play:
        from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2
        cfg.rewards["thigh_stride"] = R(func=w2.flat_thigh_stride_drive, weight=tdw, params={
            "command_name": "twist", "tol": S6_FLAT_TOL,
            "v_from": float(os.environ.get("XT_HW_THIGH_VFROM", "5.2"))})
    if os.environ.get("XT_HW_STRIDE_FADE", "0") == "1":
        _fade_stride_limiters(cfg)
    ryw = float(os.environ.get("XT_HW_RELYAW", "0") or 0)
    if ryw > 0 and not play and "relative_yaw" not in cfg.rewards:
        from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2
        cfg.rewards["relative_yaw"] = R(func=w2.relative_yaw_tracking, weight=ryw,
                                        params={"command_name": "twist"})
    tm = _hw_terrain_mode()
    if tm in ("min", "flat"):
        _hw_terrain(cfg, tm)
    md = os.environ.get("XT_HW_MOTOR_DR", "keep")
    if md == "off":
        cfg.events.pop("actuator_dr", None)
    elif md == "sym":
        cfg.events["actuator_dr"] = EventTermCfg(mode="reset", func=s6.actuator_dr, params={
            "leg_strength": (0.95, 1.05), "leg_speed": (0.95, 1.05),
            "wheel_strength": (0.95, 1.05), "wheel_speed": (0.95, 1.05)})
    # realism (v3 from-scratch chain): XT_MOTOR_CURVE=hardware (motor model v3 + battery sag + actuator DR at
    # XT_HW_WIDTH), XT_EVAL_CONTACTS=1 (eval wheel contacts), XT_ECOT_W / XT_INFEASIBLE_W. No-op when unset.
    if not play:
        _apply_motor_curve(cfg)
    # XT_HW_CONTROL=<scale>: the w11 / w12 controllability terms (yaw undershoot, speed retention in turns, relative
    # yaw, heading integral, lateral drift, straight-line yaw rate, yaw drift window) at scale x w12's tuned weights,
    # plus a 15 % yaw-in-place lane. 0 / unset = off. The v3 chain sets 0.5 at P2B and 1.0 from P2C.
    ctl = float(os.environ.get("XT_HW_CONTROL", "0") or 0)
    if ctl > 0.0 and not play:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as _s6c
        from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as _w2c
        cfg.rewards["relative_yaw"] = R(func=_w2c.relative_yaw_tracking, weight=5.0 * ctl,
                                        params={"command_name": "twist", "std_floor": 0.02, "loose_floor": 0.04})
        cfg.rewards["yaw_undershoot"] = R(func=pa.yaw_undershoot_penalty, weight=-10.0 * ctl,
                                          params={"command_name": "twist", "min_ratio": 0.85, "min_cmd": 0.01})
        cfg.rewards["speed_retention_in_turns"] = R(func=pa.speed_retention_in_turns, weight=4.0 * ctl, params={
            "command_name": "twist", "min_yaw_cmd": 0.05, "min_retention_ratio": 0.78, "decay_rate": 0.45})
        cfg.rewards["heading_integral"] = R(func=_s6c.heading_integral_window, weight=-2.5 * ctl,
                                            params={"command_name": "twist", "tau_s": 5.0, "lat_acc_max": 6.0})
        cfg.rewards["lateral_drift_at_speed"] = R(func=pa.lateral_drift_at_speed_penalty, weight=-2.0 * ctl,
                                                  params={"command_name": "twist"})
        cfg.rewards["yaw_rate_straight"] = R(func=pa.yaw_rate_straight_l1, weight=-2.0 * ctl,
                                             params={"command_name": "twist", "vx_min": 0.3})
        cfg.rewards["yaw_drift_window"] = R(func=pa.yaw_drift_window_l1, weight=-2.5 * ctl,
                                            params={"command_name": "twist", "window_s": 3.0, "vx_min": 0.3})
        # speed tracking (the chain's weights are the legacy chain's weak ones: track_lin 0.3, no under-speed hinge; w12
        # needed a fine-tune for them): linear tracker boosted, plus a symmetric forward-speed band. Same scale as the
        # control terms (0.5 at P2B, 1.0 from P2C).
        _tl = cfg.rewards.get("track_lin_vel_x_lin")
        if _tl is not None:
            _tl.weight = max(float(_tl.weight), 3.0 * ctl)
            _tl.params = {**_tl.params, "scale": float(os.environ.get("XT_SPEED_MAX", "6.5"))}
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hwt
        cfg.rewards["forward_speed_band"] = R(func=_hwt.forward_speed_band, weight=-4.0 * ctl,
                                              params={"command_name": "twist", "tol": 0.15, "scale": 0.5})
        twist = cfg.commands["twist"]
        twist.yaw_in_place_range = (0.015, 1.5)
        twist.yaw_in_place_crawl_frac = 0.20
        # --- graded-metric terms (docs/legacy/FINETUNE_LOOP_2026-11-16.md section 3: no flat falls > self-collisions >
        # total falls > controllability C > speed, plus deployability D). Values = the w12 / wave-5 recipe that produced
        # the saved references (scripts/v3/launch_w12_realism.sh, dhav1w_plan_a_wave5_env_cfg defaults); the legacy chain
        # never had them, which is why every chain policy needed those fine-tune waves. Blended in with the control scale
        # (0.5 at P2B, 1.0 from P2C). Stride fade (P2DMid / P2E) still halves leg penalties at dash commands on flat.
        sc = min(ctl, 1.0)
        bl = lambda old, new, f=sc: float(old) + (float(new) - float(old)) * f
        # Terms that constrain the leg stroke (the speed source above 3.44 m/s) or take samples from the speed lanes:
        # action rate / smoothness, self-clearance gaps, the in-place-yaw share. The w12 values were tuned on a policy
        # already at ~5.9 m/s; applied while speed is still being built they risk the 5.56 plateau (FINETUNE_LOOP 4b).
        # Mode "ramp" brings them in by stage (P2B 0.15, P2C 0.35, P2DMid 0.65, P2E 1.0, read from the stage's speed
        # curriculum start); mode "full" applies them at the control scale. Mode: XT_HW_GRADE or the file
        # <repo>/logs/hw_grade_mode (A/B on 2026-11-20: eval-cluster full, a6g ramp). The other terms (standing pose,
        # orientation, swing clearance, tracking) do not fight speed and are always at the control scale.
        _gm = os.environ.get("XT_HW_GRADE", "").strip()
        if not _gm:
            _gf = os.path.join(os.environ.get("XT_HW_OVERRIDE_DIR") or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), *([".."] * 6), "logs"), "hw_grade_mode")
            _gm = open(_gf).read().strip() if os.path.isfile(_gf) else "full"
        _xs = round(float(cfg.curriculum["speed_levels"].params.get("x_start", 0.0)), 1) if "speed_levels" in cfg.curriculum else 0.0
        sf = sc * ({4.2: 0.15, 4.5: 0.35, 4.7: 0.65, 5.5: 1.0}.get(_xs, 1.0) if _gm == "ramp" else 1.0)
        print(f"[hw_overrides] graded terms: mode={_gm} control={sc:g} stroke-limiting scale={sf:.2f}")
        twist.rel_yaw_in_place_envs = bl(0.0, 0.40, sf)                   # w12 W5_REL_YAW_IN_PLACE (in-place C)
        for k, w, f in (("action_rate", -0.28, sf), ("smoothness", -0.14, sf),   # D: leg action rate
                        ("flat_orientation", -3.5, sc), ("ang_vel_xy", -0.10, sc),  # falls under shoves / curbs
                        ("stand_still", -10.0, sc)):                               # standing pose < 6 deg per joint
            if k in cfg.rewards and float(cfg.rewards[k].weight) > w:
                cfg.rewards[k].weight = bl(cfg.rewards[k].weight, w, f)
        if "self_clearance" in cfg.rewards:                                # self-collision rollouts (main metric)
            r_ = cfg.rewards["self_clearance"]
            r_.weight = bl(r_.weight, -600.0, sf)
            r_.params = {**r_.params, "min_ipsilateral": bl(0.22, 0.28, sf), "min_lateral": bl(0.10, 0.20, sf)}
        if sc >= 1.0:
            from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as _s6g
            from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as _w2g
            # blocks / curbs falls: wheel lift over 10-12 cm lips (rough-terrain gated inside the term)
            cfg.rewards["swing_clearance"] = R(func=_s6g.swing_clearance, weight=-2.5,
                                               params={"command_name": "twist", "target": 0.075, "asset_cfg": _S6_WHEEL_BODIES})
            # high-speed droop (flat-gated, turn-relaxed)
            cfg.rewards["under_speed"] = R(func=_w2g.under_speed, weight=-12.0,
                                           params={"command_name": "twist", "v_from": 4.8})
    # XT_HW_CRITIC_PRIV=1: critic also sees the hardware state (battery, motor params, thermal) and the drift state
    # (heading error, lateral offset since the last command change); needs XT_MOTOR_CURVE=hardware.
    # XT_HW_GYRO_BIAS=1: the actor's gyro input carries this episode's constant bias (mdp/hw.py), same width.
    if os.environ.get("XT_MOTOR_CURVE", "") == "hardware":
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hwo
        if os.environ.get("XT_HW_CRITIC_PRIV", "0") == "1" and "critic" in cfg.observations:
            for k, f in (("hw_privileged", _hwo.hw_privileged), ("drift_state", _hwo.drift_state)):
                cfg.observations["critic"].terms[k] = ObservationTermCfg(func=f, clip=(-100.0, 100.0))
            from xterra_loco.mjlab.tasks.velocity.mdp import observations as _xoc
            crit = cfg.observations["critic"].terms
            crit["actuation"] = ObservationTermCfg(func=_hwo.actuation_privileged)
            crit["physics"] = ObservationTermCfg(func=_hwo.physics_privileged, clip=(-100.0, 100.0))
            crit["payload"] = ObservationTermCfg(func=_xoc.payload_system_privileged)
            # longer critic horizon: 5 frames (0.1 s) of the fast-changing dynamic terms
            hl = int(os.environ.get("XT_CRITIC_HIST", "5"))
            for k in ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_vel", "actions",
                      "foot_contact_forces", "actuation", "physics", "drift_state"):
                if k in crit and hl > 1:
                    crit[k].history_length = hl
                    crit[k].flatten_history_dim = True
            # raw accelerometer (specific force): the robot has it, but the deploy runtime does not feed it to the
            # actor, so it goes to the critic only
            cfg.observations["critic"].terms["imu_lin_acc"] = ObservationTermCfg(
                func=mjlab_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_acc"}, scale=0.1,
                clip=(-100.0, 100.0))
        if os.environ.get("XT_HW_GYRO_BIAS", "0") == "1" and "base_ang_vel" in cfg.observations["actor"].terms:
            g = cfg.observations["actor"].terms["base_ang_vel"]
            g.func, g.params = _hwo.gyro_biased, {"sensor_name": "robot/imu_ang_vel"}
    # XT_HW_LATENCY="<obs_max_steps>,<act_max_substeps>": sensor delay on the actor's IMU / joint terms (0..obs control
    # steps of 20 ms, 10 % hold) and command delay on every actuator (0..act physics substeps of 5 ms). "0,0" = off.
    lat = os.environ.get("XT_HW_LATENCY", "").strip()
    if lat and not play:
        import dataclasses as _dc
        o_lag, a_lag = (int(x) for x in lat.split(","))
        if o_lag > 0:
            for tn in ("joint_pos", "joint_vel", "base_ang_vel", "projected_gravity"):
                t = cfg.observations["actor"].terms.get(tn)
                if t is not None:
                    t.delay_min_lag, t.delay_max_lag, t.delay_per_env, t.delay_hold_prob = 0, o_lag, True, 0.10
        if a_lag > 0:
            robot = cfg.scene.entities["robot"]
            art = robot.articulation
            robot.articulation = _dc.replace(art, actuators=tuple(
                _dc.replace(a, delay_min_lag=0, delay_max_lag=a_lag, delay_update_period=0) for a in art.actuators))
    # XT_HW_PROMOTE_ERR=<rel err>: speed-cap promotion threshold (pooled at-cap error). With the control terms on,
    # turning commands at speed legitimately lose forward speed (speed retention >= 0.78), which kept P2B's pooled error
    # at 0.155-0.17 against its 0.15 gate (eval-cluster, 500 it stuck at 4.3) while straight-line error was ~2 %.
    pe = float(os.environ.get("XT_HW_PROMOTE_ERR", "0") or 0)
    if pe > 0 and "speed_levels" in cfg.curriculum:
        prm = cfg.curriculum["speed_levels"].params
        _de = float(os.environ.get("XT_HW_DEMOTE_ERR", "0") or 0)   # explicit demote bar; default pe + 0.2 (>= stage's own)
        cfg.curriculum["speed_levels"].params = {**prm, "promote_rel_err": pe, "demote_rel_err": (
            _de if _de > 0 else max(float(prm.get("demote_rel_err", 0.35)), pe + 0.2))}
    # XT_HW_POS_REWARD=1: per-step reward = max(sum of all shaping terms, 0) + the termination term (legged_gym's
    # only_positive_rewards, with the death penalty kept outside the clip). Chain E's P2C collapsed on both machines
    # (RUNS_V3 3.7c): shaping penalties made every step net-negative, a death cost only -4, and the cheapest death is a
    # leg-leg contact. With the clip, staying alive is never worse than 0 and dying always costs the full penalty.
    # Per-term logs stay raw. Applied at the manager class, in this process only; off = stock mjlab compute.
    # XT_HW_POS_EXEMPT=<name,name,...> (v4, docs/V4_P2F_ROBUST.md): these terms are added OUTSIDE the clip like
    # `termination`, so safety / hard-limit penalties keep their gradient in states whose shaping sum is negative (the at-cap
    # sprint lane under an unreachable cap). Unset = chain-E behaviour (termination only). The patched compute also leaves
    # env._xt_shaping_neg (shaping < 0 per env) for mdp/v4.v4_monitor.
    # XT_V8=1 (docs/V8_PLAN.md): per step = termination + r_pos * exp(c_soft * neg_soft + c_safe * neg_safe), the neg sums
    # in per-second units (Ji et al. 2022, arXiv 2202.05481; Margolis & Agrawal 2022, arXiv 2212.03238). r_pos = the
    # positive parts of all terms, neg = the negative parts (sorted by the sign of the VALUE). Never negative, so ending
    # an episode never pays, and every penalty keeps a gradient in every state. Replaces the positive-only clip, its
    # exempt set and floors, and v7's alive bonus. Term weights and thresholds are unchanged; the safety family
    # (motor / wheel limits, contact) gets the larger coefficient. Applies at every stage of a v8 launch.
    if os.environ.get("XT_V8", "0") == "1" and not play:
        import torch
        from mjlab.managers.reward_manager import RewardManager as _RM
        if not getattr(_RM, "_xt_v8_patched", False):
            # c x r_pos = a penalty unit's weight against a tracking unit (1 = the old additive sum). Recorded r_pos mean
            # is 10-11 /s: c_safe 0.08 keeps the motor / wheel limits, contacts, posture and tracking penalties at ~0.9
            # (0.1 = parity put 5-7 % of W2b / v7 steps below a factor of 0.1); the rest (soft) is at ~0.33.
            _cs = float(os.environ.get("XT_V8_C_SOFT", "0.03"))
            _ch = float(os.environ.get("XT_V8_C_SAFE", "0.08"))
            _safe = {"wheel_clearance", "calf_clearance", "self_clearance", "self_proximity", "self_collisions",
                     "torque_slew", "target_beyond_range", "wheel_target_clip", "grounded_wheel_speed",
                     "barrier_speed", "barrier_torque", "barrier_thermal", "barrier_power", "joint_pos_soft_limit",
                     "over_no_load", "infeasible_torque", "thermal_overload",
                     # the posture and tracking terms v5 - v7 kept acting on every step (outside the clip): same strength
                     "base_height", "ride_height_floor", "hip_zero", "hip_still", "launch_pitch", "v8_launch_pitch",
                     "forward_speed_band", "under_speed", "yaw_undershoot", "yaw_still",
                     "track_lin_vel_y_lin", "track_lin_vel_y"}

            def _compute_v8(self, dt):
                self._reward_buf[:] = 0.0
                pos = torch.zeros_like(self._reward_buf)
                soft = torch.zeros_like(self._reward_buf)
                safe = torch.zeros_like(self._reward_buf)
                term = torch.zeros_like(self._reward_buf)
                scale = dt if self._scale_by_dt else 1.0
                for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs, strict=False)):
                    if term_cfg.weight == 0.0:
                        self._step_reward[:, term_idx] = 0.0
                        continue
                    value = term_cfg.func(self._env, **term_cfg.params)
                    self._check_term_shape(name, value)
                    value = value * term_cfg.weight * scale
                    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    if name == "termination":
                        term += value
                    else:
                        pos += value.clamp(min=0.0)
                        if name in _safe:
                            safe += value.clamp(max=0.0)
                        else:
                            soft += value.clamp(max=0.0)
                    self._episode_sums[name] += value
                    self._step_reward[:, term_idx] = value / scale
                factor = torch.exp((_cs * soft + _ch * safe) / scale)
                self._env._xt_v8 = (factor.detach(), (pos / scale).detach(), (soft / scale).detach(), (safe / scale).detach())
                self._reward_buf += term + pos * factor
                return self._reward_buf
            _RM.compute = _compute_v8
            _RM._xt_v8_patched = True
            _RM._xt_pos_patched = True   # the positive-only clip below must not replace it
            print(f"[hw_overrides] v8 reward: pos * exp({_cs} * soft_neg/s + {_ch} * safety_neg/s) + termination; "
                  f"safety family {sorted(_safe)}")
    if os.environ.get("XT_HW_POS_REWARD", "0") == "1" and not play:
        import torch
        from mjlab.managers.reward_manager import RewardManager as _RM
        if not getattr(_RM, "_xt_pos_patched", False):
            _exempt = {"termination"} | {s.strip() for s in os.environ.get("XT_HW_POS_EXEMPT", "").split(",") if s.strip()}
            if os.environ.get("XT_V5", "0") == "1":
                # v5 (2026-11-24, docs/SIM2REAL.md 3.5): posture is a hardware requirement (the meet: knees near the ground,
                # splayed hips), so it keeps acting on the clipped (hardest) steps like the barriers do
                _exempt |= {"base_height", "hip_zero"}
            # XT_HW_POS_EXEMPT_FLOOR=<per-second rate> (v4): floor on the summed exempt terms OTHER than termination, so the
            # per-step return of a living robot is bounded below; pair it with a death penalty larger than the discounted
            # cost of living at the floor (gamma 0.99: ~100 steps x floor x dt), or dying becomes optimal again (the P2C
            # collapse mechanism). 0 / unset = no floor.
            _floor = float(os.environ.get("XT_HW_POS_EXEMPT_FLOOR", "0") or 0)
            # v7 (docs/V7_PLAN.md): (a) +alive bonus per second, outside clip and floors, so a living step is never
            # negative and ending the episode never pays; (b) speed_progress is outside both too; (c) the contact family
            # has its OWN floor: under the shared 40 it saturated on 87-100 % of contact steps (no gradient)
            _v7 = os.environ.get("XT_V7", "0") == "1" and os.environ.get("XT_V6", "1") == "1"
            _alive = float(os.environ.get("XT_V7_ALIVE", "40") or 0) if _v7 else 0.0
            _cfloor = float(os.environ.get("XT_V7_CONTACT_FLOOR", "80") or 0) if _v7 else 0.0
            # v16 J (2026-12-01): XT_V16_CONTACT_FLOOR=<per-second rate> gives the contact family its own floor without v7:
            # under the shared exempt floor (30 /s) self_clearance alone reaches -46.7 /s at wheel contact, so the bucket
            # saturated and muted yaw / speed / motor gradients together with the clearance one
            if not _v7 and float(os.environ.get("XT_V16_CONTACT_FLOOR", "0") or 0) > 0.0:
                _cfloor = float(os.environ["XT_V16_CONTACT_FLOOR"])
            _contact = ({"wheel_clearance", "calf_clearance", "self_clearance", "self_proximity", "self_collisions",
                         "self_clearance_closing", "rear_stance_back", "same_side_lateral"} if _cfloor > 0.0 else set())
            _free = {"speed_progress"} if _v7 else set()

            def _compute_pos(self, dt):
                self._reward_buf[:] = 0.0
                shaping = torch.zeros_like(self._reward_buf)
                exempt = torch.zeros_like(self._reward_buf)
                contact = torch.zeros_like(self._reward_buf)
                scale = dt if self._scale_by_dt else 1.0
                for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs, strict=False)):
                    if term_cfg.weight == 0.0:
                        self._step_reward[:, term_idx] = 0.0
                        continue
                    value = term_cfg.func(self._env, **term_cfg.params)
                    self._check_term_shape(name, value)
                    value = value * term_cfg.weight * scale
                    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    if name == "termination" or name in _free:
                        self._reward_buf += value
                    elif name in _contact:
                        contact += value
                    elif name in _exempt:
                        exempt += value
                    else:
                        shaping += value
                    self._episode_sums[name] += value
                    self._step_reward[:, term_idx] = value / scale
                self._env._xt_shaping_neg = shaping < 0.0
                if _floor > 0.0:
                    self._env._xt_exempt_floor_bind = exempt < -_floor * scale
                    exempt = exempt.clamp(min=-_floor * scale)
                if _cfloor > 0.0:
                    self._env._xt_contact_floor_bind = contact < -_cfloor * scale
                    contact = contact.clamp(min=-_cfloor * scale)
                self._reward_buf += exempt + contact + shaping.clamp(min=0.0) + _alive * scale
                return self._reward_buf
            _RM.compute = _compute_pos
            _RM._xt_pos_patched = True
            print(f"[hw_overrides] positive-only shaping reward ON; outside the clip: {sorted(_exempt)}")
            if _cfloor > 0.0 and not _v7:
                print(f"[hw_overrides] v16: contact floor {_cfloor}/s for {sorted(_contact)} (exempt floor {_floor}/s for the rest)")
            if _v7:
                print(f"[hw_overrides] v7: alive bonus {_alive}/s, contact floor {_cfloor} for {sorted(_contact)}, free {sorted(_free)}")
    # XT_HW_SLEW=<weight> (negative): leg torque-slew penalty on the thigh + calf joints (hw.torque_slew), threshold
    # XT_HW_SLEW_THR N.m/s (default 700: the D aspiration at control-step scale, see hw.torque_slew). Chain E's P2C / P2DMid / P2E probes sit at a leg-mean p99 of
    # 12.5-14k against the 11k hard cap (the bench statistic); nothing in the chain trained slew directly.
    _sw = float(os.environ.get("XT_HW_SLEW", "0") or 0)
    if _sw != 0.0 and not play:
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hws
        cfg.rewards["torque_slew"] = R(func=_hws.torque_slew, weight=_sw, params={
            "thr": float(os.environ.get("XT_HW_SLEW_THR", "700")), "scale": 700.0,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint", ".*_calf_joint"))})
        print(f"[hw_overrides] torque_slew weight {_sw:g} thr {os.environ.get('XT_HW_SLEW_THR', '700')}")
    # XT_HW_GATE=straight: the speed cap gates on the straight-line at-cap error (commands.py bandst_x) instead of the
    # pooled at-cap error. Unset = pooled (the chain-E behaviour). Pair with a straight-line XT_HW_PROMOTE_ERR.
    gt = os.environ.get("XT_HW_GATE", "").strip()
    if gt and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "gate": gt}
    # XT_HW_GRIP=<m/s^2>: lateral-acceleration cap |wz * vx| on EVERY command lane, heading-controller envs included
    grip = float(os.environ.get("XT_HW_GRIP", "0") or 0)
    if grip > 0 and "twist" in cfg.commands:
        cfg.commands["twist"].max_lat_acc = grip
        cfg.commands["twist"].clamp_heading_lat_acc = True
    # XT_HW_DEADBAND_FIX=1: the w11 yaw dead-band fix for every stage (posture terms treated |cmd| <= 0.10 as
    # "stand still" and penalised stepping for small yaw commands; thresholds -> 0.01 cmd / 0.05 velocity).
    if os.environ.get("XT_HW_DEADBAND_FIX", "0") == "1":
        for name in ("joint_pos_penalty", "stand_still"):
            r = cfg.rewards.get(name)
            curr = r.params if r is not None else None
            while isinstance(curr, dict):
                if "command_threshold" in curr:
                    curr["command_threshold"] = 0.01
                if "velocity_threshold" in curr:
                    curr["velocity_threshold"] = 0.05
                curr = curr.get("inner_params") if isinstance(curr.get("inner_params"), dict) else None
    # XT_V4=1 (v4 scratch chain, scripts/v4/chain_scratch_v4.sh): apply the v4 changes to this chain stage, scheduled by
    # stage (config/dhav1w/v4_env_cfg.apply_v4, docs/V4_P2F_ROBUST.md section 8); variant from XT_V4_VARIANT. Unset = no-op.
    if v4_stage and os.environ.get("XT_V5", "0") == "1":   # v5 scratch chain (scripts/v5/chain_scratch_v5.sh, docs/V5_PLAN.md)
        from .v5_env_cfg import apply_v5
        cfg = apply_v5(cfg, v4_stage, os.environ.get("XT_V5_VARIANT", "base"), play=play)
    elif v4_stage and os.environ.get("XT_V4", "0") == "1":
        from .v4_env_cfg import apply_v4
        cfg = apply_v4(cfg, v4_stage, os.environ.get("XT_V4_VARIANT", "base"), play=play)
    if v4_stage and os.environ.get("XT_V8", "0") == "1" and os.environ.get("XT_V8_V3EDIT", "0") == "1":
        assert os.environ.get("XT_V5", "0") == "1", "XT_V8_V3EDIT keeps the v5 environment: run with XT_V5=1"
        from .v5_env_cfg import apply_v8_v3edit
        cfg = apply_v8_v3edit(cfg)   # the reward set only
    # XT_V9=1 (docs/V9_PLAN.md 15, scripts/v3/hw_chain_scratch.sh V=9): chain E's stage + the v4-v8 changes v9 keeps
    if os.environ.get("XT_V9", "0") == "1":
        from .v9_env_cfg import apply_v9
        cfg = apply_v9(cfg, os.environ.get("XT_V9_STAGE", ""), play=play)
    # XT_HW_KEEP_SAFETY=1 (v4, opt-in): the IRRL imitation phase (plan_a.reward_phase_schedule) scales every term that is not a
    # mimic or keep_term by 1e-6, which switched the hardware penalties off during chain E's v3 / Stride imitation (monitor
    # 2026-11-19 18:12: soft_limit / thermal / tgt_range 0.0). This appends the hardware / safety terms to keep_terms.
    if os.environ.get("XT_HW_KEEP_SAFETY", "0") == "1" and "reward_phases" in cfg.curriculum:
        _safe = [k for k in ("target_beyond_range", "thermal_overload", "over_no_load", "joint_pos_soft_limit",
                             "infeasible_torque", "torque_slew", "self_collisions", "self_proximity", "termination")
                 if k in cfg.rewards]
        p = cfg.curriculum["reward_phases"].params
        cfg.curriculum["reward_phases"].params = {**p, "keep_terms": tuple(dict.fromkeys(tuple(p.get("keep_terms", ())) + tuple(_safe)))}
    return cfg
