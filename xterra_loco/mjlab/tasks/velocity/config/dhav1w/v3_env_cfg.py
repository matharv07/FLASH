"""v3 env and runner configs (docs/PLAN_V3_EXECUTION.md). Tasks:

  xTerra-Mjlab-Velocity-V3Teacher-Dhav1w   privileged teacher, PPO + Constraints-as-Terminations
  (student distillation and fine-tune tasks are added in Phase 1)

Built on the P2C env (tested terrain, payload / COM / push randomisation, split friction, SWAQ group, stride
reference), with:
* eval physics: 2 ms timestep, decimation 10, eval wheel contacts (condim 6, torsional / rolling friction,
  impratio 100), actuator latency 0-20 ms on all 16 motors (lags re-expressed in 2 ms steps)
* hardware layer (mdp/hw.py): motor curve, battery sag, strength / gains, gyro bias, grass
* a new, short reward set (about a dozen terms); hardware limits as CaT constraints (mdp/v3.py, rl/v3_ppo.py)
* a from-scratch curriculum: IRRL imitation (400 it) then relaxation (200 it), tracking-gated speed cap
  1.0 -> 6.5 m/s, competence-driven randomisation width / CaT p_max / imitation fade
* 20 s episodes, driver-like command lanes

Every number is in V3 below, not in environment variables, so a run is reproduced by its git hash.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.tasks.velocity.mdp import hw, v3
from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa
from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6

from . import apex_p2_env_cfg as p2
from .plan_a_rl_cfg import PlanAPpoCfg
from .rl_cfg import _PPO_CFG

V3 = dict(
    timestep=0.002,
    decimation=10,
    episode_s=20.0,
    actor_history=20,
    leg_lag=(1, 10),          # physics steps of 2 ms -> 2-20 ms
    wheel_lag=(0, 10),        # 0-20 ms
    speed_start=1.0,
    speed_max=6.5,
    imitation_iters=400,
    relax_iters=200,
    mimic_final=0.3,
    rewards={
        "track_lin_vel_x": 2.0,
        "track_lin_vel_x_lin": 1.0,
        "track_ang_vel_z": 1.0,
        "track_ang_vel_z_lin": 1.0,
        "track_lin_vel_y": 0.5,
        "heading_hold": -1.0,
        "electrical_cot": -0.2,
        "diagonal_support": 0.3,
        "wheel_ground_share": 0.3,
        "stand_still": -0.5,
        "smoothness": -0.02,
        "wheel_action_smoothness": -0.005,
        "base_height": -2.0,
        "flat_orientation": -1.0,
        "trot_roll_mimic": 2.0,
    },
)

_KEEP_REWARDS = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_ang_vel_z", "track_ang_vel_z_lin",
                 "track_lin_vel_y", "stand_still", "smoothness", "wheel_action_smoothness", "base_height",
                 "flat_orientation", "trot_roll_mimic")


def _physics(cfg) -> None:
    cfg.sim.mujoco.timestep = V3["timestep"]
    cfg.decimation = V3["decimation"]
    p2._s6_eval_contacts(cfg)                  # condim 6, (mu, 0.02, 0.01), impratio 100, per-wheel DR
    p2._s6_self_collision(cfg, terminate=False)  # robot-robot contact on + sensor (its reward is removed below)
    sensors = []
    for s in cfg.scene.sensors or ():
        if getattr(s, "history_length", 0) and s.history_length > 1:
            s = dataclasses.replace(s, history_length=V3["decimation"])   # histories are per physics substep
        sensors.append(s)
    cfg.scene.sensors = tuple(sensors)
    robot = cfg.scene.entities["robot"]
    acts = []
    for a in robot.articulation.actuators:
        wheel = any("wheel" in e for e in a.target_names_expr)
        lo, hi = V3["wheel_lag"] if wheel else V3["leg_lag"]
        acts.append(dataclasses.replace(a, delay_min_lag=lo, delay_max_lag=hi, delay_update_period=0))
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
    cfg.episode_length_s = V3["episode_s"]


def _legal_clips(cfg) -> None:
    """The deploy.yaml clip set that makes a policy legal (docs/TARGET_METRICS.md): thighs and calves inside
    their joint ranges, wheels +-40 rad/s, hips unclipped. Written into the action terms, so deploy.yaml
    carries them and training sees exactly what the robot will run."""
    for name, act in cfg.actions.items():
        if name.startswith("Vel_"):
            act.clip = {".*_wheel_joint": (-40.0, 40.0)}
        elif name.startswith("Pos_"):
            act.clip = {".*_thigh_joint": p2.WAVE1_JOINT_RANGES[".*_thigh_joint"],
                        ".*_calf_joint": p2.WAVE1_JOINT_RANGES[".*_calf_joint"]}
    if "trot_roll_mimic" in cfg.rewards:
        cfg.rewards["trot_roll_mimic"].params = {**cfg.rewards["trot_roll_mimic"].params, "wheel_speed_limit": 40.0}


def _observations(cfg) -> None:
    actor = cfg.observations["actor"]
    actor.history_length = V3["actor_history"]
    g = actor.terms["base_ang_vel"]
    g.func, g.params = hw.gyro_biased, {"sensor_name": "robot/imu_ang_vel"}
    T = ObservationTermCfg
    priv = {"hw_privileged": T(func=hw.hw_privileged), "drift_state": T(func=hw.drift_state)}
    # teacher: noise-free current frame + privileged physics (the SWAQ recon terms) + hardware state
    recon = cfg.observations["recon"]
    teacher_terms = {k: copy.deepcopy(v) for k, v in recon.terms.items()}
    teacher_terms.update(copy.deepcopy(priv))
    for t in teacher_terms.values():
        t.clip = (-100.0, 100.0)
    cfg.observations["teacher"] = ObservationGroupCfg(terms=teacher_terms, concatenate_terms=True,
                                                      enable_corruption=False)
    critic = cfg.observations["critic"]
    for k, v in priv.items():
        critic.terms[k] = copy.deepcopy(v)
        critic.terms[k].clip = (-100.0, 100.0)
    cfg.observations["cat"] = ObservationGroupCfg(terms={"delta": T(func=v3.cat_delta)},
                                                  concatenate_terms=True, enable_corruption=False)


def _rewards(cfg) -> None:
    R = RewardTermCfg
    kept = {k: cfg.rewards[k] for k in _KEEP_REWARDS if k in cfg.rewards}
    missing = [k for k in _KEEP_REWARDS if k not in kept]
    if missing:
        raise KeyError(f"v3: base env lacks reward terms {missing}")
    cfg.rewards.clear()
    cfg.rewards.update(kept)
    cfg.rewards["heading_hold"] = R(func=hw.heading_hold, weight=0.0, params={})
    cfg.rewards["electrical_cot"] = R(func=hw.electrical_cot, weight=0.0, params={"command_name": "twist"})
    cfg.rewards["diagonal_support"] = R(func=s6.symmetric_diagonal_gait, weight=0.0,
                                        params={"command_name": "twist", "vx_min": 3.0, "vx_full": 4.0})
    cfg.rewards["wheel_ground_share"] = R(func=v3.wheel_ground_share, weight=0.0,
                                          params={"command_name": "twist", "v_from": 3.0})
    for k, w in V3["rewards"].items():
        cfg.rewards[k].weight = w
    # Switch imitation to thigh-led stride reference (reaches up to 6.5 m/s)
    if "trot_roll_mimic" in cfg.rewards:
        old = cfg.rewards["trot_roll_mimic"]
        keep = {k: old.params[k] for k in ("command_name", "leg_cfg", "wheel_cfg", "wheel_radius", "pose_command_name") if k in old.params}
        cfg.rewards["trot_roll_mimic"] = R(
            func=s6.thigh_stride_mimic,
            weight=V3["rewards"]["trot_roll_mimic"],
            params={**keep, **p2.S6_THIGH_REF, "wheel_speed_limit": 40.0},
        )
    # tracking kernels must stay alive up to the top speed
    for name, std_max in (("track_lin_vel_x", 0.4 * V3["speed_max"]),):
        r = cfg.rewards[name]
        if "std_max" in r.params:
            r.params = {**r.params, "std_max": std_max}


def _events(cfg) -> None:
    for k in ("actuator_dr", "motor_curve"):
        cfg.events.pop(k, None)
    cfg.events["hw_reset"] = EventTermCfg(mode="reset", func=hw.hw_reset, params={})
    cfg.events["hw_step"] = EventTermCfg(mode="step", func=hw.hw_step, params={})
    cfg.events["ground_patches"] = EventTermCfg(mode="interval", interval_range_s=(2.0, 5.0),
                                                func=hw.resample_ground, params={})


def _commands_and_curricula(cfg) -> None:
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (V3["episode_s"], V3["episode_s"])
    twist.mid_switch_frac = 0.3
    twist.mid_switch_s = (4.0, 12.0)
    twist.rel_atcap_envs = 0.40
    twist.atcap_band_frac = 0.15
    twist.rel_heading_envs = 0.20
    twist.rel_standing_envs = 0.10
    twist.rel_yaw_in_place_envs = 0.10
    twist.forward_no_heading = True
    twist.yaw_in_forward_range = (-0.3, 0.3)
    twist.rel_probe_envs = 0.10
    twist.probe_abs = 0.3
    twist.ranges.lin_vel_x = (-1.0, V3["speed_start"])
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "x_start": V3["speed_start"], "x_max": V3["speed_max"], "start_iter": V3["imitation_iters"],
        "step": 0.1, "promote_rel_err": 0.25, "demote_rel_err": 0.40, "min_iters_between": 10,
    }
    cfg.curriculum["reward_phases"].params = {
        **cfg.curriculum["reward_phases"].params,
        "imitation_iters": V3["imitation_iters"], "relax_iters": V3["relax_iters"],
        "mimic_final": V3["mimic_final"], "keep_terms": (), "ramp_terms": None,
    }
    cfg.curriculum["v3_competence"] = CurriculumTermCfg(func=v3.v3_competence, params={
        "steps_per_iter": p2.STEPS_PER_ITER})
    for name, prog_max in (("directional_progress", V3["speed_max"]),):
        if name in cfg.rewards:
            cfg.rewards[name].params = {**cfg.rewards[name].params, "max_progress_rate": prog_max}


def dhav1w_v3_teacher_env_cfg(play: bool = False):
    cfg = p2.dhav1w_plan_a_p2c_env_cfg(play=play)
    _physics(cfg)
    _legal_clips(cfg)
    _observations(cfg)
    _rewards(cfg)
    if play:
        cfg.commands["twist"].ranges.lin_vel_x = (-1.5, V3["speed_max"])
        return cfg
    _events(cfg)
    _commands_and_curricula(cfg)
    return cfg


# ============================================================ runner
@dataclasses.dataclass
class V3PpoCfg(PlanAPpoCfg):
    class_name: str = "xterra_loco.mjlab.rl.v3_ppo:CaTPPO"
    cat_group: str = "cat"
    multi_critic: bool = False


def dhav1w_v3_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    base = {k: getattr(_PPO_CFG, k) for k in _PPO_CFG.__dataclass_fields__ if k != "class_name"}
    base.update(num_mini_batches=4, schedule="fixed", learning_rate=5.0e-4, entropy_coef=0.01)
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
                              "std_range": (0.1, 4.0)},
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=V3PpoCfg(**base),
        obs_groups={"actor": ("teacher",), "critic": ("critic", "recon")},
        experiment_name="mjlab/dhav1w/v3",
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=p2.STEPS_PER_ITER,
        max_iterations=6000,
        clip_actions=100.0,
    )


# ============================================================ student (stage S: DAgger distillation)
V3_STUDENT = dict(
    action_filter_hz=8.0,      # P0.1: in-network Butterworth, trained in
    num_experts=1,             # single MLP head (MoE stays an A/B arm)
    student_std=0.2,           # exploration noise while the student drives (DAgger)
    lr=1.0e-3,
)


def dhav1w_v3_student_env_cfg(play: bool = False):
    """The teacher env at full randomisation width and full CaT p_max from the first step."""
    cfg = dhav1w_v3_teacher_env_cfg(play=play)
    if not play:
        cfg.curriculum["v3_competence"].params = {**cfg.curriculum["v3_competence"].params,
                                                  "width_start": 1.0, "pmax_start": 0.25}
        # no imitation phase for the student: the teacher is the reference
        cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params,
                                                  "imitation_iters": 0, "relax_iters": 0}
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "start_iter": 0}
    return cfg


@dataclasses.dataclass
class V3DistillRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "xterra_loco.mjlab.rl.v3_distill:V3DistillRunner"
    student: dict = dataclasses.field(default_factory=dict)
    teacher: dict = dataclasses.field(default_factory=dict)


def dhav1w_v3_student_runner_cfg() -> V3DistillRunnerCfg:
    from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS

    teacher = dhav1w_v3_teacher_runner_cfg().actor
    return V3DistillRunnerCfg(
        student={
            "class_name": "xterra_loco.mjlab.rl.plan_a_model:PlanAActorModel",
            "hidden_dims": (256, 128), "activation": "elu", "obs_normalization": True,
            "term_dims": DHAV1W_TERM_DIMS, "encoder_type": "fd_mlp", "encoder_hidden_dims": (512, 256),
            "latent_dim": 64, "num_experts": V3_STUDENT["num_experts"], "gate_hidden_dims": (64, 32),
            "recon_group": None, "action_filter_hz": V3_STUDENT["action_filter_hz"], "action_filter_dt": 0.02,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": V3_STUDENT["student_std"],
                                 "std_type": "scalar"},
        },
        teacher={"class_name": "rsl_rl.models.mlp_model:MLPModel", **dataclasses.asdict(teacher)},
        algorithm={"class_name": "rsl_rl.algorithms:Distillation", "num_learning_epochs": 2,
                   "gradient_length": 15, "learning_rate": V3_STUDENT["lr"], "max_grad_norm": 1.0,
                   "loss_type": "mse"},
        obs_groups={"student": ("actor",), "teacher": ("teacher",)},
        experiment_name="mjlab/dhav1w/v3",
        logger="tensorboard",
        save_interval=25,
        num_steps_per_env=p2.STEPS_PER_ITER,
        max_iterations=1500,
        clip_actions=100.0,
    )
