"""Environment and runner of the v9 distillation: the v9 baseline's P2C task exactly as trained (all rewards, terrain, motor /
battery / thermal / sensor / ground / friction / payload randomisation), with these changes:
  * pushes from every direction (front, back, side, top, legs) instead of lateral only; same size, duration and spacing
  * command speed up to 6.5 m/s from the start (v9: training ramp 4.5 -> 5.0, deploy.yaml 6.5)
  * command mix, so the two speed experts get data (with v9's mix only 4 % of samples were straight running above 3 m/s):
    forward-only envs 40 % (v9: 20 %), 80 % of the top-speed lane straight (v9: 0 %), body pose nominal 70 % (v9: 30 %)
  * a penalty on any leg joint's real angle beyond 95 % of its range (the student learns the limits; it has no guard)
Randomisation width is set by XT_HW_WIDTH in the launcher (1.0 = full ranges; v9 trained at 0.6)."""
from __future__ import annotations

import math
import os

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.mdp import v4, v5, v10
from xterra_loco.mjlab.v9distill.guard import RANGE
from xterra_loco.mjlab.v9distill.push import push_any_direction

BASE_TASK = "xTerra-Mjlab-Velocity-PlanAVCP2C-Dhav1w"
VX_MAX = float(os.environ.get("V9D_VX_MAX", "6.5"))   # training cap and deploy.yaml top (v9: 6.5)
# V9D_TUNE=1: reward weights changed for the tuning runs (before -> after): body height -10 -> -40 and orientation -3.5 -> -7
# (pose commands are followed 26-53 %), standing still -10 -> -5 but OUTSIDE the positive-only clip (common.TUNE_ENV):
# inside it, -25 zeroed the whole reward on 95 % of standing steps, so standing had no gradient (runs v9t*, thighs / calves
# 13-22 deg off the default pose), forward /
# sideways tracking 1 -> 1.5, speed band -4 -> -5, self-collision -1 -> -2.5. Height is measured from the ground under the wheels,
# error capped at 0.15 m.
# The launcher also sets self-proximity -1 -> -2 and the hard-terrain share 0.2 -> 0.3 (common.TUNE_ENV).
TUNE_WEIGHTS = {"base_height": -40.0, "flat_orientation": -7.0, "stand_still": -5.0, "track_lin_vel_x": 1.5,
                "track_lin_vel_y": 1.5, "forward_speed_band": -5.0, "self_collisions": -2.5}


def joint_beyond_95(env, unit: float = 0.05, cap: float = 20.0) -> torch.Tensor:
    """Exponential in how far each leg joint's real angle is beyond 95 % of its range (0 inside it): 1 at `unit` rad beyond
    (about the real limit), 4 at 0.10, 11 at 0.15, at most `cap` per joint."""
    d = env.scene["robot"]
    t = getattr(env, "_v9d_jr", None)
    if t is None:
        legs = [i for i, n in enumerate(d.joint_names) if not n.endswith("_wheel_joint")]
        mid, half = zip(*[(0.5 * (lo + hi), 0.475 * (hi - lo)) for lo, hi in (RANGE[d.joint_names[i].split("_")[1]] for i in legs)])
        mid, half = torch.tensor(mid, device=env.device), torch.tensor(half, device=env.device)
        t = env._v9d_jr = (torch.tensor(legs, device=env.device), mid - half, mid + half)
    q = d.data.joint_pos[:, t[0]]
    over = torch.relu(q - t[2]) + torch.relu(t[1] - q)
    return (torch.expm1((over / unit).clamp(max=10.0)) / (math.e - 1.0)).clamp(max=cap).sum(-1)


def env_cfg(play: bool = False):
    cfg = load_env_cfg(BASE_TASK, play=play)
    if play:
        return cfg
    old = cfg.events["push_impulse"].params
    cfg.events["push_impulse"] = EventTermCfg(func=push_any_direction, mode="step", params={
        "force_range": tuple(old["force_range"]), "leg_force": (40.0, 100.0), "duration_s": tuple(old["duration_s"]),
        "cooldown_s": tuple(old["cooldown_s"]), "asset_cfg": SceneEntityCfg("robot")})
    sp = cfg.curriculum["speed_levels"]
    sp.params = {**sp.params, "x_start": VX_MAX, "x_max": VX_MAX}
    cfg.commands["base_pose"].rel_default_envs = 0.7
    cfg.rewards["joint_beyond_95"] = RewardTermCfg(func=joint_beyond_95, weight=-1.0, params={})
    # V9D_PITCH_W != 0 (run v9d5: -200, v9's XT_V8_PITCH_W): pitch beyond 2.9 deg in the first 2.5 s after a command, smooth
    # ground only. Outside the positive-only clip (listed in XT_HW_POS_EXEMPT).
    pitch_w = float(os.environ.get("V9D_PITCH_W", "0"))
    if pitch_w:
        cfg.rewards["v8_launch_pitch"] = RewardTermCfg(func=v5.v8_launch_pitch, weight=pitch_w, params={"command_name": "twist"})
    cfg.commands["twist"].rel_forward_envs = 0.4
    cfg.commands["twist"].atcap_straight_frac = 0.8
    if os.environ.get("V9D_TUNE", "0") == "1":      # minor tuning of v9d3b it1800 (2026-11-30); see TUNE_WEIGHTS
        for name, weight in TUNE_WEIGHTS.items():
            cfg.rewards[name].weight = weight
        # height above the ground under the four wheels. The task's own term uses WORLD z, which is off by more than 3 cm
        # on 29 % of training steps (curbs, blocks, fields), so at -40 it taught crouching (runs v9t2_*, 0.41 m)
        cfg.rewards["base_height"] = RewardTermCfg(func=v4.base_height_terrain, weight=TUNE_WEIGHTS["base_height"], params={
            "command_name": "base_pose", "max_error": 0.15, "axle_cfg": SceneEntityCfg("robot", site_names=v4._AXLES)})
        # the standing penalty counts only when the body is nearly still; at the default 0.05 that was ~11 % of standing
        # steps under exploration noise, so it did little and the standing pose drifted (runs v9t_*, it200: 13 deg)
        cfg.rewards["stand_still"].params = {**cfg.rewards["stand_still"].params, "velocity_threshold": 0.3}
        cfg.commands["base_pose"].rel_default_envs = 0.5
    # V9D_SPEED_BARRIER=1 (two-teacher run, 2026-11-30): v12's leg joint-speed barrier, read at physics-substep resolution
    # (mdp/v10.py, the v12 code line): free below 95 % of the live no-load speed, 1 /s at no-load, e-fold every 3 %, capped
    # at 10 /s per joint (and the torque barrier below). The v9 family drives the rear calves to 1.07x no-load on most flat runs; v12 stays under 0.94x.
    if os.environ.get("V9D_SPEED_BARRIER", "0") == "1":
        cfg.rewards["barrier_speed"] = RewardTermCfg(func=v10.barrier_speed_sub, weight=-1.0,
                                                     params={"r0": 0.95, "r_lim": 1.0, "w": 0.03, "cap": 10.0})
        # and v12's torque barrier (v12 pick gate: torque over the motor envelope 0 %): PD torque request / available
        # torque at that speed, free below 0.90, 1 /s at the envelope, capped at 5 /s per joint
        cfg.rewards["barrier_torque"] = RewardTermCfg(func=v10.barrier_torque_sub, weight=-0.5,
                                                      params={"r0": 0.90, "r_lim": 1.0, "w": 0.05, "cap": 5.0})
    return cfg


def runner_cfg():
    cfg = load_rl_cfg(BASE_TASK)
    a = cfg.actor
    a.class_name = "xterra_loco.mjlab.v9distill.algo:DistillActor"
    a.num_experts, a.has_estimator, a.action_soft_clip, a.cmd_window = 3, False, 0.0, 0.0
    # run v9d3b: v9's action filter exactly (10 Hz 2-pole Butterworth + soft bound at 5 % of the deploy.yaml clips, set by the
    # runner from params/deploy.yaml as for v9)
    a.action_filter_hz = float(os.environ.get("V9D_FILTER_HZ", "0"))
    a.action_soft_clip = float(os.environ.get("V9D_SOFT_CLIP", "0"))
    wheel = lambda leg, wh: [leg, leg, leg, wh] * 4     # noqa: E731
    a.distribution_cfg = {"class_name": "xterra_loco.mjlab.rl.plan_a_model:ClampedGaussianDistribution",
                          "init_std": wheel(0.3, 0.3), "std_min": 0.1, "std_max": wheel(0.3, 0.3)}   # noise capped at 0.3
    al = cfg.algorithm
    al.schedule, al.learning_rate, al.entropy_coef = "fixed", 2.0e-4, 0.0
    al.balance_coef, al.gate_entropy_coef, al.rec_coef = 0.0, 0.0, 1.0       # SWAQ on all the time; routing replaces balance
    if os.environ.get("V9D_TUNE", "0") == "1":
        a.distribution_cfg["init_std"], a.distribution_cfg["std_max"] = wheel(0.2, 0.2), wheel(0.2, 0.2)
        al.learning_rate = float(os.environ.get("V9D_LR", "5e-5"))
    cfg.experiment_name = "mjlab/v9distill"
    cfg.save_interval = 200
    cfg.seed = 1
    return cfg
