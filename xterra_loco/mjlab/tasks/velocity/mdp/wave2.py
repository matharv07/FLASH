"""Wave-2 reward terms: the speed drive of the 669 recipe (origin/vishesh SpeedPush, plan_a.py),
ported verbatim so a fine-tune keeps the incentives its parent was trained with."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp.scratch6 import terrain_flat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def under_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_from: float = 5.5,
    sensor_name: str | None = "terrain_scan",
    tol: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """max(0, target_v_x - v_x) for commands above ``v_from`` on flat ground (negative weight).
    Flat-gated: on blocks / curbs slowing down is allowed, so it never pays for recklessness.
    Turn-relaxed: cornering requires tire friction headroom (traction circle), so turning bleeds target speed."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vc = cmd[:, 0]
    wz = cmd[:, 2].abs() if cmd.shape[1] > 2 else torch.zeros_like(vc)
    # Physically grounded: high-speed turns bleed forward speed to maintain cornering grip.
    retention = torch.clamp(1.0 - 0.40 * wz, min=0.75, max=1.0)
    target_vc = vc * retention
    short = (target_vc - asset.data.root_link_lin_vel_b[:, 0]).clamp(min=0.0) * (vc > v_from).float()
    if sensor_name is not None and sensor_name in env.scene.sensors:
        short = short * terrain_flat(env, sensor_name, tol).squeeze(-1)
    return short


def thigh_stride_drive(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_from: float = 5.5,
    min_rear_speed: float = 6.0,
    max_rear_speed: float = 14.0,
    thigh_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("RL_thigh_joint", "RR_thigh_joint")),
) -> torch.Tensor:
    """Rear-thigh angular speed at high commands (669's stride). Positive weight.

    2026-11-20 fix: ``thigh_cfg`` is a default argument, which the reward manager never resolves, so its joint_ids stayed
    slice(None) and the term averaged |qd| over ALL 16 joints (wheels at ~29 rad/s dominate): chain E paid ~0.70 at the
    cmd-6 dash instead of the intended rear-thigh ~0.17 (eval-cluster P2DMid jt6.npz). Resolved here once per env."""
    if isinstance(thigh_cfg.joint_ids, slice) and thigh_cfg.joint_names:
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw
        thigh_cfg = _hw._res(env, thigh_cfg)
    asset: Entity = env.scene[thigh_cfg.name]
    vc = env.command_manager.get_command(command_name)[:, 0]
    gate = (vc > v_from).float()
    qd_rear = asset.data.joint_vel[:, thigh_cfg.joint_ids].abs().mean(dim=-1)
    norm_spd = ((qd_rear - min_rear_speed) / max(1e-3, max_rear_speed - min_rear_speed)).clamp(0.0, 1.0)
    return norm_spd * gate


def relative_yaw_tracking(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    std_rel: float = 0.15,
    std_floor: float = 0.03,
    loose_rel: float = 0.5,
    loose_floor: float = 0.1,
    loose_mix: float = 0.4,
    min_cmd: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Yaw counterpart of plan_a.relative_tracking_kernel, active for |cmd_wz| > min_cmd.

    The linear yaw term (1 - |e| / 1 rad/s) pays only 0.1 more for executing a 0.1 rad/s turn than for
    ignoring it, and yaw_overshoot (-2, signed) punishes any overshoot, so undershooting is the cheap
    answer: 0-2 % of small in-place turns and 24 % / 131 % pilot corrections at top speed (2moelock
    benchmark). Here the kernel width scales with |cmd|: ignoring a 0.1 rad/s turn scores ~0.15,
    executing it 1.0, at every command size and every forward speed."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = cmd - asset.data.root_link_ang_vel_b[:, 2]
    s_t = torch.clamp(std_rel * cmd.abs(), min=std_floor)
    s_l = torch.clamp(loose_rel * cmd.abs(), min=loose_floor)
    k = (1.0 - loose_mix) * torch.exp(-torch.square(err / s_t)) + loose_mix * torch.exp(-torch.square(err / s_l))
    return k * (cmd.abs() > min_cmd).float()


def flat_thigh_stride_drive(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_from: float = 5.2,
    min_rear_speed: float = 2.5,
    max_rear_speed: float = 14.0,
    sensor_name: str | None = "terrain_scan",
    tol: float = 0.03,
    thigh_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("RL_thigh_joint", "RR_thigh_joint")),
) -> torch.Tensor:
    """thigh_stride_drive (669 SpeedPushFlat3 settings: v_from 5.2, no dead zone below 2.5 rad/s), paid on
    flat ground only so blocks / curbs never reward a long stride."""
    r = thigh_stride_drive(env, command_name, v_from, min_rear_speed, max_rear_speed, thigh_cfg)
    if sensor_name is not None and sensor_name in env.scene.sensors:
        r = r * terrain_flat(env, sensor_name, tol).squeeze(-1)
    return r


def fast_faded(
    env: "ManagerBasedRlEnv",
    inner: str,
    inner_params: dict,
    command_name: str,
    v0: float = 5.0,
    v1: float = 5.8,
    keep: float = 0.0,
    flat_only: bool = False,
    flat_tol: float = 0.03,
    sensor_name: str = "terrain_scan",
    gate: str | None = None,
    **entity_cfgs: SceneEntityCfg,
) -> torch.Tensor:
    """``inner * (1 - (1 - keep) * ramp(vx_cmd, v0 -> v1))`` (origin/vishesh plan_a.fast_gated): a term
    that holds the gait back at dash commands fades out there and is unchanged below v0.
    ``flat_only``: the fade applies on flat ground only.
    ``gate`` (v4, optional): dotted ``module:function`` returning a [N] 0..1 ground label, used INSTEAD of the
    3 cm flat gate (v4.terrain_smooth also counts pitch undulation as dash ground). None = unchanged.
    SceneEntityCfg params (asset_cfg, leg_cfg, ...) sit at top level so the manager resolves their ids,
    and are forwarded to ``inner``."""
    import importlib

    mod, fn = inner.split(":")
    kw = {**inner_params, **entity_cfgs}
    val = getattr(importlib.import_module(mod), fn)(env, **kw)
    vx = env.command_manager.get_command(command_name)[:, 0]
    s = ((vx - v0) / (v1 - v0)).clamp(0.0, 1.0)
    if flat_only and gate:
        gm, gf = gate.split(":")
        s = s * getattr(importlib.import_module(gm), gf)(env).reshape(-1)
    elif flat_only and sensor_name in env.scene.sensors:   # blocks / curbs / slopes keep the full regulariser
        s = s * terrain_flat(env, sensor_name, flat_tol).reshape(-1)
    return val * (1.0 - (1.0 - keep) * s)
