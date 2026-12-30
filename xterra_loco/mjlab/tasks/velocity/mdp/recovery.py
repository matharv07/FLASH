"""Fall-recovery plumbing (Branch D2): tipped-pose resets, recoverable terminations, rewards.

A fraction of envs is reset ``z_drop`` metres up in a random tipped orientation (up to fully
upside-down). For ``window_s`` seconds those envs are exempt from the orientation / base-contact
terminations and are paid for getting upright and back to standing height; afterwards the
normal terminations apply again, so an unrecovered robot still ends its episode.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _state(env: "ManagerBasedRlEnv") -> torch.Tensor:
    if not hasattr(env, "_xt_recover") or env._xt_recover.shape[0] != env.num_envs:
        env._xt_recover = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env._xt_recover


def recovering_mask(env: "ManagerBasedRlEnv", window_s: float) -> torch.Tensor:
    """True for tipped-start envs still inside their recovery window."""
    rec = _state(env)
    return rec & (env.episode_length_buf.float() * env.step_dt < window_s)


def reset_tipped_pose(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    frac: float = 0.15,
    z_drop: float = 0.35,
    roll_max: float = 3.14159,
    pitch_max: float = 1.2,
    inverted_share: float = 0.3,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Reset-mode event; must come AFTER ``reset_base`` in the events dict."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    rec = _state(env)
    pick = torch.rand(env_ids.numel(), device=env.device) < frac
    rec[env_ids] = pick
    ids = env_ids[pick]
    if ids.numel() == 0:
        return
    m = ids.numel()
    asset: Entity = env.scene[asset_cfg.name]
    inv = torch.rand(m, device=env.device) < inverted_share
    roll = (torch.rand(m, device=env.device) * 2 - 1) * roll_max
    roll = torch.where(inv, torch.sign(roll) * (3.14159 - 0.4 * torch.rand(m, device=env.device)), roll)
    pitch = (torch.rand(m, device=env.device) * 2 - 1) * pitch_max
    yaw = (torch.rand(m, device=env.device) * 2 - 1) * 3.14159
    dflt = asset.data.default_root_state[ids].clone()
    pos = dflt[:, 0:3] + env.scene.env_origins[ids]
    pos[:, 2] += z_drop
    quat = quat_mul(dflt[:, 3:7], quat_from_euler_xyz(roll, pitch, yaw))
    asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=ids)
    asset.write_root_link_velocity_to_sim(torch.zeros(m, 6, device=env.device), env_ids=ids)


def masked_termination(
    env: "ManagerBasedRlEnv", inner, inner_params: dict | None = None, window_s: float = 8.0
) -> torch.Tensor:
    """Run the wrapped termination, but never during a tipped-start env's recovery window."""
    done = inner(env, **(inner_params or {}))
    return done & ~recovering_mask(env, window_s)


def recovery_upright(env: "ManagerBasedRlEnv", window_s: float = 8.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(1 - g_z_body) / 2: 0 upside-down, 0.5 on its side, 1 upright; paid only while recovering."""
    asset: Entity = env.scene[asset_cfg.name]
    up = 0.5 * (1.0 - asset.data.projected_gravity_b[:, 2])
    return up * recovering_mask(env, window_s).float()


def recovery_standing_bonus(
    env: "ManagerBasedRlEnv", window_s: float = 8.0, upright_gz: float = -0.9, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Extra pay once the robot is back upright (g_z < -0.9) during its window."""
    asset: Entity = env.scene[asset_cfg.name]
    ok = asset.data.projected_gravity_b[:, 2] < upright_gz
    return (ok & recovering_mask(env, window_s)).float()
