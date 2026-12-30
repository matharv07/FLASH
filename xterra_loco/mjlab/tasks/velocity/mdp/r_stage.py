"""Stage R reward terms (user 2026-12-03 22:30-23:00, docs/V19_HABITS.md §8). All negative-weight penalties: keep them outside the
positive-only clip (XT_V92_EXEMPT_EXTRA). Wired by v9_env_cfg._apply_r; every knob default off.

* strafe_leak     : |v_x body| while strafing (|cmd vy| >= vy_min, |cmd vx| <= vx_tol, |cmd wz| <= vx_tol). Command suite (Y31 100 /
                    Y36 50, cmd vy +-0.5): both drift backwards 0.10-0.23 m/s (2 m over 10 s); the tracking exp kernel barely sees it.
* launch_dwell    : acceleration deficit max(0, a_ref - a_x) during a forward launch on smooth ground (cmd vx >= cmd_min, measured
                    v in [v_lo, v_hi], cmd - v >= gap). Every model (P3 included) dwells ~0.3-0.5 s at 1.7-2.1 m/s (roll-to-stride
                    hand-over, a ~1 m/s2); Y36 50 passes it faster than Y31 100. a_ref 2.0 only prices the dwell (mean launch
                    acceleration is ~2.3-2.6 m/s2), so it does not ask for more peak torque.
* stand_creep_slope: v14.stand_creep x (1 + (x_slope - 1) * clip(sin(body tilt) / sin(10 deg), 0, 1)): every benched model rolls
                    0.3-0.8 m/s down (or drives up) a 15-25 deg slope at cmd 0.
* uncapped_only   : wraps any reward term and zeroes it where the wheel runs a stage-R speed cap (hw.wheel_capped), e.g. the
                    > 5 m/s under_speed_dash, which a 33 rad/s wheel can only meet by over-striding.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def strafe_leak(env: "ManagerBasedRlEnv", command_name: str = "twist", vy_min: float = 0.2, vx_tol: float = 0.1,
                dead: float = 0.03, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    on = (cmd[:, 1].abs() >= vy_min) & (cmd[:, 0].abs() <= vx_tol) & (cmd[:, 2].abs() <= vx_tol)
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    return (vx.abs() - dead).clamp(min=0.0) * on.float()


def launch_dwell(env: "ManagerBasedRlEnv", command_name: str = "twist", a_ref: float = 2.0, cmd_min: float = 3.0,
                 v_lo: float = 0.8, v_hi: float = 3.5, gap: float = 1.0, sensor_name: str = "terrain_scan",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4
    cmd = env.command_manager.get_command(command_name)
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    prev = getattr(env, "_xt_r_vx_prev", None)
    if prev is None or prev.shape != vx.shape:
        prev = vx.clone()
    a = (vx - prev) / float(env.step_dt)
    fresh = env.episode_length_buf <= 1
    a = torch.where(fresh, torch.zeros_like(a), a)
    env._xt_r_vx_prev = vx.clone()
    on = (cmd[:, 0] >= cmd_min) & (cmd[:, 1].abs() <= 0.1) & (cmd[:, 2].abs() <= 0.1) & (vx >= v_lo) & (vx <= v_hi) \
        & ((cmd[:, 0] - vx) >= gap) & ~fresh
    if sensor_name in env.scene.sensors:
        on = on & (_v4.terrain_smooth(env, sensor_name).reshape(-1) > 0.5)
    return (a_ref - a).clamp(min=0.0, max=a_ref) * on.float()


def stand_creep_slope(env: "ManagerBasedRlEnv", command_name: str = "twist", x_slope: float = 3.0, tilt_full_deg: float = 10.0,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    import math
    from xterra_loco.mjlab.tasks.velocity.mdp import v14 as _v14
    base = _v14.stand_creep(env, command_name=command_name, asset_cfg=asset_cfg)
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    tilt = torch.norm(g[:, :2], dim=-1)
    f = (tilt / math.sin(math.radians(tilt_full_deg))).clamp(0.0, 1.0)
    return base * (1.0 + (x_slope - 1.0) * f)


def uncapped_only(env: "ManagerBasedRlEnv", wrapped: str, wrapped_params: dict, **_unused) -> torch.Tensor:
    """wrapped = "module:function" of the original term, called with wrapped_params; zero where the wheel is capped."""
    cache = env.__dict__.setdefault("_xt_r_wrapped", {})
    fn = cache.get(wrapped)
    if fn is None:
        mod, name = wrapped.split(":")
        fn = cache[wrapped] = getattr(importlib.import_module(mod), name)
    out = fn(env, **wrapped_params)
    from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw
    return out * (1.0 - _hw.wheel_capped(env).reshape(-1))
