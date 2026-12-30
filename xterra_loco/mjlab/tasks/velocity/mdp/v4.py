"""v4 MDP terms for the "P2F robust" fix stage (docs/V4_P2F_ROBUST.md).

Every term here is new; nothing in the chain-E envs uses this module, so importing it changes nothing elsewhere.

Gates
    terrain_smooth        1 where the ground under the robot has no steps (adjacent scan rays differ < step_tol and the
                          patch spread < spread_max): flat, football-pitch undulation, waves. 0 on blocks, curbs, stairs,
                          steep slopes. Replaces the "scan spread < 3 cm" flat gate, which classed a mown pitch as rough.
    smooth_gated          inner reward x terrain_smooth (keep="smooth") or x (1 - terrain_smooth) (keep="rough").
Rewards
    yaw_ratio_band        symmetric yaw tracking band (replaces the one-sided yaw_undershoot_penalty).
    base_height_terrain   commanded height measured from the ground under the wheels, not world z.
    rough_progress_v4     on stepped ground, pay for any forward speed between 0.4 x cmd and cmd + 0.5.
    stance_slip           grounded-wheel longitudinal slip beyond a threshold (grass / dew traction).
    thigh_stride_safe     the flat thigh-stride drive, smooth-gated and switched off when same-side wheels close in.
Events
    surface_reset / surface_interval   grass vs hard ground per env (hw.resample_ground) with matching wheel friction:
                          dry grass, dew-wet grass, hard ground, plus a share of envs on wide split-mu friction.
Curricula
    terrain_levels_robust promote only if the robot covered the distance AND survived (no termination);
                          demote on a fall or too little distance.
    limit_ramp            ramps the hard-limit penalty weights from a fraction to full over the first iterations.
    v4_monitor            logs how often the positive-only reward clip binds (all envs and the at-cap lane).
"""
from __future__ import annotations

import importlib
import math
from typing import TYPE_CHECKING

import torch

from xterra_loco.mjlab.assets.dhav1w import motor_model as _MM

from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_WHEEL_R = 0.086
_WHEEL_BODIES = tuple(f"{l}_wheel" for l in ("FL", "FR", "RL", "RR"))
_WHEEL_JOINTS = tuple(f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR"))
_AXLES = tuple(f"{l}_axle" for l in ("FL", "FR", "RL", "RR"))


def _call(path: str, env, **kw):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)(env, **kw)


# ============================================================ gates
def terrain_smooth(env: "ManagerBasedRlEnv", sensor_name: str = "terrain_scan", step_tol: float = 0.035,
                   spread_max: float = 0.20) -> torch.Tensor:
    """[N] float in {0, 1}. The terrain scan is a 17 x 11 grid at 0.1 m (1.6 x 1.0 m, yaw-aligned). A step edge of a
    block / curb / stair gives a jump > step_tol between neighbouring rays; pitch undulation (13 cm over metres), waves
    and 3 cm clumps do not. spread_max keeps steep slopes (15 deg = 0.43 m over 1.6 m) out of "smooth". Rays that miss
    (off the grid) count as not smooth. Cached once per physics step (many terms read it)."""
    key = (int(getattr(env, "_sim_step_counter", -1)), sensor_name, step_tol, spread_max)
    cache = getattr(env, "_xt_v4_smooth", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    sensor = env.scene[sensor_name]
    z = sensor.data.hit_pos_w[..., 2]
    pat = sensor.cfg.pattern
    nx = int(round(pat.size[0] / pat.resolution)) + 1
    ny = int(round(pat.size[1] / pat.resolution)) + 1
    ok = torch.isfinite(z).all(dim=-1)
    zz = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    if zz.shape[-1] == nx * ny:
        g = zz.view(-1, ny, nx)                       # meshgrid(x, y, indexing="xy"): rows = y, cols = x
        jump = torch.maximum((g[:, :, 1:] - g[:, :, :-1]).abs().amax(dim=(1, 2)),
                             (g[:, 1:, :] - g[:, :-1, :]).abs().amax(dim=(1, 2)))
    else:                                           # unknown layout: fall back to the spread alone
        jump = torch.zeros(zz.shape[0], device=zz.device)
    spread = zz.amax(dim=-1) - zz.amin(dim=-1)
    out = (ok & (jump < step_tol) & (spread < spread_max)).float()
    env._xt_v4_smooth = (key, out)
    return out


def smooth_gated(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, keep: str = "smooth",
                 step_tol: float = 0.035, spread_max: float = 0.20, **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """``inner`` (dotted ``module:function``) evaluated with ``inner_params`` (+ SceneEntityCfg params at top level so the
    manager resolves them), times the smooth gate (keep="smooth") or its complement (keep="rough")."""
    val = _call(inner, env, **{**inner_params, **entity_cfgs})
    s = terrain_smooth(env, step_tol=step_tol, spread_max=spread_max)
    return val * (s if keep == "smooth" else 1.0 - s)


def steady_gated(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                 grace_s: float = 2.0, **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """``inner`` x 1[time since the episode start AND since the last command resample >= grace_s]. For steady-state
    speed-tracking penalties (forward_speed_band, under_speed): from a standing start at cmd 6.5 they charged
    ((6.5 - 0.15) / 0.5)^2 x 4 ~ 645 per step-unit during the unavoidable launch, drove the shaping sum negative on every
    launch (the positive-only clip then zeroed every other term there; v4 smoke: clip bound on 67 % of env-steps) and
    taught nothing about launching. The launch is shaped by the rise bonus instead."""
    val = _call(inner, env, **{**inner_params, **entity_cfgs})
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    return val * (steps.float() * float(env.step_dt) >= grace_s).float()


# ============================================================ rewards
def yaw_ratio_band(env: "ManagerBasedRlEnv", command_name: str = "twist", lo: float = 0.85, hi: float = 1.15,
                   abs_tol: float = 0.03, min_cmd: float = 0.01, inplace_window_s: float = 0.0, inplace_vx: float = 0.3,
                   deadband_wz: float = 0.0, deadband_vx: float = 0.3,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Symmetric replacement of plan_a.yaw_undershoot_penalty (negative weight).

    Undershoot side is identical to the old term: relu(lo - ratio), ratio = |wz| / |cmd| (0 when turning the wrong way).
    Overshoot side is new: relu(ratio - hi), with an absolute tolerance so tiny commands are not judged on noise
    (overshoot counted only beyond max(hi * |cmd|, |cmd| + abs_tol)), capped at 1.0 so it never exceeds the undershoot
    side's worst case of ``lo``. Chain E's P2DMid turned at a ~0.25-0.33 rad/s floor for 0.1-0.2 rad/s commands at
    3-5 m/s (164-278 %): with only the undershoot side, over-turning was free while under-turning cost up to 8.5.

    ``inplace_window_s`` > 0: for |cmd vx| < inplace_vx the ratio uses a running mean of the yaw rate (time constant
    inplace_window_s, reset on a command change / episode start). Slow in-place turns are stick-slip: the wheel velocity
    PD (kd 0.5) cannot break the 0.2 N.m wheel joint friction for the ~0.23 rad/s wheel speeds a 0.1 rad/s turn needs,
    so the robot has to over-command its wheels or step, and the instantaneous rate jumps; the mean is what a pilot
    sees (test 2026-11-20: P2DMid in place at 0.2 rad/s turns 13 / 34 / 59 % at wheel mu 1.2 / 0.8 / 0.3)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd3 = env.command_manager.get_command(command_name)
    cmd = cmd3[:, 2]
    wz = asset.data.root_link_ang_vel_b[:, 2]
    if inplace_window_s > 0.0:
        a = min(1.0, float(env.step_dt) / inplace_window_s)
        ema = getattr(env, "_xt_v4_wz_ema", None)
        last = getattr(env, "_xt_v4_wz_cmd", None)
        if ema is None or ema.shape != wz.shape:
            ema, last = wz.clone(), cmd.clone()
        fresh = (env.episode_length_buf <= 1) | ((cmd - last).abs() > 1e-3)
        ema = torch.where(fresh, wz, (1.0 - a) * ema + a * wz)
        env._xt_v4_wz_ema, env._xt_v4_wz_cmd = ema.detach(), cmd.clone()
        wz = torch.where(cmd3[:, 0].abs() < inplace_vx, ema, wz)
    c = cmd.abs().clamp(min=1e-3)
    same = (cmd * wz) > 0.0
    ratio = torch.where(same, wz.abs() / c, torch.zeros_like(wz))
    under = torch.clamp(lo - ratio, min=0.0)
    over_mag = torch.clamp(wz.abs() - torch.maximum(hi * c, c + abs_tol), min=0.0) / c
    over = torch.where(same, over_mag, torch.zeros_like(over_mag)).clamp(max=1.0)
    # deadband_wz (v9.2): slow in-place yaw (|cmd wz| < deadband_wz at |cmd vx| < deadband_vx) is not judged: the wheel joint
    # friction makes it stick-slip (A1 turns 5 % of a 0.1 rad/s in-place command), and charging it pays the legs to step.
    judged = (cmd.abs() > min_cmd) & ~((cmd.abs() < deadband_wz) & (cmd3[:, 0].abs() < deadband_vx))
    return (under + over) * judged.float()


def base_height_terrain(env: "ManagerBasedRlEnv", command_name: str = "base_pose", sensor_name: str = "foot_terrain_patch",
                        max_error: float = 0.15, axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                        asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(height - target)^2, height = base z - mean ground z under the four axles (centre ray of each wheel's patch),
    target = nominal + base_pose command, error clamped at ``max_error``, upright-gated. Replaces
    rewards.base_height_command with world z, which on curb tiles (spawn platforms at +-(n+1) h, up to +-0.96 m)
    measured terrain elevation instead of posture."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    h = sensor.data.heights                                    # [N, 4, P]: site z - hit z
    site_z = asset.data.site_pos_w[:, axle_cfg.site_ids, 2]   # [N, 4]
    mid = h.shape[-1] // 2
    hit = h[..., mid]
    miss = (sensor.data.distances.view_as(h)[..., mid] < 0) | ~torch.isfinite(hit)
    ground = site_z - torch.nan_to_num(hit, nan=0.0)
    base_z = asset.data.root_link_pos_w[:, 2]
    term = env.command_manager.get_term(command_name)
    target = term.cfg.default_height + env.command_manager.get_command(command_name)[:, 0]
    ground = torch.where(miss, (base_z - target).unsqueeze(-1).expand_as(ground), ground)
    err = (base_z - ground.mean(dim=-1) - target).clamp(-max_error, max_error)
    up = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return torch.square(err) * up


def rough_progress_v4(env: "ManagerBasedRlEnv", command_name: str = "twist", min_ratio: float = 0.4,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(+) scratch6.rough_progress on the v4 gate: on stepped ground any forward speed in [min_ratio cmd, cmd + 0.5]
    pays, so the robot may slow down on blocks / curbs / stairs instead of being pushed to the dash command there."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    fwd, bwd = cmd > 0.2, cmd < -0.2
    err_f = torch.clamp(torch.clamp(cmd * min_ratio, min=0.1) - vx, min=0.0) + torch.clamp(vx - (cmd + 0.5), min=0.0)
    err_b = torch.clamp((cmd - 0.5) - vx, min=0.0) + torch.clamp(vx - torch.clamp(cmd * min_ratio, max=-0.1), min=0.0)
    err = torch.where(fwd, err_f, torch.where(bwd, err_b, vx.abs()))
    return torch.exp(-torch.square(err / 0.5)) * (1.0 - terrain_smooth(env)) * (fwd | bwd).float()


def stance_slip(env: "ManagerBasedRlEnv", command_name: str = "twist", thr: float = 0.15, vx_min: float = 0.5,
                sensor_name: str = "wheels_ground_contact", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over GROUNDED wheels of relu(|slip| - thr)^2, slip = (w r - v_hub_fwd) / max(|v_hub_fwd|, 0.5), v_hub_fwd =
    wheel-hub velocity along the base heading (same definition as hw.physics_privileged). Peak traction is at ~0.1-0.2
    slip; beyond it a wheel spins (launch on dew-wet grass) or skids (touchdown, braking) and loses grip and yaw
    authority. Active for forward commands above vx_min."""
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    cache = getattr(env, "_xt_v4_slip_ids", None)
    if cache is None:
        names = list(asset.joint_names)
        wid = torch.tensor([names.index(j) for j in _WHEEL_JOINTS], device=env.device)
        bid = asset.find_bodies(list(_WHEEL_BODIES), preserve_order=True)[0]
        cache = (wid, bid)
        env._xt_v4_slip_ids = cache
    wid, bid = cache
    q = d.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    nrm = torch.sqrt(fx * fx + fy * fy).clamp(min=1e-6)
    v_hub = d.body_link_lin_vel_w[:, bid, :2]
    v_f = v_hub[..., 0] * (fx / nrm)[:, None] + v_hub[..., 1] * (fy / nrm)[:, None]
    slip = (d.joint_vel[:, wid] * _WHEEL_R - v_f) / v_f.abs().clamp(min=0.5)
    found = env.scene[sensor_name].data.found
    grounded = (found.view(found.shape[0], -1)[:, :4] > 0).float()
    pen = (torch.square(torch.relu(slip.abs().clamp(max=5.0) - thr)) * grounded).sum(dim=-1)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return pen * (cmd > vx_min).float()


def thigh_stride_safe(env: "ManagerBasedRlEnv", command_name: str = "twist", v_from: float = 5.2, gap_min: float = 0.28,
                      gap_full: float = 0.32, axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES)) -> torch.Tensor:
    """wave2.flat_thigh_stride_drive (rear-thigh sweep speed at dash commands) on the v4 smooth gate, faded to 0 as the
    closest same-side axle pair closes from gap_full to gap_min (the self_clearance hinge start): the stride push stops
    paying for sweep exactly where the antiphase front / rear wheels would clip (chain E's 32 of 46 wheel-wheel rollouts)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as w2

    r = w2.thigh_stride_drive(env, command_name, v_from=v_from, min_rear_speed=2.5, max_rear_speed=14.0)
    asset: Entity = env.scene[axle_cfg.name]
    p_w = asset.data.site_pos_w[:, axle_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    qb = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, p_w.shape[1], -1)
    p = quat_apply_inverse(qb.reshape(-1, 4), p_w.reshape(-1, 3)).view_as(p_w)
    gap = torch.minimum(torch.norm(p[:, 0, :2] - p[:, 2, :2], dim=-1), torch.norm(p[:, 1, :2] - p[:, 3, :2], dim=-1))
    safe = ((gap - gap_min) / max(gap_full - gap_min, 1e-3)).clamp(0.0, 1.0)
    return r * safe * terrain_smooth(env)


# ============================================================ events
def _set_wheel_mu(env, env_ids: torch.Tensor, mu: torch.Tensor, wheel_cfg: SceneEntityCfg) -> None:
    asset = env.scene[wheel_cfg.name]
    gid = asset.indexing.geom_ids[wheel_cfg.geom_ids]
    fr = env.sim.model.geom_friction
    fr[env_ids[:, None], gid[None, :], 0] = mu.to(fr.dtype)


def _surface(env, env_ids, grass_frac: float, wet_frac: float, mu_dry_grass, mu_wet_grass, mu_hard, split_frac: float,
             mu_split, wheel_cfg: SceneEntityCfg) -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp import hw

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    hw.resample_ground(env, env_ids, grass_frac=grass_frac)           # Crr / solref / blade drag per env (hw layer)
    st = hw.state(env)
    wheel_cfg = hw._res(env, wheel_cfg)
    d = env.device
    grass = (st.crr[env_ids] > 0.025).any(dim=-1)                    # hw.resample_ground: grass Crr >= 0.03, hard <= 0.02
    wet = torch.rand(n, device=d) < wet_frac
    split = torch.rand(n, device=d) < split_frac

    def u(rng, shape):
        return rng[0] + torch.rand(shape, device=d) * (rng[1] - rng[0])

    base = torch.where(grass, torch.where(wet, u(mu_wet_grass, n), u(mu_dry_grass, n)), u(mu_hard, n))
    mu = base[:, None] * u((0.92, 1.08), (n, 4))                     # small per-wheel spread (patchy surface)
    mu = torch.where(split[:, None], u(mu_split, (n, 4)), mu)        # robustness share: independent split-mu wheels
    _set_wheel_mu(env, env_ids, mu, wheel_cfg)
    env.__dict__.setdefault("_xt_v4_surface", torch.zeros(env.num_envs, dtype=torch.long, device=d))
    env._xt_v4_surface[env_ids] = torch.where(grass, torch.where(wet, 2, 1), 0)   # 0 hard, 1 dry grass, 2 wet grass


@requires_model_fields("geom_friction", "dof_frictionloss", "geom_solref")
def surface_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, grass_frac: float = 0.5, wet_frac: float = 0.5,
                  mu_dry_grass: tuple[float, float] = (0.55, 0.90), mu_wet_grass: tuple[float, float] = (0.30, 0.55),
                  mu_hard: tuple[float, float] = (0.60, 1.20), split_frac: float = 0.10,
                  mu_split: tuple[float, float] = (0.20, 1.30),
                  wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=tuple(f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR")),
                                                             joint_names=_WHEEL_JOINTS, body_names=_WHEEL_BODIES)) -> None:
    """Reset-mode surface draw. Must run AFTER hw_reset (it owns the hardware state) and after foot_friction (it
    overwrites the wheel sliding friction). mu ranges: rubber on dry turf ~0.55-0.9, on dew-wet turf ~0.3-0.55
    (assumed; no field data yet, NEXT_RUN_PLAN section 7 item 7)."""
    _surface(env, env_ids, grass_frac, wet_frac, mu_dry_grass, mu_wet_grass, mu_hard, split_frac, mu_split, wheel_cfg)


@requires_model_fields("geom_friction", "dof_frictionloss", "geom_solref")
def surface_interval(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, **kw) -> None:
    """Interval-mode twin of surface_reset (patches change under the robot every few seconds)."""
    surface_reset(env, env_ids, **kw)


# ============================================================ curricula
def terrain_levels_robust(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist",
                          asset_cfg: SceneEntityCfg = _ROBOT) -> dict[str, torch.Tensor]:
    """mjlab terrain_levels_vel with a survival condition. Stock: promote when the robot moved more than half a tile
    (12 m on 24 m tiles = 2 s at 6 m/s), whatever happened after; a robot that fell at 15 m still promoted. Here:
    promote = distance > size / 2 AND the episode ended by time-out; demote = terminated (fall, self-collision, ...) OR
    distance < half the commanded distance."""
    asset: Entity = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    cmd = env.command_manager.get_command(command_name)
    distance = torch.norm(asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    died = env.termination_manager.terminated[env_ids]
    move_up = (distance > gen.size[0] / 2) & ~died
    move_down = died | (distance < torch.norm(cmd[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5)
    move_down = move_down & ~move_up
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max()}
    names = list(gen.sub_terrains.keys())
    if terrain.terrain_origins is not None and terrain.terrain_origins.shape[1] == len(names):
        for i, nm in enumerate(names):
            m = terrain.terrain_types == i
            if m.any():
                out[nm] = levels[m].mean()
    return out


def limit_ramp(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, terms: tuple[str, ...], f0: float = 0.2,
               ramp_iters: int = 300, steps_per_iter: int = 24) -> dict[str, torch.Tensor]:
    """Scale the listed reward weights from f0 x to 1 x their configured value over ``ramp_iters`` PPO iterations.
    A warm-started policy that already runs the rear calf at 1.05 x no-load would otherwise meet the full hard-limit
    penalties at iteration 0 (the D7 freeze risk). Captures the configured weights on its first call; must be listed
    AFTER reward_phases (which rewrites weights every call) so it scales what reward_phases set."""
    del env_ids
    rm = env.reward_manager
    base = getattr(env, "_xt_v4_ramp_base", None)
    if base is None:
        base = {n: rm.get_term_cfg(n).weight for n in terms if n in rm.active_terms}
        env._xt_v4_ramp_base = base
    it = env.common_step_counter / max(steps_per_iter, 1)
    f = f0 + (1.0 - f0) * min(max(it / max(ramp_iters, 1), 0.0), 1.0)
    for n, w in base.items():
        rm.get_term_cfg(n).weight = w * f
    return {"scale": torch.tensor(f)}


def v4_monitor(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist") -> dict[str, torch.Tensor]:
    """Logs (Curriculum/v4_monitor/*): share of env-steps whose summed shaping reward is negative, i.e. where the
    positive-only clip (apex_p2_env_cfg.hw_overrides, XT_HW_POS_REWARD) zeroes every clipped term, over all envs and
    over the at-cap lane (EMA, ~50 steps); the share of envs on the smooth gate; surface mix."""
    del env_ids
    out: dict[str, torch.Tensor] = {}
    v8 = getattr(env, "_xt_v8", None)
    if v8 is not None:   # v8 gate metrics: the penalty factor (mean, worst 5 %) and the reward parts per second
        f, pos, soft, safe = v8
        out["v8_factor_mean"] = f.mean()
        out["v8_factor_p5"] = torch.quantile(f, 0.05)
        out["v8_pos"] = pos.mean()
        out["v8_neg_soft"] = soft.mean()
        out["v8_neg_safe"] = safe.mean()
    neg = getattr(env, "_xt_shaping_neg", None)
    if neg is not None:
        term = env.command_manager.get_term(command_name)
        lanes = {"all": torch.ones_like(neg)}
        for nm, attr in (("atcap", "is_atcap_env"), ("inplace", "is_inplace_env"), ("standing", "is_standing_env"),
                         ("forward", "is_forward_env")):
            m = getattr(term, attr, None)
            if m is not None:
                lanes[nm] = m
        floor = getattr(env, "_xt_exempt_floor_bind", None)
        a = 0.02
        ema = getattr(env, "_xt_v4_neg_ema", None)
        if ema is None:
            ema = {}
        for nm, m in lanes.items():
            if bool(m.any()):
                x = float(neg[m].float().mean())
                ema[nm] = x if nm not in ema else (1 - a) * ema[nm] + a * x
        if floor is not None:
            x = float(floor.float().mean())
            ema["exempt_floor"] = x if "exempt_floor" not in ema else (1 - a) * ema["exempt_floor"] + a * x
        cfl = getattr(env, "_xt_contact_floor_bind", None)   # v16 J: separate contact floor
        if cfl is not None:
            x = float(cfl.float().mean())
            ema["contact_floor"] = x if "contact_floor" not in ema else (1 - a) * ema["contact_floor"] + a * x
        env._xt_v4_neg_ema = ema
        for nm, v in ema.items():
            out[f"clip_bind_{nm}" if nm not in ("exempt_floor", "contact_floor") else f"{nm}_bind"] = torch.tensor(v)
    out["smooth_share"] = terrain_smooth(env).mean()
    srf = getattr(env, "_xt_v4_surface", None)
    if srf is not None:
        out["wet_grass_share"] = (srf == 2).float().mean()
        out["dry_grass_share"] = (srf == 1).float().mean()
    return out


# ============================================================ exponential limit barriers (v4.1)
def _barrier(r: torch.Tensor, r0: float, r_lim: float, w: float, cap: float) -> torch.Tensor:
    """0 below r0 (inside the reserve), a (exp((r - r0) / w) - 1) above it, scaled so the cost is exactly 1 at the
    limit r_lim and saturating at ``cap``: mild in the reserve band [r0, r_lim], e-fold every w beyond it. The cap keeps
    the per-step cost bounded (these terms sit outside the positive-only clip, and the death penalty must stay larger
    than the discounted cost of living with them; docs/V4_P2F_ROBUST.md 3.2)."""
    a = 1.0 / (math.exp((r_lim - r0) / w) - 1.0)
    x = ((r - r0) / w).clamp(min=0.0, max=30.0)
    return (a * torch.expm1(x)).clamp(max=cap)


def _legs(asset):
    from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
    return list(s6._leg_actuators(asset))


def barrier_speed(env: "ManagerBasedRlEnv", r0: float = 0.95, r_lim: float = 1.0, w: float = 0.03, cap: float = 10.0,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Leg joint speed / this env's LIVE no-load speed (strength / speed DR, battery sag), summed over leg joints.
    Replaces scratch6.over_no_load_speed (which charged 0.90-1.0 and almost nothing past it). Defaults: free below 0.95
    (the reserve gate, NEXT_RUN_PLAN 4.6), 1 /s at no-load, 6.3 /s at 1.05, capped at 10 /s (reached at ~1.063)."""
    asset = env.scene[asset_cfg.name]
    out = torch.zeros(env.num_envs, device=env.device)
    for act in _legs(asset):
        r = asset.data.joint_vel[:, act.target_ids].abs() / _MM.net_noload(act).clamp(min=1e-3)
        out += _barrier(r, r0, r_lim, w, cap).sum(dim=-1)
    return out


def barrier_torque(env: "ManagerBasedRlEnv", r0: float = 0.90, r_lim: float = 1.0, w: float = 0.05, cap: float = 5.0,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Leg PD torque REQUEST / the torque the motor can give in that direction at this speed (dc_motor_clip bounds),
    summed over leg joints. Replaces scratch6.infeasible_torque. A request past the envelope does not hurt the motor
    (it just gives less), but a policy that lives there is bang-bang PD: jitter, slew, heat (C1). Free below 0.90 of the
    envelope, 1 /s at the envelope, capped at 5 /s (~1.08)."""
    asset = env.scene[asset_cfg.name]
    d = asset.data
    out = torch.zeros(env.num_envs, device=env.device)
    for act in _legs(asset):
        ids = act.target_ids
        pos, vel = d.joint_pos[:, ids], d.joint_vel[:, ids]
        tau = act.stiffness * (d.joint_pos_target[:, ids] - pos) + act.damping * (d.joint_vel_target[:, ids] - vel)
        sat, vl, fl = act.saturation_effort, act.velocity_limit_motor.clamp(min=1e-3), act.force_limit
        top = torch.clamp(sat * (1.0 - vel / vl), max=fl)           # largest positive torque available
        bot = torch.clamp(sat * (-1.0 - vel / vl), min=-fl)         # most negative torque available
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hwm
        if _hwm.LEG_OFFICIAL:   # v18 fix: official-curve legs give S (1 - x)(1 + 0.5547 x), not the plain linear law (the
            # barrier read a 36 N.m thigh request at 0.47x as 1.27 of a 28.3 N.m envelope; the motor has 35.6). Same test as hw.py.
            off = ((sat / fl.clamp(min=1e-6) - _hwm.OFF_RATIO).abs() < 0.01) & (act.velocity_limit_motor < 30.0)
            beta = torch.where(off, torch.full_like(sat, _hwm.OFF_BETA), torch.zeros_like(sat))
            x = vel / vl
            top = torch.clamp(sat * (1.0 - x) * (1.0 + beta * x.clamp(0.0, 1.0)), max=fl)
            bot = torch.clamp(sat * (-1.0 - x) * (1.0 + beta * (-x).clamp(0.0, 1.0)), min=-fl)
        avail = torch.where(tau >= 0.0, top, -bot)
        r = torch.where(avail > 1e-3, tau.abs() / avail.clamp(min=1e-3), torch.full_like(tau, 10.0))
        r = torch.where(tau.abs() < 1e-3, torch.zeros_like(r), r)
        out += _barrier(r, r0, r_lim, w, cap).sum(dim=-1)
    return out


def barrier_torque_wheel(env: "ManagerBasedRlEnv", r0: float = 0.80, r_lim: float = 0.90, w: float = 0.05, cap: float = 5.0,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """v18: barrier_torque for the WHEELS (velocity-PD, stiffness 0): torque request kd (w_target - w) over the torque the
    wheel can give in that direction at its speed (the per-env DC law: linear 14 / 45 or the corner law, clipped at the force
    limit), summed over the wheels. Free below r0, 1 /s at r_lim. Negative weight, keep outside the clip."""
    asset = env.scene[asset_cfg.name]
    d = asset.data
    out = torch.zeros(env.num_envs, device=env.device)
    for act in asset.actuators:
        if getattr(act, "saturation_effort", None) is None or getattr(act, "force_limit", None) is None:
            continue
        if not bool((act.stiffness == 0).all()):
            continue
        ids = act.target_ids
        vel = d.joint_vel[:, ids]
        tau = act.damping * (d.joint_vel_target[:, ids] - vel)
        sat, vl, fl = act.saturation_effort, act.velocity_limit_motor.clamp(min=1e-3), act.force_limit
        top = torch.clamp(sat * (1.0 - vel / vl), max=fl)
        bot = torch.clamp(sat * (-1.0 - vel / vl), min=-fl)
        from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw_r   # stage R: price torque on the CAPPED curve
        gate = _hw_r.wheel_cap_gate(env, vel)
        if gate is not None:
            g, form, wcap = gate   # (not `cap`: that is this barrier's saturation argument)
            top = torch.where((form == 1) & (vel >= 0), torch.minimum(top, top.clamp(min=0.0) * g), top)
            bot = torch.where((form == 1) & (vel < 0), torch.maximum(bot, bot.clamp(max=0.0) * g), bot)
            vt = torch.maximum(torch.minimum(d.joint_vel_target[:, ids], wcap), -wcap)
            tau = torch.where(form == 2, act.damping * (vt - vel), tau)
        avail = torch.where(tau >= 0.0, top, -bot)
        r = torch.where(avail > 1e-3, tau.abs() / avail.clamp(min=1e-3), torch.full_like(tau, 10.0))
        r = torch.where(tau.abs() < 1e-3, torch.zeros_like(r), r)
        out += _barrier(r, r0, r_lim, w, cap).sum(dim=-1)
    return out


def barrier_thermal(env: "ManagerBasedRlEnv", r0: float = 0.50, r_lim: float = 0.55, w: float = 0.05, cap: float = 3.0,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Leg rms torque (hardware layer's 3 s EMA) / peak, summed over leg joints. Replaces hw.thermal_overload. Free below
    0.50 (the reserve gate), 1 /s at the 0.55 derate onset, capped at 3 /s (~0.62; P2DMid's front thigh runs 0.68)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import hw

    st = hw.state(env)
    r = st.tau2.sqrt() / st.peak.clamp(min=1e-3)
    names = list(env.scene[asset_cfg.name].joint_names)
    mask = torch.tensor([not n.endswith("_wheel_joint") for n in names], device=env.device)
    return (_barrier(r, r0, r_lim, w, cap) * mask).sum(dim=-1)


def barrier_power(env: "ManagerBasedRlEnv", p_lim: float = 1650.0, r0: float = 0.90, w: float = 0.05,
                  cap: float = 10.0) -> torch.Tensor:
    """Battery-side electrical power (hw layer: mech positive power + copper loss + idle) / p_lim. A BMS / driver current
    trip ends the run (GAIT_IDEAS_V3 11.3: 80 A peak at ~24 V is ~1.9 kW; cap the launch peak at 1.6-1.7 kW). Free below
    0.9 x p_lim, 1 /s at p_lim, capped at 10 /s (~1.12 x p_lim). One step stale (hw_step runs after the reward)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import hw

    st = hw.state(env)
    return _barrier(st.p_elec / p_lim, r0, 1.0, w, cap)



# ============================================================ payload (v4.1 fix)
@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def payload_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, zero_frac: float = 0.2, **kw) -> None:
    """plan_a.pseudo_inertia_whole_com at RESET with a RANDOM nominal share. The stock event pins the FIRST
    round(n * zero_frac) envs of the batch it is given; under the global interval timer that was the whole fleet, but a
    reset batch is 1-5 envs, where round(n * 0.2) = 0, so no env would ever run unloaded."""
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    if env_ids.numel() == 0:
        return
    zero = torch.rand(env_ids.numel(), device=env_ids.device) < zero_frac
    if zero.any():
        pa.pseudo_inertia_whole_com(env, env_ids[zero], zero_frac=1.0, **kw)
    if (~zero).any():
        pa.pseudo_inertia_whole_com(env, env_ids[~zero], zero_frac=0.0, **kw)


# ============================================================ gait (GAIT_IDEAS_V3 G1 / R4)
def rear_stroke_centre(env: "ManagerBasedRlEnv", command_name: str = "twist", x_min: float = -0.07, scale: float = 0.03,
                       vx_from: float = 4.5, tau_s: float = 0.5,
                       leg_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("RL_thigh_link", "RR_thigh_link"),
                                                                site_names=("RL_axle", "RR_axle"))) -> torch.Tensor:
    """((x_min - x_c)+ / scale)^2 summed over the rear legs, x_c = running mean (tau_s, ~1.5 strides) of the rear axle x
    relative to its thigh joint in the base frame. GAIT_IDEAS_V3 R4: the rear stroke centred ~0.12 m behind the hip
    makes the sweep knee-led and drives the rear calf past no-load (1.53 -> 0.97 x no-load when centred at -0.05 m in the
    gait lab). Penalises only the stroke CENTRE, not the stroke length. Dash commands on smooth ground only."""
    asset: Entity = env.scene[leg_cfg.name]
    d = asset.data
    rel_w = d.site_pos_w[:, leg_cfg.site_ids, :] - d.body_link_pos_w[:, leg_cfg.body_ids, :]
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
    x = quat_apply_inverse(q.reshape(-1, 4), rel_w.reshape(-1, 3)).view_as(rel_w)[..., 0]   # [N, 2]
    a = min(1.0, float(env.step_dt) / tau_s)
    ema = getattr(env, "_xt_v4_rear_x", None)
    if ema is None or ema.shape != x.shape:
        ema = x.clone()
    ema = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), x, (1.0 - a) * ema + a * x)
    env._xt_v4_rear_x = ema.detach()
    vx = env.command_manager.get_command(command_name)[:, 0]
    gate = (vx > vx_from).float() * terrain_smooth(env)
    return torch.square(torch.relu(x_min - ema) / scale).sum(dim=-1) * gate


GRAVITY_BIAS_MAX_RAD = 0.026   # set by v4_env_cfg.apply_v4; NOT a term param (params are written to deploy.yaml)


def gravity_biased(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Actor projected gravity with this episode's constant attitude-estimator bias (v4 scratch, sim2real).

    The robot does not measure gravity: its IMU fuses gyro and accelerometer into an attitude estimate, which carries a
    roll / pitch bias of ~0.5-2 deg (mounting, accelerometer bias, filter tuning) for the whole run. Training fed the true
    vector (+-0.05 per-step noise and 0-1 step delay only), so a balance policy could lean on an exact level reference it
    will not have on hardware (NEXT_RUN_PLAN 11.3 "IMU realism"). Per-episode bias, uniform in +-GRAVITY_BIAS_MAX_RAD (0.026 rad =
    1.5 deg) about the body x / y axes, drawn on the first step of each episode; small-angle rotation g + b x g, renormalised.
    Same width / name / params as the stock term (``__deploy_name__``), so the deploy contract is unchanged."""
    asset: Entity = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b
    b = getattr(env, "_xt_v4_att_bias", None)
    if b is None or b.shape[0] != g.shape[0]:
        b = torch.zeros(g.shape[0], 3, device=g.device)
        env._xt_v4_att_bias = b
    fresh = env.episode_length_buf <= 1
    if bool(fresh.any()):
        n = int(fresh.sum())
        b[fresh, :2] = (torch.rand(n, 2, device=g.device) * 2.0 - 1.0) * GRAVITY_BIAS_MAX_RAD
    g2 = g + torch.cross(b, g, dim=-1)
    return g2 / g2.norm(dim=-1, keepdim=True).clamp(min=1e-6)


gravity_biased.__deploy_name__ = "projected_gravity"
