"""v5 MDP terms (docs/V5_PLAN.md). The v4 terms (mdp/v4.py) are reused unchanged and imported, not copied; this
module holds only what v5 adds or changes. Every term returns a per-env tensor and takes a negative weight unless
stated.

    posture   base_height_band (2.4), hip_zero (2.10), roll_pose (2.10), front_axle_ahead (2.4), height_osc (2.4)
    gait      roll_quiet (2.2), idle_leg_dash (2.3)
    heading   yaw_still (2.6)
    motors    barrier_thermal_v5 (2.1: on the v5 slow-heat integrator, onset per env)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import v4

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_AXLES = ("FL_axle", "FR_axle", "RL_axle", "RR_axle")
_HIPS = ("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint")
_LEG_PITCH = tuple(f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("thigh", "calf"))
_THIGHS = ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")
_WHEELS = ("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint")


def _ids(env, names: tuple[str, ...], asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    key = "_xt_v5_ids_" + "_".join(names)
    ids = getattr(env, key, None)
    if ids is None:
        all_names = list(env.scene[asset_cfg.name].joint_names)
        ids = torch.tensor([all_names.index(n) for n in names], device=env.device)
        setattr(env, key, ids)
    return ids


def _fade(v: torch.Tensor, v_full: float, v_zero: float) -> torch.Tensor:
    """1 below v_full, 0 above v_zero, linear in between."""
    return ((v_zero - v) / max(v_zero - v_full, 1e-6)).clamp(0.0, 1.0)


# Pure-rolling ceiling of the WEAKEST randomised robot (strength 0.80, no-load 0.95, 24 V bus; legs at the default pose,
# deploy wheel PD, target clip 45 rad/s) at two rolling-resistance coefficients, measured 2026-11-24 (docs/V5_PLAN.md 10,
# scratchpad roll_corners.py): Crr 0.01 -> 3.13 m/s, Crr 0.15 -> 2.73 m/s (nominal robot: 3.51 / 3.25 on hard / grass).
WEAK_ROLL_CEIL = ((0.01, 3.13), (0.15, 2.73))
ROLL_RELEASE_FRAC = 0.90   # legs fully released at 90 % of that ceiling (tracking margin; grass blade drag not modelled)
ROLL_BLEND = 0.5           # m/s from full rolling-first cost to none


def _roll_fade(env: "ManagerBasedRlEnv", command_name: str, v_full: float, v_zero: float, adaptive: bool) -> torch.Tensor:
    """1 = full "roll, do not step" cost, 0 = legs free. adaptive: per env, from its rolling resistance (hw st.roll_crr,
    the organisers' contact counted as Crr 0.116): released by ROLL_RELEASE_FRAC x the weakest robot's rolling ceiling,
    over ROLL_BLEND m/s (hard ~2.3 -> 2.8, organisers' contact ~2.05 -> 2.55, grass ~2.25 -> 2.75 down to 2.0 -> 2.5).
    The fixed v_full / v_zero window is the fallback when the hw layer has no ground sample."""
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    if adaptive:
        from xterra_loco.mjlab.tasks.velocity.mdp import hw
        crr = getattr(hw.state(env), "roll_crr", None)
        if crr is not None:
            (c0, v0), (c1, v1) = WEAK_ROLL_CEIL
            v_z = ROLL_RELEASE_FRAC * (v0 + (crr - c0) * (v1 - v0) / (c1 - c0)).clamp(min=2.0, max=v0)
            return ((v_z - vx) / ROLL_BLEND).clamp(0.0, 1.0)
    return _fade(vx, v_full, v_zero)


LAT_VX_FULL, LAT_VX_ZERO = 1.5, 2.5   # a sideways command counts as stepping only at low forward speed


def _lat_slow(cmd: torch.Tensor) -> torch.Tensor:
    """1 at |vx cmd| <= 1.5, 0 from 2.5 m/s. 2026-11-25 21:00 (docs/V5_PLAN.md 10): the stepping gate tested |vy| alone,
    and the base command draws vy uniformly in +-1.0, so 57 % of Stride's envs counted as "stepping", 26 % of ALL envs
    at > 3 m/s among them (a dash with 0.5 m/s drift). Their stride imitation was zeroed (trot_roll_mimic 1.59 -> 0.60
    during imitation in every run since 07:12) and, with XT_V5_STRAFE2, their forward tracking kept at x1 through
    imitation, so rolling at 3.2 m/s out-paid copying the stride: no stride formed (C, A2)."""
    return _fade(cmd[:, 0].abs(), LAT_VX_FULL, LAT_VX_ZERO)


def _not_lateral(env: "ManagerBasedRlEnv", command_name: str, vy_full: float = 0.15, vy_zero: float = 0.3) -> torch.Tensor:
    """1 for |vy cmd| <= vy_full, 0 from vy_zero (linear between). The rolling-pose / rolling-quiet / front-axle terms
    are "roll, do not step" terms; a strafe needs steps, so they must stand down for lateral commands. Without this
    gate v5 P2B (A it 1600) stood still for every vy command: sim2sim vy 0.00 at 0.5 and 1.0 m/s (v3 P2B: 0.42 / 1.00;
    docs/V5_PLAN.md 10, 2026-11-24 fix). Same threshold as hip_zero's vy_max 0.2, smoothed to avoid a reward step.
    Only at low forward speed (_lat_slow): at >= 2.5 m/s a vy command is a drifting dash, rolled / strode, not stepped."""
    cmd = env.command_manager.get_command(command_name)
    return 1.0 - (1.0 - _fade(cmd[:, 1].abs(), vy_full, vy_zero)) * _lat_slow(cmd)


def lateral_scaled(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                   k_lat: float = 0.0, lateral_only: bool = False, **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """``lateral_only``: gate on sideways commands only (not in-place turns); k_lat > 1 boosts the term there.
    ``inner`` (dotted ``module:function``) x [1 - (1 - k_lat) * (1 - _not_stepping)]: k_lat of the term remains under a
    stepping command: sideways (|vy cmd| >= 0.3; full weight at <= 0.15) or an in-place turn (|wz| >= 0.1 at |vx| < 0.3). For the rolling-gait terms that charge every step a strafe
    takes (the trot-roll reference, which at vx 0 means "wheels still"; wheel airtime; the action rate). Reward-landscape
    matrix, 2026-11-25 (docs/V5_PLAN.md 10): under P2S's rewards standing still out-scored chain E's strafe, and A's
    P2S policy stood still for every sideways command (sim2sim and the training env, vy 0.00)."""
    val = v4._call(inner, env, **{**inner_params, **entity_cfgs})
    lat = 1.0 - (_not_lateral(env, command_name) if lateral_only else _not_stepping(env, command_name))
    return val * (1.0 - (1.0 - k_lat) * lat)


def stepping_kept(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                  **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """IRRL imitation, masked keep (2026-11-25, docs/V5_PLAN.md 10). The wrapped term sits in reward_phases' keep_terms
    (weight x1 throughout) and scales itself by the task scale everywhere EXCEPT under stepping commands (sideways /
    in-place turn): there it stays at x1 through imitation. The trot-roll reference has no stepping in it, so with every
    task term at 1e-6 Stride's imitation erased the S3 strafe and in-place yaw (A Stride it 400: vy 0.00, wz 0.07);
    keeping tracking globally instead paid an idle robot for vy / wz stillness in rolling envs (standing beat rolling at
    3.5 m/s). Identical to the unwrapped term once the task scale is 1 (after relaxation, and every non-IRRL stage)."""
    val = v4._call(inner, env, **{**inner_params, **entity_cfgs})
    s_task = float(getattr(env, "_xt_task_scale", 1.0))
    if s_task >= 1.0:
        return val
    step = 1.0 - _not_stepping(env, command_name)
    return val * (step + (1.0 - step) * s_task)


def _not_inplace_yaw(env: "ManagerBasedRlEnv", command_name: str, wz_full: float = 0.05, wz_zero: float = 0.1,
                     vx_max: float = 0.3) -> torch.Tensor:
    """0 for an in-place yaw command (|wz cmd| >= wz_zero while |vx cmd| < vx_max), 1 without one (|wz| <= wz_full),
    linear between. A slow in-place turn cannot be rolled: the wheel PD cannot break the 0.2 N.m wheel joint friction
    at the ~0.23 rad/s a 0.1 rad/s turn needs (v4.yaw_ratio_band docstring), so it is stick-slip or stepping, and the
    rolling-gait terms charged every step of it (2026-11-25: in-place 0.1 / 0.2 / 0.3 rad/s turned 1 / 5 / 45 % in v5
    P2S, 32 / 33 / 62 % in chain E P2DMid; benchmark band 80-120 %)."""
    cmd = env.command_manager.get_command(command_name)
    inplace = (cmd[:, 0].abs() < vx_max).float() * (1.0 - _fade(cmd[:, 2].abs(), wz_full, wz_zero))
    return 1.0 - inplace


def _not_stepping(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    """1 for rolling commands, 0 for commands a wheeled-legged robot meets by stepping: sideways (|vy| >= 0.3) or an
    in-place turn (|wz| >= 0.1 at |vx| < 0.3)."""
    return _not_lateral(env, command_name) * _not_inplace_yaw(env, command_name)


def _grounded(env, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    found = env.scene[sensor_name].data.found
    return (found.view(found.shape[0], -1)[:, :4] > 0).float()


# ============================================================ posture
def base_height_band(env: "ManagerBasedRlEnv", command_name: str = "base_pose", band: float = 0.02,
                     max_error: float = 0.15, lin_k: float = 0.0, sensor_name: str = "foot_terrain_patch",
                     axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """v4.base_height_terrain with a free band: relu(|height - target| - band)^2 (terrain-relative height, target =
    nominal 0.4405 + base_pose command, clamped at max_error, upright-gated). Held at every speed (docs 2.4)."""
    asset: Entity = env.scene[asset_cfg.name]
    h = env.scene[sensor_name].data.heights
    site_z = asset.data.site_pos_w[:, axle_cfg.site_ids, 2]
    mid = h.shape[-1] // 2
    hit = h[..., mid]
    miss = (env.scene[sensor_name].data.distances.view_as(h)[..., mid] < 0) | ~torch.isfinite(hit)
    ground = site_z - torch.nan_to_num(hit, nan=0.0)
    base_z = asset.data.root_link_pos_w[:, 2]
    term = env.command_manager.get_term(command_name)
    target = term.cfg.default_height + env.command_manager.get_command(command_name)[:, 0]
    ground = torch.where(miss, (base_z - target).unsqueeze(-1).expand_as(ground), ground)
    err = (base_z - ground.mean(dim=-1) - target).abs().clamp(max=max_error)
    up = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    # lin_k (2026-11-24, docs/SIM2REAL.md 3.5): a linear pull beyond the band. The quadratic alone cost ~0.01 /s at the
    # measured 5 cm crouch at 5 m/s (0.385 m vs 0.4405), next to ~1 /s of smoothness cost, so the policy ignored it.
    x = torch.relu(err - band)
    # the linear pull applies only where the pose command asks for the nominal height (the deployment case; hardware always
    # sends it). Pose-command envs (height offsets -0.30..+0.05 m on 40-70 % of envs) keep the plain quadratic: with the
    # linear term there, ignoring a crouch command cost ~1.5 /s instead of ~0.17 /s and pose-following (not in the PS)
    # outweighed the stride and the strafe (Stride start, 2026-11-25 02:00; docs/V5_PLAN.md 10).
    nominal = (env.command_manager.get_command(command_name)[:, 0].abs() < 0.01).float()
    return (torch.square(x) + lin_k * nominal * x) * up


def height_osc(env: "ManagerBasedRlEnv", thr: float = 0.15, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """relu(|base vertical velocity| - thr)^2: large height changes while moving (the meet; TARGET_METRICS 4.3)."""
    vz = env.scene[asset_cfg.name].data.root_link_lin_vel_w[:, 2]
    return torch.square(torch.relu(vz.abs() - thr))


def hip_zero(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.03, vy_max: float = 0.2,
             wz_max: float = 0.3, lin_k: float = 0.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over hips relu(|q_hip| - tol)^2 while the lateral and yaw commands are small. The parent rolls with the
    hips splayed +-0.165 rad at 1 m/s (track 0.40 -> 0.51 m) holding 5.4 N.m RMS each (docs 2.10)."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, _ids(env, _HIPS)]
    cmd = env.command_manager.get_command(command_name)
    # sideways exemption only at low forward speed (2026-11-25 21:00, _lat_slow): it exempted ~half of all envs at any
    # speed (vy uniform +-1.0), so hips were unpriced in fast drifting dashes (A P2C hip 0.068 rad; the meet: hips at 0)
    lat = (cmd[:, 1].abs() >= vy_max).float() * _lat_slow(cmd)
    gate = (1.0 - lat) * (cmd[:, 2].abs() < wz_max).float()
    x = torch.relu(q.abs() - tol)   # lin_k: linear pull beyond tol (the meet: "keep the hips at zero"; 0.08-0.10 rad measured)
    # in-place turns (|wz| >= 0.1 at |vx| < 0.3): the linear pull stands down (a slow pivot uses ~0.1 rad of hip: the
    # linear part cost it -0.38 to -0.50 / step and made the dead zone), the quadratic stays so splay is still priced
    # (Mehul: hips widening or going inwards = COT and wheel collisions). 2026-11-25
    lin = (lin_k * _not_inplace_yaw(env, command_name)).unsqueeze(-1)
    return (torch.square(x) + lin * x).sum(-1) * gate


def roll_pose(env: "ManagerBasedRlEnv", command_name: str = "twist", v_full: float = 2.5, v_zero: float = 3.3,
              tol: float = 0.08, adaptive: bool = False, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Thigh / calf distance from the default pose beyond tol, while rolling (|vx cmd| < v_full, fading out by v_zero).
    The parent's rear thighs sit 0.17-0.25 rad back while rolling (docs 2.10)."""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, _LEG_PITCH)
    dq = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    fade = _roll_fade(env, command_name, v_full, v_zero, adaptive)
    return torch.square(torch.relu(dq.abs() - tol)).sum(-1) * fade * _not_stepping(env, command_name)


def front_axle_ahead(env: "ManagerBasedRlEnv", x_min: float = -0.02,
                     axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                     hip_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("FL_thigh_link", "FR_thigh_link")),
                     command_name: str = "twist", v_full: float = 2.5, v_zero: float = 3.3, adaptive: bool = False,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over the grounded front wheels of relu(x_min - dx)^2, dx = front axle x minus its hip (thigh joint) x in the
    body frame. The meet: front wheels must sit under the front hips (behind them: falls forward when kicked from
    behind, costs COT). Default pose: dx = +0.008 m; x_min -0.02 allows 2 cm behind."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    dp = d.site_pos_w[:, axle_cfg.site_ids[:2], :] - d.body_link_pos_w[:, hip_cfg.body_ids, :]
    qb = d.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
    dx = quat_apply_inverse(qb.reshape(-1, 4), dp.reshape(-1, 3)).view(-1, 2, 3)[..., 0]
    fade = _roll_fade(env, command_name, v_full, v_zero, adaptive)   # rolling only: a stride sweeps the wheel behind the hip
    return ((torch.square(torch.relu(x_min - dx)) * _grounded(env)[:, :2]).sum(-1) * fade
            * _not_stepping(env, command_name))


# ============================================================ gait
def roll_quiet(env: "ManagerBasedRlEnv", command_name: str = "twist", v_full: float = 2.5, v_zero: float = 3.3,
               lift_w: float = 1.0, adaptive: bool = False, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Rolling first (docs 2.2): leg pitch-joint speed^2 plus lifted wheels, full below v_full, fading to 0 at v_zero.
    Every randomised robot can roll to 2.5 m/s with thrust to spare (v3.1 wheel: nominal 3.4-3.5 m/s)."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, _ids(env, _LEG_PITCH)]
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    lifted = 4.0 - _grounded(env).sum(-1)
    return ((torch.square(qd).sum(-1) + lift_w * lifted) * _roll_fade(env, command_name, v_full, v_zero, adaptive)
            * (vx > 0.1).float() * _not_stepping(env, command_name))


def idle_leg_dash(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 3.5,
                  wheel_min: float = 40.0, thigh_rms_max: float = 2.0, tau_s: float = 0.4, grace_s: float = 2.0,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """The v4 collapse mode (docs 2.3; V4_FAILURE_ANALYSIS 5): at cmd > v_min, after the launch grace, on smooth ground,
    1 when the grounded wheels average above wheel_min rad/s AND the thigh speed RMS over ~tau_s is below
    thigh_rms_max. Costs nothing to a striding policy."""
    d = env.scene[asset_cfg.name].data
    th = d.joint_vel[:, _ids(env, _THIGHS)]
    ema = getattr(env, "_xt_v5_thigh_ms", None)
    if ema is None or ema.shape[0] != th.shape[0]:
        ema = torch.zeros(th.shape[0], device=env.device)
    a = min(1.0, float(env.step_dt) / tau_s)
    ema = torch.where(env.episode_length_buf <= 1, torch.square(th).mean(-1), (1 - a) * ema + a * torch.square(th).mean(-1))
    env._xt_v5_thigh_ms = ema.detach()
    g = _grounded(env)
    w = (d.joint_vel[:, _ids(env, _WHEELS)].abs() * g).sum(-1) / g.sum(-1).clamp(min=1.0)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    steady = (steps.float() * float(env.step_dt) >= grace_s).float()
    idle = ((w > wheel_min) & (ema.sqrt() < thigh_rms_max)).float()
    return idle * (cmd > v_min).float() * steady * v4.terrain_smooth(env)


# ============================================================ heading
def yaw_still(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.03, cmd_tol: float = 0.01,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """relu(|yaw rate| - tol)^2 when no yaw is commanded, at every speed, from t = 0 (the parent weaves +-0.2 rad/s at
    3 m/s and kicks to -0.49 rad/s at launch; docs 2.6)."""
    wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    return torch.square(torch.relu(wz.abs() - tol)) * (cmd_wz.abs() < cmd_tol).float()


def yaw_still_slow(env: "ManagerBasedRlEnv", command_name: str = "twist", tau: float = 1.0, tol: float = 0.012,
                   cmd_tol: float = 0.01, cap: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v9: min(relu(|running mean (tau) of yaw rate| - tol), cap) when no yaw is commanded. yaw_still (and
    yaw_rate_straight) price the INSTANTANEOUS rate, which on A1 is the stride wobble (+-0.1-0.24 rad/s): removing the drift
    changes their charge by ~0 at any weight (analysis/v9_tests_2026-11-28/traces/yaw_terms.py). The 1 s mean sees only the
    drift: 70-85 % of its launch charge is removable (yaw_slow.py). tol 0.012 = the actor's gyro-bias DR at width 0.6, below
    which the policy cannot observe a bias. The mean restarts on an episode start and on a yaw-command change."""
    wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    ema = getattr(env, "_xt_v9_wz_ema", None)
    last = getattr(env, "_xt_v9_wz_cmd", None)
    if ema is None or ema.shape != wz.shape:
        ema, last = torch.zeros_like(wz), cmd_wz.clone()
    fresh = (env.episode_length_buf <= 1) | ((cmd_wz - last).abs() > 0.05)
    a = min(1.0, float(env.step_dt) / tau)
    ema = torch.where(fresh, torch.zeros_like(ema), (1.0 - a) * ema + a * wz)
    env._xt_v9_wz_ema, env._xt_v9_wz_cmd = ema.detach(), cmd_wz.clone()
    return torch.relu(ema.abs() - tol).clamp(max=cap) * (cmd_wz.abs() < cmd_tol).float()


def joint_stop_barrier(env: "ManagerBasedRlEnv", m0: float = 0.15, m_lim: float = 0.05, w: float = 0.02, cap: float = 10.0,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v9.3: hard-stop margin as a v4 exponential barrier, summed over thigh / calf. margin = distance of the ACTUAL joint
    position to the nearer MJCF stop (hw._LEG_RANGES = the MJCF ranges). Free above m0 (0.15 rad), 1 /s at m_lim (0.05 rad),
    e-fold every w (0.02 rad) closer, capped per joint. hw.joint_pos_soft_limit is linear (A1's rear calf 33 mrad from the
    stop cost ~0.7 /s; A2 went 26 mrad past it)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    asset = env.scene[asset_cfg.name]
    ids, lo, hi, _ = hw._range_tensors(env, asset)
    q = asset.data.joint_pos[:, ids]
    margin = torch.minimum(q - lo, hi - q)
    return v4._barrier(-margin, -m0, -m_lim, w, cap).sum(-1)


def barrier_speed_sustained(env: "ManagerBasedRlEnv", r0: float = 0.95, tau: float = 1.0, x_ref: float = 0.02,
                            w: float = 0.01, cap: float = 5.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v9.3: SUSTAINED leg over-speed. x = running mean (time constant tau) of relu(|w| / net no-load - r0) per leg joint;
    cost = expm1(x / w) / expm1(x_ref / w), capped, summed. A one-off spike (an obstacle: 0.1 s at 1.10x adds ~0.015 x 0.1)
    barely moves x; running past no-load on every stride (A1's rear calf at 6.5 m/s: excess up to 0.12 for ~30 % of the
    time, x ~0.02) costs 1 /s per joint and rises exponentially beyond. Reset at episode start."""
    asset = env.scene[asset_cfg.name]
    r = torch.cat([asset.data.joint_vel[:, act.target_ids].abs() / v4._MM.net_noload(act).clamp(min=1e-3)
                   for act in v4._legs(asset)], dim=-1)
    ex = torch.relu(r - r0)
    a = min(1.0, float(env.step_dt) / tau)
    ema = getattr(env, "_xt_v93_spd_ema", None)
    if ema is None or ema.shape != ex.shape:
        ema = torch.zeros_like(ex)
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
    ema = torch.where(fresh, torch.zeros_like(ema), (1.0 - a) * ema + a * ex)
    env._xt_v93_spd_ema = ema.detach()
    return (torch.expm1(ema / w) / math.expm1(x_ref / w)).clamp(max=cap).sum(-1)


# ============================================================ motors
def thermal_horizon(env: "ManagerBasedRlEnv", command_name: str = "twist", h_dash: float = 20.0,
                    v_dash: float = 4.0, lead_k: float = 10.0, p: float = 20.0, cap: float = 3.0,
                    h_run: float | None = None, conv_speed: str = "achieved") -> torch.Tensor:
    """Toyota's steady-state temperature reward (arXiv 2611.22231, eq. 5-9) adapted to a short dash on shared robots
    (docs/V5_PLAN.md 2.1c). Per joint, with the 1 s-averaged heat input P and the true simulated temperature T:
        T_ss  = T_amb + P R / (1 + c_v |v|)              (steady state)
        T_H   = T_ss + (T - T_ss) exp(-H / tau),  tau = R C / (1 + c_v |v|)
        |v|   = the ACHIEVED planar body speed (conv_speed="achieved", default since 2026-11-26), the speed the simulated
                plant cools with (hw._derate_v5_step); "commanded" = |v_cmd| as Toyota, which over-states the cooling of a
                robot slower than its command (launch, stall, under-tracking: ~4 % at 5.5 of 6 m/s, ~1.9x when stuck)
        H     = h_dash at dash commands (|v_cmd| >= v_dash): will this joint reach the derate knee within one dash?
              = infinity (T_H = T_ss) below: normal operation must be sustainable (Toyota's original criterion)
        T*    = relu(T_H - (T_knee - lead_k)) / lead_k     (0 until lead_k below the knee, 1 at the knee)
        r     = || T* ||_p over the derating joints, p = 20 (the hottest joint dominates), capped
    A cool robot dashing at full power pays nothing (its motors cannot reach the knee in 20 s); a robot that starts hot
    pays for every gait that would push a joint into derate before the dash ends. The policy stays blind; only the
    reward uses the simulated temperature. Falls back to 0 when the v5 thermal model is off."""
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    st = hw.state(env)
    if getattr(st, "d5", None) is None:
        return torch.zeros(env.num_envs, device=env.device)
    vc = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1, keepdim=True)
    if conv_speed == "achieved":
        va = torch.norm(env.scene[_ROBOT.name].data.root_link_lin_vel_b[:, :2], dim=-1, keepdim=True)
    elif conv_speed == "commanded":
        va = vc
    else:
        raise ValueError(f"thermal_horizon: conv_speed {conv_speed!r} (achieved | commanded)")
    conv = 1.0 + st.d5["c_v"] * va
    t_ss = st.d5_t_amb + st.d5_pbar * st.d5_R / conv
    tau = st.d5_R * st.d5_C / conv
    dash = vc >= v_dash
    # h_run (2026-11-24 fix, docs/V5_PLAN.md 10): a FINITE horizon below the dash too. The infinite one (T_H = T_ss) asked
    # "would this gait overheat if held forever" (R C = 4-30 min); chain E's strafe (legs ~98 W) scored -4.5 / step vs
    # -0.19 standing and v5 never learnt to strafe. 120 s = one task run: a cool robot pays nothing, a hot one still pays.
    far = torch.exp(-h_run / tau) if h_run is not None else torch.zeros_like(tau)
    decay = torch.where(dash, torch.exp(-h_dash / tau), far)
    t_h = t_ss + (st.d5_T - t_ss) * decay
    x = torch.relu(t_h - (st.d5_t_k1 - lead_k)) / lead_k * st.d5_mask.float()
    return (x.clamp(max=cap) ** p).mean(-1).pow(1.0 / p) * (st.d5_mask.float().mean() > 0).float()


# ============================================================ launch / braking / turning reference (docs 2.6)
def _vref(env, command_name: str = "twist", a_range: tuple[float, float] = (2.0, 3.0), a_dec: float = 3.0,
          a_lat: float = 4.5, jerk: float = 8.0, overcap_margin: float | None = None, vx_phys_max: float | None = None,
          asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Per-env forward speed reference, updated once per control step: follows the commanded vx with acceleration
    <= a_max (drawn per episode from a_range), deceleration <= a_dec, and a grip limit: with a yaw command the target
    is capped at a_lat / |wz| (slow down, then turn); a_lat = the chain's own command clamp (max_lat_acc 4.5). Starts each episode at the robot's own speed. The policy never
    observes it; only the speed rewards use it (vref_wrapped).

    v6 (docs/V5_ISSUES.md register 2, 3h PA10, N3 / N20): a_range is a single value (3 m/s^2, jerk 15 m/s^3), so the
    reference is the same for every launch and inferable from the command and the robot's own speed.
    overcap_margin (N4, A4): a forward command above the speed curriculum's cap + margin means "your fastest": the
    reference is capped at cap + margin (the probe lane's own top), so over-cap commands up to the deploy maximum are
    trained and judged against the speed the stage can reach, not against an unreachable command."""
    key = int(env.common_step_counter)
    c = getattr(env, "_xt_v5_vref_cache", None)
    if c is not None and c[0] == key:
        return c[1]
    cmd = env.command_manager.get_command(command_name)
    vx_cmd, wz = cmd[:, 0], cmd[:, 2]
    # per-robot grip: min(a_lat, 0.6 mu_min g), mu_min = the lowest wheel friction this env drew (surface model)
    gids = getattr(env, "_xt_v5_wheel_gids", None)
    if gids is None:
        try:
            mjm = env.sim.mj_model
            gids = torch.tensor([mjm.geom(f"robot/{L}_wheel_collision").id for L in ("FL", "FR", "RL", "RR")], device=env.device)
        except Exception:  # noqa: BLE001
            gids = torch.zeros(0, dtype=torch.long, device=env.device)
        env._xt_v5_wheel_gids = gids
    a_grip = torch.full_like(vx_cmd, a_lat)
    if gids.numel() > 0:
        fr = env.sim.model.geom_friction
        mu = fr[:, gids, 0].amin(-1) if fr.dim() == 3 else fr[gids, 0].amin().expand_as(vx_cmd)
        a_grip = torch.minimum(a_grip, 0.6 * mu * 9.81)
    target = torch.where(wz.abs() > 0.05, torch.sign(vx_cmd) * torch.minimum(vx_cmd.abs(), a_grip / wz.abs().clamp(min=1e-3)),
                         vx_cmd)
    cap = getattr(env, "_xt_speed_cap", None)
    top = None
    if overcap_margin is not None and cap is not None:
        top = torch.full_like(target, float(cap) + float(overcap_margin))
    if vx_phys_max is not None:
        # F3 item 1 "min(cmd, achievable top speed)": never above what THIS robot's battery delivers (measured curve,
        # docs/SIM2REAL.md: 29.4 V -> 6.49 m/s, 25.2 V -> 6.04 m/s, ~0.107 m/s per V). A sagged robot judged against
        # 6.5 m/s chased an unreachable reference: the A4 / A1 stall trap.
        from xterra_loco.mjlab.tasks.velocity.mdp import hw
        voc = getattr(hw.state(env), "v_oc", None)
        ach = torch.full_like(target, float(vx_phys_max))
        if voc is not None and voc.shape == target.shape:
            ach = torch.minimum(ach, 6.49 - 0.107 * (29.4 - voc))
        top = ach if top is None else torch.minimum(top, ach)
    if top is not None:
        target = torch.where(target > 0, torch.minimum(target, top), target)
    n, d = env.num_envs, env.device
    v = getattr(env, "_xt_v5_vref", None)
    amax = getattr(env, "_xt_v5_amax", None)
    if v is None or v.shape[0] != n:
        v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0].clone()
        amax = a_range[0] + torch.rand(n, device=d) * (a_range[1] - a_range[0])
    fresh = env.episode_length_buf <= 1
    if fresh.any():
        v = torch.where(fresh, env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0], v)
        amax = torch.where(fresh, a_range[0] + torch.rand(n, device=d) * (a_range[1] - a_range[0]), amax)
    dt = float(env.step_dt)
    up = target.abs() > v.abs()   # speeding up (either direction) is limited by a_max, slowing down by a_dec
    alim = torch.where(up, amax, torch.full_like(amax, a_dec))
    acc = getattr(env, "_xt_v5_aref", None)
    if acc is None or acc.shape[0] != n:
        acc = torch.zeros(n, device=d)
    acc = torch.where(fresh, torch.zeros_like(acc), acc)
    e = target - v
    # jerk-limited approach: the acceleration moves by <= jerk dt per step, is capped by alim, and by sqrt(2 jerk |e|)
    # so it reaches zero as v reaches the target (no overshoot)
    a_cap = torch.minimum(alim, torch.sqrt(2.0 * jerk * e.abs()))
    a_des = torch.sign(e) * a_cap
    acc = acc + (a_des - acc).clamp(-jerk * dt, jerk * dt)
    step = acc * dt
    v = torch.where(step.abs() >= e.abs(), target, v + step)
    env._xt_v5_aref = acc.detach()
    env._xt_v5_vref, env._xt_v5_amax = v.detach(), amax
    env._xt_v5_vref_cache = (key, env._xt_v5_vref)
    return env._xt_v5_vref


def vref_wrapped(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                 a_range: tuple[float, float] = (2.0, 3.0), a_dec: float = 3.0, a_lat: float = 4.5,
                 jerk: float = 8.0, overcap_margin: float | None = None, vx_phys_max: float | None = None,
                 **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """``inner`` evaluated with the forward command replaced by the ramped reference (_vref); restored afterwards.
    Every wrapped term must pass the same reference parameters: _vref is computed once per step (cached)."""
    vref = _vref(env, command_name, a_range, a_dec, a_lat, jerk, overcap_margin, vx_phys_max)
    cmd = env.command_manager.get_command(command_name)
    saved = cmd[:, 0].clone()
    try:
        cmd[:, 0] = vref
        return v4._call(inner, env, **{**inner_params, **entity_cfgs})
    finally:
        cmd[:, 0] = saved


def launch_overshoot(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.1,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """relu(vx - (vref + tol))^2 for forward motion: no overshoot of the ramped reference (peak = command)."""
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    vref = _vref(env, command_name)
    return torch.square(torch.relu(vx - vref - tol)) * (vref > 0.2).float()


def launch_pitch(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.08, launch_s: float = 2.0,
                 launch_gain: float = 2.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """relu(|body pitch| - tol)^2, doubled in the first launch_s after a command change (the meet: no nose-dive at
    high acceleration; the parent dips 11 cm and pitches at every launch)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    pitch = torch.atan2(-g[:, 0], -g[:, 2])
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    gain = torch.where(steps.float() * float(env.step_dt) < launch_s, launch_gain, 1.0)
    return torch.square(torch.relu(pitch.abs() - tol)) * gain


def v8_launch_pitch(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.05, cap: float = 0.2,
                    window_s: float = 2.5, vx_min: float = 1.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v8: min(relu(|pitch| - tol), cap)^2 during the first window_s after a reset or a command change with a
    forward command above vx_min, on smooth ground only (on slopes and blocks a pitched body is correct). The older
    launch_pitch (tol 0.08, weight -5) cost 0.15 / s at 9 deg against ~28 / s of reward and stays as it was."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    pitch = torch.atan2(-g[:, 0], -g[:, 2])
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    cmd = env.command_manager.get_command(command_name)
    on = (steps.float() * float(env.step_dt) < window_s) & (cmd[:, 0].abs() > vx_min)
    from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4
    try:
        smooth = _v4.terrain_smooth(env).float()
    except Exception:  # noqa: BLE001  a task without the terrain scan: treat as smooth
        smooth = torch.ones_like(pitch)
    return torch.square(torch.relu(pitch.abs() - tol).clamp(max=cap)) * on.float() * smooth


def leg_power_dash(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 3.0,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Leg mechanical power sum |tau w| / (m g) at forward commands above v_min, NOT gated on tracking: heavy leg use
    while failing to reach the speed is charged too (the meet: "using so much legs at 5 m/s and not even achieving").
    Small weight; ecot_v5 is the main COT term."""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, _HIPS + _LEG_PITCH)
    p = (asset.data.qfrc_actuator[:, ids] * asset.data.joint_vel[:, ids]).abs().sum(-1)
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return p / (mass * 9.81) * (cmd > v_min).float()


def rear_axle_under_hip(env: "ManagerBasedRlEnv", x_min: float = -0.14,
                        axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                        hip_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("RL_thigh_link", "RR_thigh_link")),
                        asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over grounded rear wheels of relu(x_min - dx)^2, dx = rear axle x minus its hip x (body frame). Default
    stance dx = -0.085 m; x_min -0.14 lets the stride stroke work but stops the wheels trailing far behind the hips
    (the meet: wheels behind the hips cost forward stability)."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    d = env.scene[asset_cfg.name].data
    dp = d.site_pos_w[:, axle_cfg.site_ids[2:], :] - d.body_link_pos_w[:, hip_cfg.body_ids, :]
    qb = d.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
    dx = quat_apply_inverse(qb.reshape(-1, 4), dp.reshape(-1, 3)).view(-1, 2, 3)[..., 0]
    return (torch.square(torch.relu(x_min - dx)) * _grounded(env)[:, 2:]).sum(-1)


# ============================================================ standing, lateral, smoothness, impacts, COT
def stand_hold(env: "ManagerBasedRlEnv", command_name: str = "twist", xy_w: float = 4.0,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """At zero command: leg joint distance from the default pose^2 + xy_w * base horizontal speed^2 (the meet:
    drifting at zero velocity; "a simple joint position penalty")."""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, _HIPS + _LEG_PITCH)
    dq = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    vxy = asset.data.root_link_lin_vel_b[:, :2]
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :3].abs().amax(-1) < 0.05).float()
    return (torch.square(dq).sum(-1) + xy_w * torch.square(vxy).sum(-1)) * still


def lateral_roll(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.05, vy_min: float = 0.2,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """relu(|body roll| - tol)^2 while moving sideways (the meet: leaning in vy passes on flat, falls on rocks)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    vy = env.command_manager.get_command(command_name)[:, 1]
    return torch.square(torch.relu(roll.abs() - tol)) * (vy.abs() > vy_min).float()


def torque_jerk(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """||tau_t - 2 tau_{t-1} + tau_{t-2}||^2 over the leg joints at the control step (second difference of torque)."""
    d = env.scene[asset_cfg.name].data
    ids = _ids(env, _HIPS + _LEG_PITCH)
    tau = d.qfrc_actuator[:, ids]
    p1, p2 = getattr(env, "_xt_v5_tau1", None), getattr(env, "_xt_v5_tau2", None)
    if p1 is None or p1.shape != tau.shape:
        p1, p2 = tau.clone(), tau.clone()
    fresh = (env.episode_length_buf <= 2).unsqueeze(-1)
    out = torch.where(fresh, torch.zeros_like(tau), torch.square(tau - 2 * p1 + p2)).sum(-1)
    env._xt_v5_tau2, env._xt_v5_tau1 = p1.detach(), tau.detach().clone()
    return out


def impact_force(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact", k: float = 1.5,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over wheels of (relu(F_n - k x static share) / static share)^2 (large contact forces; the meet)."""
    asset = env.scene[asset_cfg.name]
    try:
        f = env.scene[sensor_name].data.force
    except Exception:  # noqa: BLE001
        return torch.zeros(env.num_envs, device=env.device)
    fn = f.reshape(env.num_envs, -1, 3)[:, :4, 2].abs()
    share = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1, keepdim=True) * 9.81 / 4.0
    return torch.square(torch.relu(fn - k * share) / share).sum(-1)


def ecot_v5(env: "ManagerBasedRlEnv", command_name: str = "twist", band: float = 0.05, clip: float = 3.0,
            asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(sum |tau w| + copper - nothing for idle) / (m g max(cmd, 0.5)), charged only while |v - cmd| <= band x cmd, so
    the policy cannot buy COT by under-tracking (docs 2.9). Braking work counts (the benchmark and the battery pay it)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    asset = env.scene[asset_cfg.name]
    st = hw.state(env, asset_cfg)
    nj = st.kcu.numel()
    tau, qd = asset.data.qfrc_actuator[:, :nj], asset.data.joint_vel[:, :nj]
    p = (tau * qd).abs().sum(-1) + (st.kcu * tau * tau).sum(-1)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1)
    on = ((vx - cmd).abs() <= band * cmd.abs().clamp(min=0.5)) & (cmd.abs() > 0.2)
    return (p / (mass * 9.81 * cmd.abs().clamp(min=0.5))).clamp(max=clip) * on.float()


# ============================================================ monitor
def v5_monitor(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist", grace_s: float = 3.0,
               asset_cfg: SceneEntityCfg = _ROBOT) -> dict[str, torch.Tensor]:
    """Curriculum-slot logger (no state change): relative forward-speed error |vx - cmd| / cmd of steady forward envs
    (>= grace_s since the last command change) by command bin and by surface (0 hard, 1 dry grass, 2 wet grass);
    lateral tracking ratio; mean derate factor; idle-legs share at cmd > 3.5. The v4 collapse was invisible in the
    pooled error; this makes it visible."""
    del env_ids
    d = env.scene[asset_cfg.name].data
    cmd = env.command_manager.get_command(command_name)
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    steady = steps.float() * float(env.step_dt) >= grace_s
    vx, cx = d.root_link_lin_vel_b[:, 0], cmd[:, 0]
    rel = (vx - cx).abs() / cx.abs().clamp(min=0.3)
    out: dict[str, torch.Tensor] = {}
    nan = torch.tensor(float("nan"), device=env.device)
    for lo in range(1, 7):
        m = steady & (cx >= lo) & (cx < lo + 1)
        out[f"err_vx_{lo}_{lo + 1}"] = rel[m].mean() if m.any() else nan
    # "clean" bins (docs/MEASURING_SPEED.md): only smooth ground (where the speed terms act; slowing on blocks / curbs is
    # allowed by design) and near-straight forward commands (|wz|, |vy| < 0.3). The pooled bins above also count stepped
    # tiles, turns and strafes, so in P2C on they read 0.2-0.4 even when straight-line tracking is a few per cent.
    # errc = mean |error| / command, biasc = mean signed (v - cmd) / command (negative = slow).
    try:
        from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4
        smooth = _v4.terrain_smooth(env) > 0.5
    except Exception:  # noqa: BLE001  no terrain scan in this stage: all ground counts as smooth
        smooth = torch.ones_like(steady)
    clean = steady & smooth & (cmd[:, 2].abs() < 0.3) & (cmd[:, 1].abs() < 0.3)
    signed = (vx - cx) / cx.abs().clamp(min=0.3)
    for lo in range(1, 7):
        m = clean & (cx >= lo) & (cx < lo + 1)
        out[f"errc_vx_{lo}_{lo + 1}"] = rel[m].mean() if m.any() else nan
        out[f"biasc_vx_{lo}_{lo + 1}"] = signed[m].mean() if m.any() else nan
    out["clean_share"] = clean.float().mean()
    srf = getattr(env, "_xt_v4_surface", None)
    fwd = steady & (cx > 1.0)
    if srf is not None:
        for k, nm in ((0, "hard"), (1, "dry_grass"), (2, "wet_grass")):
            m = fwd & (srf == k)
            out[f"err_vx_{nm}"] = rel[m].mean() if m.any() else nan
    lat = steady & (cmd[:, 1].abs() > 0.3)
    out["vy_ratio"] = (d.root_link_lin_vel_b[lat, 1] / cmd[lat, 1]).mean() if lat.any() else nan
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    st = hw.state(env)
    out["derate_mean"] = st.derate.mean() if getattr(st, "derate", None) is not None and torch.is_tensor(st.derate) else nan
    out["derate_min"] = st.derate.amin(-1).mean() if getattr(st, "derate", None) is not None and torch.is_tensor(st.derate) else nan
    return out


# ============================================================ v6 fixes (2026-11-26, docs/V5_ISSUES.md "Chain audit")
# R1: on stepped ground v5 gated every speed term off and left rough_progress, a Gaussian around 40 % of the command
# that pays ~0 below 1 m/s at a 6.5 m/s command: stopping was free and A learnt to stand at blocks (benchmark: 77 of 120
# Monte Carlo runs stalled at P2E). R2: the terrain curriculum demoted every slow or self-collided episode, so stepped
# tiles stayed at level 2-3 of 9 for the whole chain. R4: the speed band ignored reverse and <= 1 m/s and had a
# 0.15 m/s free zone. R7: in-place turns could skid and drift for free. R3: wheel-on-wheel contacts on obstacles.
STEPPED_TERRAINS = ("blocks", "curbs_up", "curbs_down", "stairs_up", "stairs_down", "stepping")


def _stepped(env) -> torch.Tensor:
    """[N] 1 on stepped ground (a step edge in the terrain scan), 0 on smooth ground: 1 - v4.terrain_smooth."""
    return 1.0 - v4.terrain_smooth(env)


def _v_target_step(cmd_vx: torch.Tensor, v_step: float) -> torch.Tensor:
    return cmd_vx.abs().clamp(max=v_step)


def step_progress(env: "ManagerBasedRlEnv", command_name: str = "twist", v_step: float = 3.0, vx_min: float = 0.3,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(+) R1. On stepped ground only: progress along the command, LINEAR from a standstill, sign(cmd) vx / v_t clipped
    to [0, 1], v_t = min(|cmd vx|, v_step). Any forward motion pays, so stopping at an obstacle is never the optimum.
    0 on smooth ground (the normal speed terms act there) and for |cmd vx| <= vx_min."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    vt = _v_target_step(cmd, v_step).clamp(min=1e-3)
    prog = (torch.sign(cmd) * vx / vt).clamp(0.0, 1.0)
    return prog * (cmd.abs() > vx_min).float() * _stepped(env)


def step_deficit(env: "ManagerBasedRlEnv", command_name: str = "twist", v_step: float = 3.0, vx_min: float = 0.3,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) R1. On stepped ground only: relu(v_t - sign(cmd) vx), v_t = min(|cmd vx|, v_step): the dash terms' deficit
    penalty against a LOWERED target instead of switching them off. Slowing to v_step on blocks is free; below it costs
    linearly (from a standstill at a 6.5 m/s command: 3.0 /step-unit)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    short = torch.relu(_v_target_step(cmd, v_step) - torch.sign(cmd) * vx)
    return short * (cmd.abs() > vx_min).float() * _stepped(env)


def speed_band_v6(env: "ManagerBasedRlEnv", command_name: str = "twist", vx_min: float = 0.3, wz_max: float = 0.3,
                  tol: float = 0.05, scale: float = 0.5, lin_k: float = 0.5, lin_tol_rel: float = 0.02,
                  lin_tol_min: float = 0.05, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) R4. hw.forward_speed_band made symmetric: |cmd vx| > vx_min in BOTH directions (was cmd vx > 1.0, so reverse
    and 1 m/s had no band), quadratic beyond tol 0.05 (was 0.15) and the linear pull beyond 2 % (min 0.05) at EVERY
    speed (was only below 4 m/s). Inside the old free zone v5's energy / smoothness costs parked the robot ~0.1 m/s
    slow; this keeps a gradient there."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    c = cmd[:, 0]
    err = (vx - c).abs()
    gate = ((c.abs() > vx_min) & (cmd[:, 2].abs() < wz_max)).float()
    out = torch.square(torch.relu(err - tol) / scale)
    tol_l = (c.abs() * lin_tol_rel).clamp(min=lin_tol_min)
    out = out + lin_k * torch.relu(err - tol_l)
    return out * gate


def inplace_drift(env: "ManagerBasedRlEnv", command_name: str = "twist", lin_max: float = 0.05, wz_min: float = 0.05,
                  tol: float = 0.03, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) R7. Base translation during an in-place yaw command: relu(|v_xy| - tol) when |cmd vx|, |cmd vy| < lin_max and
    |cmd wz| > wz_min. A turned by skid-steering and wandered 0.07-0.10 m/s off the spot (chain E 0.02)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=-1)
    inplace = (cmd[:, 0].abs() < lin_max) & (cmd[:, 1].abs() < lin_max) & (cmd[:, 2].abs() > wz_min)
    return torch.relu(v - tol) * inplace.float()


def wheel_gap(env: "ManagerBasedRlEnv", onset: float = 0.24, scale: float = 0.04, asset_cfg: SceneEntityCfg = _ROBOT
              ) -> torch.Tensor:
    """(-) R3. Front-to-rear wheel clearance per side: sum over sides of (relu(onset - d) / scale)^2, d = the distance
    between the front and rear wheel hubs. Wheel radius 0.086 m, so hubs touch at 0.172 m; onset 0.24 leaves ~7 cm of
    tyre gap. The benchmark's commonest self-contact (front wheel on rear wheel, up to 1181 N) happened braking into
    obstacle edges; the -2000 termination taught avoiding obstacles instead of keeping the gap."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = getattr(env, "_xt_v6_wheel_body_ids", None)
    if ids is None:
        names = list(asset.body_names)
        ids = [names.index(n) for n in ("FL_wheel", "RL_wheel", "FR_wheel", "RR_wheel")]
        env._xt_v6_wheel_body_ids = ids
    p = asset.data.body_link_pos_w[:, ids, :]
    dl = torch.norm(p[:, 0] - p[:, 1], dim=-1)
    dr = torch.norm(p[:, 2] - p[:, 3], dim=-1)
    return torch.square(torch.relu(onset - dl) / scale) + torch.square(torch.relu(onset - dr) / scale)


def terrain_levels_v6(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist",
                      v_step: float = 3.0, fall_terms: tuple[str, ...] = ("fell_over", "bad_root_state", "base_contact"),
                      stepped_floor: int | None = None, floor_ramp_iters: int = 600, steps_per_iter: int = 24,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> dict[str, torch.Tensor]:
    """R2. v4.terrain_levels_robust with two changes. Demote only on a FALL (fell_over / bad_root_state / base_contact),
    not on any termination: a self-collision termination demoted the env, so the stepped tiles stayed at level 2-3 of 9
    for A's whole chain and it never trained on the benchmark's 10-12 cm obstacles. On stepped tiles the expected
    distance uses v_t = min(|cmd|, v_step) instead of the full command (they may be crossed slower).

    v6 N13 (stepped-level schedule, docs/V5_ISSUES.md 3c): ``stepped_floor`` is a minimum level for the envs on stepped
    tiles (blocks / curbs / stairs), raised linearly from 0 to ``stepped_floor`` over the stage's first
    ``floor_ramp_iters`` iterations. A's and chain E's stepped levels stayed at 2-3 of 9 under promotion alone; the
    schedule (>= 5 by P2C, >= 7 by P2DMid) makes the benchmark's 10-12 cm obstacles part of training. Falls still
    demote, but never below the floor."""
    asset: Entity = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    cmd = env.command_manager.get_command(command_name)
    distance = torch.norm(asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    tm = env.termination_manager
    fell = torch.zeros_like(distance, dtype=torch.bool)
    for k in fall_terms:
        if k in tm.active_terms:
            fell = fell | tm.get_term(k)[env_ids]
    died = tm.terminated[env_ids]
    names = list(gen.sub_terrains.keys())
    stepped_ids = torch.tensor([i for i, n in enumerate(names) if n in STEPPED_TERRAINS], device=distance.device)
    on_step = torch.isin(terrain.terrain_types[env_ids], stepped_ids) if stepped_ids.numel() else torch.zeros_like(fell)
    v_cmd = torch.norm(cmd[env_ids, :2], dim=1)
    v_exp = torch.where(on_step, v_cmd.clamp(max=v_step), v_cmd)
    move_up = (distance > gen.size[0] / 2) & ~died
    move_down = fell | (distance < v_exp * env.max_episode_length_s * 0.5)
    move_down = move_down & ~move_up
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)
    floor_now = 0
    if stepped_floor is not None and stepped_floor > 0 and stepped_ids.numel() and terrain.terrain_origins is not None:
        it = float(env.common_step_counter) / max(int(steps_per_iter), 1)
        floor_now = (int(stepped_floor) if floor_ramp_iters <= 0   # v16 J: ramp 0 = full floor from the first reset
                     else int(min(float(stepped_floor), float(stepped_floor) * it / max(float(floor_ramp_iters), 1.0))))
        floor_now = min(floor_now, int(terrain.max_terrain_level) - 1)
        if floor_now > 0:
            ids = env_ids[on_step & (terrain.terrain_levels[env_ids] < floor_now)]
            if ids.numel():
                terrain.terrain_levels[ids] = floor_now
                terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max(), "stepped_floor": torch.tensor(float(floor_now))}
    if terrain.terrain_origins is not None and terrain.terrain_origins.shape[1] == len(names):
        for i, nm in enumerate(names):
            m = terrain.terrain_types == i
            if m.any():
                out[nm] = levels[m].mean()
    return out


def inplace_wheel_spin(env: "ManagerBasedRlEnv", command_name: str = "twist", free: float = 1.5, lin_max: float = 0.05,
                       wz_min: float = 0.05, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) R7b. Skid-steering in an in-place turn: relu(mean |wheel speed| - free) while |cmd vx|, |cmd vy| < lin_max and
    |cmd wz| > wz_min. A turned 1 rad/s by spinning its wheels at 3.8-4.0 rad/s in opposite directions with its hips /
    thighs 25-45 % stiller than chain E (1.6 rad/s): v5's leg costs (smoothness x1.8, torque_slew, hip_zero, self_proximity
    x5 against chain E) made sliding cheaper than stepping round the pivot."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = getattr(env, "_xt_v6_wheel_joint_ids", None)
    if ids is None:
        names = list(asset.joint_names)
        ids = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
        env._xt_v6_wheel_joint_ids = ids
    w = asset.data.joint_vel[:, ids].abs().mean(-1)
    cmd = env.command_manager.get_command(command_name)
    inplace = (cmd[:, 0].abs() < lin_max) & (cmd[:, 1].abs() < lin_max) & (cmd[:, 2].abs() > wz_min)
    return torch.relu(w - free) * inplace.float()


def speed_faded(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                v_full: float = 3.0, v_zero: float = 4.0, **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """``inner`` x a forward-speed fade: full for |cmd vx| <= v_full, 0 for |cmd vx| >= v_zero, linear between.
    v6 (2026-11-26, user): hips at zero (nominal profile) while rolling and at low speed; above ~3 m/s the stance may
    widen for roll stability (A rocked 1.0-1.6 deg SD at 3.5-5 m/s against chain E's 0.4-0.6 with half its stance)."""
    val = v4._call(inner, env, **{**inner_params, **entity_cfgs})
    c = env.command_manager.get_command(command_name)[:, 0].abs()
    return val * _fade(c, v_full, v_zero)


def stance_workspace(env: "ManagerBasedRlEnv", front_min: float = -0.06, rear_max: float = 0.05, scale: float = 0.03,
                     axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                     hip_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("FL_thigh_link", "FR_thigh_link",
                                                                                     "RL_thigh_link", "RR_thigh_link")),
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) Grounded-wheel workspace bounds ("kinematic leg utility", Bjelonic et al. 2021, arXiv 2010.06322): sum over
    GROUNDED wheels of (relu(front_min - dx) / scale)^2 for the fronts and (relu(dx - rear_max) / scale)^2 for the rears,
    dx = axle x minus its own thigh-joint x in the base frame. The same-side wheels are coplanar, 0.448 m apart, and
    touch at a 0.172 m hub distance; A's and chain E's dash trot (front / rear 164-179 deg out of phase, stroke half-
    amplitude 0.13-0.16 m) leaves 0.26-0.27 m, i.e. ~9 cm, which a block knocking a front wheel back closes (all the
    benchmark's wheel-on-wheel contacts were on obstacles / a harsh robot). With these bounds the gap is >= 0.448 +
    front_min - rear_max = 0.338 m whenever both wheels are down, and a wheel dragged past its bound has to be lifted and
    stepped (the reflex the obstacle stall lacked) rather than left to fold back."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    d = env.scene[asset_cfg.name].data
    dp = d.site_pos_w[:, axle_cfg.site_ids, :] - d.body_link_pos_w[:, hip_cfg.body_ids, :]
    qb = d.root_link_quat_w.unsqueeze(1).expand(-1, 4, -1)
    dx = quat_apply_inverse(qb.reshape(-1, 4), dp.reshape(-1, 3)).view(-1, 4, 3)[..., 0]
    g = _grounded(env)
    front = torch.square(torch.relu(front_min - dx[:, :2]) / scale) * g[:, :2]
    rear = torch.square(torch.relu(dx[:, 2:] - rear_max) / scale) * g[:, 2:]
    return front.sum(-1) + rear.sum(-1)


# ============================================================ v6 root-cause fixes (2026-11-27, docs/V5_ISSUES.md register)
# RC2 (register 1): PPO adds its exploration noise AFTER the in-policy action filter, so the smoothness / action-rate /
# torque-slew / roll_quiet terms charged white noise (18-50x the gait's own cost); leg noise collapsed to 0.28-0.36 and
# the legs stopped exploring (no stepping turns, no strafe, no climbing). These terms are now computed on the policy's
# MEAN action (rl/plan_a_ppo.PlanAPPO.act hands it to the env every step); the executed action is still the sample.
# RC1: A's dash stride collides in the training physics (same-side hubs 0.149-0.165 m, contact 0.172): one clearance
# term with a speed-scheduled margin, the front stroke moved forward, rear stroke bound relaxed.
WHEEL_R = 0.086
HUB_CONTACT = 2.0 * WHEEL_R        # same-side hub distance at tyre contact
_WHEEL_BODIES = ("FL_wheel", "RL_wheel", "FR_wheel", "RR_wheel")


def _act_layout(env) -> dict:
    """Per flat action column: joint id, position (True) or velocity term, scale [N, A] and offset [N, A]."""
    lay = getattr(env, "_xt_v6_act_layout", None)
    if lay is not None:
        return lay
    am = env.action_manager
    n, d = env.num_envs, env.device
    jid, pos, sc, of = [], [], [], []
    for name, term in am._terms.items():
        dim = int(term.action_dim)
        tids = getattr(term, "_target_ids", None)
        jid += [int(i) for i in tids.tolist()] if tids is not None else [-1] * dim
        pos += [name.startswith("Pos_") or "Position" in type(term).__name__] * dim
        s = getattr(term, "_scale", 1.0)
        o = getattr(term, "_offset", 0.0)
        sc.append(s.to(d).expand(n, dim) if torch.is_tensor(s) else torch.full((n, dim), float(s), device=d))
        of.append(o.to(d).expand(n, dim) if torch.is_tensor(o) else torch.full((n, dim), float(o), device=d))
    lay = {"jid": torch.tensor(jid, device=d, dtype=torch.long), "pos": torch.tensor(pos, device=d, dtype=torch.bool),
           "scale": torch.cat(sc, dim=1), "offset": torch.cat(of, dim=1)}
    env._xt_v6_act_layout = lay
    return lay


def _cols_for(env, joint_names: tuple[str, ...], position: bool = True) -> torch.Tensor:
    key = "_xt_v6_cols_" + ("p_" if position else "v_") + "_".join(joint_names)
    c = getattr(env, key, None)
    if c is None:
        lay = _act_layout(env)
        names = list(env.scene[_ROBOT.name].joint_names)
        want = [names.index(j) for j in joint_names]
        cols = []
        for j in want:
            m = ((lay["jid"] == j) & (lay["pos"] == position)).nonzero().flatten()
            if m.numel() == 0:
                raise KeyError(f"v5: no {'position' if position else 'velocity'} action column for joint {names[j]}")
            cols.append(int(m[0]))
        c = torch.tensor(cols, device=env.device, dtype=torch.long)
        setattr(env, key, c)
    return c


def _mu_hist(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(y*_t, y*_{t-1}, y*_{t-2}): the action sequence the DETERMINISTIC policy would execute, updated once per control
    step. PlanAPPO.act hands over the distribution mean mu_t (env._xt_act_mean, flagged fresh for one step) and the
    in-policy filter's coefficients (env._xt_act_filter). The filter y_t = b0 raw_t - a1 y_{t-1} - a2 y_{t-2} reads the
    previous EXECUTED (sampled) actions a_{t-1}, a_{t-2}, so mu_t carries the last steps' exploration noise (measured,
    chain E P2B at 3.5 m/s: mean-action smoothness 4.7x, slew 5.8x the deterministic value). The noise-free sequence is
        y*_t = mu_t - a1 (y*_{t-1} - a_{t-1}) - a2 (y*_{t-2} - a_{t-2})
    (exact for the filter's recursion; the network's own input still sees the sampled history, a second-order effect).
    Without a PPO mean (play, sim2sim harnesses, scripted policies) the executed action is used, which there IS the
    deterministic action. The first step of an episode has no history (zero rate / jerk)."""
    key = int(env.common_step_counter)
    h = getattr(env, "_xt_v6_mu", None)
    if h is not None and h[0] == key:
        return h[1], h[2], h[3]
    am = env.action_manager
    a = am.action
    mu = getattr(env, "_xt_act_mean", None)
    have_mu = mu is not None and getattr(env, "_xt_act_mean_fresh", False) and tuple(mu.shape) == tuple(a.shape)
    env._xt_act_mean_fresh = False
    mu = (mu if have_mu else a).detach().to(device=a.device, dtype=a.dtype).clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
    if h is None or h[1].shape != mu.shape:
        p1, p2 = mu.clone(), mu.clone()
    else:
        p1, p2 = h[1], h[2]
    coef = getattr(env, "_xt_act_filter", None) if have_mu else None
    if coef is not None:
        a1, a2 = coef
        y = mu - a1 * (p1 - am.prev_action) - a2 * (p2 - am.prev_prev_action)
    else:
        y = mu
    y = torch.where(fresh, mu, y)
    p1 = torch.where(fresh, y, p1)
    p2 = torch.where(fresh, y, p2)
    env._xt_v6_mu = (key, y, p1, p2)
    return y, p1, p2


def mean_action_wrapped(env: "ManagerBasedRlEnv", inner: str, inner_params: dict, command_name: str = "twist",
                        **entity_cfgs: SceneEntityCfg) -> torch.Tensor:
    """RC2 / N2: ``inner`` (an action-rate / smoothness term reading env.action_manager.action / prev_action /
    prev_prev_action) evaluated on the policy's mean-action history instead of the sampled one. The deploy policy is
    the mean, so the smoothness the deployed robot shows is exactly what is priced; exploration noise is free."""
    del command_name
    am = env.action_manager
    mu, p1, p2 = _mu_hist(env)
    saved = (am._action, am._prev_action, am._prev_prev_action)
    try:
        am._action, am._prev_action, am._prev_prev_action = mu, p1, p2
        return v4._call(inner, env, **{**inner_params, **entity_cfgs})
    finally:
        am._action, am._prev_action, am._prev_prev_action = saved


def _kp_full(env, asset) -> torch.Tensor:
    nj = len(asset.joint_names)
    kp = torch.zeros(env.num_envs, nj, device=env.device)
    for act in asset.actuators:
        st = getattr(act, "stiffness", None)
        if st is None:
            continue
        ids = act.target_ids
        kp[:, ids] = st.to(kp.dtype) if torch.is_tensor(st) else float(st)
    return kp


def torque_slew_mean(env: "ManagerBasedRlEnv", thr: float = 700.0, scale: float = 700.0,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """RC2 / N2: hw.torque_slew on the torque the MEAN action would have produced, tau_mu = tau - kp * scale * (a - mu)
    on the position-controlled joints (the PD difference between the sampled and the mean target; motor saturation
    ignored). Same thresholds and form as hw.torque_slew: mean over the selected joints of (relu(|d tau/dt| - thr) /
    scale)^2 at the control step, first step of an episode skipped."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator.clone()
    lay = _act_layout(env)
    mu, _, _ = _mu_hist(env)
    a = env.action_manager.action
    pc = lay["pos"].nonzero().flatten()
    jp = lay["jid"][pc]
    kp = _kp_full(env, asset)
    tau[:, jp] = tau[:, jp] - kp[:, jp] * lay["scale"][:, pc] * (a[:, pc] - mu[:, pc])
    tau = tau[:, asset_cfg.joint_ids]
    prev = getattr(env, "_xt_v6_slew_prev", None)
    if prev is None or prev.shape != tau.shape:
        prev = tau.clone()
    dd = (tau - prev).abs() / env.step_dt
    dd = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(dd), dd)
    env._xt_v6_slew_prev = tau.detach().clone()
    return torch.square(torch.relu(dd - thr) / scale).mean(dim=-1)


def _mu_target_rate(env, joint_names: tuple[str, ...]) -> torch.Tensor:
    """[N, J] rate of the MEAN position target (rad/s) for the named joints: scale * (mu_t - mu_{t-1}) / dt."""
    lay = _act_layout(env)
    cols = _cols_for(env, joint_names, True)
    mu, p1, _ = _mu_hist(env)
    return (mu[:, cols] - p1[:, cols]) * lay["scale"][:, cols] / float(env.step_dt)


def roll_quiet_mean(env: "ManagerBasedRlEnv", command_name: str = "twist", v_full: float = 2.5, v_zero: float = 3.3,
                    lift_w: float = 1.0, adaptive: bool = False, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """3h PA2 / N16: roll_quiet with the leg pitch-joint speed^2 replaced by the speed^2 of the MEAN position target
    (sampled noise made the term 5x larger: -0.05 -> -0.28 for A at 2 m/s). Lifted wheels unchanged."""
    qd = _mu_target_rate(env, _LEG_PITCH)
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    lifted = 4.0 - _grounded(env).sum(-1)
    return ((torch.square(qd).sum(-1) + lift_w * lifted) * _roll_fade(env, command_name, v_full, v_zero, adaptive)
            * (vx > 0.1).float() * _not_stepping(env, command_name))


def _hub_gaps(env, asset_cfg: SceneEntityCfg = _ROBOT, in_plane: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Same-side front-to-rear wheel hub distance per side (left, right), 3D (the default; contact at 0.172 m).
    in_plane=True measures sqrt(dx^2 + dz^2) in the base frame only. 2026-11-27: tried in the runs and REVERTED. It
    closed the strong arm's exploit (front legs tucked inward to move the wheels out of line, 3D distance then grew)
    but every arm trained with it from P2C failed the sim2sim dash at every probe (W5c / W3c, iterations 200-800)
    while the same seed with the 3D distance dashed 4.7-4.95 m/s. The exploit only paid at the strong clearance
    weight (-20); the strong arms now keep the calibrated -10 (docs/V6_RUNS_HANDOVER.md 5d)."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    asset: Entity = env.scene[asset_cfg.name]
    ids = getattr(env, "_xt_v6_wheel_body_ids", None)
    if ids is None:
        names = list(asset.body_names)
        ids = [names.index(n) for n in _WHEEL_BODIES]
        env._xt_v6_wheel_body_ids = ids
    p = asset.data.body_link_pos_w[:, ids, :]
    dl_w, dr_w = p[:, 0] - p[:, 1], p[:, 2] - p[:, 3]
    if not in_plane:
        return torch.norm(dl_w, dim=-1), torch.norm(dr_w, dim=-1)
    q = asset.data.root_link_quat_w
    dl, dr = quat_apply_inverse(q, dl_w), quat_apply_inverse(q, dr_w)
    return torch.norm(dl[:, [0, 2]], dim=-1), torch.norm(dr[:, [0, 2]], dim=-1)


def wheel_clearance(env: "ManagerBasedRlEnv", command_name: str = "twist", margin_slow: float = 0.03,
                    margin_dash: float = 0.05, v_slow: float = 2.0, v_dash: float = 4.0, scale: float = 0.02,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) RC1 / N1 / H3: same-side wheel clearance with a safety margin, per side (relu(onset - d) / scale)^2,
    d = front-to-rear hub distance (contact at 0.172 m), onset = contact + margin, the margin rising from margin_slow
    (|v| <= v_slow) to margin_dash (|v| >= v_dash), v = max(|cmd vx|, |vx|). Replaces v6 #4 wheel_gap (-0.03 per step
    at A's worst gap against a -2000 termination every 5 s). With weight -2: 4 cm inside the 5 cm dash margin (a
    0.182 m gap) costs -8 per side, above what A's stride gained against rear_stroke_centre (-3.3 per step, 3h PA1);
    at A's 0.149 m about -27. The minimum gap is logged for the picker's training-env probe (env._xt_v6_hub_gap)."""
    dl, dr = _hub_gaps(env, asset_cfg)
    env._xt_v6_hub_gap = torch.minimum(dl, dr).detach()
    v = torch.maximum(env.command_manager.get_command(command_name)[:, 0].abs(),
                      env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0].abs())
    m = margin_slow + (margin_dash - margin_slow) * ((v - v_slow) / max(v_dash - v_slow, 1e-6)).clamp(0.0, 1.0)
    onset = HUB_CONTACT + m
    return torch.square(torch.relu(onset - dl) / scale) + torch.square(torch.relu(onset - dr) / scale)


def front_stroke_centre(env: "ManagerBasedRlEnv", command_name: str = "twist", x_min: float = 0.03, scale: float = 0.03,
                        vx_from: float = 4.5, tau_s: float = 0.5,
                        leg_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("FL_thigh_link", "FR_thigh_link"),
                                                                 site_names=("FL_axle", "FR_axle"))) -> torch.Tensor:
    """(-) N10: the mirror of v4.rear_stroke_centre for the FRONT legs: ((x_min - x_c)+ / scale)^2, x_c = running mean
    (tau_s) of the front axle x relative to its thigh joint (base frame). Moving the front stroke centre forward to
    +x_min (default stance +0.008 m) opens the same-side wheel gap at the dash (sideways spread does not clear coplanar
    wheels, 9b 4); together with the relaxed rear bound about +6 cm. Dash commands on smooth ground only."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    d = env.scene[leg_cfg.name].data
    rel_w = d.site_pos_w[:, leg_cfg.site_ids, :] - d.body_link_pos_w[:, leg_cfg.body_ids, :]
    q = d.root_link_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
    x = quat_apply_inverse(q.reshape(-1, 4), rel_w.reshape(-1, 3)).view_as(rel_w)[..., 0]
    a = min(1.0, float(env.step_dt) / tau_s)
    ema = getattr(env, "_xt_v6_front_x", None)
    if ema is None or ema.shape != x.shape:
        ema = x.clone()
    ema = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), x, (1.0 - a) * ema + a * x)
    env._xt_v6_front_x = ema.detach()
    vx = env.command_manager.get_command(command_name)[:, 0]
    gate = (vx > vx_from).float() * v4.terrain_smooth(env)
    return torch.square(torch.relu(x_min - ema) / scale).sum(dim=-1) * gate


_HIP_OUT = (1.0, -1.0, 1.0, -1.0)   # outward abduction = +q (left), -q (right); hw.stance_width


def _hip_gate(env, command_name: str, vy_max: float, wz_max: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    lat = (cmd[:, 1].abs() >= vy_max).float() * _lat_slow(cmd)
    return (1.0 - lat) * (cmd[:, 2].abs() < wz_max).float()


def hip_hold(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.02, lin_k: float = 0.5,
             width: float = 0.06, v0: float = 3.0, v1: float = 4.0, vy_max: float = 0.2, wz_max: float = 0.3,
             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) N9 / H1 (user requirement "hips still at speed"; Mehul: "keep the hips at zero"): every hip held at a
    speed-scheduled stance angle, sum over hips of relu(|out - target| - tol)^2 + lin_k relu(...), out = outward
    abduction, target = 0 at |cmd vx| <= v0 rising to ``width`` outward (symmetric) by v1. Replaces v6 #15, which faded
    hip_zero OFF above 4 m/s and left only stance_width's floor: nothing held the hips at the dash. Same command gate
    as hip_zero (sideways at low speed and yaw commands exempt); the linear part stands down in in-place turns."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, _ids(env, _HIPS)]
    out = q * torch.tensor(_HIP_OUT, device=env.device)
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    tgt = (width * ((vx - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)).unsqueeze(-1)
    x = torch.relu((out - tgt).abs() - tol)
    lin = (lin_k * _not_inplace_yaw(env, command_name)).unsqueeze(-1)
    return (torch.square(x) + lin * x).sum(-1) * _hip_gate(env, command_name, vy_max, wz_max)


def hip_still(env: "ManagerBasedRlEnv", command_name: str = "twist", v_from: float = 2.5, v_full: float = 3.5,
              free: float = 0.2, cap: float = 3.0, vy_max: float = 0.2, wz_max: float = 0.3,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) N9 / PA7: hip motion at speed, sum over hips of min(relu(|qd_hip| - free), cap)^2 (rad/s)^2, ramped in from
    v_from to v_full forward command (A's front hips: SD 0.036 rad, speed RMS 0.61 rad/s at 6 m/s with hip_zero on).
    Measured joint speed, not the mean target rate: the 50 Hz mean-target rate of a striding policy reads ~10x the
    joint speed (chain E at 6 m/s: -30 per step at weight -0.2), so it priced the stride, not the hip motion. Only the
    four hips, only at dash commands: exploration noise there is a cost the user asked for (hips still at speed)."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, _ids(env, _HIPS)]
    x = torch.relu(qd.abs() - free).clamp(max=cap)
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    ramp = ((vx - v_from) / max(v_full - v_from, 1e-6)).clamp(0.0, 1.0)
    return torch.square(x).sum(-1) * ramp * _hip_gate(env, command_name, vy_max, wz_max)


def _fwd_accel(env, tau_s: float = 0.06, asset_cfg: SceneEntityCfg = _ROBOT) -> tuple[torch.Tensor, torch.Tensor]:
    """(a, j): low-passed (tau_s) forward acceleration of the base and its time derivative, once per control step;
    zero for the first 3 steps of an episode."""
    key = int(env.common_step_counter)
    c = getattr(env, "_xt_v6_acc_cache", None)
    if c is not None and c[0] == key:
        return c[1], c[2]
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    dt = float(env.step_dt)
    st = getattr(env, "_xt_v6_jerk", None)
    if st is None or st[0].shape != vx.shape:
        st = (vx.clone(), torch.zeros_like(vx))
    v_prev, a_prev = st
    k = min(1.0, dt / tau_s)
    a = (1.0 - k) * a_prev + k * (vx - v_prev) / dt
    j = (a - a_prev) / dt
    fresh = env.episode_length_buf <= 3
    a = torch.where(fresh, torch.zeros_like(a), a)
    j = torch.where(fresh, torch.zeros_like(j), j)
    env._xt_v6_jerk = (vx.detach().clone(), a.detach())
    env._xt_v6_acc_cache = (key, a.detach(), j.detach())
    return a, j


def long_jerk(env: "ManagerBasedRlEnv", j_free: float = 15.0, scale: float = 15.0, tau_s: float = 0.06,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) N11 / C3 / H4: forward surge, (relu(|j| - j_free) / scale)^2, j = the forward jerk of the base (time
    derivative of the low-passed forward acceleration), at every speed. j_free = the launch reference's own jerk
    limit (15 m/s^3), so a launch that follows the reference is free. A surges at 29-34 m/s^3 RMS (chain E 20.5)."""
    _, j = _fwd_accel(env, tau_s, asset_cfg)
    return torch.square(torch.relu(j.abs() - j_free) / scale)


def no_stall(env: "ManagerBasedRlEnv", command_name: str = "twist", lead: float = 0.2, a_free: float = 0.3,
             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) F3 item 2: a speed DIP while the launch reference is ahead, relu(-a - a_free) when vref - vx > lead
    (forward commands). A's launch stalled 0.2-0.6 s at the roll-to-stride switch (wheels at their ceiling); the
    speed band only charges the growing deficit, this charges slowing down itself, so a dip is always a loss."""
    v = getattr(env, "_xt_v5_vref", None)
    if v is None or v.shape[0] != env.num_envs:
        return torch.zeros(env.num_envs, device=env.device)
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    a, _ = _fwd_accel(env, asset_cfg=asset_cfg)
    behind = ((v - vx) > lead) & (env.command_manager.get_command(command_name)[:, 0] > 0.5)
    return torch.relu(-a - a_free) * behind.float()


def grounded_wheel_speed(env: "ManagerBasedRlEnv", command_name: str = "twist", onset: float = 34.0, scale: float = 4.0,
                         v_from: float = 3.0, v_full: float = 3.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) F3 item 3 / C5: grounded wheels spinning past ``onset`` rad/s at forward commands above v_from, sum over
    grounded wheels of (relu(|w| - onset) / scale)^2. A pins its grounded wheels at the 40 rad/s free spin (no net push
    there) and waits for the stride: the two-phase launch and its 16-35 % higher cost of transport. Chain E strides
    from ~2.5 m/s with its wheels at 28-31 rad/s and launches in one push. 34 rad/s = 2.9 m/s pure rolling, so rolling
    commands below v_from are free."""
    asset: Entity = env.scene[asset_cfg.name]
    wid = getattr(env, "_xt_v6_wheel_joint_ids", None)
    if wid is None:
        names = list(asset.joint_names)
        wid = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
        env._xt_v6_wheel_joint_ids = wid
    w = asset.data.joint_vel[:, wid].abs()
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    ramp = ((vx - v_from) / max(v_full - v_from, 1e-6)).clamp(0.0, 1.0)
    return (torch.square(torch.relu(w - onset) / scale) * _grounded(env)).sum(-1) * ramp


def wheel_target_clip(env: "ManagerBasedRlEnv", limit: float = 42.0, scale: float = 3.0) -> torch.Tensor:
    """(-) N12 / H5 / D3: wheel speed targets of the MEAN action beyond what a loaded wheel delivers (free spin 40-45
    rad/s; A runs its targets at the 45 rad/s clip), sum of (relu(|target| - limit) / scale)^2. On hardware a target
    past the deliverable speed is pure error (no thrust, more current)."""
    lay = _act_layout(env)
    mu, _, _ = _mu_hist(env)
    vc = (~lay["pos"]).nonzero().flatten()
    if vc.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device)
    tgt = lay["offset"][:, vc] + lay["scale"][:, vc] * mu[:, vc]
    return torch.square(torch.relu(tgt.abs() - limit) / scale).sum(-1)


def _ride_height(env, sensor_name: str = "foot_terrain_patch",
                 axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Base height above the ground under the axles (the base_height_band measurement; world z where no hit)."""
    asset: Entity = env.scene[asset_cfg.name]
    h = env.scene[sensor_name].data.heights
    site_z = asset.data.site_pos_w[:, axle_cfg.site_ids, 2]
    mid = h.shape[-1] // 2
    hit = h[..., mid]
    miss = (env.scene[sensor_name].data.distances.view_as(h)[..., mid] < 0) | ~torch.isfinite(hit)
    ground = site_z - torch.nan_to_num(hit, nan=0.0)
    base_z = asset.data.root_link_pos_w[:, 2]
    ground = torch.where(miss, torch.zeros_like(ground), ground)
    return base_z - ground.mean(dim=-1)


def ride_height_floor(env: "ManagerBasedRlEnv", h_min: float = 0.40, h_dash: float = 0.38, v0: float = 3.5,
                      v1: float = 4.0, scale: float = 0.03, command_name: str = "twist", pose_command: str = "base_pose",
                      sensor_name: str = "foot_terrain_patch",
                      axle_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=_AXLES),
                      asset_cfg: SceneEntityCfg = _ROBOT, launch_s: float = 0.0) -> torch.Tensor:
    """(-) N14 / C4 / C6 / G0: ride-height floor, (relu(floor - h) / scale)^2, h = base height above the ground under
    the axles. floor = h_min (0.40 m) on stepped ground and below v0; on smooth ground it eases to h_dash (0.38 m) from
    v0 to v1 forward command (G0: hold >= 0.40 m, let the dash drop to ~0.38). A crawled over blocks at 0.27-0.37 m;
    chain E dashes at 0.356 m (base_height alone costs that ~-0.7 per step, less than the speed a crouch buys).
    Nominal-pose envs only (a commanded crouch is not charged), upright-gated."""
    h = _ride_height(env, sensor_name, axle_cfg, asset_cfg)
    up = torch.clamp(-env.scene[asset_cfg.name].data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    nominal = torch.ones_like(h)
    if pose_command in env.command_manager.active_terms:
        nominal = (env.command_manager.get_command(pose_command)[:, 0].abs() < 0.01).float()
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    ease = ((vx - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0) * (1.0 - _stepped(env))
    if launch_s > 0.0:   # v7: no easing in the first launch_s after an episode start / command change (no launch squat)
        steps = env.episode_length_buf
        ssr = getattr(env.command_manager.get_term(command_name), "steps_since_resample", None)
        if ssr is not None:
            steps = torch.minimum(steps, ssr)
        ease = ease * (steps.float() * float(env.step_dt) >= launch_s).float()
    floor = h_min - (h_min - h_dash) * ease
    return torch.square(torch.relu(floor - h) / scale) * nominal * up


# ------------------------------------------------------------ v7 (docs/V7_PLAN.md)
def _calf_pairs(names: list[tuple[str, str]]) -> list[int]:
    """Pair indices that actually collide (W2b benchmark, all 37 contact runs): a front thigh / calf against the same-side
    rear wheel, and the two front (or two rear) calves against each other."""
    out = []
    for k, (a, b) in enumerate(names):
        (la, ga), (lb, gb) = (a.split("_", 1), b.split("_", 1))
        same_side = la[1] == lb[1] and {la[0], lb[0]} == {"F", "R"}
        front_to_rear_wheel = same_side and gb.startswith("wheel") and (ga.startswith("calf") or ga.startswith("thigh"))
        calf_calf = la[0] == lb[0] and la != lb and ga.startswith("calf") and gb.startswith("calf")
        if front_to_rear_wheel or calf_calf:
            out.append(k)
    return out


def calf_clearance(env: "ManagerBasedRlEnv", margin: float = 0.05, scale: float = 0.02,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v7: worst-pair hinge (relu(margin - c) / scale)^2 on the pairs of _calf_pairs, c = surface clearance (m,
    mdp/self_proximity.py). wheel_clearance sees hubs only and self_proximity (exp, sigma 1 cm) is felt within about
    1 cm; this starts at 5 cm. Per side / axle group the CLOSEST pair is charged (several capsules of one link are one
    event). The minimum clearance is kept in env._xt_v7_calf_c for monitoring."""
    from xterra_loco.mjlab.tasks.velocity.mdp.self_proximity import SelfProximity

    asset = env.scene[asset_cfg.name]
    cache = getattr(env, "_xt_v7_calf", None)
    if cache is None:
        types = [int(g.type) for g in asset.spec.geoms]
        sizes = [list(g.size) for g in asset.spec.geoms]
        sp = SelfProximity(list(asset.geom_names), types, sizes, device=env.device)
        idx = _calf_pairs(sp.pairs)
        groups: dict[tuple[str, str], list[int]] = {}
        for k in idx:
            a, b = sp.pairs[k]
            groups.setdefault((a[:2], b[:2]), []).append(k)
        cache = env._xt_v7_calf = (sp, [torch.tensor(v, device=env.device) for v in groups.values()])
        print(f"[v7] calf_clearance: {len(idx)} pairs in {len(groups)} leg groups", flush=True)
    sp, groups = cache
    c = sp.clearance(asset.data.geom_pos_w, asset.data.geom_quat_w)
    worst = torch.stack([c[:, g].amin(-1) for g in groups], -1)
    env._xt_v7_calf_c = worst.amin(-1).detach()
    return torch.square(torch.relu(margin - worst) / scale).sum(-1)


def speed_progress(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 1.0,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(+) v7: clip(vx / vref, 0, 1), 1 when the forward reference is below v_min. Wrapped like the speed terms
    (vref_wrapped), so cmd vx here IS the ramped reference (3 m/s^2, grip cap, battery ceiling, over-cap "your
    fastest"): running ahead of the ramp earns nothing, and a sagged or low-grip robot is not paid less for physics it
    cannot beat. Added outside the clip and floors: the only speed gradient on a state whose penalties sit at the floor
    (W4's rolling plateau: 93-98 % of steps at exactly -40)."""
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    ref = env.command_manager.get_command(command_name)[:, 0]
    return torch.where(ref > v_min, (vx / ref.clamp(min=v_min)).clamp(0.0, 1.0), torch.ones_like(vx))


# ------------------------------------------------------------ events (N18 moving starts, N8 missed control steps)
def moving_start(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, frac: float = 0.25,
                 v_frac: tuple[float, float] = (0.7, 1.0), vx_min: float = 0.8, command_name: str = "twist",
                 asset_cfg: SceneEntityCfg = _ROBOT) -> None:
    """3h PA5 / N18 (mode "step"): every episode started from standstill, so at-speed states came only from launching,
    and A collided ~4 s into each launch (RC1): almost no training time at top speed. Right after a reset (the step
    event runs after the command is resampled), ``frac`` of the envs with a straight forward command (vx >= vx_min,
    |vy| < 0.3, |wz| < 0.5) start MOVING at U(v_frac) x the command, heading-aligned, wheels rolling at v / r."""
    del env_ids
    fresh = env.episode_length_buf == 0
    if not bool(fresh.any()):
        return
    cmd = env.command_manager.get_command(command_name)
    ok = fresh & (cmd[:, 0] >= vx_min) & (cmd[:, 1].abs() < 0.3) & (cmd[:, 2].abs() < 0.5)
    ok &= torch.rand(env.num_envs, device=env.device) < frac
    ids = ok.nonzero().flatten()
    if ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    u = v_frac[0] + torch.rand(ids.numel(), device=env.device) * (v_frac[1] - v_frac[0])
    v = cmd[ids, 0] * u
    yaw = asset.data.heading_w[ids]
    vel = torch.zeros(ids.numel(), 6, device=env.device)
    vel[:, 0], vel[:, 1] = v * torch.cos(yaw), v * torch.sin(yaw)
    asset.write_root_link_velocity_to_sim(vel, env_ids=ids)
    wid = getattr(env, "_xt_v6_wheel_joint_ids", None)
    if wid is None:
        names = list(asset.joint_names)
        wid = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
        env._xt_v6_wheel_joint_ids = wid
    # every wheel joint axis is +y in its body (dhav1w.xml): forward rolling is +v / r on all four
    qd = asset.data.joint_vel[ids].clone()
    qd[:, wid] = (v / WHEEL_R).unsqueeze(-1)
    asset.write_joint_velocity_to_sim(qd, env_ids=ids)
    env._xt_v6_moving_starts = int(getattr(env, "_xt_v6_moving_starts", 0)) + int(ids.numel())


def missed_step_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, p_max: float = 0.20,
                      share: float = 0.5) -> None:
    """F3c 5 / N8 (mode "reset"): missed control steps (a policy overrun: the actuators hold the previous command).
    ``share`` of the envs draw a per-episode miss probability U(0, p_max) (the benchmark tests 10-25 %); the rest 0.
    Applied by the ActionManager patch install_missed_steps()."""
    install_missed_steps()
    p = getattr(env, "_xt_v6_miss_p", None)
    if p is None or p.shape[0] != env.num_envs:
        p = torch.zeros(env.num_envs, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = env_ids.numel()
    draw = torch.rand(n, device=env.device) * p_max
    p[env_ids] = torch.where(torch.rand(n, device=env.device) < share, draw, torch.zeros_like(draw))
    env._xt_v6_miss_p = p


def action_lag_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, share: float = 0.3) -> None:
    """v18 (mode "reset"): ``share`` of the envs run the whole episode with a one-control-step action lag (20 ms; the bench
    tests 0-20 ms sensor delay). Applied by the install_missed_steps() ActionManager patch."""
    install_missed_steps()
    m = getattr(env, "_xt_v18_lag", None)
    if m is None or m.shape[0] != env.num_envs:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    m[env_ids] = torch.rand(env_ids.numel(), device=env.device) < share
    env._xt_v18_lag = m
    prev = getattr(env, "_xt_v18_prev", None)
    if prev is not None:
        prev[env_ids] = 0.0


def install_missed_steps() -> None:
    """Patch ActionManager.process_action (this process only): where env._xt_v6_miss_p is set, each env repeats its
    previous action with that probability. Envs without the event are untouched."""
    from mjlab.managers.action_manager import ActionManager as _AM
    if getattr(_AM, "_xt_v6_miss_patched", False):
        return
    orig = _AM.process_action

    def process_action(self, action: torch.Tensor) -> None:
        lag = getattr(self._env, "_xt_v18_lag", None)   # v18: one-step action lag (the motors get the previous policy output)
        if lag is not None and lag.shape[0] == action.shape[0]:
            action = action.to(self.device)
            prev = getattr(self._env, "_xt_v18_prev", None)
            if prev is None or prev.shape != action.shape:
                prev = action.clone()
            new_prev = action.clone()
            action = torch.where(lag.unsqueeze(-1), prev.to(action.dtype), action)
            self._env._xt_v18_prev = new_prev
        p = getattr(self._env, "_xt_v6_miss_p", None)
        if p is not None and p.shape[0] == action.shape[0]:
            action = action.to(self.device)
            miss = torch.rand(p.shape[0], device=action.device) < p
            if bool(miss.any()):
                action = torch.where(miss.unsqueeze(-1), self._action.to(action.dtype), action)
        return orig(self, action)

    _AM.process_action = process_action
    _AM._xt_v6_miss_patched = True


# ------------------------------------------------------------ critic-only state (3h PA11 / N21)
CRITIC_V6_DIM = 8


def critic_v6_state(env: "ManagerBasedRlEnv", command_name: str = "twist",
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """[N, 8] reward-internal states the critic could not see: launch reference vref and vref - vx, time since the last
    command change (s, capped at 5: the grace timers), rear and front stroke-centre EMAs (2 + 2), the heading integral.
    Critic only (not deployed). Zeros before the first reward step."""
    n, d = env.num_envs, env.device
    out = torch.zeros(n, CRITIC_V6_DIM, device=d)
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    v = getattr(env, "_xt_v5_vref", None)
    if v is not None and v.shape[0] == n:
        out[:, 0], out[:, 1] = v, v - vx
    term = env.command_manager.get_term(command_name)
    steps = env.episode_length_buf
    ssr = getattr(term, "steps_since_resample", None)
    if ssr is not None:
        steps = torch.minimum(steps, ssr)
    out[:, 2] = (steps.float() * float(env.step_dt)).clamp(max=5.0)
    for k, sl in (("_xt_v4_rear_x", slice(3, 5)), ("_xt_v6_front_x", slice(5, 7))):
        e = getattr(env, k, None)
        if e is not None and e.shape == (n, 2):
            out[:, sl] = e
    hi = getattr(env, "_xt_hdg_int", None)
    if hi is not None and hi.shape == (n,):
        out[:, 7] = hi
    return out


def v6_monitor(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str = "twist",
               asset_cfg: SceneEntityCfg = _ROBOT) -> dict[str, torch.Tensor]:
    """Curriculum-slot logger: same-side hub gap (min / p5 / mean over envs) for dash commands, the share of steps
    inside 4 cm of contact, mean-vs-sampled action spread on the legs (the noise the RC2 penalties no longer charge),
    moving starts so far."""
    del env_ids
    nan = torch.tensor(float("nan"), device=env.device)
    out: dict[str, torch.Tensor] = {}
    gap = getattr(env, "_xt_v6_hub_gap", None)
    cmd = env.command_manager.get_command(command_name)
    if gap is not None and gap.shape[0] == env.num_envs:
        dash = cmd[:, 0] >= 4.5
        g = gap[dash] if bool(dash.any()) else gap
        out["hub_gap_min"] = g.min()
        out["hub_gap_p5"] = torch.quantile(g.float(), 0.05) if g.numel() > 1 else g.min()
        out["hub_gap_mean"] = g.mean()
        out["hub_gap_lt_4cm"] = (g < HUB_CONTACT + 0.04).float().mean()
    else:
        out["hub_gap_min"] = nan
    h = getattr(env, "_xt_v6_mu", None)
    if h is not None:
        lay = _act_layout(env)
        pc = lay["pos"].nonzero().flatten()
        out["leg_noise_rms"] = (env.action_manager.action[:, pc] - h[1][:, pc]).pow(2).mean().sqrt()
    out["moving_starts"] = torch.tensor(float(getattr(env, "_xt_v6_moving_starts", 0)), device=env.device)
    return out


# ------------------------------------------------------------ wheel kicks (Mehul: perturbations on the wheels while moving)
from xterra_loco.mjlab.tasks.velocity.mdp.plan_a import lateral_push_impulse as _lateral_push  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply as _quat_apply  # noqa: E402


class wheel_kick_impulse(_lateral_push):
    """(event, mode "step") The base push of plan_a.lateral_push_impulse applied to ONE randomly chosen body of
    ``asset_cfg`` (the four wheels) per push. The review (V5_PLAN 0.1, lines 316-320) expects kicks anywhere, wheels
    included, while moving; every checkpoint rolls 17-20 deg from a 250 N sideways kick on a front wheel at 4 m/s
    (analysis/mehul_battery_2026-11-27), and training only ever pushed the base."""

    def __call__(self, env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg,
                 longitudinal_frac: float = 0.4, body_point_offset=None) -> None:
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            z = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))
        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        lo, hi = force_range
        mag = torch.rand(n, device=self._device) * (hi - lo) + lo
        sign = torch.where(torch.rand(n, device=self._device) < 0.5, -1.0, 1.0)
        f_b = torch.zeros(n, 3, device=self._device)
        f_b[:, 1] = sign * mag
        f_b[:, 0] = (torch.rand(n, device=self._device) * 2 - 1) * longitudinal_frac * hi
        f_w = _quat_apply(self._asset.data.root_link_quat_w[ids], f_b)
        f_w[:, 2] = 0.0
        pick = torch.randint(0, self._num_bodies, (n,), device=self._device)
        onehot = torch.nn.functional.one_hot(pick, self._num_bodies).to(f_w.dtype).unsqueeze(-1)
        forces = (f_w.unsqueeze(1) * onehot).contiguous()
        self._asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = torch.rand(n, device=self._device) * (d_hi - d_lo) + d_lo
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


def self_contact_onset(env: "ManagerBasedRlEnv", sensor_name: str = "self_collision", threshold: float = 10.0,
                       force_scale: float = 100.0, cap: float = 3.0) -> torch.Tensor:
    """v9 test arm (docs/V9_PLAN.md 15): a one-off cost each time robot-robot contact STARTS (the max contact force over
    the control step's substeps crosses ``threshold`` N after a step below it), sized 1 + force / force_scale, capped.
    Never a per-step charge while the contact lasts: a sustained penalty with a cheap death made dying optimal (the
    chain E P2C collapse). Negative weight. Without a force history the sensor's contact flag is used."""
    sensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    if fh is None:
        f = sensor.data.found.flatten(1).float().sum(-1) * (threshold + 1.0)
    else:
        f = torch.norm(fh, dim=-1).flatten(1).max(dim=-1).values
    on = f > threshold
    prev = getattr(env, "_xt_v9_contact_prev", None)
    if prev is None or prev.shape != on.shape:
        prev = torch.zeros_like(on)
    prev = prev & (env.episode_length_buf > 1)
    env._xt_v9_contact_prev = on.clone()
    return (on & ~prev).float() * (1.0 + f / force_scale).clamp(max=cap)
