"""Plan A MDP terms (PLAN_A.md sections 1 and 3.2).

Rewards
    rolling_mimic         IRRL Eq. 10 with a PHASE-FREE, command-conditioned
                          rolling reference (nominal stance + kinematic wheel speeds).
    cost_of_transport     sum|tau*qdot| / (m_total * g * max(|v_x|, v_min)).
    self_clearance        hinge on wheel-axle site distances (training has no
                          robot-robot contacts: FULL_COLLISION conaffinity=0).
Observations (training-only ``recon`` / critic groups)
    wheel_friction        per-wheel sliding friction (randomized by foot_friction).
    wheel_terrain_patch   3x3 ground patch under each wheel, relative to the
                          mean under-wheel ground (no ring buffer).
Curricula
    reward_phase_schedule IRRL imitation -> relaxation weight schedule.
    speed_by_tracking     forward-cap curriculum gated on at-cap tracking error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_G = 9.81


# ============================================================== rewards
def rolling_mimic(
    env: "ManagerBasedRlEnv",
    command_name: str,
    leg_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    half_track: float = 0.1976,
    wheel_speed_limit: float = 40.0,
    pos_k: float = 2.0,
    vel_k: float = 0.02,
    pos_w: float = 0.25,
    vel_w: float = 0.75,
) -> torch.Tensor:
    """IRRL Eq. 10, phase-free: ``0.25 exp(-2|q_R-q|^2) + 0.75 exp(-dt|qd_R-qd|^2)``.

    q_R   = default leg stance (the calibrated INIT_STATE).
    qd_R  = 0 for legs; for wheels (all axes +y, +omega rolls forward)
            left  (FL, RL): (v_x - w_z * b) / r
            right (FR, RR): (v_x + w_z * b) / r
    ``vel_k`` = IRRL's dt (0.02 s at 50 Hz). Lateral v_y has no rolling
    reference and is left to the task rewards.
    """
    asset: Entity = env.scene[leg_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    q = asset.data.joint_pos[:, leg_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, leg_cfg.joint_ids]
    qd_leg = asset.data.joint_vel[:, leg_cfg.joint_ids]
    qd_wheel = asset.data.joint_vel[:, wheel_cfg.joint_ids]  # FL, FR, RL, RR

    vx, wz = cmd[:, 0:1], cmd[:, 2:3]
    side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device)  # FL FR RL RR
    w_ref = ((vx + side * wz * half_track) / wheel_radius).clamp(-wheel_speed_limit, wheel_speed_limit)

    pos_err = torch.sum(torch.square(q - q0), dim=1)
    vel_err = torch.sum(torch.square(qd_leg), dim=1) + torch.sum(torch.square(qd_wheel - w_ref), dim=1)
    return pos_w * torch.exp(-pos_k * pos_err) + vel_w * torch.exp(-vel_k * vel_err)


def cost_of_transport(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _ROBOT,
    v_min: float = 0.3,
    clip: float = 3.0,
) -> torch.Tensor:
    """Instantaneous CoT ``sum|tau qd| / (m g max(|v_x|, v_min))`` (dimensionless).

    ``m`` is the live (payload-randomized) robot mass. ``v_min`` keeps standing
    from dividing by ~0; ``clip`` bounds transients (pushes, landings).
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.sum(torch.abs(tau * qd), dim=1)
    body_ids = asset.indexing.body_ids
    mass = env.sim.model.body_mass[:, body_ids].sum(dim=1)
    vx = asset.data.root_link_lin_vel_b[:, 0].abs().clamp(min=v_min)
    return (power / (mass * _G * vx)).clamp(max=clip)


def self_clearance(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    min_ipsilateral: float = 0.22,
    min_lateral: float = 0.10,
    max_axle_z: float = -0.20,
) -> torch.Tensor:
    """Squared hinge on wheel-axle geometry in the base frame (sites FL, FR, RL, RR).

    * ipsilateral front/rear wheels closer than ``min_ipsilateral`` in xy
      (nominal 0.537 m; wheels touch at 2r = 0.172 m),
    * left/right wheels of an axle closer than ``min_lateral`` in y
      (nominal 0.395 m; tyres touch at 0.054 m),
    * any axle above ``max_axle_z`` (nominal -0.354 m) -- a wheel folded up
      into the trunk.
    """
    asset: Entity = env.scene[asset_cfg.name]
    p_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, p_w.shape[1], -1)
    p = quat_apply_inverse(q.reshape(-1, 4), p_w.reshape(-1, 3)).view_as(p_w)
    fl, fr, rl, rr = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    pen = torch.zeros(p.shape[0], device=env.device)
    for a, b in ((fl, rl), (fr, rr)):
        d = torch.norm(a[:, :2] - b[:, :2], dim=1)
        pen += torch.square(torch.clamp(min_ipsilateral - d, min=0.0))
    for a, b in ((fl, fr), (rl, rr)):
        d = (a[:, 1] - b[:, 1]).abs()
        pen += torch.square(torch.clamp(min_lateral - d, min=0.0))
    pen += torch.sum(torch.square(torch.clamp(p[:, :, 2] - max_axle_z, min=0.0)), dim=1)
    return pen


def self_clearance_closing(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    d0: float = 0.23,
) -> torch.Tensor:
    """v16 J (expert, 2026-12-01): closing-velocity clearance on the same-side wheel pairs (FL-RL, FR-RR).
    ``sum max(0, d0 - d) * max(0, -dd/dt)`` with d the base-frame xy axle distance (nominal 0.537 m; tyres touch at
    0.172 m): charges wheels that are near AND still approaching, not a wheel that is merely near. dd/dt is a finite
    difference over one control step, 0 on the first step of an episode. Units m * m/s; negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    p_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, p_w.shape[1], -1)
    p = quat_apply_inverse(q.reshape(-1, 4), p_w.reshape(-1, 3)).view_as(p_w)
    fl, fr, rl, rr = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    d = torch.stack([torch.norm(fl[:, :2] - rl[:, :2], dim=1), torch.norm(fr[:, :2] - rr[:, :2], dim=1)], dim=1)
    prev = getattr(env, "_xt_clr_prev", None)
    if prev is None or prev.shape != d.shape:
        prev = d.clone()
    ddot = (d - prev) / env.step_dt
    fresh = env.episode_length_buf <= 1
    ddot = torch.where(fresh.unsqueeze(1), torch.zeros_like(ddot), ddot)
    env._xt_clr_prev = d.detach().clone()
    return (torch.clamp(d0 - d, min=0.0) * torch.clamp(-ddot, min=0.0)).sum(dim=1)


def same_side_lateral(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    dy_min: float = 0.06,
    v0: float = 2.0,
    v1: float = 3.5,
) -> torch.Tensor:
    """v16 stage G (geometry, 2026-12-01 23:00): FRONT wheels outboard of the same-side REAR wheels by >= dy_min (base frame,
    axle sites FL, FR, RL, RR). Linear hinge sum_sides max(0, dy_min - outboard offset), ramped in on the forward command
    v0 -> v1 (standing / slow stance untouched: the bench's standing check allows 0.10 rad from default).
    Why: the same-side wheel-centre distance at cmd 6 is 0.184 m (M1 400) / 0.169 m with the 6.5 remap against 0.172 m tyre
    contact, while v9d3 keeps 0.255 m partly through a 4.3 cm lateral offset. Tyres are 5.4 cm wide: with the centres offset by
    more than that, front and rear wheels cannot touch whatever the stroke; front OUTBOARD also keeps the front tyre clear of the
    rear calf (4.6 cm inboard of the rear tyre). Units m; negative weight; contact bucket."""
    asset: Entity = env.scene[asset_cfg.name]
    p_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, p_w.shape[1], -1)
    p = quat_apply_inverse(q.reshape(-1, 4), p_w.reshape(-1, 3)).view_as(p_w)
    fl, fr, rl, rr = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    off_l = fl[:, 1] - rl[:, 1]          # left side: +y outboard
    off_r = rr[:, 1] - fr[:, 1]          # right side: -y outboard
    pen = torch.clamp(dy_min - off_l, min=0.0) + torch.clamp(dy_min - off_r, min=0.0)
    v = env.command_manager.get_command(command_name)[:, 0]
    ramp = ((v - v0) / max(v1 - v0, 1e-3)).clamp(0.0, 1.0)
    return pen * ramp


def base_vx(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v16 stage M: measured forward speed (base frame) [N, 1], a privileged column of the 'anchor' obs group (not a policy input)
    so PlanAPPO can gate the fast-dash teacher on the robot's actual speed, not its command (launches stay on the safe teacher)."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :1]


def cadence_deficit(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    f_target: float = 3.10,
    v0: float = 5.0,
    v1: float = 5.6,
    tau: float = 0.6,
    hyst: float = 0.08,
    alpha: float = 0.3,
    joint_name: str = "FL_thigh_joint",
    sensor_name: str = "terrain_scan",
    flat_tol: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """v16 stage C (2026-12-01): stride-cadence push on the flat straight dash. Speed = wheel roll + stroke x cadence; every
    v16 / v17 speed push lengthened the STROKE, which closes the same-side tyre gap (traces: J4 3.6 cm -> 1-2 cm, raw contact).
    Cadence at the same stroke keeps the gap; its cost is joint speed (J4 at cmd 6: 2.86 Hz, rear calf p99 0.75x no-load; x1.10 ->
    0.82x, inside the 0.85x gate; x1.15 breaks it), so f_target 3.10 Hz.
    Estimator (per env, control rate): FL thigh angle vs its exponential mean (time constant ``tau``) with +-``hyst`` rad
    hysteresis; every up-crossing is one stride; f = ema(1 / stride period, ``alpha``), capped by 1 / (time since the last
    up-crossing), so a robot that stops stepping decays to 0. Offline on recorded gaits it matches the FFT within 0.03 Hz and is
    blind to 0.03 rad jitter. Penalty = ramp(measured vx, v0 -> v1) * [flat, straight (|vy|, |wz| <= 0.1), cmd_x > v0] *
    max(0, f_target - f). Units Hz; negative weight; keep it outside the clip (XT_V92_EXEMPT_EXTRA)."""
    from xterra_loco.mjlab.tasks.velocity.mdp.wave2 import terrain_flat

    asset: Entity = env.scene[asset_cfg.name]
    j = getattr(env, "_xt_cad_j", None)
    if j is None:
        j = list(asset.joint_names).index(joint_name)
        env._xt_cad_j = j
    q = asset.data.joint_pos[:, j]
    t = env.episode_length_buf.float() * env.step_dt
    fresh = env.episode_length_buf <= 1
    st = getattr(env, "_xt_cad", None)
    if st is None or st["m"].shape != q.shape:
        st = {"m": q.clone(), "s": torch.zeros_like(q), "tl": torch.full_like(q, -1.0), "f": torch.zeros_like(q)}
    m = torch.where(fresh, q, st["m"] + (env.step_dt / tau) * (q - st["m"]))
    s = torch.where(fresh, torch.zeros_like(q), st["s"])
    tl = torch.where(fresh, torch.full_like(q, -1.0), st["tl"])
    f = torch.where(fresh, torch.zeros_like(q), st["f"])
    d = q - m
    up = (s <= 0) & (d > hyst)
    down = (s >= 0) & (d < -hyst)
    have = up & (tl >= 0)
    fi = 1.0 / (t - tl).clamp(min=1e-3)
    f = torch.where(have, torch.where(f > 0, f + alpha * (fi - f), fi), f)
    tl = torch.where(up, t, tl)
    s = torch.where(up, torch.ones_like(s), torch.where(down, -torch.ones_like(s), s))
    env._xt_cad = {"m": m.detach(), "s": s.detach(), "tl": tl.detach(), "f": f.detach()}
    fe = torch.where(tl >= 0, torch.minimum(f, 1.0 / (t - tl).clamp(min=1e-3)), torch.zeros_like(f))
    env._xt_cad_f = fe.detach()
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    gate = (cmd[:, 0] > v0) & (cmd[:, 1].abs() <= 0.1) & (cmd[:, 2].abs() <= 0.1)
    if sensor_name in env.scene.sensors:
        gate = gate & (terrain_flat(env, sensor_name, flat_tol).reshape(-1) > 0.5)
    ramp = ((vx - v0) / max(v1 - v0, 1e-3)).clamp(0.0, 1.0)
    return ramp * gate.float() * torch.clamp(f_target - fe, min=0.0)


def rear_stance_back(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    x_max: float = -0.34,
    tau: float = 0.3,
    v0: float = 3.5,
    v1: float = 4.5,
    gate: str = "cmd",
    spread_min: float = 0.0,
) -> torch.Tensor:
    """v16 stage L (2026-12-01): make same-side wheel space for a longer / faster stride.
    Measured at cmd 6 (local sim, FK of the recorded gait): J4 1000's same-side stroke centres are front +0.255 / rear -0.284 m
    (spread 0.539) with a 3.6 cm min tyre gap; v9d3 +0.224 / -0.362 (spread 0.588) with 11 cm at the same stroke.
    Each axle's base-frame x is averaged with a per-env exponential mean (time constant ``tau`` s; 0.6 s passes ~9 % of the
    2.9 Hz stride, so it measures the stroke CENTRE, not the phase), reset on the first step of an episode.
    * spread_min > 0 (L v2): penalty = sum over the two sides of max(0, spread_min - (ema x_front - ema x_rear)). The policy may
      reach it by moving the front stroke forward or the rear back; a whole-stance shift (body lean) does not count.
    * spread_min = 0 (L v1): penalty = sum over RL, RR of max(0, ema x_rear - x_max) (gameable by a whole-stance shift).
    Ramp: gate "cmd" -> (cmd_x - v0) / (v1 - v0); gate "vel" -> (measured v_x - v0) / (v1 - v0), and only when cmd_x >= v0, so the
    launch, the roll-to-stride hand-off and slow terrain keep the warm start's stance. Units m; negative weight; contact bucket."""
    asset: Entity = env.scene[asset_cfg.name]
    p_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, p_w.shape[1], -1)
    p = quat_apply_inverse(q.reshape(-1, 4), p_w.reshape(-1, 3)).view_as(p_w)
    x = p[:, :, 0]                                      # FL, FR, RL, RR (site order as in self_clearance)
    prev = getattr(env, "_xt_rear_ema", None)
    if prev is None or prev.shape != x.shape:
        prev = x.clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    a = min(1.0, env.step_dt / max(tau, 1e-3))
    ema = torch.where(fresh, x, prev + a * (x - prev))
    env._xt_rear_ema = ema.detach().clone()
    cmd = env.command_manager.get_command(command_name)
    v = asset.data.root_link_lin_vel_b[:, 0] if gate == "vel" else cmd[:, 0]
    ramp = ((v - v0) / max(v1 - v0, 1e-3)).clamp(0.0, 1.0)
    if gate == "vel":
        ramp = ramp * (cmd[:, 0] >= v0).float()
    if spread_min > 0.0:
        sp = torch.stack([ema[:, 0] - ema[:, 2], ema[:, 1] - ema[:, 3]], dim=1)
        pen = torch.clamp(spread_min - sp, min=0.0).sum(dim=1)
    else:
        pen = torch.clamp(ema[:, 2:4] - x_max, min=0.0).sum(dim=1)
    return ramp * pen


# =============================================================== events
from mjlab.envs.mdp.events import apply_body_impulse as _apply_body_impulse  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402


class lateral_push_impulse(_apply_body_impulse):
    """Spec push: ``|F|`` in ``force_range`` along the BASE lateral axis (random
    sign), plus a smaller longitudinal component, held for ``duration_s``.

    The stock event samples each WORLD axis independently in ``force_range``,
    which makes a +-250 N range up to 433 N with a vertical part -- not the
    "250 N lateral for 0.1 s" of the spec. Expiry/cooldown bookkeeping is
    inherited unchanged.
    """

    def __call__(
        self,
        env,
        env_ids,
        force_range,
        torque_range,
        duration_s,
        cooldown_s,
        asset_cfg,
        longitudinal_frac: float = 0.4,
        body_point_offset=None,
    ) -> None:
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
        quat = self._asset.data.root_link_quat_w[ids]
        f_w = quat_apply(quat, f_b)
        f_w[:, 2] = 0.0
        forces = f_w.unsqueeze(1).expand(n, self._num_bodies, 3).contiguous()
        torques = torch.zeros_like(forces)
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = torch.rand(n, device=self._device) * (d_hi - d_lo) + d_lo
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


# ========================================================= observations
def wheel_friction(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sliding friction coefficient of each wheel geom ``[B, 4]``."""
    asset: Entity = env.scene[asset_cfg.name]
    gids = asset.indexing.geom_ids[asset_cfg.geom_ids]
    fr = env.sim.model.geom_friction
    if fr.ndim == 2:  # not randomized -> shared across envs
        return fr[gids, 0].unsqueeze(0).expand(env.num_envs, -1)
    return fr[:, gids, 0]


def wheel_terrain_patch(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "foot_terrain_patch",
) -> torch.Tensor:
    """Current 3x3 ground patch under each wheel, relative to the mean under-wheel ground.

    Same geometry as ``observations.foot_terrain_height_history`` but stateless
    (that function owns a ring buffer that must not be shared). ``[B, 4*9]``.
    """
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights  # [B, F, P]
    asset: Entity = env.scene[asset_cfg.name]
    site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    ground = site_z.unsqueeze(-1) - heights
    miss = (sensor.data.distances < 0).view_as(heights)
    ground = torch.where(miss, site_z.unsqueeze(-1).expand_as(ground), ground)
    centre = ground[:, :, ground.shape[-1] // 2]
    return (ground - centre.mean(dim=1).view(-1, 1, 1)).reshape(ground.shape[0], -1)


# ============================================================ curricula
def reward_phase_schedule(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    mimic_terms: tuple[str, ...],
    imitation_iters: int,
    relax_iters: int,
    mimic_final: float,
    steps_per_iter: int,
    keep_terms: tuple[str, ...] = (),
    ramp_terms: dict | None = None,
) -> dict[str, torch.Tensor]:
    """IRRL two-step schedule as reward reweighting (PLAN_A.md 3.1).

    ``ramp_terms`` {name: (mult_start, mult_end, ramp_start_iter, ramp_iters)} additionally scales
    a term's weight linearly from mult_start to mult_end (used to tighten smoothness penalties
    gradually on a warm start without a second weight writer fighting this one).

    it < imitation_iters                : mimic x1, every other term x0
    imitation_iters .. +relax_iters     : linear blend
    afterwards                          : mimic x mimic_final, others x1
    Base weights are captured on first call so the schedule is idempotent.
    ``keep_terms`` stay at x1 throughout (warm-started IRRL: keep the stability the
    checkpoint already has while the new reference is imitated).
    """
    del env_ids
    rm = env.reward_manager
    base = getattr(env, "_xt_plan_a_base_weights", None)
    if base is None:
        base = {n: rm.get_term_cfg(n).weight for n in rm.active_terms}
        env._xt_plan_a_base_weights = base
    it = env.common_step_counter / max(steps_per_iter, 1)
    if it < imitation_iters:
        a = 0.0
    elif relax_iters <= 0:
        a = 1.0  # warm-started stages begin fully relaxed
    else:
        a = float(min(max((it - imitation_iters) / relax_iters, 0.0), 1.0))
    s_mimic = 1.0 + a * (mimic_final - 1.0)
    # Floor at 1e-6 rather than 0: the reward manager SKIPS zero-weight terms,
    # which would freeze stateful terms (sliding windows) until relaxation.
    s_task = max(a, 1e-6)
    env._xt_task_scale = s_task   # read by v5.stepping_kept (keep terms that follow the task scale outside stepping envs)
    for name, w in base.items():
        scale = s_mimic if name in mimic_terms else (1.0 if name in keep_terms else s_task)
        if ramp_terms and name in ramp_terms:
            m0, m1, it0, n = ramp_terms[name]
            f = float(min(max((it - it0) / max(n, 1), 0.0), 1.0))
            scale *= m0 + f * (m1 - m0)
        rm.get_term_cfg(name).weight = w * scale
    return {"task_scale": torch.tensor(s_task), "mimic_scale": torch.tensor(s_mimic)}


def joint_torque_soft_limit(
    env: "ManagerBasedRlEnv",
    torque_limit: float = 40.0,
    soft_ratio: float = 0.9,
    max_violation: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Quadratic penalty on |applied torque| above ``soft_ratio * torque_limit`` (N.m), clamped."""
    asset = env.scene[asset_cfg.name]
    tau = torch.abs(asset.data.qfrc_actuator[:, asset_cfg.joint_ids])
    v = torch.clamp(tau - soft_ratio * torque_limit, min=0.0, max=max_violation)
    return torch.sum(torch.square(v), dim=1)


def speed_by_tracking(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_start: float,
    x_max: float,
    x_min: float | None = None,
    x_back_max: float = 1.5,
    step: float = 0.1,
    promote_rel_err: float = 0.15,
    demote_rel_err: float = 0.35,
    min_band_steps: float = 200_000.0,
    min_iters_between: int = 20,
    start_iter: int = 0,
    steps_per_iter: int = 24,
    gate: str = "pooled",
    demote_windows: int = 1,
) -> dict[str, torch.Tensor]:
    """Forward-cap curriculum on the pooled relative error in the at-cap band.

    ``demote_windows`` (v5): demote only after that many CONSECUTIVE windows above ``demote_rel_err`` (v4's single
    noisy window pulled the cap from 5.8 to 5.5, where it then sat for ~1700 iterations). Default 1 = old behaviour.

    ``gate="straight"`` gates on the straight-line at-cap band instead (``bandst_x_*``: |wz cmd| <= 0.05,
    |vy cmd| <= 0.15), i.e. on measured forward speed rather than on turning envs' legitimate speed loss. Both
    errors are always logged (``speed_rel_err`` = the gated one, ``speed_rel_err_pooled`` / ``_straight``).

    Reads the command term's ``band_x_err`` / ``band_x_mag`` / ``band_x_cnt``
    accumulators of the envs being reset (pre-zeroing). Decoupled from terrain
    level (v1 tied speed to terrain; see PLAN_A.md row 5). Backward speed is
    capped at ``x_back_max`` -- not judged, not worth samples.
    """
    term = env.command_manager.get_term(command_name)
    cap = getattr(env, "_xt_speed_cap", None)
    if cap is None:
        cap = float(x_start)
        env._xt_speed_cap = cap
        env._xt_speed_err_sum = 0.0
        env._xt_speed_mag_sum = 0.0
        env._xt_speed_cnt = 0.0
    if not hasattr(env, "_xt_speedst_err_sum"):
        env._xt_speedst_err_sum = env._xt_speedst_mag_sum = env._xt_speedst_cnt = 0.0
    straight = gate == "straight"
    it = env.common_step_counter / max(steps_per_iter, 1)
    m = term.metrics
    if len(env_ids) > 0 and "band_x_err" in m and it >= start_iter:
        env._xt_speed_err_sum += float(m["band_x_err"][env_ids].sum())
        env._xt_speed_mag_sum += float(m["band_x_mag"][env_ids].sum())
        env._xt_speed_cnt += float(m["band_x_cnt"][env_ids].sum())
        if "bandst_x_err" in m:
            env._xt_speedst_err_sum += float(m["bandst_x_err"][env_ids].sum())
            env._xt_speedst_mag_sum += float(m["bandst_x_mag"][env_ids].sum())
            env._xt_speedst_cnt += float(m["bandst_x_cnt"][env_ids].sum())
        last_it = getattr(env, "_xt_speed_last_it", float(start_iter))
        # Window must be large AND at least `min_iters_between` iterations long:
        # a 2000-step window filled every iteration with 4096 envs and walked the
        # cap 1.0 -> 3.4 m/s in ~25 iterations, far ahead of the policy.
        gate_cnt = env._xt_speedst_cnt if straight else env._xt_speed_cnt
        if gate_cnt >= min_band_steps and it - last_it >= min_iters_between:
            env._xt_speed_last_it = it
            rel_p = env._xt_speed_err_sum / max(env._xt_speed_mag_sum, 1e-6)
            rel_s = (env._xt_speedst_err_sum / env._xt_speedst_mag_sum
                     if env._xt_speedst_mag_sum > 0 else float("nan"))
            env._xt_speed_rel_err_pooled, env._xt_speed_rel_err_straight = rel_p, rel_s
            rel = rel_s if straight else rel_p
            floor = float(x_min) if x_min is not None else float(x_start)
            bad = int(getattr(env, "_xt_speed_bad_windows", 0))
            if rel < promote_rel_err:
                cap = min(cap + step, x_max)
                bad = 0
            elif rel > demote_rel_err:
                bad += 1
                if bad >= int(demote_windows):
                    cap = max(cap - step, floor)
                    bad = 0
            else:
                bad = 0
            env._xt_speed_bad_windows = bad
            env._xt_speed_rel_err = rel
            env._xt_speed_err_sum = env._xt_speed_mag_sum = env._xt_speed_cnt = 0.0
            env._xt_speedst_err_sum = env._xt_speedst_mag_sum = env._xt_speedst_cnt = 0.0
    env._xt_speed_cap = cap
    term.cfg.ranges.lin_vel_x = (-min(cap, x_back_max), cap)
    return {
        "speed_cap_x": torch.tensor(cap),
        "speed_rel_err": torch.tensor(float(getattr(env, "_xt_speed_rel_err", float("nan")))),
        "speed_rel_err_pooled": torch.tensor(float(getattr(env, "_xt_speed_rel_err_pooled", float("nan")))),
        "speed_rel_err_straight": torch.tensor(float(getattr(env, "_xt_speed_rel_err_straight", float("nan")))),
    }


# ======================================================================
# Plan A v3 (PLAN_A.md section 4): trot-roll past the wheel limit
# ======================================================================
import math as _math  # noqa: E402

from mjlab.envs.mdp.dr import pseudo_inertia as _pseudo_inertia  # noqa: E402
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields  # noqa: E402

_LEGS = ("FL", "FR", "RL", "RR")
# Diagonal pairs in antiphase: FL+RR at phi, FR+RL at phi + pi.
_LEG_PHASE = {"FL": 0.0, "FR": _math.pi, "RL": _math.pi, "RR": 0.0}
_TROT_CACHE: dict = {}
_THIGH_LEG_R = 0.36   # hip-to-axle distance at the default stance (FL 0.354, RL 0.365 m)


def _foot_offset(ph: float, S: float, h: float, beta: float, lift_shape: str):
    """(dx, dz, in_stance) of the wheel axle about its nominal stance point at leg phase
    ph in [0, 2pi). ``lift_shape="sin"`` with beta=0.5 is the original v3 table;
    ``"plateau"`` is ``scripts/gait/stride_feasibility.py:foot_path`` (raised-cosine lift
    over the first/last 30 % of swing, flat top), the gait that measured 4.1 m/s."""
    import numpy as np

    p = ph / (2 * np.pi)
    # "thigh": the constant hip-to-axle-length stance arc is applied in _build_trot_table, about each
    # leg's own hip (here dz is the lift only). An arc about the stance point was wrong for the rear
    # legs, whose wheels sit 8-12 cm behind the hip: it made the rear knee change leg length.
    arc = lambda x: 0.0  # noqa: E731
    if p < beta:
        s = p / beta
        x = S / 2 - S * s
        return x, arc(x), True
    s = (p - beta) / (1 - beta)
    if lift_shape == "thigh":
        # Thigh-led swing (Scratch-6 "thigh"): leaves and lands with the stance sweep velocity u, so
        # the leg reverses smoothly instead of stopping dead at liftoff (the cosine swing below
        # starts from rest: a velocity jump of S/beta per cycle). Acceleration ~ cos(pi s): peak
        # pi^2/2 (S + u), ~18 % under a cubic Hermite, near the bang-bang minimum of 4 (S + u).
        # The foot overshoots the stroke end by ~u^2/(2a) while reversing. sin^2 lift: zero vertical
        # speed at touchdown.
        u = S * (1 - beta) / beta           # stance sweep speed in swing-phase units
        dx = -S / 2 - u * s + (S + u) * (1 - np.cos(np.pi * s)) / 2
        return dx, arc(dx) + h * np.sin(np.pi * s) ** 2, False
    dx = -S / 2 + S * (1 - np.cos(np.pi * s)) / 2
    if lift_shape == "plateau":
        k = max(0.0, min(1.0, s / 0.3, (1.0 - s) / 0.3))
        dz = h * (0.5 - 0.5 * np.cos(np.pi * k))
    else:
        dz = h * np.sin(np.pi * s)
    return dx, dz, False


def _build_trot_table(s_max: float, n_s: int, n_phase: int, lift: float, lift_full_s: float,
                      beta: float = 0.5, lift_shape: str = "sin", splay: float = 0.0):
    """Joint-space reference cycles for the trot-roll family, by 2-link IK.

    Per stroke S (grid 0..s_max) and phase phi in [0, 2pi), each leg's wheel
    centre follows, in its hip's sagittal plane (base frame, hip abduction 0)::

        stance phi' in [0, pi):  x = x0 + S/2 - S*s,               z = z0      (s = phi'/pi)
        swing  phi' in [pi,2pi): x = x0 - S/2 + S*(1-cos(pi*s))/2, z = z0 + h*sin(pi*s)

    Stance is LINEAR in phase, so the backward sweep speed u = 2*S*f is constant
    and every grounded wheel can roll at the same (v - u)/r. h ramps in with S so
    S = 0 is exactly the static nominal stance (the v2 rolling reference).
    Returns ``(names, q[n_s, n_phase, 12], stance[n_phase, 4])`` in leg order.
    """
    import mujoco
    import numpy as np

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import INIT_STATE, get_spec
    import re

    m = get_spec().compile()
    d = mujoco.MjData(m)
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for pat, v in INIT_STATE.joint_pos.items():
            if re.fullmatch(pat, n):
                d.qpos[m.jnt_qposadr[j]] = v
    d.qpos[:3] = (0.0, 0.0, 0.45)
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    q_default = d.qpos.copy()
    mujoco.mj_kinematics(m, d)
    base = d.xpos[m.body("base").id].copy()

    names, cols = [], []
    for leg in _LEGS:
        for jn in ("hip", "thigh", "calf"):
            names.append(f"{leg}_{jn}_joint")
    phis = np.arange(n_phase) * 2 * np.pi / n_phase
    s_grid = np.linspace(0.0, s_max, n_s)
    q_tab = np.zeros((n_s, n_phase, 12))
    stance = np.zeros((n_phase, 4))
    jacp = np.zeros((3, m.nv))
    for li, leg in enumerate(_LEGS):
        wb = m.body(f"{leg}_wheel").id
        jt, jc = m.joint(f"{leg}_thigh_joint"), m.joint(f"{leg}_calf_joint")
        qa = [m.jnt_qposadr[jt.id], m.jnt_qposadr[jc.id]]
        da = [m.jnt_dofadr[jt.id], m.jnt_dofadr[jc.id]]
        lo = np.array([m.jnt_range[jt.id][0], m.jnt_range[jc.id][0]])
        hi = np.array([m.jnt_range[jt.id][1], m.jnt_range[jc.id][1]])
        d.qpos[:] = q_default
        mujoco.mj_kinematics(m, d)
        p0 = d.xpos[wb] - base
        p0[0] += splay if leg[0] == "F" else -splay   # stroke centre: front forward, rear back
        hip = d.xpos[m.body(f"{leg}_thigh_link").id] - base
        L_hip = float(np.hypot(p0[0] - hip[0], p0[2] - hip[2]))   # sagittal hip-to-axle length
        for k, phi in enumerate(phis):
            ph = (phi + _LEG_PHASE[leg]) % (2 * np.pi)
            stance[k, li] = 1.0 if _foot_offset(ph, 0.0, 0.0, beta, lift_shape)[2] else 0.0
        for si, S in enumerate(s_grid):
            h = lift * min(1.0, S / max(lift_full_s, 1e-6))
            d.qpos[:] = q_default
            for k, phi in enumerate(phis):
                ph = (phi + _LEG_PHASE[leg]) % (2 * np.pi)
                dx, dz, _ = _foot_offset(ph, S, h, beta, lift_shape)
                tgt = p0 + np.array([dx, 0.0, dz])
                if lift_shape == "thigh":
                    # constant leg length about this leg's hip: the knee stays still, the thigh strokes
                    xr = tgt[0] - hip[0]
                    tgt[2] = hip[2] - np.sqrt(max(L_hip**2 - xr * xr, 1e-6)) + dz
                for _ in range(30):  # Newton on (thigh, calf); warm-started along the cycle
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    err = (tgt - (d.xpos[wb] - base))[[0, 2]]
                    if np.linalg.norm(err) < 1e-5:
                        break
                    mujoco.mj_jacBody(m, d, jacp, None, wb)
                    J = jacp[[0, 2]][:, da]
                    dq = np.linalg.lstsq(J, err, rcond=None)[0]
                    d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
                q_tab[si, k, li * 3 + 0] = d.qpos[m.jnt_qposadr[m.joint(f"{leg}_hip_joint").id]]
                q_tab[si, k, li * 3 + 1] = d.qpos[qa[0]]
                q_tab[si, k, li * 3 + 2] = d.qpos[qa[1]]
    return names, q_tab, stance


def _trot_tables(env, leg_cfg, s_max, n_s, n_phase, lift, lift_full_s, freq, beta=0.5, lift_shape="sin", splay=0.0):
    key = (id(env), s_max, n_s, n_phase, lift, lift_full_s, freq, beta, lift_shape, splay)
    if key in _TROT_CACHE:
        return _TROT_CACHE[key]
    import numpy as np

    names, q_tab, stance = _build_trot_table(s_max, n_s, n_phase, lift, lift_full_s, beta, lift_shape, splay)
    asset: Entity = env.scene[leg_cfg.name]
    ids = leg_cfg.joint_ids
    sel = list(asset.joint_names) if isinstance(ids, slice) else [asset.joint_names[i] for i in ids]
    perm = [names.index(n) for n in sel]  # table column order -> asset obs order
    q_tab = q_tab[:, :, perm]
    # reference joint velocity along the cycle: dq/dphi * 2*pi*f (central difference)
    dphi = 2 * np.pi / n_phase
    dq = (np.roll(q_tab, -1, axis=1) - np.roll(q_tab, 1, axis=1)) / (2 * dphi) * (2 * np.pi * freq)
    phis = np.arange(n_phase) * dphi
    dev = env.device
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    out = (t(q_tab), t(dq), t(stance), t(np.cos(phis)), t(np.sin(phis)))
    _TROT_CACHE[key] = out
    return out


def trot_roll_mimic(
    env: "ManagerBasedRlEnv",
    command_name: str,
    leg_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    sensor_name: str = "wheels_ground_contact",
    wheel_radius: float = 0.086,
    half_track: float = 0.1976,
    wheel_speed_limit: float = 40.0,
    v_roll: float = 3.0,
    freq: float = 2.0,
    s_max: float = 0.30,
    lift: float = 0.04,
    lift_full_s: float = 0.10,
    n_s: int = 16,
    n_phase: int = 64,
    tau: float = 0.02,
    pos_k: float = 2.0,
    vel_k: float = 0.02,
    beta: float = 0.5,
    lift_shape: str = "sin",
    gate_margin: float | None = None,
    pose_command_name: str | None = None,
    progress_gate: bool = False,
    band_boost: float = 0.0,
) -> torch.Tensor:
    """IRRL Eq. 10 on a command-conditioned trot-roll cycle, tracked PHASE-FREE.

    S(v) = clip((v - v_roll) * beta / f, 0, s_max) (stance sweep speed u = S*f/beta,
    = 2*S*f for the v3 default beta 0.5): zero below v_roll, so the reward is then
    exactly the v2 rolling mimic. Above, the robot is rewarded for (a) being on the
    reference orbit at its own soft-argmin phase phi*, (b) advancing phi* at 2*pi*f,
    (c) wheel contact matching the stance schedule.
    Wheel reference (stance and pre-spun swing): (v_cmd - u -+ w_z*b) / r.
    The policy never observes phi (obs contract unchanged).

    ``gate_margin`` (stride run): v = min(v_cmd, v_base + gate_margin) for the STROKE
    only, so the stride grows as the robot actually speeds up (lift-first switch-on,
    no striding from a standstill); wheels then track min(v_cmd, v_roll).
    """
    q_tab, dq_tab, stance, cphi, sphi = _trot_tables(
        env, leg_cfg, s_max, n_s, n_phase, lift, lift_full_s, freq, beta, lift_shape
    )
    asset: Entity = env.scene[leg_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx, wz = cmd[:, 0], cmd[:, 2]
    S = stride_length(env, command_name, v_roll, freq, s_max, beta, gate_margin)
    s_frac = S / s_max

    # interpolate the S grid
    x = s_frac * (n_s - 1)
    i0 = x.floor().long().clamp(0, n_s - 1)
    i1 = (i0 + 1).clamp(max=n_s - 1)
    a = (x - i0.float()).view(-1, 1, 1)
    qR = q_tab[i0] * (1 - a) + q_tab[i1] * a  # [B, P, 12]
    if pose_command_name is not None:
        # shift the whole cycle by the pose command's joint offset (Pipeline 2)
        q_pose = pose_joint_ref(env, leg_cfg, pose_command_name)
        q_def = asset.data.default_joint_pos[:, leg_cfg.joint_ids]
        qR = qR + (q_pose - q_def).unsqueeze(1)
    dqR = dq_tab[i0] * (1 - a) + dq_tab[i1] * a

    q = asset.data.joint_pos[:, leg_cfg.joint_ids]
    qd = asset.data.joint_vel[:, leg_cfg.joint_ids]
    dist = torch.sum(torch.square(q.unsqueeze(1) - qR), dim=-1)  # [B, P]
    w = torch.softmax(-dist / tau, dim=-1)
    pos_err = torch.sum(w * dist, dim=-1)
    qd_ref = torch.einsum("bp,bpj->bj", w, dqR)
    phi = torch.atan2(w @ sphi, w @ cphi)

    prev = getattr(env, "_xt_trot_phi_prev", None)
    fresh = env.episode_length_buf <= 1
    if prev is None or prev.shape != phi.shape:
        prev = phi.clone()
    prev = torch.where(fresh, phi, prev)
    dphi = torch.remainder(phi - prev + _math.pi, 2 * _math.pi) - _math.pi
    env._xt_trot_phi_prev = phi.detach().clone()
    prog = (dphi / (2 * _math.pi * freq * env.step_dt)).clamp(0.0, 1.0)

    found = env.scene[sensor_name].data.found
    contact = (found.view(found.shape[0], -1)[:, :4] > 0).float()
    c_ref = w @ stance  # [B, 4]
    c_match = 1.0 - (contact - c_ref).abs().mean(dim=-1)

    side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device)
    if gate_margin is None:
        v_axle = vx - S * freq / beta
    else:
        v_axle = torch.minimum(vx, torch.full_like(vx, v_roll))
    v_wheel = v_axle.unsqueeze(1) + side * wz.unsqueeze(1) * half_track
    w_ref = (v_wheel / wheel_radius).clamp(-wheel_speed_limit, wheel_speed_limit)
    wd = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    vel_err = torch.sum(torch.square(qd - qd_ref), dim=-1) + torch.sum(torch.square(wd - w_ref), dim=-1)

    base = 0.25 * torch.exp(-pos_k * pos_err) + 0.75 * torch.exp(-vel_k * vel_err)
    # progress_gate (P2-S): in the stride band the reward is paid only for MOVING along the
    # cycle; the default form still paid ~0.28 of full to a still-legged rolling pose, which
    # sits on the orbit. band_boost scales the whole term up by (1 + band_boost * S/s_max),
    # so the reference keeps pulling at full stride after relaxation.
    p_w = 1.0 if progress_gate else 0.5
    out = base * (1 - p_w * s_frac + p_w * s_frac * prog) * (1 - 0.3 * s_frac + 0.3 * s_frac * c_match)
    return out * (1.0 + band_boost * s_frac)


def wheel_overspeed_contact(
    env: "ManagerBasedRlEnv",
    wheel_cfg: SceneEntityCfg,
    sensor_name: str = "wheels_ground_contact",
    limit: float = 40.0,
) -> torch.Tensor:
    """sum over GROUNDED wheels of relu(|omega| - limit)^2. Above ~40 rad/s a
    grounded wheel is a brake (dc_motor_clip top envelope < losses; < 0 past 45)."""
    asset: Entity = env.scene[wheel_cfg.name]
    found = env.scene[sensor_name].data.found
    contact = (found.view(found.shape[0], -1)[:, :4] > 0).float()
    w = asset.data.joint_vel[:, wheel_cfg.joint_ids].abs()
    return torch.sum(contact * torch.square(torch.clamp(w - limit, min=0.0)), dim=-1)


@requires_model_fields(
    "body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const
)
def pseudo_inertia_whole_com(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float],
    robot_com_xy: float = 0.07,
    robot_com_z: tuple[float, float] = (-0.03, 0.14),
    payload_ref_kg: float = 10.0,
    zero_frac: float = 0.2,
    n_bins: int = 6,
    hard_frac: float = 0.0,
    hard_z_min_frac: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> None:
    """Payload DR where the spec's COM band is the WHOLE-ROBOT COM (team reading).

    A payload p on the base shifts the whole-robot COM by Delta; the base-body
    COM must then move by t = Delta * M_total / m_base. Delta is drawn in the
    spec box scaled by min(p / payload_ref_kg, 1) (no payload -> no shift; 10 kg
    -> full +-7 cm xy / -3..+14 cm z). Implemented with ``n_bins`` alpha bins
    (one ``pseudo_inertia`` call each) because the stock event samples t
    independently of alpha. The first ``zero_frac`` of envs stay nominal.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    asset: Entity = env.scene[asset_cfg.name]
    row = int(asset.indexing.body_ids[list(asset.body_names).index("base")])
    default_mass = env.sim.get_default_field("body_mass")
    m0 = float(default_mass[row])
    M0 = float(default_mass[asset.indexing.body_ids].sum())
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    zero_ids, pay_ids = env_ids[:n_zero], env_ids[n_zero:]
    z = (0.0, 0.0)
    if zero_ids.numel() > 0:
        _pseudo_inertia(env, zero_ids, alpha_range=z, t1_range=z, t2_range=z, t3_range=z, asset_cfg=asset_cfg)
    if pay_ids.numel() == 0:
        return
    edges = torch.linspace(alpha_range[0], alpha_range[1], n_bins + 1).tolist()
    # Oversample the spec corner: ``hard_frac`` of the payload envs get the heaviest
    # alpha bin and COM z in the top ``1 - hard_z_min_frac`` of the z range (xy full range).
    n_hard = round(pay_ids.numel() * hard_frac)
    if n_hard > 0:
        hard_ids, pay_ids = pay_ids[:n_hard], pay_ids[n_hard:]
        a_mid = 0.5 * (edges[-2] + edges[-1])
        m_base = m0 * _math.exp(2 * a_mid)
        p = max(m_base - m0, 0.0)
        scale = min(p / payload_ref_kg, 1.0) * (M0 - m0 + m_base) / m_base
        z_lo = robot_com_z[0] + hard_z_min_frac * (robot_com_z[1] - robot_com_z[0])
        _pseudo_inertia(
            env,
            hard_ids,
            alpha_range=(edges[-2], edges[-1]),
            t1_range=(-robot_com_xy * scale, robot_com_xy * scale),
            t2_range=(-robot_com_xy * scale, robot_com_xy * scale),
            t3_range=(z_lo * scale, robot_com_z[1] * scale),
            asset_cfg=asset_cfg,
        )
    which = torch.randint(0, n_bins, (pay_ids.numel(),), device=pay_ids.device)
    for b in range(n_bins):
        ids = pay_ids[which == b]
        if ids.numel() == 0:
            continue
        a_mid = 0.5 * (edges[b] + edges[b + 1])
        m_base = m0 * _math.exp(2 * a_mid)
        p = max(m_base - m0, 0.0)
        scale = min(p / payload_ref_kg, 1.0) * (M0 - m0 + m_base) / m_base
        _pseudo_inertia(
            env,
            ids,
            alpha_range=(edges[b], edges[b + 1]),
            t1_range=(-robot_com_xy * scale, robot_com_xy * scale),
            t2_range=(-robot_com_xy * scale, robot_com_xy * scale),
            t3_range=(robot_com_z[0] * scale, robot_com_z[1] * scale),
            asset_cfg=asset_cfg,
        )


# ======================================================================
# Plan A v3 continuation (stages III/IV): NaN guard
# ======================================================================
def nonfinite_state(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT, max_joint_vel: float = 500.0) -> torch.Tensor:
    """Terminate (=> reset) envs whose physics state went NaN/Inf or exploded.
    MuJoCo-Warp does not auto-reset diverged worlds; one NaN env killed v3."""
    a: Entity = env.scene[asset_cfg.name]
    parts = [a.data.root_link_pos_w, a.data.root_link_quat_w, a.data.root_link_lin_vel_w,
             a.data.root_link_ang_vel_w, a.data.joint_pos, a.data.joint_vel]
    bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for p in parts:
        bad |= ~torch.isfinite(p).all(dim=-1)
    bad |= a.data.joint_vel.abs().amax(dim=-1) > max_joint_vel
    return bad


def yaw_rate_straight_l1(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
    vx_min: float = 0.3,
) -> torch.Tensor:
    """|yaw rate| in forward-lane envs (command (vx, 0, 0), the evaluator's dash).

    The command is body-frame, so after a knock the robot should keep going straight
    on its NEW heading, not swing back. So this penalizes turning itself, with no
    heading memory. L1 rather than a kernel: the yaw-tracking kernel (std 0.25)
    scores a 0.03 rad/s bias at 0.994, so v3 stage III kept a steady -0.02..-0.03
    rad/s turn (12-23 m sideways over 15 s) and let obstacle knocks accumulate."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    cmd = term.command
    active = term.is_forward_env & ~term.is_standing_env & (cmd[:, 0] > vx_min)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return asset.data.root_link_ang_vel_b[:, 2].abs() * active.float() * upright


def yaw_drift_window_l1(
    env: "ManagerBasedRlEnv",
    command_name: str,
    window_s: float = 2.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
    vx_min: float = 0.3,
) -> torch.Tensor:
    """|heading change over the last ``window_s``| [rad] in forward-lane envs.

    A constant yaw-rate bias (0.02-0.08 rad/s) is invisible to a per-step rate penalty
    (S3-straight's yaw_rate_straight_l1 made drift worse) but it ACCUMULATES here: 0.05 rad/s
    is 0.1 rad over 2 s, so the value function can credit it. The window forgets after
    ``window_s``, so a push or a block knock is not punished for the rest of the episode.
    State: cumulative yaw per env and a ring of its past values (all envs step together)."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    wz = asset.data.root_link_ang_vel_b[:, 2]
    n = wz.shape[0]
    w = max(int(round(window_s / float(env.step_dt))), 2)
    cum = getattr(env, "_xt_yawcum", None)
    ring = getattr(env, "_xt_yawring", None)
    if cum is None or cum.shape[0] != n or ring is None or ring.shape != (n, w):
        cum = torch.zeros(n, device=wz.device)
        ring = torch.zeros(n, w, device=wz.device)
        env._xt_yawptr = 0
    fresh = env.episode_length_buf <= 1
    cum = torch.where(fresh, torch.zeros_like(cum), cum + wz.detach() * float(env.step_dt))
    ring[fresh] = 0.0
    ptr = env._xt_yawptr % w
    drift = cum - ring[:, ptr]
    ring[:, ptr] = cum
    env._xt_yawptr += 1
    env._xt_yawcum, env._xt_yawring = cum, ring
    cmd = term.command
    active = term.is_forward_env & ~term.is_standing_env & (cmd[:, 0] > vx_min)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return drift.abs().clamp(max=1.0) * active.float() * upright


# ======================================================================
# Stride-roll run (RUNS.md "v3-Stride"): the scripted gait of
# scripts/gait/stride_feasibility.py as the IRRL reference, flat/field terrain only
# ======================================================================
def stride_length(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_roll: float,
    freq: float,
    s_max: float,
    beta: float = 0.5,
    gate_margin: float | None = None,
) -> torch.Tensor:
    """Reference stroke S [m] per env: clip((v - v_roll) * beta / f, 0, s_max).

    v = commanded v_x, or with ``gate_margin`` min(v_cmd, v_base + gate_margin).
    """
    vx = env.command_manager.get_command(command_name)[:, 0]
    if gate_margin is not None:
        v_base = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        vx = torch.minimum(vx, v_base + gate_margin)
    return ((vx - v_roll) * beta / freq).clamp(0.0, s_max)


def stride_gated(
    env: "ManagerBasedRlEnv",
    inner: str,
    inner_params: dict,
    command_name: str,
    v_roll: float,
    freq: float,
    s_max: float,
    beta: float = 0.5,
    gate_margin: float | None = None,
    keep: float = 0.0,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """``inner(env, **inner_params) * (1 - (1 - keep) * S / s_max)``.

    ``asset_cfg`` is forwarded to ``inner`` (top level so the manager resolves its ids).

    Rolling-era penalties that a stride necessarily pays (wheel airtime, touchdowns,
    leg pose away from the static stance, leg action rate) fade out as the reference
    stride grows; below v_roll they are unchanged. ``inner`` is a dotted path
    ``module:function`` so the config stays picklable.
    """
    import importlib

    mod, fn = inner.split(":")
    kw = dict(inner_params)
    if asset_cfg is not None:
        kw["asset_cfg"] = asset_cfg
    val = getattr(importlib.import_module(mod), fn)(env, **kw)
    S = stride_length(env, command_name, v_roll, freq, s_max, beta, gate_margin)
    return val * (1.0 - (1.0 - keep) * S / s_max)


# ======================================================================
# Pose-consistent joint reference (Pipeline 2): the base-pose command (height,
# pitch, roll) mapped to leg joint angles by IK, wheels kept at their nominal
# ground points. Rewards that used to pull toward the DEFAULT stance pull here.
# ======================================================================
_POSE_CACHE: dict = {}
POSE_GRID = {"h": (-0.30, 0.05, 15), "pitch": (-0.30, 0.30, 13), "roll": (-0.20, 0.20, 9)}


def _base_rot(pitch: float, roll: float):
    """Base orientation for a (pitch, roll) command, in the command's sign convention
    (positive pitch tips +x DOWN, positive roll tips +y DOWN). Verified against the
    command's projected-gravity target in ``_build_pose_table``."""
    import numpy as np

    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return ry @ rx


def _build_pose_table(grid=POSE_GRID):
    """q[nh, np, nr, 12] (leg order FL FR RL RR x hip thigh calf) and the axle
    position residual [m] per grid point (> ~1 cm = pose not reachable)."""
    import re

    import mujoco
    import numpy as np

    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import INIT_STATE, get_spec

    m = get_spec().compile()
    d = mujoco.MjData(m)
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for pat, v in INIT_STATE.joint_pos.items():
            if re.fullmatch(pat, n):
                d.qpos[m.jnt_qposadr[j]] = v
    d.qpos[:3] = (0.0, 0.0, 0.0)
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    q_default = d.qpos.copy()
    mujoco.mj_kinematics(m, d)
    # nominal axle points in the base frame (base at origin, identity)
    p0 = {leg: d.xpos[m.body(f"{leg}_wheel").id].copy() for leg in _LEGS}

    # sign check: R^T (0,0,-1) must equal the command's gravity target
    for pt, rl in ((0.2, 0.0), (0.0, 0.15), (0.2, -0.1)):
        g = _base_rot(pt, rl).T @ np.array([0, 0, -1.0])
        tgt = (np.sin(pt), -np.sin(rl) * np.cos(pt))
        assert abs(g[0] - tgt[0]) < 1e-6 and abs(g[1] - tgt[1]) < 1e-6, (pt, rl, g, tgt)

    hs = np.linspace(*grid["h"]); ps = np.linspace(*grid["pitch"]); rs = np.linspace(*grid["roll"])
    q_tab = np.zeros((len(hs), len(ps), len(rs), 12))
    resid = np.zeros((len(hs), len(ps), len(rs), 4))
    jac = np.zeros((3, m.nv))
    for li, leg in enumerate(_LEGS):
        wb = m.body(f"{leg}_wheel").id
        js = [m.joint(f"{leg}_{n}_joint") for n in ("hip", "thigh", "calf")]
        qa = np.array([m.jnt_qposadr[j.id] for j in js]); da = np.array([m.jnt_dofadr[j.id] for j in js])
        lo = np.array([m.jnt_range[j.id][0] for j in js]); hi = np.array([m.jnt_range[j.id][1] for j in js])
        for ih, dh in enumerate(hs):
            for ip, pt in enumerate(ps):
                d.qpos[:] = q_default  # warm start each row from the default
                for ir, rl in enumerate(rs):
                    R = _base_rot(pt, rl)
                    # axle stays at its nominal WORLD point; base moved to (0,0,dh), rotated R
                    tgt = R.T @ (p0[leg] - np.array([0.0, 0.0, dh]))
                    for _ in range(60):
                        mujoco.mj_kinematics(m, d)
                        mujoco.mj_comPos(m, d)
                        err = tgt - d.xpos[wb]
                        if np.linalg.norm(err) < 1e-5:
                            break
                        mujoco.mj_jacBody(m, d, jac, None, wb)
                        J = jac[:, da]
                        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
                        d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
                    mujoco.mj_kinematics(m, d)
                    q_tab[ih, ip, ir, li * 3:li * 3 + 3] = d.qpos[qa]
                    resid[ih, ip, ir, li] = np.linalg.norm(tgt - d.xpos[wb])
    return hs, ps, rs, q_tab, resid


def pose_joint_ref(env: "ManagerBasedRlEnv", leg_cfg: SceneEntityCfg, pose_command_name: str = "base_pose") -> torch.Tensor:
    """Leg joint targets [B, n_leg] for each env's base-pose command (trilinear in the
    IK table, columns in ``leg_cfg`` order). Unreachable commands map to the joint-limit-
    clamped best effort, i.e. 'as low / as tilted as the legs go'."""
    key = (id(env), tuple(POSE_GRID.items()))
    if key not in _POSE_CACHE:
        hs, ps, rs, q_tab, _ = _build_pose_table()
        asset: Entity = env.scene[leg_cfg.name]
        ids = leg_cfg.joint_ids
        sel = list(asset.joint_names) if isinstance(ids, slice) else [asset.joint_names[i] for i in ids]
        names = [f"{leg}_{j}_joint" for leg in _LEGS for j in ("hip", "thigh", "calf")]
        perm = [names.index(n) for n in sel]
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=env.device)  # noqa: E731
        _POSE_CACHE[key] = (t(q_tab[..., perm]), [(float(a[0]), float(a[-1]), len(a)) for a in (hs, ps, rs)])
    tab, axes = _POSE_CACHE[key]
    cmd = env.command_manager.get_command(pose_command_name)
    idx0, frac = [], []
    for k, (lo, hi, n) in enumerate(axes):
        x = ((cmd[:, k] - lo) / (hi - lo) * (n - 1)).clamp(0.0, n - 1 - 1e-6)
        i = x.floor().long()
        idx0.append(i)
        frac.append((x - i.float()).unsqueeze(-1))
    out = torch.zeros(cmd.shape[0], tab.shape[-1], device=env.device)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (frac[0] if a else 1 - frac[0]) * (frac[1] if b else 1 - frac[1]) * (frac[2] if c else 1 - frac[2])
                out = out + w * tab[idx0[0] + a, idx0[1] + b, idx0[2] + c]
    return out


def _agility(env, command_name: str, vy_ref: float, wz_ref: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return torch.clamp(cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0)


def joint_pos_penalty_pose(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float = 0.01,
    pose_command_name: str = "base_pose",
    agility_relax: float = 0.0,
    vy_ref: float = 0.5,
    wz_ref: float = 1.0,
) -> torch.Tensor:
    """``rewards.joint_pos_penalty`` measured from the POSE-COMMAND joint reference
    instead of the default stance (the default-stance version out-weighed the height
    reward, so the policy ignored pose commands). ``agility_relax`` lowers it by up to
    that share for lateral / yaw commands, which need the legs to step."""
    asset: Entity = env.scene[asset_cfg.name]
    q_ref = pose_joint_ref(env, asset_cfg, pose_command_name)
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    dev = torch.linalg.norm(asset.data.joint_pos[:, asset_cfg.joint_ids] - q_ref, dim=1)
    moving = torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold)
    r = torch.where(moving, dev, stand_still_scale * dev)
    r = r * torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    if agility_relax > 0.0:
        r = r * (1.0 - agility_relax * _agility(env, command_name, vy_ref, wz_ref))
    return r


def stand_still_pose(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.01,
    velocity_threshold: float = 0.05,
    upright_gravity_z: float = -0.9,
    pose_command_name: str = "base_pose",
) -> torch.Tensor:
    """``go2_parity_rewards.stand_still`` with the pose-command joint reference."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    q_ref = pose_joint_ref(env, asset_cfg, pose_command_name)
    pose_error = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - q_ref), dim=1)
    cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    meas_norm = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) + torch.abs(asset.data.root_link_ang_vel_b[:, 2])
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    return pose_error * ((cmd_norm < command_threshold) & (meas_norm < velocity_threshold) & upright)


def track_ang_vel_z_lin(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``clamp(1 - |cmd_wz - w_z| / scale, 0, 1)``: the yaw counterpart of the x/y linear
    tracking terms. The exp kernel (std <= 0.25 rad/s) gives ~0 reward and ~0 gradient for
    a 0.45 rad/s error, so the policy never left the in-place-turn dead zone."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = torch.abs(cmd - asset.data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def speed_retention_in_turns(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    min_yaw_cmd: float = 0.05,
    min_retention_ratio: float = 0.75,
    decay_rate: float = 0.35,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Reward realistic forward speed retention while turning.

    Wheeled-legged physics limits turning speed: cornering forces and wheel differential
    limits bleed forward speed. Dynamically scale expected retention with yaw rate:
        expected_ratio = max(min_retention_ratio, 1.0 - decay_rate * (|wz_cmd| / 1.0))
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx_cmd = cmd[:, 0]
    wz_cmd = cmd[:, 2].abs()

    in_turn = (wz_cmd >= min_yaw_cmd) & (vx_cmd > 0.5)
    # Physically grounded speed retention curve: retains 90-95% for pilot turns (0.1-0.2 rad/s), >=75% for hard turns
    curve_retention = torch.clamp(1.0 - decay_rate * (wz_cmd / 1.0), min=min_retention_ratio, max=0.98)
    target_vx = vx_cmd * curve_retention
    actual_vx = asset.data.root_link_lin_vel_b[:, 0]

    retention_score = torch.clamp(actual_vx / torch.clamp(target_vx, min=0.1), min=0.0, max=1.0)
    return retention_score * in_turn.float()


def yaw_undershoot_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    min_ratio: float = 0.85,
    min_cmd: float = 0.01,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize undershooting commanded yaw rate (both in place and while moving).

    Active whenever |cmd_wz| > min_cmd. Computes achieved turn ratio (wz / cmd_wz).
    Penalizes when ratio < min_ratio (default 0.80), directly cutting through in-place static friction deadband.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    wz = asset.data.root_link_ang_vel_b[:, 2]

    active = cmd_wz.abs() > min_cmd
    same_dir = (cmd_wz * wz) > 0.0
    ratio = torch.where(same_dir, wz.abs() / cmd_wz.abs().clamp(min=1e-3), torch.zeros_like(wz))
    deficit = torch.clamp(min_ratio - ratio, min=0.0)
    return deficit * active.float()


# ======================================================================
# Stuck-state terms (P2-E): pinned against an obstacle with a live command.
# ======================================================================
def _stuck_ramp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float,
    vel_threshold: float,
    onset_s: float,
    ramp_s: float,
) -> torch.Tensor:
    """Per-env ramp in [0, 1]: 0 until stalled for ``onset_s``, then linear to 1 over ``ramp_s``.

    Stalled = ||cmd_xy|| > command_threshold AND base speed along the commanded
    direction < vel_threshold. The timer resets when the stall clears or the episode
    restarts. Cached per sim step so several terms share one timer without
    double-incrementing it.
    """
    step_id = env.common_step_counter
    cache = getattr(env, "_xt_stuck_cache", None)
    if cache is not None and cache[0] == step_id:
        return cache[1]

    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd, dim=1)
    cmd_dir = cmd / cmd_norm.clamp(min=1e-3).unsqueeze(1)
    proj = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
    stalled = (cmd_norm > command_threshold) & (proj < vel_threshold)

    t = getattr(env, "_xt_stuck_t", None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.zeros(env.num_envs, device=env.device)
    t = torch.where(stalled, t + env.step_dt, torch.zeros_like(t))
    t = torch.where(env.episode_length_buf <= 1, torch.zeros_like(t), t)
    env._xt_stuck_t = t

    ramp = torch.clamp((t - onset_s) / max(ramp_s, 1e-6), 0.0, 1.0)
    env._xt_stuck_cache = (step_id, ramp)
    return ramp


def stuck_state_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    command_threshold: float = 0.5,
    vel_threshold: float = 0.1,
    onset_s: float = 1.5,
    ramp_s: float = 1.0,
) -> torch.Tensor:
    """0..1 ramp while pinned against a live command; use a NEGATIVE weight."""
    return _stuck_ramp(env, command_name, command_threshold, vel_threshold, onset_s, ramp_s)


def stuck_airborne_wheel_penalty(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    command_threshold: float = 0.5,
    vel_threshold: float = 0.1,
    onset_s: float = 1.5,
    ramp_s: float = 1.0,
    air_eps: float = 0.02,
) -> torch.Tensor:
    """``stuck_ramp * (fraction of wheels airborne)``; NEGATIVE weight.

    Silent for the first ``onset_s`` of a stall, so lifting a wheel to step onto a
    block (lift_limb_face, stall_relax) stays free; it only bites once the robot is
    pinned and still holds a wheel up (the tripod hover).
    """
    ramp = _stuck_ramp(env, command_name, command_threshold, vel_threshold, onset_s, ramp_s)
    air = env.scene[sensor_name].data.current_air_time
    return ramp * (air > air_eps).float().mean(dim=1)


# ======================================================================
# Branch C2 & D: Relative tracking kernel, signed yaw overshoot, lateral & bounce terms
# ======================================================================
def relative_tracking_kernel(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    std_rel: float = 0.05,
    std_floor: float = 0.05,
    loose_rel: float = 0.30,
    loose_floor: float = 0.50,
    loose_mix: float = 0.4,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Two-scale forward tracking: (1-m)*exp(-(e/s_tight)^2) + m*exp(-(e/s_loose)^2).

    s_tight = max(std_rel*|cmd|, std_floor) pays only for near-exact tracking; s_loose keeps a
    gradient when the error is the whole command (the dead-band case, where a tight kernel is
    flat at ~0). Both scale with |cmd| so 0.5 m/s and 6 m/s are judged proportionally.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    err = cmd - asset.data.root_link_lin_vel_b[:, 0]
    s_t = torch.clamp(std_rel * cmd.abs(), min=std_floor)
    s_l = torch.clamp(loose_rel * cmd.abs(), min=loose_floor)
    return (1.0 - loose_mix) * torch.exp(-torch.square(err / s_t)) + loose_mix * torch.exp(-torch.square(err / s_l))


def yaw_overshoot_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize signed yaw error: both turning the wrong direction and turning faster than commanded.

    error = |wz - cmd_wz| when sign(wz) != sign(cmd_wz) or |wz| > |cmd_wz|.
    Returns a linear/hinged penalty magnitude so penalties remain significant.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    wz = asset.data.root_link_ang_vel_b[:, 2]

    # Signed discrepancy: wrong direction is penalized fully; same direction penalized only if overshooting
    wrong_dir = (cmd_wz * wz < 0.0) & (cmd_wz.abs() > 0.02)
    mag_overshoot = torch.clamp(wz.abs() - cmd_wz.abs(), min=0.0)
    err = torch.where(wrong_dir, (wz - cmd_wz).abs(), mag_overshoot)
    return err


def lateral_drift_at_speed_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize uncommanded lateral slip vy^2, active when commanded vy == 0."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vy_cmd = cmd[:, 1]
    vy = asset.data.root_link_lin_vel_b[:, 1]
    active = (torch.abs(vy_cmd) < 0.05).float()
    return torch.square(vy) * active


def inplace_linear_drift_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize uncommanded linear velocity (vx^2 + vy^2) when turning in place (cmd_vx == 0 and |cmd_wz| > 0.05)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx_cmd = cmd[:, 0]
    wz_cmd = cmd[:, 2]
    vel_xy = asset.data.root_link_lin_vel_b[:, :2]
    inplace_active = (torch.abs(vx_cmd) < 0.05) & (torch.abs(wz_cmd) > 0.05)
    return torch.sum(torch.square(vel_xy), dim=-1) * inplace_active.float()


def base_bounce_penalty(
    env: "ManagerBasedRlEnv",
    bounce_threshold: float = 0.35,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize vertical bounce velocity excess in WORLD frame.

    Normal periodic trot-roll stride bounce on 2200 reaches p99 ~0.355 m/s.
    Using a deadband hinge at 0.35 m/s ensures natural stride bounce is completely free,
    penalizing only true hopping/destabilizing bounces that degrade traction.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # root_link_lin_vel_w is [B, 3] world-frame velocity
    vz_world = asset.data.root_link_lin_vel_w[:, 2].abs()
    excess = torch.clamp(vz_world - bounce_threshold, min=0.0)
    return excess


def step_response_rise_bonus(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    window_s: float = 3.0,
    change_thresh: float = 0.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pays for closing in on a NEW forward command quickly: active only for ``window_s`` seconds
    after the commanded vx jumps by >= ``change_thresh`` (or the episode starts), reward
    = clamp(vx / (0.9 cmd), 0, 1). Shorter rise time => more of the window is paid at ~1."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    dt = float(env.step_dt)
    if not hasattr(env, "_xt_rise_prev") or env._xt_rise_prev.shape[0] != env.num_envs:
        env._xt_rise_prev = cmd_vx.clone()
        env._xt_rise_age = torch.full_like(cmd_vx, 1e3)
    changed = (cmd_vx - env._xt_rise_prev).abs() >= change_thresh
    fresh_ep = env.episode_length_buf <= 1
    env._xt_rise_age = torch.where(changed | fresh_ep, torch.zeros_like(cmd_vx), env._xt_rise_age + dt)
    env._xt_rise_prev = cmd_vx.clone()
    active = (env._xt_rise_age < window_s) & (cmd_vx > 1.0)
    ratio = torch.clamp(vx / (0.9 * cmd_vx.clamp(min=0.1)), 0.0, 1.0)
    return ratio * active.float()


# ============================================================ wave 1 (docs/PLAN_WAVE1_2026-11-15.md)
def self_collision_impact_after(env: "ManagerBasedRlEnv", sensor_name: str = "self_collision",
                                force_threshold: float = 50.0, start_iter: int = 100,
                                steps_per_iter: int = 24) -> torch.Tensor:
    """Self-collision termination that only switches on after ``start_iter`` PPO iterations.

    The wave-1 parents were trained with robot-robot contact disabled; terminating on their first
    contacts from iteration 0 would end most episodes and wreck the critic. Before ``start_iter``
    only the soft penalties (self_collisions, self_proximity) act."""
    from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6

    if env.common_step_counter < start_iter * steps_per_iter:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return s6.self_collision_impact(env, sensor_name=sensor_name, force_threshold=force_threshold)


def all_wheels_airborne(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact",
                        command_name: str = "twist", grace: float = 0.02,
                        min_speed_cmd: float = 0.5) -> torch.Tensor:
    """1 while every wheel has been off the ground for more than ``grace`` s (a flight / bound
    phase) under a moving command, else 0. A trot-roll always keeps one diagonal pair down."""
    sensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    flying = (air > grace).all(dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = torch.norm(cmd[:, :2], dim=1) > min_speed_cmd
    return (flying & moving).float()
