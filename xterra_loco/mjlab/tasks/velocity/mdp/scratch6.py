"""Scratch-6 MDP terms (docs/SCRATCH_6MS_PLAN.md, docs/GAIT_AND_MOTOR_ANALYSIS.md).

Groups:
  * self-collision: dense self-proximity penalty (Vishesh P2-I, validated vs MuJoCo), contact
    termination, eval-XML wheel contacts are set in the env cfg.
  * motor model: actuator DR incl. no-load speed (battery sag / reported headroom), infeasible-torque
    penalty (PD request the motor cannot deliver), over-no-load hinge.
  * jitter: leg torque-slew hinge (applied torque, not action).
  * Hound-style gait shaping: symmetric diagonal support, touchdown velocity, swing clearance.
  * hind flick (exploration run only): long hind stroke at liftoff.
  * control: heading-integral window.
  * terrain: flat/rough gating so the robot may slow on rough ground; flat label for anchor/routing.

Iteration-dependent terms read ``env.common_step_counter / steps_per_iter`` (env steps per PPO
iteration), which restarts every stage because each stage is a new process: ramps are therefore
given per stage as (from, to) multipliers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.dc_actuator import dc_motor_clip
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_LEGS = ("FL", "FR", "RL", "RR")
_WHEEL_RADIUS = 0.086


def _iteration(env, steps_per_iter: int) -> float:
    return float(env.common_step_counter) / float(max(steps_per_iter, 1))


def _ramp(env, steps_per_iter: int, ramp_from: float, ramp_to: float, ramp_iters: int) -> float:
    if ramp_iters <= 0:
        return ramp_to
    f = min(1.0, max(0.0, _iteration(env, steps_per_iter) / ramp_iters))
    return ramp_from + (ramp_to - ramp_from) * f


def _upright(env, asset: Entity) -> torch.Tensor:
    return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7


# ============================================================ self-collision
def self_proximity_penalty(
    env: "ManagerBasedRlEnv",
    margin: float = 0.02,
    sigma: float = 0.01,
    overlap_cap: float = 0.03,
    steps_per_iter: int = 24,
    ramp_from: float = 1.0,
    ramp_to: float = 1.0,
    ramp_iters: int = 0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Exponential link-proximity penalty over 180 link pairs (mdp/self_proximity.py).
    Per pair ``max(0, exp(-c/sigma) - exp(-margin/sigma))``: 0 beyond 2 cm, 0.86 touching, 7.3 at
    2 cm overlap. Scaled by a per-stage ramp (from -> to over ramp_iters)."""
    from xterra_loco.mjlab.tasks.velocity.mdp.self_proximity import SelfProximity

    asset: Entity = env.scene[asset_cfg.name]
    sp = getattr(env, "_xt_self_prox", None)
    if sp is None:
        types = [int(g.type) for g in asset.spec.geoms]
        sizes = [list(g.size) for g in asset.spec.geoms]
        sp = SelfProximity(list(asset.geom_names), types, sizes, device=env.device)
        env._xt_self_prox = sp
        print(f"[scratch6] self_proximity: {len(sp.pairs)} link pairs", flush=True)
    c = sp.clearance(asset.data.geom_pos_w, asset.data.geom_quat_w).clamp(min=-overlap_cap)
    p = (torch.exp(-c / sigma) - math.exp(-margin / sigma)).clamp(min=0.0).sum(dim=-1)
    return p * _ramp(env, steps_per_iter, ramp_from, ramp_to, ramp_iters)


def self_collision_impact(env: "ManagerBasedRlEnv", sensor_name: str = "self_collision",
                          force_threshold: float = 50.0) -> torch.Tensor:
    """Termination: two robot links touch with > force_threshold N in any substep (hardware and
    organisers treat self-collision like a fall)."""
    sensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    if fh is None:
        return sensor.data.found.sum(dim=-1) > 0
    return (torch.norm(fh, dim=-1) > force_threshold).flatten(1).any(dim=-1)


# ============================================================ motor model
def actuator_dr(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    leg_kp: tuple[float, float] = (0.7, 1.3),
    leg_kd: tuple[float, float] = (0.7, 1.3),
    leg_strength: tuple[float, float] = (0.75, 1.05),
    leg_speed: tuple[float, float] = (0.92, 1.08),
    wheel_gain: tuple[float, float] = (0.85, 1.15),
    wheel_strength: tuple[float, float] = (0.85, 1.05),
    wheel_speed: tuple[float, float] = (0.92, 1.08),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Per-joint, per-episode motor randomisation (mode "reset"). Scales the DcMotorActuator
    parameter tensors IN PLACE (they are views into the fused group). No-load speed covers battery
    sag (below 1) and the reported real-motor headroom (above 1); nominal stays the repo value."""
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return

    def u(rng, k):
        lo, hi = rng
        return lo + torch.rand(n, k, device=env.device) * (hi - lo)

    for act in asset.actuators:
        if getattr(act, "stiffness", None) is None or getattr(act, "saturation_effort", None) is None:
            continue
        if not hasattr(act, "_xt_dr_default"):
            act._xt_dr_default = {name: getattr(act, name).clone() for name in act.param_names}
        d = act._xt_dr_default
        k = act.stiffness.shape[1]
        wheel = bool((d["stiffness"] == 0).all())
        if wheel:
            act.damping[env_ids] = d["damping"][env_ids] * u(wheel_gain, k)
            s, v = u(wheel_strength, k), u(wheel_speed, k)
        else:
            act.stiffness[env_ids] = d["stiffness"][env_ids] * u(leg_kp, k)
            act.damping[env_ids] = d["damping"][env_ids] * u(leg_kd, k)
            s, v = u(leg_strength, k), u(leg_speed, k)
        act.force_limit[env_ids] = d["force_limit"][env_ids] * s
        act.saturation_effort[env_ids] = d["saturation_effort"][env_ids] * s
        if "velocity_limit_motor" in d:
            act.velocity_limit_motor[env_ids] = d["velocity_limit_motor"][env_ids] * v


def _leg_actuators(asset: Entity):
    for act in asset.actuators:
        if getattr(act, "stiffness", None) is None or getattr(act, "saturation_effort", None) is None:
            continue
        nominal = getattr(act, "_xt_dr_default", None)
        st = nominal["stiffness"] if nominal is not None else act.stiffness
        if bool((st == 0).all()):
            continue  # wheels (velocity loop)
        yield act


def infeasible_torque(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT,
                      scale: float = 10.0) -> torch.Tensor:
    """sum over leg joints of ((tau_PD - clip(tau_PD)) / scale)^2: the part of the PD torque the
    motor's torque-speed region cannot deliver (Hound / BP2: a policy that plans inside the motor
    region is faster on hardware and does not rely on clipping, a source of calf jitter)."""
    asset: Entity = env.scene[asset_cfg.name]
    data = asset.data
    out = torch.zeros(env.num_envs, device=env.device)
    for act in _leg_actuators(asset):
        ids = act.target_ids
        pos, vel = data.joint_pos[:, ids], data.joint_vel[:, ids]
        tau = act.stiffness * (data.joint_pos_target[:, ids] - pos) + act.damping * (data.joint_vel_target[:, ids] - vel)
        clipped = dc_motor_clip(tau, act.saturation_effort, act.velocity_limit_motor, act.force_limit, vel)
        out += torch.square((tau - clipped) / scale).sum(dim=-1)
    return out


def over_no_load_speed(env: "ManagerBasedRlEnv", onset: float = 0.95, asset_cfg: SceneEntityCfg = _ROBOT,
                       include_wheels: bool = True, include_legs: bool = True) -> torch.Tensor:
    """sum of (100 * relu(|w| / w_noload_NOMINAL - onset))^2. Nominal = repo value (what the
    organisers' safety sim checks), not the per-episode randomised one. 100 % of no-load costs
    25 per joint, 105 % costs 100."""
    asset: Entity = env.scene[asset_cfg.name]
    out = torch.zeros(env.num_envs, device=env.device)
    for act in asset.actuators:
        vl = getattr(act, "velocity_limit_motor", None)
        if vl is None:
            continue
        nominal = getattr(act, "_xt_dr_default", {}).get("velocity_limit_motor", None)
        if nominal is None:   # live NET no-load (motor_model.net_noload: excludes the passive-loss compensation)
            s = getattr(act, "xt_noload_scale", None)
            nominal = vl if s is None else vl * s
        elif getattr(act, "xt_noload_scale", None) is not None:
            nominal = nominal * act.xt_noload_scale
        wheel = bool((getattr(act, "_xt_dr_default", {}).get("stiffness", act.stiffness) == 0).all())
        if (wheel and not include_wheels) or (not wheel and not include_legs):   # v9.1: legs priced by v4.barrier_speed
            continue
        r = asset.data.joint_vel[:, act.target_ids].abs() / nominal
        out += torch.square(100.0 * torch.relu(r - onset)).sum(dim=-1)
    return out


def leg_torque_slew(env: "ManagerBasedRlEnv", threshold: float = 1000.0, scale: float = 250.0,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")),
                    state_key: str = "_xt_prev_leg_tau") -> torch.Tensor:
    """sum over leg joints of (relu(|d tau / dt| - threshold) / scale)^2 on the APPLIED torque, at
    the 20 ms control step. Action-rate penalties did not lower torque slew (2200: ActRate 10.9 ->
    7.4, slew 8.3k -> 9.1k); this acts on the torque itself. Calibration (2200 at 6 m/s): control-
    step slew p50 250, p90 800, p99 1500 N.m/s (the benchmark's 9k p99 is at 0.5 ms, intra-step)."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    prev = getattr(env, state_key, None)
    setattr(env, state_key, tau.clone())   # one key per term instance (two instances in "thigh")
    if prev is None or prev.shape != tau.shape:
        return torch.zeros(env.num_envs, device=env.device)
    rate = (tau - prev).abs() / float(env.step_dt)
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
    rate = torch.where(fresh, torch.zeros_like(rate), rate)
    return torch.square(torch.relu(rate - threshold) / scale).sum(dim=-1)


# ============================================================ Hound-style gait
def _contacts(env, sensor_name: str) -> torch.Tensor:
    return env.scene[sensor_name].data.found > 0      # [N, 4] FL, FR, RL, RR


def symmetric_diagonal_gait(env: "ManagerBasedRlEnv", command_name: str = "twist",
                            sensor_name: str = "wheels_ground_contact", vx_min: float = 3.0,
                            vx_full: float = 4.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Hound's symmetric-gait reward (+): 1 when exactly one diagonal pair (FL+RR or FR+RL) is in
    contact. Gated in from vx_min to vx_full commanded speed so low-speed rolling is untouched.
    Spreads torque over all four legs (our rear calves saturate first, FR/RL do most stepping)."""
    asset: Entity = env.scene[asset_cfg.name]
    c = _contacts(env, sensor_name)
    fl, fr, rl, rr = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    diag = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)
    vx = env.command_manager.get_command(command_name)[:, 0]
    gate = torch.clamp((vx - vx_min) / max(vx_full - vx_min, 1e-3), 0.0, 1.0)
    return diag.float() * gate * _upright(env, asset)


def touchdown_velocity(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact",
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in _LEGS))) -> torch.Tensor:
    """Hound's contact-velocity penalty: sum of wheel vz^2 at the step a wheel makes contact.
    Targets the 2.9x body-weight landing peaks and the torque spikes they cause."""
    asset: Entity = env.scene[asset_cfg.name]
    c = _contacts(env, sensor_name)
    prev = getattr(env, "_xt_td_prev", None)
    env._xt_td_prev = c.clone()
    if prev is None or prev.shape != c.shape:
        return torch.zeros(env.num_envs, device=env.device)
    touch = c & ~prev & (env.episode_length_buf > 1).unsqueeze(-1)
    vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
    return (torch.square(vz.clamp(max=0.0)) * touch.float()).sum(dim=-1)


def swing_clearance(env: "ManagerBasedRlEnv", command_name: str = "twist",
                    contact_sensor: str = "wheels_ground_contact", height_sensor: str = "foot_terrain_patch",
                    target: float = 0.06, vx_min: float = 0.5,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in _LEGS))) -> torch.Tensor:
    """Hound's swing clearance (penalty): for wheels in the air, (min(h, target) - target)^2 *
    sqrt(|v_xy|), h = wheel-bottom clearance above the terrain under the axle. One-sided: only too
    LOW a swing costs, so a blind robot learns to carry ~6 cm over unseen edges."""
    asset: Entity = env.scene[asset_cfg.name]
    c = _contacts(env, contact_sensor)
    h = env.scene[height_sensor].data.heights
    if h.dim() == 3:
        h = h.min(dim=-1).values
    h = h - _WHEEL_RADIUS
    v = torch.norm(asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    short = torch.square(torch.clamp(h, max=target) - target)
    moving = (env.command_manager.get_command(command_name)[:, :2].norm(dim=-1) > vx_min).float()
    return (short * torch.sqrt(v + 1e-6) * (~c).float()).sum(dim=-1) * moving


# ============================================================ hind flick (exploration)
def hind_stroke(env: "ManagerBasedRlEnv", command_name: str = "twist", sensor_name: str = "wheels_ground_contact",
                vx_min: float = 4.0, behind_min: float = 0.05, behind_span: float = 0.20,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("RL_hip_link", "RR_hip_link", "RL_wheel", "RR_wheel"))) -> torch.Tensor:
    """(+) At a hind wheel's liftoff, how far behind its hip it is (body frame), mapped to [0, 1]
    over behind_min .. behind_min + behind_span. Rewards a long backward hind sweep (Hound / BP2
    hind-leg propulsion, the "flick" seen in the 6.87 m/s video) at commanded speed >= vx_min.
    Self-proximity, contact termination and over-no-load terms keep it legal."""
    asset: Entity = env.scene[asset_cfg.name]
    c = _contacts(env, sensor_name)[:, 2:4]
    prev = getattr(env, "_xt_hs_prev", None)
    env._xt_hs_prev = c.clone()
    if prev is None or prev.shape != c.shape:
        return torch.zeros(env.num_envs, device=env.device)
    lift = prev & ~c
    p = asset.data.body_link_pos_w[:, asset_cfg.body_ids]            # [N, 4, 3]
    q = asset.data.root_link_quat_w
    rel = p[:, 2:4] - p[:, 0:2]
    rel_b = torch.stack([quat_apply_inverse(q, rel[:, i]) for i in range(2)], dim=1)
    behind = (-rel_b[..., 0] - behind_min).clamp(min=0.0) / behind_span
    vx = env.command_manager.get_command(command_name)[:, 0]
    return (behind.clamp(max=1.0) * lift.float()).sum(dim=-1) * (vx >= vx_min).float() * _upright(env, asset)


# ============================================================ control
def heading_integral_window(env: "ManagerBasedRlEnv", command_name: str = "twist", tau_s: float = 2.0,
                            lat_acc_max: float = 6.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|leaky integral of (yaw rate - cmd yaw rate)| [rad], time constant tau_s, for every command.
    A 0.05 rad/s bias (every policy so far at 2 m/s) integrates to ~0.1 rad. Reset on episode start
    and on a command change; off beyond the grip limit."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    e = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
    dt = float(env.step_dt)
    buf = getattr(env, "_xt_hdg_int", None)
    last = getattr(env, "_xt_hdg_cmd", None)
    if buf is None or buf.shape[0] != env.num_envs:
        buf = torch.zeros(env.num_envs, device=env.device)
        last = cmd.clone()
    reset = (env.episode_length_buf <= 1) | ((cmd[:, 2] - last[:, 2]).abs() > 0.05)
    buf = torch.where(reset, torch.zeros_like(buf), buf * math.exp(-dt / tau_s) + e * dt)
    env._xt_hdg_int, env._xt_hdg_cmd = buf, cmd.clone()
    active = ((cmd[:, 0] * cmd[:, 2]).abs() <= lat_acc_max).float()
    return buf.abs().clamp(max=1.0) * active * _upright(env, asset)


# ============================================================ terrain gating
def _scan_spread(env, sensor_name: str) -> torch.Tensor:
    z = env.scene[sensor_name].data.hit_pos_w[..., 2]
    ok = torch.isfinite(z)
    zmax = torch.where(ok, z, torch.full_like(z, -1e9)).max(dim=-1).values
    zmin = torch.where(ok, z, torch.full_like(z, 1e9)).min(dim=-1).values
    return torch.where(ok.any(dim=-1), zmax - zmin, torch.zeros_like(zmax))


def terrain_flat(env: "ManagerBasedRlEnv", sensor_name: str = "terrain_scan", tol: float = 0.03) -> torch.Tensor:
    """Privileged label [N, 1]: 1 where the scan height spread < tol. NOT a policy input; read by
    PlanAPPO for the flat-ground anchor and the routing loss (obs group "anchor")."""
    return (_scan_spread(env, sensor_name) < tol).float().unsqueeze(-1)


def terrain_gated(env: "ManagerBasedRlEnv", inner, inner_params: dict | None = None, keep: str = "flat",
                  sensor_name: str = "terrain_scan", tol: float = 0.03) -> torch.Tensor:
    """Evaluate ``inner`` only on flat (keep="flat") or rough (keep="rough") ground."""
    flat = _scan_spread(env, sensor_name) < tol
    m = flat if keep == "flat" else ~flat
    return inner(env, **(inner_params or {})) * m.float()


def rough_progress(env: "ManagerBasedRlEnv", command_name: str = "twist", sensor_name: str = "terrain_scan",
                   tol: float = 0.03, min_ratio: float = 0.4, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(+) On ROUGH ground only: reward in [min_ratio * cmd, cmd + 0.5] (or symmetric backward range),
    so the robot may slow down on stairs / blocks instead of sprinting into them. 0 on flat (the
    normal tracking terms, flat-gated, apply there)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    fwd = cmd > 0.2
    bwd = cmd < -0.2
    lo_fwd = torch.clamp(cmd * min_ratio, min=0.1)
    hi_fwd = cmd + 0.5
    err_fwd = torch.clamp(lo_fwd - vx, min=0.0) + torch.clamp(vx - hi_fwd, min=0.0)
    lo_bwd = cmd - 0.5
    hi_bwd = torch.clamp(cmd * min_ratio, max=-0.1)
    err_bwd = torch.clamp(lo_bwd - vx, min=0.0) + torch.clamp(vx - hi_bwd, min=0.0)
    err = torch.where(fwd, err_fwd, torch.where(bwd, err_bwd, vx.abs()))
    rough = _scan_spread(env, sensor_name) >= tol
    return torch.exp(-torch.square(err / 0.5)) * rough.float() * (fwd | bwd).float()


# ============================================================ efficiency
def cost_of_transport_planar(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT,
                             v_min: float = 0.3, clip: float = 3.0) -> torch.Tensor:
    """Instantaneous CoT sum|tau qd| / (m g max(|v_xy|, v_min)), matching the evaluator's definition
    (scripts/eval_policy_dhav1w.py: mean power / (m g mean planar speed)). plan_a.cost_of_transport
    divides by |v_x| only, so every strafe or slow turn hit the clip (3.0) and strafing was
    penalised ~10x harder than the 41-test CoT does."""
    asset: Entity = env.scene[asset_cfg.name]
    power = torch.abs(asset.data.qfrc_actuator * asset.data.joint_vel).sum(dim=1)
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(dim=1)
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1).clamp(min=v_min)
    return (power / (mass * 9.81 * v)).clamp(max=clip)


# ============================================================ thigh-led stride (variant "thigh")
def thigh_stride_schedule(v: torch.Tensor, lo: float, hi: float, v_lo: float, v_hi: float) -> torch.Tensor:
    """Linear in speed from ``lo`` at v_lo to ``hi`` at v_hi, flat outside (stride frequency and
    stance fraction of the thigh-led reference)."""
    a = ((v - v_lo) / max(v_hi - v_lo, 1e-6)).clamp(0.0, 1.0)
    return lo + (hi - lo) * a


def thigh_stride_mimic(
    env: "ManagerBasedRlEnv",
    command_name: str,
    leg_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    sensor_name: str = "wheels_ground_contact",
    wheel_radius: float = 0.086,
    half_track: float = 0.1976,
    wheel_speed_limit: float = 40.0,
    v_roll: float = 3.3,
    f_lo: float = 1.75,
    f_hi: float = 2.3,
    beta_lo: float = 0.36,
    beta_hi: float = 0.16,
    n_beta: int = 6,
    v_flo: float = 4.2,
    v_fhi: float = 5.6,
    v_ref_max: float = 6.2,
    s_max: float = 0.22,
    splay: float = 0.04,
    lift: float = 0.06,
    lift_full_s: float = 0.05,
    n_s: int = 16,
    n_phase: int = 64,
    tau: float = 0.02,
    pos_k: float = 2.0,
    vel_k: float = 0.02,
    lift_shape: str = "thigh",
    gate_margin: float | None = 1.2,
    pose_command_name: str | None = None,
    progress_gate: bool = True,
    band_boost: float = 1.0,
    **_unused,
) -> torch.Tensor:
    """``plan_a.trot_roll_mimic`` with a thigh-led stride whose frequency and stance fraction follow
    the speed (docs/THIGH_LED_GAIT.md).

    The old reference (1.75 Hz, 45 % stance, S <= 0.30 m, flat stance path, swing from rest) stops
    growing at 4.17 m/s and then only pulls the robot back. This one:
      * stance on a constant-leg-length arc (knee still, stroke from the thigh, body bobs ~2 cm);
      * swing leaves and lands at the stance sweep speed (near-minimum thigh acceleration);
      * stroke centres splayed (front +3 cm, rear -3 cm) for front/rear wheel clearance;
      * f 1.75 -> 2.6 Hz and stance 36 % -> 22 % between 4.2 and 5.6 m/s (stance tables at
        ``n_beta`` levels, nearest per env). At 6 m/s: S 0.22 m, sweep 2.6 m/s, wheels 39.5 rad/s,
        thigh swing-back at its 40 N.m limit (offline check: scripts/gait/check_thigh_ref.py)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

    betas = [beta_lo + (beta_hi - beta_lo) * k / max(n_beta - 1, 1) for k in range(n_beta)]
    key = ("thigh_stack", id(env), s_max, n_s, n_phase, lift, lift_full_s, tuple(betas), lift_shape, splay)
    if key not in pa._TROT_CACHE:
        tabs = [pa._trot_tables(env, leg_cfg, s_max, n_s, n_phase, lift, lift_full_s, 1.0, b, lift_shape, splay)
                for b in betas]
        pa._TROT_CACHE[key] = tuple(torch.stack([t[j] for t in tabs]) for j in range(3)) + tabs[0][3:]
    q_all, dq_all, st_all, cphi, sphi = pa._TROT_CACHE[key]   # [nb, ns, P, 12] x2, [nb, P, 4]
    beta_t = torch.tensor(betas, device=env.device)

    asset: Entity = env.scene[leg_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx, wz = cmd[:, 0], cmd[:, 2]
    v = vx
    if gate_margin is not None:
        v = torch.minimum(vx, env.scene["robot"].data.root_link_lin_vel_b[:, 0] + gate_margin)
    v = v.clamp(max=v_ref_max)   # the stride stops growing where the thigh runs out of torque
    f = thigh_stride_schedule(v, f_lo, f_hi, v_flo, v_fhi)
    # longest stance that still reaches v with the capped stroke: beta = s_max f / (v - v_roll),
    # rounded DOWN to a table level so the sweep speed is never short
    b_want = (s_max * f / (v - v_roll).clamp(min=1e-3)).clamp(beta_hi, beta_lo)
    bi = ((beta_lo - b_want) / max(beta_lo - beta_hi, 1e-6) * (n_beta - 1) - 1e-4).ceil().long().clamp(0, n_beta - 1)
    beta = beta_t[bi]
    S = ((v - v_roll) * beta / f).clamp(0.0, s_max)
    s_frac = S / s_max

    x = s_frac * (n_s - 1)
    i0 = x.floor().long().clamp(0, n_s - 1)
    i1 = (i0 + 1).clamp(max=n_s - 1)
    a = (x - i0.float()).view(-1, 1, 1)
    qR = q_all[bi, i0] * (1 - a) + q_all[bi, i1] * a                    # [B, P, 12]
    if pose_command_name is not None:
        q_pose = pa.pose_joint_ref(env, leg_cfg, pose_command_name)
        q_def = asset.data.default_joint_pos[:, leg_cfg.joint_ids]
        qR = qR + (q_pose - q_def).unsqueeze(1)
    dqR = (dq_all[bi, i0] * (1 - a) + dq_all[bi, i1] * a) * f.view(-1, 1, 1)

    q = asset.data.joint_pos[:, leg_cfg.joint_ids]
    qd = asset.data.joint_vel[:, leg_cfg.joint_ids]
    dist = torch.sum(torch.square(q.unsqueeze(1) - qR), dim=-1)
    w = torch.softmax(-dist / tau, dim=-1)
    pos_err = torch.sum(w * dist, dim=-1)
    qd_ref = torch.einsum("bp,bpj->bj", w, dqR)
    phi = torch.atan2(w @ sphi, w @ cphi)

    prev = getattr(env, "_xt_thigh_phi_prev", None)
    fresh = env.episode_length_buf <= 1
    if prev is None or prev.shape != phi.shape:
        prev = phi.clone()
    prev = torch.where(fresh, phi, prev)
    dphi = torch.remainder(phi - prev + math.pi, 2 * math.pi) - math.pi
    env._xt_thigh_phi_prev = phi.detach().clone()
    prog = (dphi / (2 * math.pi * f * env.step_dt)).clamp(0.0, 1.0)

    found = env.scene[sensor_name].data.found
    contact = (found.view(found.shape[0], -1)[:, :4] > 0).float()
    c_ref = torch.einsum("bp,bpk->bk", w, st_all[bi])
    c_match = 1.0 - (contact - c_ref).abs().mean(dim=-1)

    side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device)
    v_axle = vx - S * f / beta
    w_ref = ((v_axle.unsqueeze(1) + side * wz.unsqueeze(1) * half_track) / wheel_radius).clamp(
        -wheel_speed_limit, wheel_speed_limit)
    wd = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    vel_err = torch.sum(torch.square(qd - qd_ref), dim=-1) + torch.sum(torch.square(wd - w_ref), dim=-1)

    base = 0.25 * torch.exp(-pos_k * pos_err) + 0.75 * torch.exp(-vel_k * vel_err)
    p_w = 1.0 if progress_gate else 0.5
    out = base * (1 - p_w * s_frac + p_w * s_frac * prog) * (1 - 0.3 * s_frac + 0.3 * s_frac * c_match)
    return out * (1.0 + band_boost * s_frac)


# ============================================================ launch (time to speed)
def _launch_age(env: "ManagerBasedRlEnv", command_name: str, change_thresh: float, v_start_max: float,
                asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Seconds since the last launch: an episode start or a forward-command jump >= change_thresh
    while the robot is still slower than v_start_max. Updated once per env step (shared by every
    launch-relaxed term)."""
    step = int(env.common_step_counter)
    if getattr(env, "_xt_launch_step", None) == step and getattr(env, "_xt_launch_age", None) is not None:
        return env._xt_launch_age
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    prev = getattr(env, "_xt_launch_cmd", None)
    age = getattr(env, "_xt_launch_age", None)
    if prev is None or prev.shape[0] != env.num_envs:
        prev, age = cmd.clone(), torch.full_like(cmd, 1e3)
    onset = (env.episode_length_buf <= 1) | (((cmd - prev).abs() >= change_thresh) & (vx.abs() < v_start_max))
    age = torch.where(onset, torch.zeros_like(age), age + float(env.step_dt))
    env._xt_launch_cmd, env._xt_launch_age, env._xt_launch_step = cmd.clone(), age, step
    return age


def launch_relaxed(env: "ManagerBasedRlEnv", inner, inner_params: dict | None = None, command_name: str = "twist",
                   window_s: float = 1.0, keep: float = 0.2, change_thresh: float = 0.5, v_start_max: float = 1.0,
                   cmd_min: float = 1.0, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """``inner`` penalty scaled to ``keep`` for ``window_s`` after a launch toward a forward command
    > cmd_min (plan item 7): the smoothness / slew / wheel-rate terms otherwise tax exactly the big
    action and torque steps a fast start needs (old runs: 2.6-4.1 s to 5 m/s vs P2-E 2.3 s).
    ``inner`` is a callable or "module:function"; ``asset_cfg`` stays top level so the manager resolves it."""
    if isinstance(inner, str):
        import importlib

        mod, fn = inner.split(":")
        inner = getattr(importlib.import_module(mod), fn)
    kw = dict(inner_params or {})
    if asset_cfg is not None:
        kw["asset_cfg"] = asset_cfg
    val = inner(env, **kw)
    age = _launch_age(env, command_name, change_thresh, v_start_max)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    relax = (age < window_s) & (cmd > cmd_min)
    return val * torch.where(relax, torch.full_like(val, keep), torch.ones_like(val))


def stair_stuck_limb_lift_reflex(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    pitch_incline_thresh: float = -0.08,
    stalled_vx_thresh: float = 0.25,
    cmd_vx_min: float = 0.20,
    lift_rate_max: float = 0.60,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Quadruped stair climbing reflex (learned from ANYmal / Spot stair gaits):
    When the robot is inclined nose-up on stairs AND forward motion is stalled against a step:
      1. Rewards front leg retraction (bending calf and flexing thigh) to lift front wheels
         12-15 cm above the ground so they hook over the vertical step lip onto the tread.
      2. Rewards base upward rise (rear leg extension pushing the chassis up onto the step).
      3. Completely dormant (0.0) on flat ground or when rolling freely.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_vx = cmd[:, 0]

    # Incline detection: projected gravity gx < -0.08 indicates nose-up pitch (> ~5 degrees)
    gx = asset.data.projected_gravity_b[:, 0]
    is_inclined = gx < pitch_incline_thresh

    # Stalled detection: commanded forward but forward velocity is blocked
    vx_body = asset.data.root_link_lin_vel_b[:, 0]
    is_stalled = (cmd_vx > cmd_vx_min) & (vx_body < stalled_vx_thresh)

    stuck_gate = is_inclined & is_stalled

    q = asset.data.joint_pos
    qd = asset.data.joint_vel

    # Front calf retraction (bending knees): nominal is -1.44 rad. Retracting to -1.7 .. -2.6 rad lifts feet
    # FL calf = 2, FR calf = 6
    front_calf_retract = (
        torch.clamp(-1.45 - q[:, 2], min=0.0, max=1.2) +
        torch.clamp(-1.45 - q[:, 6], min=0.0, max=1.2)
    )

    # Front thigh lift: nominal is 0.65 rad. Lifting forward to 1.0 .. 1.8 rad
    # FL thigh = 1, FR thigh = 5
    front_thigh_lift = (
        torch.clamp(q[:, 1] - 0.65, min=0.0, max=1.2) +
        torch.clamp(q[:, 5] - 0.65, min=0.0, max=1.2)
    )

    # Front joint upward velocity (active lifting motion)
    front_lift_vel = (
        torch.clamp(-qd[:, 2], min=0.0, max=5.0) +
        torch.clamp(-qd[:, 6], min=0.0, max=5.0) +
        torch.clamp(qd[:, 1], min=0.0, max=5.0) +
        torch.clamp(qd[:, 5], min=0.0, max=5.0)
    )

    # Base upward velocity (climbing the step)
    base_rise = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], min=0.0, max=lift_rate_max)

    # Composite reflex reward: active lift + posture carrot
    reflex = front_calf_retract + front_thigh_lift + 0.1 * front_lift_vel + 2.0 * base_rise
    return stuck_gate.float() * (reflex + 0.25)


def stair_stuck_wheel_burnout_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    pitch_incline_thresh: float = -0.08,
    stalled_vx_thresh: float = 0.25,
    cmd_vx_min: float = 0.20,
    wheel_speed_onset: float = 2.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalize spinning wheels fruitlessly against a vertical step face while stalled.
    Forces the policy to stop useless wheel burnout and use its legs to step onto the riser.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_vx = cmd[:, 0]

    gx = asset.data.projected_gravity_b[:, 0]
    is_inclined = gx < pitch_incline_thresh
    vx_body = asset.data.root_link_lin_vel_b[:, 0]
    is_stalled = (cmd_vx > cmd_vx_min) & (vx_body < stalled_vx_thresh)

    stuck_gate = is_inclined & is_stalled

    # Wheel velocities: FL=3, FR=7, RL=11, RR=15
    qd = asset.data.joint_vel
    front_wheel_speed = torch.clamp(qd[:, 3].abs() - wheel_speed_onset, min=0.0) + torch.clamp(qd[:, 7].abs() - wheel_speed_onset, min=0.0)

    return stuck_gate.float() * front_wheel_speed

