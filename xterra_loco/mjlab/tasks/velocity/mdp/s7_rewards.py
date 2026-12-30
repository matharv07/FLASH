"""S7 Rewards (docs/REVERSED_CURRICULA_PLAN.md).

Implements:
  1. ``s7_thigh_stride_mimic``:
     Re-keys the stride schedule on u = v - v_roll:
       v_flo = v_roll + 0.9
       v_fhi = v_roll + 2.3
       v_ref_max = v_roll + 2.9
     When lambda = 1.0 (v_roll = 3.3), this identically matches Scratch-6 (4.2, 5.6, 6.2).
     At lower lambda, it scales frequency and stance fraction to match the current authority.
  2. ``weakest_leg_span``:
     Rewards full four-leg stride by evaluating the minimum thigh angle span across all 4 legs
     divided by the reference span at the current sweep velocity u, clipped to 1.0.
  3. ``calf_speed_hinge``:
     Quadratic hinge penalty above 60% of calf nominal no-load speed (w_nl = 9.52 rad/s):
       sum relu(|qdot_calf| / w_nl - 0.6)^2
  4. ``touchdown_rim_match``:
     Penalizes mismatch between wheel rim speed and axle forward velocity at the instant of touchdown:
       sum (w_wheel * r - v_axle_x)^2 at touchdown onset.
  5. ``stance_wheel_slip``:
     Penalizes relative slip between the wheel and ground during stance.
  6. ``above_roll_limit``:
     Gate helper returning 1.0 only when v_cmd > v_roll(lambda) + margin.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .s7_tracker import get_s7_tracker, update_s7_tracker
from .s7_curriculums import compute_v_roll

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_LEGS = ("FL", "FR", "RL", "RR")
_WHEEL_RADIUS = 0.086
_CALF_W_NL = 9.52


def _upright(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7


def above_roll_limit(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    margin: float = 0.3,
) -> torch.Tensor:
    """Gate: 1.0 when commanded forward velocity exceeds v_roll(lambda) + margin, 0.0 otherwise."""
    state = getattr(env, "_xt_s7_curriculum_state", None)
    lam = state["lambda"] if state is not None else 1.0
    v_roll = compute_v_roll(lam)
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    return (vx_cmd > (v_roll + margin)).float()


# ======================================================================
# 1. Re-keyed Thigh Stride Mimic
# ======================================================================
def s7_thigh_stride_mimic(
    env: "ManagerBasedRlEnv",
    command_name: str,
    leg_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    sensor_name: str = "wheels_ground_contact",
    wheel_radius: float = _WHEEL_RADIUS,
    half_track: float = 0.1976,
    wheel_speed_limit: float = 40.0,
    v_roll: float | None = None,
    f_lo: float = 1.75,
    f_hi: float = 2.3,
    beta_lo: float = 0.36,
    beta_hi: float = 0.16,
    n_beta: int = 6,
    v_flo: float | None = None,
    v_fhi: float | None = None,
    v_ref_max: float | None = None,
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
    key_on_u: bool = True,
    **_unused,
) -> torch.Tensor:
    """Thigh-led stride mimic with schedule re-keyed on sweep u = v - v_roll."""
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

    # Keep s7_tracker fresh each step
    update_s7_tracker(env)

    # Determine dynamic v_roll from curriculum if not explicitly passed
    if v_roll is None:
        state = getattr(env, "_xt_s7_curriculum_state", None)
        lam = state["lambda"] if state is not None else 1.0
        v_roll = compute_v_roll(lam)

    # Key schedule on leg sweep u
    if key_on_u or v_flo is None:
        v_flo = v_roll + 0.9
        v_fhi = v_roll + 2.3
        v_ref_max = v_roll + 2.9
    else:
        v_flo = 4.2 if v_flo is None else v_flo
        v_fhi = 5.6 if v_fhi is None else v_fhi
        v_ref_max = 6.2 if v_ref_max is None else v_ref_max

    betas = [beta_lo + (beta_hi - beta_lo) * k / max(n_beta - 1, 1) for k in range(n_beta)]
    key = ("thigh_stack", id(env), s_max, n_s, n_phase, lift, lift_full_s, tuple(betas), lift_shape, splay)
    if key not in pa._TROT_CACHE:
        tabs = [pa._trot_tables(env, leg_cfg, s_max, n_s, n_phase, lift, lift_full_s, 1.0, b, lift_shape, splay)
                for b in betas]
        pa._TROT_CACHE[key] = tuple(torch.stack([t[j] for t in tabs]) for j in range(3)) + tabs[0][3:]
    q_all, dq_all, st_all, cphi, sphi = pa._TROT_CACHE[key]
    beta_t = torch.tensor(betas, device=env.device)

    asset: Entity = env.scene[leg_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx, wz = cmd[:, 0], cmd[:, 2]
    v = vx
    if gate_margin is not None:
        v = torch.minimum(vx, env.scene["robot"].data.root_link_lin_vel_b[:, 0] + gate_margin)
    v = v.clamp(max=v_ref_max)

    # Frequency schedule
    a = ((v - v_flo) / max(v_fhi - v_flo, 1e-6)).clamp(0.0, 1.0)
    f = f_lo + (f_hi - f_lo) * a

    # Longest stance that still reaches v with the capped stroke
    b_want = (s_max * f / (v - v_roll).clamp(min=1e-3)).clamp(beta_hi, beta_lo)
    bi = ((beta_lo - b_want) / max(beta_lo - beta_hi, 1e-6) * (n_beta - 1) - 1e-4).ceil().long().clamp(0, n_beta - 1)
    beta = beta_t[bi]
    S = ((v - v_roll) * beta / f).clamp(0.0, s_max)
    s_frac = S / s_max

    x = s_frac * (n_s - 1)
    i0 = x.floor().long().clamp(0, n_s - 1)
    i1 = (i0 + 1).clamp(max=n_s - 1)
    a_frac = (x - i0.float()).view(-1, 1, 1)
    qR = q_all[bi, i0] * (1 - a_frac) + q_all[bi, i1] * a_frac
    leg_joint_ids = leg_cfg.joint_ids
    if isinstance(leg_joint_ids, slice):
        leg_joint_ids, _ = asset.find_joints([".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])
    wheel_joint_ids = wheel_cfg.joint_ids
    if isinstance(wheel_joint_ids, slice):
        wheel_joint_ids, _ = asset.find_joints(".*_wheel_joint")

    if pose_command_name is not None:
        q_pose = pa.pose_joint_ref(env, leg_cfg, pose_command_name)
        q_def = asset.data.default_joint_pos[:, leg_joint_ids]
        qR = qR + (q_pose - q_def).unsqueeze(1)
    dqR = (dq_all[bi, i0] * (1 - a_frac) + dq_all[bi, i1] * a_frac) * f.view(-1, 1, 1)

    q = asset.data.joint_pos[:, leg_joint_ids]
    qd = asset.data.joint_vel[:, leg_joint_ids]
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
    wd = asset.data.joint_vel[:, wheel_joint_ids]
    vel_err = torch.sum(torch.square(qd - qd_ref), dim=-1) + torch.sum(torch.square(wd - w_ref), dim=-1)

    base = 0.25 * torch.exp(-pos_k * pos_err) + 0.75 * torch.exp(-vel_k * vel_err)
    p_w = 1.0 if progress_gate else 0.5
    out = base * (1 - p_w * s_frac + p_w * s_frac * prog) * (1 - 0.3 * s_frac + 0.3 * s_frac * c_match)
    out = out * (1.0 + band_boost * s_frac)

    # Gated on command above rolling speed (or explicit gate_speed)
    gate_speed = _unused.get("gate_speed", v_roll + 0.3)
    gate = (vx > gate_speed).float()
    return out * gate * _upright(env, asset)


# ======================================================================
# 1b. Rolling mimic, limited to the rolling envelope
# ======================================================================
def s7_rolling_mimic(
    env: "ManagerBasedRlEnv",
    command_name: str,
    leg_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float = _WHEEL_RADIUS,
    margin: float = 0.3,
) -> torch.Tensor:
    """plan_a.rolling_mimic (the term V3 learns to roll from), with two changes for the wheel ramp:

    * the wheel reference is clamped to the current wheel clip (lambda * 45 rad/s), so it never asks
      for a wheel speed the action clip forbids;
    * it pays only for |v_cmd| <= v_roll(lambda) + margin. Above that the stride reference takes
      over; an ungated rolling mimic pays for still legs there and so works against the stride.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as pa

    state = getattr(env, "_xt_s7_curriculum_state", None)
    lam = state["lambda"] if state is not None else 1.0
    v_roll = compute_v_roll(lam)
    out = pa.rolling_mimic(env, command_name, leg_cfg, wheel_cfg, wheel_radius=wheel_radius,
                           wheel_speed_limit=min(lam * 45.0, 40.0))
    vx = env.command_manager.get_command(command_name)[:, 0]
    return out * (vx.abs() <= v_roll + margin).float()


# ======================================================================
# 2. Weakest Leg Span (Forces Rear Legs to Stride)
# ======================================================================
def weakest_leg_span(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    ref_span_at_u2: float = 0.95,
    margin: float = 0.3,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """min over 4 legs of (thigh_span / target_span), clipped to 1.0.
    Gated to active stride regime (v_cmd > v_roll + margin)."""
    update_s7_tracker(env)
    tracker = get_s7_tracker(env)
    asset: Entity = env.scene[asset_cfg.name]

    # Target reference span scales with commanded u = v_cmd - v_roll
    state = getattr(env, "_xt_s7_curriculum_state", None)
    lam = state["lambda"] if state is not None else 1.0
    v_roll = compute_v_roll(lam)
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    u = (vx_cmd - v_roll).clamp(min=0.1)

    # Reference span approx: ~0.5 rad at u=0.8, ~1.15 rad at u=2.7
    ref_span = (0.35 + 0.30 * u).clamp(min=0.4, max=1.2)
    spans = tracker.per_leg_span  # [N, 4]

    # Ratio of actual span to expected span
    ratio = spans / ref_span.unsqueeze(-1)
    min_ratio = ratio.min(dim=-1).values.clamp(max=1.0)

    gate = above_roll_limit(env, command_name, margin=margin)
    return min_ratio * gate * _upright(env, asset)


# ======================================================================
# 3. Calf Speed Hinge (Motor Protection)
# ======================================================================
def calf_speed_hinge(
    env: "ManagerBasedRlEnv",
    onset: float = 0.60,
    w_nl: float = _CALF_W_NL,
    calf_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Quadratic penalty: sum relu(|qdot_calf| / w_nl - 0.6)^2 across all calves."""
    robot: Entity = env.scene["robot"]
    c_ids = getattr(env, "_xt_s7_calf_joint_ids", None)
    if c_ids is None:
        c_names = [f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")]
        env._xt_s7_calf_joint_ids = [robot.find_joints(n)[0][0] for n in c_names]
        c_ids = env._xt_s7_calf_joint_ids

    qvel_calf = robot.data.joint_vel[:, c_ids].abs()
    ratio = qvel_calf / w_nl
    viol = torch.relu(ratio - onset)
    return torch.square(viol).sum(dim=-1)


# ======================================================================
# 4. Touchdown Rim Speed Match
# ======================================================================
def touchdown_rim_match(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    wheel_radius: float = _WHEEL_RADIUS,
    wheel_joint_cfg: SceneEntityCfg | None = None,
    wheel_body_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalizes (w_wheel * r - v_axle,x)^2 at contact onset (touchdown)."""
    update_s7_tracker(env)
    tracker = get_s7_tracker(env)
    robot: Entity = env.scene["robot"]

    w_ids = getattr(env, "_xt_s7_wheel_joint_ids", None)
    if w_ids is None:
        w_names = [f"{l}_wheel_joint" for l in _LEGS]
        env._xt_s7_wheel_joint_ids = [robot.find_joints(n)[0][0] for n in w_names]
        b_names = [f"{l}_wheel" for l in _LEGS]
        env._xt_s7_wheel_body_ids = [robot.find_bodies(n)[0][0] for n in b_names]
        w_ids = env._xt_s7_wheel_joint_ids
    b_ids = env._xt_s7_wheel_body_ids

    # Wheel angular speed [N, 4]
    w_wheel = robot.data.joint_vel[:, w_ids]
    rim_speed = w_wheel * wheel_radius

    # Axle linear velocity in body frame [N, 4]
    q_root = robot.data.root_link_quat_w
    v_axle_w = robot.data.body_link_lin_vel_w[:, b_ids]  # [N, 4, 3]
    v_axle_b_x = torch.stack([
        quat_apply_inverse(q_root, v_axle_w[:, i])[:, 0] for i in range(4)
    ], dim=1)

    diff = rim_speed - v_axle_b_x
    touch = tracker.touchdown_onset.float()  # [N, 4]

    return (torch.square(diff) * touch).sum(dim=-1)


# ======================================================================
# 4b. Stride air time (legged_gym feet_air_time, bounded and stride-gated)
# ======================================================================
def stride_air_time(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    threshold: float = 0.20,
    cap: float = 0.15,
    margin: float = 0.3,
) -> torch.Tensor:
    """Pay for stepping: sum over wheels of clamp(last_air_time - threshold, 0, cap) at first contact.

    The classic legged_gym / IsaacLab feet_air_time term, the one reward that produced stepping in
    the rudraksh legs-first runs (docs/REVERSED_CURRICULA_PLAN.md, section 3.4). Differences:
      * gated to the stride regime (v_cmd > v_roll(lambda) + margin), so rolling is never taxed
        or tempted to hop;
      * each landing is capped at ``cap`` seconds above the threshold, so long flights or
        two-wheel balancing cannot be farmed.
    """
    sensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    last_air = sensor.data.last_air_time
    pay = torch.clamp(last_air - threshold, min=0.0, max=cap) * first_contact
    return torch.sum(pay, dim=1) * above_roll_limit(env, command_name, margin)


# ======================================================================
# 5. Stance Wheel Slip
# ======================================================================
def stance_wheel_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    wheel_radius: float = _WHEEL_RADIUS,
    wheel_joint_cfg: SceneEntityCfg | None = None,
    wheel_body_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalizes slip between wheel rim and ground during stance."""
    robot: Entity = env.scene["robot"]
    sensor = env.scene[sensor_name]
    found = sensor.data.found
    c = (found.view(found.shape[0], -1)[:, :4] > 0).float()  # [N, 4] in stance

    w_ids = getattr(env, "_xt_s7_wheel_joint_ids", None)
    if w_ids is None:
        w_names = [f"{l}_wheel_joint" for l in _LEGS]
        env._xt_s7_wheel_joint_ids = [robot.find_joints(n)[0][0] for n in w_names]
        b_names = [f"{l}_wheel" for l in _LEGS]
        env._xt_s7_wheel_body_ids = [robot.find_bodies(n)[0][0] for n in b_names]
        w_ids = env._xt_s7_wheel_joint_ids
    b_ids = env._xt_s7_wheel_body_ids

    w_wheel = robot.data.joint_vel[:, w_ids]
    rim_speed = w_wheel * wheel_radius

    q_root = robot.data.root_link_quat_w
    v_axle_w = robot.data.body_link_lin_vel_w[:, b_ids]
    v_axle_b_x = torch.stack([
        quat_apply_inverse(q_root, v_axle_w[:, i])[:, 0] for i in range(4)
    ], dim=1)

    slip = torch.square(rim_speed - v_axle_b_x)
    return (slip * c).sum(dim=-1)


