"""S7 Curriculums (docs/REVERSED_CURRICULA_PLAN.md).

Implements:
  1. ``wheel_authority``:
     - Controls lambda in [0.3, 1.0].
     - Rewrites action term ``_clip[:, :, 0/1] = -+lambda * 45.0`` on each of
       Vel_FL, Vel_FR, Vel_RL, Vel_RR.
     - Pushes lambda-dependent parameters into active reward terms:
       v_roll(lambda) = 3.3 * min(1.125 * lambda, 1.0)
       wheel_speed_limit = min(lambda * 45.0, 40.0)
       gait gating thresholds = v_roll(lambda) + margin.
     - In Stage B, promotes lambda by +0.05 when filtered high-band relative tracking error < 0.25
       AND active stride rear span >= rear_span_min (held for hold_iters). Never demotes.
     - Sets forward speed command cap = v_roll(lambda) + u_cap.
  2. ``s7_u_cap_curriculum``:
     - Curriculum over u_cap (leg sweep speed cap).
     - Promotes u_cap from u_start to u_max in Stage A and Stage E.
     - Filtered relative tracking error (transient-excluded from band_x_err / band_x_mag).
     - Rear span evaluated exclusively on envs in the active stride regime (v_cmd > v_roll + 0.3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from .s7_tracker import get_s7_tracker

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_WHEEL_MAX_TARGET_SPEED = 45.0   # Deployed target clip (rad/s)
_WHEEL_SETTLE_SPEED = 40.0       # Physical no-load settling speed (rad/s)
_NOMINAL_WHEEL_RADIUS = 0.086
_BASE_V_ROLL = 3.3


def compute_v_roll(lam: float) -> float:
    """v_roll(lambda) = 3.3 * min(1.125 * lambda, 1.0)"""
    return _BASE_V_ROLL * min(1.125 * lam, 1.0)


def _get_curriculum_metrics(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    v_roll_val: float,
    state: dict,
) -> tuple[float, float]:
    """Returns (filtered_relative_error, sprint_rear_span).

    1. Filtered relative error: accumulates high-band tracking error and magnitude
       from command_manager's band_x_err / band_x_mag over resetting env_ids.
       This excludes startup launch transients (via transient_steps) and standing envs.
    2. Sprint rear span: evaluates rear thigh span exclusively on environments
       currently commanded in the active stride regime (v_cmd > v_roll + 0.3).
    """
    cmd_term = env.command_manager.get_term(command_name)
    tracker = get_s7_tracker(env)

    # 1. Error tracking over reset envs
    if len(env_ids) > 0 and hasattr(cmd_term, "metrics") and "band_x_err" in cmd_term.metrics:
        b_err = cmd_term.metrics["band_x_err"]
        b_mag = cmd_term.metrics["band_x_mag"]
        b_cnt = cmd_term.metrics["band_x_cnt"]
        if b_err.shape[0] >= env.num_envs:
            state["err_sum"] = state.get("err_sum", 0.0) + float(b_err[env_ids].sum().item())
            state["mag_sum"] = state.get("mag_sum", 0.0) + float(b_mag[env_ids].sum().item())
            state["cnt_sum"] = state.get("cnt_sum", 0.0) + float(b_cnt[env_ids].sum().item())

    # Form pooled relative error
    mag_sum = state.get("mag_sum", 0.0)
    if mag_sum > 20.0:
        rel_err = state["err_sum"] / mag_sum
        state["last_rel_err"] = rel_err
        # Periodic memory decay to prevent ancient history from locking curriculum
        if state.get("cnt_sum", 0.0) > 20_000.0:
            state["err_sum"] *= 0.5
            state["mag_sum"] *= 0.5
            state["cnt_sum"] *= 0.5
    else:
        # No data yet: 1.0 (not tracking). The old 0.15 default let u_cap promote at launch on noise
        # (pilot A5: two promotions in the first iterations with random-leg span 0.43, then demoted).
        rel_err = state.get("last_rel_err", 1.0)

    # 2. Sprint rear span: evaluate ONLY on envs commanded in stride regime
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    stride_mask = vx_cmd > (v_roll_val + 0.3)
    # nan-safe: one env with a non-finite joint state made the mean NaN, the EMA then stayed NaN for the
    # rest of the run, and every `span >= required` test was False, so nothing could promote
    # (S7R-1, 2026-11-14: rel_err 0.097 with u_cap pinned at 0.8 and Gait/rear_span = nan).
    import math as _math
    prev_ema = state.get("rear_span_ema")
    if prev_ema is not None and not _math.isfinite(prev_ema):
        prev_ema = None
    vals = tracker.rear_span[stride_mask] if stride_mask.any() else tracker.rear_span
    vals = vals[torch.isfinite(vals)]
    if stride_mask.any() and vals.numel() > 0:
        step_stride_span = float(vals.mean().item())
        sprint_rear_span = step_stride_span if prev_ema is None else 0.9 * prev_ema + 0.1 * step_stride_span
        state["rear_span_ema"] = sprint_rear_span
    else:
        sprint_rear_span = prev_ema if prev_ema is not None else (float(vals.mean().item()) if vals.numel() > 0 else 0.0)

    return rel_err, sprint_rear_span


def wheel_authority(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stage: str = "A",
    lambda_start: float = 0.3,
    lambda_max: float = 1.0,
    lambda_step: float = 0.05,
    hold_iters: int = 50,
    promote_rel_err: float = 0.25,
    rear_span_min: float = 0.70,
    u_cap: float = 2.5,
    x_back_max: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Wheel authority curriculum (lambda) and action clip synchronizer."""
    state = getattr(env, "_xt_s7_curriculum_state", None)
    if state is None:
        state = {
            "lambda": float(lambda_start),
            "hold_count": 0,
            "total_promotions": 0,
            "u_cap": float(u_cap),
        }
        env._xt_s7_curriculum_state = state

    lam = state["lambda"]
    v_roll_val = compute_v_roll(lam)
    tracker = get_s7_tracker(env)

    # Compute transient-filtered relative error and stride-conditioned rear span
    rel_err, sprint_rear_span = _get_curriculum_metrics(env, env_ids, command_name, v_roll_val, state)

    # In Stage B, check promotion criteria
    if stage == "B" and lam < lambda_max - 1e-4:
        error_pass = rel_err < promote_rel_err
        span_pass = sprint_rear_span >= rear_span_min

        if error_pass and span_pass:
            state["hold_count"] += 1
            if state["hold_count"] >= hold_iters:
                state["lambda"] = min(lam + lambda_step, lambda_max)
                state["hold_count"] = 0
                state["total_promotions"] += 1
                lam = state["lambda"]
                v_roll_val = compute_v_roll(lam)
                print(f"[S7 Curriculum] Promoted lambda -> {lam:.2f} (rear_span={sprint_rear_span:.2f}, rel_err={rel_err:.3f})", flush=True)
        else:
            state["hold_count"] = max(0, state["hold_count"] - 1)

    # 1. Update action clips in-place on wheel action terms
    am = env.action_manager
    clip_val = lam * _WHEEL_MAX_TARGET_SPEED
    wheel_terms = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")
    for w_name in wheel_terms:
        if hasattr(am, "_terms") and w_name in am._terms:
            term = am._terms[w_name]
            if hasattr(term, "_clip") and term._clip is not None:
                term._clip[:, :, 0] = -clip_val
                term._clip[:, :, 1] = clip_val

    # 2. Update forward command cap = v_roll(lambda) + u_cap
    current_u_cap = state.get("u_cap", u_cap)
    fwd_cap = v_roll_val + current_u_cap

    cmd_term = env.command_manager.get_term(command_name)
    if cmd_term is not None and hasattr(cmd_term, "cfg"):
        # Backward is rolling only, so it is capped at the rolling limit (was a fixed 1.5 m/s, above the
        # 1.11 m/s the wheels can deliver at lambda 0.3).
        cmd_term.cfg.ranges.lin_vel_x = (-min(x_back_max, v_roll_val), fwd_cap)

    # 3. Push lambda into reward terms dynamically.
    # mjlab's RewardManager keeps _term_cfgs as a LIST parallel to _term_names, so the earlier
    # `"name" in rm._term_cfgs` test was always False and nothing was ever pushed (diag_gait kept its
    # lambda = 1 speed gate for the whole ramp). Look terms up by name instead.
    rm = getattr(env, "reward_manager", None)
    if rm is not None:
        names = list(rm.active_terms)
        if "thigh_stride_mimic" in names:
            p = rm.get_term_cfg("thigh_stride_mimic").params
            p["v_roll"] = v_roll_val
            p["wheel_speed_limit"] = min(lam * _WHEEL_MAX_TARGET_SPEED, _WHEEL_SETTLE_SPEED)
        if "diag_gait" in names:
            p = rm.get_term_cfg("diag_gait").params
            p["vx_min"] = v_roll_val + 0.3
            p["vx_full"] = v_roll_val + 1.0
        # stride_gated wrappers fade rolling-era penalties above v_roll; keep their v_roll on the ramp
        for n in names:
            cfg_t = rm.get_term_cfg(n)
            if getattr(cfg_t.func, "__name__", "") == "stride_gated":
                cfg_t.params["v_roll"] = v_roll_val

    return {
        "Curriculum/lambda": torch.tensor(lam, device=env.device),
        "Curriculum/v_roll": torch.tensor(v_roll_val, device=env.device),
        "Curriculum/u_cap": torch.tensor(current_u_cap, device=env.device),
        "Curriculum/fwd_cap": torch.tensor(fwd_cap, device=env.device),
        "Curriculum/hold_count": torch.tensor(state["hold_count"], device=env.device),
        "Gait/rear_span": torch.tensor(sprint_rear_span, device=env.device),
        "Gait/front_span": tracker.front_span.nanmean(),
        "Gait/calf_pct": tracker.calf_pct.nanmean(),
        "Metrics/rel_err_x": torch.tensor(rel_err, device=env.device),
    }


def s7_u_cap_curriculum(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    u_start: float = 0.8,
    u_max: float = 2.5,
    u_step: float = 0.1,
    hold_iters: int = 25,
    promote_rel_err: float = 0.20,
    demote_rel_err: float = 0.35,
    rear_span_min: float = 0.60,
    x_back_max: float = 1.5,
    open_iter: int = 0,
    u_hold: float = -0.1,
    steps_per_iter: int = 24,
    span_base: float = 0.35,
    span_slope: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Curriculum for leg-sweep capability u_cap used in Stage A (0.8 -> 2.5) and Stage E (2.5 -> 3.7).

    ``open_iter`` > 0 (roll-then-stride Stage A): until that iteration u_cap is held at ``u_hold``
    (forward cap = v_roll + u_hold, inside the rolling envelope) so rolling is learned first; then
    it opens to ``u_start`` once and the gated promotion below takes over.
    """
    state = getattr(env, "_xt_s7_curriculum_state", None)
    if state is None:
        state = {
            "lambda": 0.3,
            "hold_count": 0,
            "total_promotions": 0,
            "u_cap": float(u_start),
        }
        env._xt_s7_curriculum_state = state

    holding = False
    if open_iter > 0 and not state.get("u_opened", False):
        if env.common_step_counter / max(steps_per_iter, 1) < open_iter:
            state["u_cap"] = float(u_hold)
            holding = True
        else:
            state["u_cap"] = max(float(state["u_cap"]), float(u_start))
            state["u_opened"] = True
            state["hold_count"] = 0
            # tracking error gathered while rolling says nothing about the stride band
            state["err_sum"] = state["mag_sum"] = state["cnt_sum"] = 0.0
            state.pop("last_rel_err", None)
            print(f"[S7 u_cap Curriculum] Rolling phase over: u_cap opened to {state['u_cap']:.2f}", flush=True)

    u = state["u_cap"]
    lam = state["lambda"]
    v_roll_val = compute_v_roll(lam)
    tracker = get_s7_tracker(env)
    cmd_term = env.command_manager.get_term(command_name)

    rel_err, sprint_rear_span = _get_curriculum_metrics(env, env_ids, command_name, v_roll_val, state)

    # Scaled rear-span requirement: at u=0.8, reference is ~0.47 rad; climbs to rear_span_min at u>=1.7
    required_span = min(span_base + span_slope * u, rear_span_min)

    # Promotion check
    if not holding and u < u_max - 1e-4:
        if (rel_err < promote_rel_err) and (sprint_rear_span >= required_span):
            state["hold_count"] += 1
            if state["hold_count"] >= hold_iters:
                state["u_cap"] = min(u + u_step, u_max)
                state["hold_count"] = 0
                u = state["u_cap"]
                print(f"[S7 u_cap Curriculum] Promoted u_cap -> {u:.2f} (rear_span={sprint_rear_span:.2f}, req={required_span:.2f}, rel_err={rel_err:.3f})", flush=True)
        elif rel_err > demote_rel_err and u > u_start + 1e-4:
            state["hold_count"] = 0
            state["u_cap"] = max(u - u_step, u_start)
            u = state["u_cap"]
            print(f"[S7 u_cap Curriculum] Demoted u_cap -> {u:.2f} (rel_err={rel_err:.3f})", flush=True)
        else:
            state["hold_count"] = max(0, state["hold_count"] - 1)

    # Sync forward cap: v_roll + u_cap
    fwd_cap = v_roll_val + u
    if cmd_term is not None and hasattr(cmd_term, "cfg"):
        cmd_term.cfg.ranges.lin_vel_x = (-min(x_back_max, v_roll_val), fwd_cap)

    return {
        "Curriculum/u_cap": torch.tensor(u, device=env.device),
        "Curriculum/fwd_cap": torch.tensor(fwd_cap, device=env.device),
        "Curriculum/hold_count": torch.tensor(state["hold_count"], device=env.device),
        "Gait/rear_span": torch.tensor(sprint_rear_span, device=env.device),
        "Gait/front_span": tracker.front_span.nanmean(),
        "Gait/calf_pct": tracker.calf_pct.nanmean(),
        "Metrics/rel_err_x": torch.tensor(rel_err, device=env.device),
    }
