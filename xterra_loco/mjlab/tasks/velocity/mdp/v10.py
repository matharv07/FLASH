"""v10 (docs/V10_FINAL_PLAN.md section 3): actuator limits read at PHYSICS-SUBSTEP resolution, a one-off cost per hard-stop
entry, a front-thigh posture limit, and optional self-tuning (Lagrangian) multipliers on the limit terms.

Why: rewards are computed once per 20 ms control step (4 physics substeps of 5 ms). The end-of-step reading missed ~60 % of
leg over-speed and 25-50 % of stop hits (docs/V9_PLAN.md 26). Here a hook on ``env.scene.update`` (mjlab calls it after
every physics substep, see ManagerBasedRlEnv.step) records per leg joint, over the substeps of the current control step:
  * spd  max |qd| / live net no-load speed       (battery sag + speed DR, as v4.barrier_speed)
  * tq   max PD torque REQUEST / live available torque in that direction at that speed (strength DR, derate, sag; as
         v4.barrier_torque: stiffness x position error + damping x velocity error vs the dc-motor envelope)
  * mg   min distance of the thigh / calf to the nearer MJCF hard stop (hw._LEG_RANGES; negative = past the stop)
  * ent  number of NEW stop entries (margin crossing below 0) during the step, per env
The values are tagged with ``env.common_step_counter`` at sampling time: substeps of step k run with counter k-1 (the
counter is incremented after the decimation loop), and rewards of step k run with counter k, so a reader asks for tag
counter-1. The first substep of a new step resets the maxima. If the hook has not run for this step (first call after the
hook is installed) the reader falls back to the current state.

Rewards (all >= 0, used with negative weights, all bounded):
  barrier_speed_sub / barrier_torque_sub / joint_stop_barrier_sub: the v4 / v5 exponential barriers on the substep
      worst value (same shapes as v4.barrier_speed / barrier_torque and v5.joint_stop_barrier)
  stop_entry: count of new stop entries in the step (a one-off cost per hit; the reward manager scales by dt, so a
      weight of -25 costs 0.5 per entry)
  front_thigh_limit: exponential barrier on the front thigh angle past 1.1 rad (docs/V8_PLAN.md 16: front thigh <= 1.1
      separates 72 % of the same-side front-rear wheel contacts), applied while rolling only (speed fade 3 -> 4 m/s)
Self-tuning (XT_V10_LAGRANGE=1, hedge arm): one multiplier per limit family (spd, tq, stop) in [1, cap], updated once per
PPO iteration from the share of upright env-steps that broke that limit at any substep vs a target rate:
lam <- clip(lam * exp(lr * clip(log(rate / target), -1, 1)), 1, cap), lr 0.01 (at most 1 % per iteration, 1 -> 4 in >= 140
iterations), frozen during the IRRL imitation / relax phase, carried between stages through XT_V10_LAG_FILE.
The barrier rewards are multiplied by their lam.
"""
from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import v4

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_KEY = "_xt_v10_mon"
STEPS_PER_ITER = 24
FRONT_THIGHS = ("FL_thigh_joint", "FR_thigh_joint")


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default) or default)


class _Mon:
    pass


def _read(env, m):
    """Current per-joint speed ratio [N, Jl], torque-request ratio [N, Jl] (legs) and stop margin [N, K] (thigh / calf)."""
    asset = m.asset
    d = asset.data
    sp, tq = [], []
    for act in m.legs:
        ids = act.target_ids
        pos, vel = d.joint_pos[:, ids], d.joint_vel[:, ids]
        sp.append(vel.abs() / v4._MM.net_noload(act).clamp(min=1e-3))
        tau = act.stiffness * (d.joint_pos_target[:, ids] - pos) + act.damping * (d.joint_vel_target[:, ids] - vel)
        sat, vl, fl = act.saturation_effort, act.velocity_limit_motor.clamp(min=1e-3), act.force_limit
        top = torch.clamp(sat * (1.0 - vel / vl), max=fl)
        bot = torch.clamp(sat * (-1.0 - vel / vl), min=-fl)
        avail = torch.where(tau >= 0.0, top, -bot)
        r = torch.where(avail > 1e-3, tau.abs() / avail.clamp(min=1e-3), torch.full_like(tau, 10.0))
        tq.append(torch.where(tau.abs() < 1e-3, torch.zeros_like(r), r))
    q = d.joint_pos[:, m.rid]
    mg = torch.minimum(q - m.lo, m.hi - q)
    return torch.cat(sp, -1), torch.cat(tq, -1), mg


def _account(env, m) -> None:
    """Close the step held in m (tag m.tag): count limit breaks of upright envs for the self-tuning multipliers."""
    if m.spd is None:
        return
    up = (env.scene[m.asset_name].data.projected_gravity_b[:, 2] < -0.5).float()
    m.n += float(up.sum())
    m.c_spd += float(((m.spd > 1.0).any(-1).float() * up).sum())
    m.c_tq += float(((m.tq > 1.0).any(-1).float() * up).sum())
    m.c_stop += float(((m.mg < 0.0).any(-1).float() * up).sum())
    m.k += 1
    if m.k >= STEPS_PER_ITER and m.n > 0:
        rates = {"spd": m.c_spd / m.n, "tq": m.c_tq / m.n, "stop": m.c_stop / m.n}
        m.rate = rates
        # frozen while the IRRL imitation / relax phase runs (task scale < 1): only the reference is tracked there
        if m.lagrange and float(getattr(env, "_xt_task_scale", 1.0)) >= 0.999:
            for k, r in rates.items():
                t = max(m.target[k], 1e-6)
                g = max(min(math.log(max(r, 1e-6) / t), 1.0), -1.0)   # bounded: at most lr per iteration either way
                m.lam[k] = float(min(max(m.lam[k] * math.exp(m.lr * g), 1.0), m.cap))
            if m.lag_file:
                try:
                    import json
                    with open(m.lag_file + ".tmp", "w") as fh:
                        json.dump(m.lam, fh)
                    os.replace(m.lag_file + ".tmp", m.lag_file)
                except Exception:  # noqa: BLE001
                    pass
        m.n = m.c_spd = m.c_tq = m.c_stop = 0.0
        m.k = 0


def _sample(env, m) -> None:
    sp, tq, mg = _read(env, m)
    tag = int(env.common_step_counter)
    if m.tag != tag:
        _account(env, m)
        m.spd, m.tq, m.mg = sp, tq, mg
        m.ent = torch.zeros(env.num_envs, device=env.device)
        m.tag = tag
    else:
        m.spd = torch.maximum(m.spd, sp)
        m.tq = torch.maximum(m.tq, tq)
        m.mg = torch.minimum(m.mg, mg)
    inside = mg < 0.0
    fresh = (env.episode_length_buf == 0).unsqueeze(-1)   # first step after a reset: no entry counted (teleport)
    new = inside & ~m.inside & ~fresh
    m.ent = m.ent + new.float().sum(-1)
    m.inside = inside
    m.samples += 1


def monitor(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> _Mon:
    m = getattr(env, _KEY, None)
    if m is not None:
        return m
    from xterra_loco.mjlab.tasks.velocity.mdp import hw
    m = _Mon()
    m.asset_name = asset_cfg.name
    m.asset = env.scene[asset_cfg.name]
    m.legs = list(v4._legs(m.asset))
    m.rid, m.lo, m.hi, _ = hw._range_tensors(env, m.asset)
    m.tag, m.spd, m.tq, m.mg, m.ent = -10, None, None, None, None
    m.inside = torch.zeros(env.num_envs, m.rid.numel(), dtype=torch.bool, device=env.device)
    m.samples = 0
    m.n = m.c_spd = m.c_tq = m.c_stop = 0.0
    m.k = 0
    m.rate = {"spd": 0.0, "tq": 0.0, "stop": 0.0}
    m.lagrange = os.environ.get("XT_V10_LAGRANGE", "0") == "1"
    m.lam = {"spd": 1.0, "tq": 1.0, "stop": 1.0}
    m.target = {"spd": _f("XT_V10_LAG_T_SPD", "0.002"), "tq": _f("XT_V10_LAG_T_TQ", "0.01"),
                "stop": _f("XT_V10_LAG_T_STOP", "0.001")}
    m.lr = _f("XT_V10_LAG_LR", "0.01")
    m.cap = _f("XT_V10_LAG_CAP", "4.0")
    # the multipliers carry over between chain stages through this file (written by training only; the launcher sets it)
    m.lag_file = os.environ.get("XT_V10_LAG_FILE", "") if m.lagrange else ""
    if m.lag_file and os.path.exists(m.lag_file):
        try:
            import json
            with open(m.lag_file) as fh:
                m.lam.update({k: float(v) for k, v in json.load(fh).items() if k in m.lam})
        except Exception:  # noqa: BLE001
            pass
    orig = env.scene.update

    def _update(*a, **k):
        out = orig(*a, **k)
        _sample(env, m)
        return out

    env.scene.update = _update
    setattr(env, _KEY, m)
    print(f"[v10] substep limit monitor installed: {len(m.legs)} leg actuator groups, {m.rid.numel()} stop joints, "
          f"lagrange={'on' if m.lagrange else 'off'}", flush=True)
    return m


def _cur(env, asset_cfg=_ROBOT):
    """(spd, tq, mg, ent) for the step being rewarded: substep worst values, or the current state as a fallback."""
    m = monitor(env, asset_cfg)
    if m.spd is not None and m.tag == int(env.common_step_counter) - 1:
        return m, m.spd, m.tq, m.mg, m.ent
    sp, tq, mg = _read(env, m)
    return m, sp, tq, mg, torch.zeros(env.num_envs, device=env.device)


def _log(env, m) -> None:
    try:
        log = env.extras.setdefault("log", {})
        for k in ("spd", "tq", "stop"):
            log[f"v10/rate_{k}"] = torch.tensor(m.rate[k])
            if m.lagrange:
                log[f"v10/lam_{k}"] = torch.tensor(m.lam[k])
    except Exception:  # noqa: BLE001  logging only
        pass


def barrier_speed_sub(env: "ManagerBasedRlEnv", r0: float = 0.95, r_lim: float = 1.0, w: float = 0.03, cap: float = 10.0,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v4.barrier_speed on the substep worst |qd| / live net no-load, summed over leg joints, x lam_spd."""
    m, sp, _, _, _ = _cur(env, asset_cfg)
    _log(env, m)
    return v4._barrier(sp, r0, r_lim, w, cap).sum(-1) * m.lam["spd"]


def barrier_torque_sub(env: "ManagerBasedRlEnv", r0: float = 0.90, r_lim: float = 1.0, w: float = 0.05, cap: float = 5.0,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v4.barrier_torque on the substep worst PD request / live available torque, summed over leg joints, x lam_tq."""
    m, _, tq, _, _ = _cur(env, asset_cfg)
    return v4._barrier(tq, r0, r_lim, w, cap).sum(-1) * m.lam["tq"]


def joint_stop_barrier_sub(env: "ManagerBasedRlEnv", m0: float = 0.10, m_lim: float = 0.02, w: float = 0.03,
                           cap: float = 3.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) v5.joint_stop_barrier on the substep minimum stop margin, summed over thigh / calf, x lam_stop."""
    m, _, _, mg, _ = _cur(env, asset_cfg)
    return v4._barrier(-mg, -m0, -m_lim, w, cap).sum(-1) * m.lam["stop"]


def stop_entry(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) number of new hard-stop entries (margin crossing below 0 at any substep) during this step, x lam_stop."""
    m, _, _, _, ent = _cur(env, asset_cfg)
    return ent * m.lam["stop"]


def front_thigh_limit(env: "ManagerBasedRlEnv", q0: float = 1.1, q_lim: float = 1.25, w: float = 0.05, cap: float = 5.0,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=FRONT_THIGHS)) -> torch.Tensor:
    """(-) front thigh angle as a v4 barrier: free below q0 (1.1 rad), 1 /s at q_lim (1.25 rad), e-fold every w, capped.
    Used through v5.speed_faded (rolling only; the dash stride needs the range)."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    return v4._barrier(q, q0, q_lim, w, cap).sum(-1)


def ride_profile(env: "ManagerBasedRlEnv", h_roll: float = 0.42, h_dash: float = 0.34, v0: float = 3.0, v1: float = 4.5,
                 scale: float = 0.03, launch_s: float = 1.0, command_name: str = "twist", pose_command: str = "base_pose",
                 sensor_name: str = "foot_terrain_patch", axle_cfg: SceneEntityCfg | None = None,
                 smooth_only: bool = True, use_cmd: bool = True, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(-) Ride-height profile (user, 2026-11-28): the nominal stance while ROLLING, height allowed to come down with speed
    only once STRIDING. Floor on the base height above the ground under the axles (v5._ride_height):
      h_roll (0.42 = nominal 0.44 - 2 cm) for ACTUAL |vx| <= v0 (3.0 m/s, wheels alone carry up to 3.44), linear down to
      h_dash (0.34) at v1 (4.5 m/s) and flat above; for the first launch_s (1 s) after an episode start / command change the
      floor is h_dash (launch squat bounded, no tall launch).
    cost = (relu(floor - h) / scale)^2, nominal-pose envs only (a commanded crouch is not charged), upright-gated.
    Why the striding floor sits BELOW the natural dash height (0.36-0.40 at 5-6.5 m/s): a floor that pushes the dash TALLER
    makes the same thigh sweep move the hub further and same-side wheels collide (docs/V6_RUNS_HANDOVER.md 5e; v9.1's 0.40
    floor during the 2 s launch window gave 2.5-3x self-collision terminations). Base-height tracking alone (-10 x error^2)
    costs only ~0.025 /s at 5 cm low, so the v10 warm test rolled at 0.39 m at 3.25 m/s.
    rev 2 (W2 benchmark 2026-11-29: self-contacts 3 -> 8, all same-side wheel / calf on blocks / curbs / course under a 6.5
    command while held to 1.4-4.6 m/s actual = the tall rolling floor applied while striding over steps):
      smooth_only: charged on smooth ground only (v5._stepped = 0); on stepped ground height is the policy's.
      use_cmd: speed = max(|actual vx|, |commanded vx|), so a dash command never gets the rolling floor."""
    from xterra_loco.mjlab.tasks.velocity.mdp import v5
    asset = env.scene[asset_cfg.name]
    h = v5._ride_height(env, sensor_name, axle_cfg, asset_cfg)   # axle_cfg passed (resolved) by the reward config
    up = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    nominal = torch.ones_like(h)
    if pose_command in env.command_manager.active_terms:
        nominal = (env.command_manager.get_command(pose_command)[:, 0].abs() < 0.01).float()
    s = asset.data.root_link_lin_vel_b[:, 0].abs()
    if use_cmd:
        s = torch.maximum(s, env.command_manager.get_command(command_name)[:, 0].abs())
    ease = ((s - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)
    if launch_s > 0.0:
        steps = env.episode_length_buf
        ssr = getattr(env.command_manager.get_term(command_name), "steps_since_resample", None)
        if ssr is not None:
            steps = torch.minimum(steps, ssr)
        ease = torch.where(steps.float() * float(env.step_dt) < launch_s, torch.ones_like(ease), ease)
    floor = h_roll - (h_roll - h_dash) * ease
    gate = nominal * up
    if smooth_only:
        gate = gate * (1.0 - v5._stepped(env))
    return torch.square(torch.relu(floor - h) / scale) * gate

