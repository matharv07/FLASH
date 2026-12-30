"""Training-only static motor envelope (XT_MOTOR_CURVE=trapezoid; see assets/dhav1w/motor_model.py).

2026-11-22: this now applies the CURRENT BEST FIT (v3 torque-sensor fit) to the legs, no battery / DR layer: peak
x HW_PEAK_SCALE (38.7 N.m), no-load x HW_NOLOAD_SCALE (24.3 rad/s at 27.5 V), corner k drawn from HW_CORNER_BAND, and the
MJCF passive-loss compensation (motor_model.compensate_passive). The retired k = 0.35 trapezium on the repo endpoints
is gone. Wheels keep the repo endpoints with the assumed WHEEL corner. For the full hardware layer (battery sag,
randomisation, thermal) use XT_MOTOR_CURVE=hardware (mdp/hw.py).

A startup event that rewrites the DcMotorActuator ``force_limit`` / ``saturation_effort`` / ``velocity_limit_motor``
tensors in place. The actuator CFGS are untouched, so deploy.yaml (written from the cfgs) and every
sim2sim benchmark keep the organisers' linear model.

- k is drawn per env from ``corner_frac``; a ``linear_frac`` share of envs keep k = 0 (today's
  triangle), so the policy stays valid on the eval's model too.
- Wheels: with ``wheels=True`` the wheel joint's passive damping is re-derived per env so the
  free-spin balance stays at 40 rad/s (motor_model.wheel_joint_damping), as the MJCF requires.
- Runs at startup, i.e. before the first reset, so ``scratch6.actuator_dr`` caches these values as
  its defaults and its strength / speed derate scales the trapezium (k is preserved: it scales
  force_limit and saturation_effort by the same factor).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.assets.dhav1w import motor_model as MM

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


@requires_model_fields("dof_damping", "dof_frictionloss")
def trapezoid_motor_curve(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    corner_frac: tuple[float, float] = MM.HW_CORNER_BAND,          # legs (v3 fit, nominal 0.407)
    wheel_corner_frac: tuple[float, float] = MM.WHEEL_CORNER_BAND, # wheel (assumed, nominal 0.585)
    linear_frac: float = 0.0,
    wheels: bool = True,
    wheel_free_spin: float = C.WHEEL_MAX_SPEED,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    lo, hi = corner_frac
    k = lo + torch.rand(n, device=env.device) * (hi - lo)
    kw = wheel_corner_frac[0] + torch.rand(n, device=env.device) * (wheel_corner_frac[1] - wheel_corner_frac[0])
    repo = torch.rand(n, device=env.device) < linear_frac
    k = torch.where(repo, torch.zeros_like(k), k)
    kw = torch.where(repo, torch.zeros_like(kw), kw)
    if not hasattr(env, "_xt_motor_k"):
        env._xt_motor_k = torch.zeros(env.num_envs, device=env.device)
    env._xt_motor_k[env_ids] = k

    for act in asset.actuators:
        if getattr(act, "saturation_effort", None) is None or getattr(act, "force_limit", None) is None:
            continue
        if hasattr(act, "_xt_dr_default"):
            raise RuntimeError("trapezoid_motor_curve must run before actuator_dr caches its defaults")
        is_wheel = bool((act.stiffness == 0).all())
        if is_wheel and not wheels:
            continue
        if is_wheel:
            sat = act.force_limit[env_ids] / (1.0 - kw[:, None])
            act.saturation_effort[env_ids] = sat
        else:
            F = act.force_limit[env_ids] * MM.HW_PEAK_SCALE
            S = F / (1.0 - k[:, None])
            V = act.velocity_limit_motor[env_ids] * MM.HW_NOLOAD_SCALE
            if MM.HW_COMPENSATE_PASSIVE:
                adr = asset.indexing.joint_v_adr[act.target_ids]
                b = env.sim.model.dof_damping[env_ids[:, None], adr[None, :]].to(F.dtype)
                fr = env.sim.model.dof_frictionloss[env_ids[:, None], adr[None, :]].to(F.dtype)
                V0 = V
                F, S, V = MM.compensate_passive(F, S, V, b, fr, k[:, None])
                if getattr(act, "xt_noload_scale", None) is None:
                    act.xt_noload_scale = torch.ones_like(act.force_limit)
                act.xt_noload_scale[env_ids] = torch.where((~repo)[:, None], V0 / V, torch.ones_like(V))
            hw = (~repo)[:, None]
            act.force_limit[env_ids] = torch.where(hw, F, act.force_limit[env_ids])
            act.saturation_effort[env_ids] = torch.where(hw, S, act.force_limit[env_ids])
            act.velocity_limit_motor[env_ids] = torch.where(hw, V, act.velocity_limit_motor[env_ids])
        if is_wheel:
            vnl = act.velocity_limit_motor[env_ids]
            damp = (sat * (1.0 - wheel_free_spin / vnl) - C.WHEEL_JOINT_FRICTIONLOSS) / wheel_free_spin
            if MM.wheel_loss_model() == "v3.1":   # v3.1: hardware envs take the nominal damping (motor_model)
                damp = torch.where(repo[:, None], damp, torch.full_like(damp, MM.WHEEL_DAMPING))
            adr = asset.indexing.joint_v_adr[act.target_ids]
            env.sim.model.dof_damping[env_ids[:, None], adr[None, :]] = damp.to(env.sim.model.dof_damping.dtype)
