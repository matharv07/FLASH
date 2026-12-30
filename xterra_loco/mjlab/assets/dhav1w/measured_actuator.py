"""Leg actuator with the MEASURED torque-speed curve of the hardware sweep (replaces the linear DC-motor law for hip / thigh / knee).

Hip / thigh (actuator side, G = 10):  tau_max(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s.
Knee (2:1 reduction after the actuator): tau_knee(w) = 2 tau(2 w): plateau 77.42, zero torque at 12.15 rad/s.
Braking (torque against the motion), no data yet; two choices, env MEAS_BRAKE:
    mirror            the earlier default (all training runs before 2026-11-27, including push85): braking mirrors the motoring
                      curve, so the envelope is symmetric and is zero beyond the zero-torque speed.
    bemf (default)    back-EMF estimate. A voltage limit with winding resistance, tau_v(w) = 69.9 (1 -/+ w / 24.3) (one straight
                      line fitted to the falling part of the measured curve; rmse 0.8 N.m over 0..24.3), and a current limit equal
                      to the plateau. Along the direction of motion (w >= 0):  -38.71 <= tau <= h(w), with h = the measured curve
                      up to 24.3 and 69.9 (1 - w / 24.3) < 0 beyond (forced braking), floored at -38.71 (reached at 37.8 rad/s;
                      ASSUMED: the driver holds its current limit beyond that). Also assumed: no field weakening, constant bus
                      voltage, same current limit when braking. A prediction, not a measurement.

The curve is written in the same three per-env parameters the mjlab DC law (and the repo's domain randomisation, mdp.plan_a.actuator_dr)
already carry, so nothing else changes:
    force_limit F        = plateau torque              (38.71 / 77.42)
    saturation_effort S  = stall torque of the fit     (53.34 / 106.68)
    velocity_limit_motor = zero-torque speed v_nl      (24.3  / 12.15)
    tau_max = min(F, S (1 - C1 x - C2 x^2)),  x = |w| / v_nl,  0 beyond x = 1
with C1 = -0.9759 * 24.3 / 53.34, C2 = -0.04997 * 24.3^2 / 53.34 (same for the knee, whose curve is the hip curve rescaled).
Strength randomisation scales F and S together, speed randomisation scales v_nl: exactly the measured unit-to-unit spread.
A per-step multiplicative noise (std ``MEAS_NOISE``, default 0.05, env MEAS_NOISE) on the available torque models the scatter of the
sweep around its P50 fit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque

HIP_F, HIP_S, HIP_VNL = 38.71, 53.34, 24.3
KNEE_F, KNEE_S, KNEE_VNL = 2 * HIP_F, 2 * HIP_S, HIP_VNL / 2
C1 = -0.9759 * HIP_VNL / HIP_S
C2 = -0.04997 * HIP_VNL ** 2 / HIP_S
BEMF_STALL = 69.9 / HIP_S          # voltage-only stall torque of the back-EMF line, as a multiple of S (same ratio for the knee)
NOISE = float(os.environ.get("MEAS_NOISE", "0.05"))
BRAKE = os.environ.get("MEAS_BRAKE", "bemf")
if BRAKE not in ("mirror", "bemf", "random"):
    raise ValueError(f"MEAS_BRAKE must be 'mirror', 'bemf' or 'random', got {BRAKE!r}")


def measured_limits(saturation, vnl, force, vel, brake: str = BRAKE):
    """(tau_min, tau_max) at joint velocity ``vel``."""
    x = vel.abs() / vnl
    env = torch.clamp(saturation * (1.0 + C1 * x + C2 * x * x), min=0.0)
    env = torch.where(x > 1.0, torch.zeros_like(env), env)
    env = torch.minimum(env, force * torch.ones_like(env))
    if brake == "mirror":
        return -env, env
    # h = the most torque ALONG the motion: measured curve up to vnl, the back-EMF line (negative) beyond, never below -force
    h = torch.where(x > 1.0, BEMF_STALL * saturation * (1.0 - x), env)
    h = torch.maximum(h, -force * torch.ones_like(h))
    full = force * torch.ones_like(h)
    fwd = vel >= 0
    return torch.where(fwd, -full, -h), torch.where(fwd, h, full)


def measured_clip(effort, saturation, vnl, force, vel, noise: float = 0.0, brake: str = BRAKE, use_bemf=None):
    if brake == "random":                        # per env: use_bemf [num_envs, num_joints] in {0, 1}
        lo_b, hi_b = measured_limits(saturation, vnl, force, vel, "bemf")
        lo_m, hi_m = measured_limits(saturation, vnl, force, vel, "mirror")
        sel = use_bemf > 0.5
        lo, hi = torch.where(sel, lo_b, lo_m), torch.where(sel, hi_b, hi_m)
    else:
        lo, hi = measured_limits(saturation, vnl, force, vel, brake)
    if noise > 0.0:
        k = torch.clamp(1.0 + noise * torch.randn_like(hi), 0.7, 1.3)
        lo, hi = lo * k, hi * k
    return torch.clamp(effort, min=lo, max=hi)


class MeasuredLegActuator(DcMotorActuator):
    param_names = (*DcMotorActuator.param_names, "brake_bemf")

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        # which envs get the back-EMF braking under MEAS_BRAKE=random: a fixed seeded draw, so the hip/thigh and knee
        # instances (and both braking laws of one robot) agree
        g = torch.Generator().manual_seed(1234)
        pick = (torch.rand(data.nworld, generator=g) < 0.5).float().to(device)
        self.brake_bemf = pick.unsqueeze(1).repeat(1, len(self._target_names))

    @staticmethod
    def control_law(params, cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return measured_clip(torque, params["saturation_effort"], params["velocity_limit_motor"], params["force_limit"],
                             cmd.vel, NOISE, BRAKE, params["brake_bemf"])

    def _clip_effort(self, effort):
        return measured_clip(effort, self.saturation_effort, self.velocity_limit_motor, self.force_limit,
                             self._joint_vel_clipped, NOISE, BRAKE, self.brake_bemf)


@dataclass(kw_only=True)
class MeasuredLegActuatorCfg(DcMotorActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return MeasuredLegActuator(self, entity, target_ids, target_names)


def measured_leg_cfgs(delayed: bool = True):
    """(hip + thigh, knee) actuator configs on the measured curve, same gains / armature / delay as the repo's."""
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as K

    kw = dict(delay_min_lag=1, delay_max_lag=4, delay_update_period=0) if delayed else {}
    hip = MeasuredLegActuatorCfg(target_names_expr=(".*_hip_joint", ".*_thigh_joint"), stiffness=K.STIFFNESS_HIP,
                                 damping=K.DAMPING_HIP, effort_limit=HIP_F, saturation_effort=HIP_S, velocity_limit=HIP_VNL,
                                 armature=K.ARMATURE_LEG, **kw)
    knee = MeasuredLegActuatorCfg(target_names_expr=(".*_calf_joint",), stiffness=K.STIFFNESS_KNEE, damping=K.DAMPING_KNEE,
                                  effort_limit=KNEE_F, saturation_effort=KNEE_S, velocity_limit=KNEE_VNL,
                                  armature=K.ARMATURE_LEG, **kw)
    return hip, knee


def apply_measured_legs(cfg, delayed: bool = True) -> None:
    """Swap the leg actuators of the robot entity in an env cfg for the measured ones (wheels untouched)."""
    art = cfg.scene.entities["robot"].articulation
    hip, knee = measured_leg_cfgs(delayed)
    new = []
    for a in art.actuators:
        names = " ".join(a.target_names_expr)
        if "_wheel_" in names:
            new.append(a)
        elif "_calf_" in names:
            new.append(knee)
        else:
            new.append(hip)
    art.actuators = tuple(new)
