"""Batched per-wheel friction and rolling-resistance event utilities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def wheel_geom_cfg() -> SceneEntityCfg:
    return SceneEntityCfg(
        "robot",
        geom_names=(
            "FL_wheel_collision",
            "FR_wheel_collision",
            "RL_wheel_collision",
            "RR_wheel_collision",
        ),
    )


def write_wheel_mu(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, mu: torch.Tensor) -> None:
    """Write sliding friction to each env's wheel geoms.

    MuJoCo chooses friction from the geom with higher priority. DHAV-1W wheel
    geoms have priority 1 and terrain defaults to 0, so the wheel value is the
    contact value. MuJoCo-Warp stores randomized geom fields per environment;
    the shared-model CPU path only permits one value and therefore rejects a
    genuinely per-env field rather than silently collapsing it.
    """

    asset = env.scene[asset_cfg.name]
    local_ids = asset_cfg.geom_ids
    global_ids = asset.indexing.geom_ids[local_ids]
    friction = env.sim.model.geom_friction
    if friction.ndim == 2:
        if mu.shape[0] > 1 and not torch.allclose(mu, mu[:1].expand_as(mu)):
            raise RuntimeError(
                "Per-environment wheel friction requires MuJoCo-Warp's batched model; "
                "the shared-model CPU backend cannot represent this field."
            )
        friction[global_ids, 0] = mu[0]
    else:
        friction[:, global_ids, 0] = mu


class WheelFrictionField:
    """Per-step smooth mu(x,y) plus optional hard painted-line strips."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._params = dict(cfg.params)
        self._device = env.device
        self._num_envs = env.num_envs
        self._dt = env.step_dt
        self._generator = torch.Generator(device=env.device)
        self._generator.manual_seed(int(self._params.get("seed", 42)))
        count = int(self._params["line_count"])
        self._line_x = torch.rand((env.num_envs, count), device=env.device, generator=self._generator)
        self._line_x *= float(self._params["strip_length_m"])
        self._line_y = (torch.rand((env.num_envs, count), device=env.device, generator=self._generator) - 0.5)
        self._line_y *= float(self._params["strip_width_m"])
        self._line_angle = torch.rand((env.num_envs, count), device=env.device, generator=self._generator)
        self._line_angle *= math.pi
        self._lr_delta = torch.rand((env.num_envs, 1), device=env.device, generator=self._generator)
        self._lr_delta *= float(self._params["lr_delta_max"])

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, **_kwargs) -> None:
        del env_ids
        asset = env.scene[asset_cfg.name]
        local_ids = asset_cfg.geom_ids
        pos = asset.data.geom_pos_w[:, local_ids]
        origins = env.scene.env_origins
        x = pos[..., 0] - origins[:, None, 0]
        y = pos[..., 1] - origins[:, None, 1]
        p = self._params
        mu = float(p["mu_start"]) + (float(p["mu_end"]) - float(p["mu_start"])) * (
            x / float(p["strip_length_m"])
        ).clamp(0.0, 1.0)
        # Left/right means a difference of at most lr_delta_max between sides.
        side = torch.where(y >= 0.0, 0.5, -0.5)
        mu = mu + side * self._lr_delta

        if self._line_x.shape[1]:
            dx = x.unsqueeze(-1) - self._line_x[:, None, :]
            dy = y.unsqueeze(-1) - self._line_y[:, None, :]
            a = self._line_angle[:, None, :]
            distance = torch.abs(-dx * torch.sin(a) + dy * torch.cos(a))
            on_line = (distance <= float(p["line_width_m"]) / 2.0).any(dim=-1)
            mu = torch.where(on_line, torch.full_like(mu, float(p["line_mu"])), mu)
        write_wheel_mu(env, asset_cfg, mu.clamp(0.05, 1.5))


class FlickeringWheelFriction:
    """Per-environment timer and ramp between two wheel friction states."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self._low, self._high = float(p["mu_low"]), float(p["mu_high"])
        self._ramp_s = float(p["ramp_s"])
        self._interval = tuple(float(v) for v in p["interval_s"])
        self._dt = float(env.step_dt)
        self._device = env.device
        self._timer = torch.zeros(env.num_envs, device=env.device)
        self._current = torch.full((env.num_envs, 4), self._high, device=env.device)
        self._start = self._current.clone()
        self._target = torch.full_like(self._current, self._low)
        self._ramp_elapsed = torch.full((env.num_envs,), self._ramp_s, device=env.device)
        self._next_change = self._sample_interval(env.num_envs)

    def _sample_interval(self, n: int) -> torch.Tensor:
        lo, hi = self._interval
        return torch.rand(n, device=self._device) * (hi - lo) + lo

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, **_kwargs) -> None:
        del env_ids
        self._timer += self._dt
        switch = self._timer >= self._next_change
        if switch.any():
            self._start[switch] = self._current[switch]
            self._target[switch] = torch.where(
                self._current[switch, 0:1] > (self._low + self._high) / 2.0,
                torch.full_like(self._target[switch], self._low),
                torch.full_like(self._target[switch], self._high),
            )
            self._timer[switch] = 0.0
            self._ramp_elapsed[switch] = 0.0
            self._next_change[switch] = self._sample_interval(int(switch.sum()))
        self._ramp_elapsed = (self._ramp_elapsed + self._dt).clamp(max=self._ramp_s)
        alpha = (self._ramp_elapsed / max(self._ramp_s, self._dt)).unsqueeze(-1)
        self._current = self._start + alpha * (self._target - self._start)
        write_wheel_mu(env, asset_cfg, self._current)


class WheelRollingResistance:
    """Apply Crr*N+c*v as an axle torque, with N read per wheel from contacts."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._p = dict(cfg.params)
        self._device = env.device
        self._wheel_r = float(self._p["wheel_radius_m"])
        self._normal_sensor = str(self._p.get("normal_sensor", "wheels_ground_contact"))

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, **_kwargs) -> None:
        del env_ids
        asset = env.scene[asset_cfg.name]
        body_ids = asset_cfg.body_ids
        joint_ids = asset_cfg.joint_ids
        body_q = asset.data.body_link_quat_w[:, body_ids]
        axis_local = torch.zeros((*body_q.shape[:2], 3), device=self._device)
        axis_local[..., 1] = 1.0
        axis_world = quat_apply(body_q, axis_local)
        omega = asset.data.joint_vel[:, joint_ids]
        speed = omega.abs() * self._wheel_r
        contact_force = env.scene[self._normal_sensor].data.force
        normal_load = contact_force[..., 2].abs()
        drag_n = float(self._p["crr"]) * normal_load + float(self._p["c_ns_m"]) * speed
        torque_mag = drag_n * self._wheel_r
        sign = torch.sign(omega).unsqueeze(-1)
        torques = -sign * torque_mag.unsqueeze(-1) * axis_world
        forces = torch.zeros_like(torques)
        asset.write_external_wrench_to_sim(
            forces, torques, body_ids=body_ids
        )


def calibrated_drag_coefficient(
    *, target_speed_m_s: float, crr: float, normal_load_n: float,
    wheel_radius_m: float, motor_torque_nm: float = 14.0,
    no_load_speed_rad_s: float = 45.0, friction_loss_nm: float = 0.2,
    joint_damping_nms: float = 0.03388889,
) -> float:
    """Solve the wheel torque-speed balance for linear rolling drag ``c``."""

    omega = target_speed_m_s / wheel_radius_m
    motor = motor_torque_nm * (1.0 - omega / no_load_speed_rad_s)
    passive = friction_loss_nm + joint_damping_nms * omega
    rolling = crr * normal_load_n * wheel_radius_m
    return max(0.0, (motor - passive - rolling) / (target_speed_m_s * wheel_radius_m))


def rolling_speed_from_drag(
    *, c_ns_m: float, crr: float, normal_load_n: float,
    wheel_radius_m: float, motor_torque_nm: float = 14.0,
    no_load_speed_rad_s: float = 45.0, friction_loss_nm: float = 0.2,
    joint_damping_nms: float = 0.03388889,
) -> float:
    numerator = motor_torque_nm - friction_loss_nm - crr * normal_load_n * wheel_radius_m
    denominator = (
        motor_torque_nm / no_load_speed_rad_s
        + joint_damping_nms
        + c_ns_m * wheel_radius_m**2
    )
    return wheel_radius_m * max(0.0, numerator / denominator)
