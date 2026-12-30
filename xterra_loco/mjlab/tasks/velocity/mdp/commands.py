"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the HIM obs contract (``command`` first,
3-dim) and the estimator's command-drop slice stay untouched.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class UniformBasePoseCommand(CommandTerm):
    """Uniform base-pose command ``(height, pitch, roll)``.

    * ``height`` is TERRAIN-RELATIVE (metres above the local ground) — the
      tracking reward measures it against a terrain-clearance sensor, so the
      same command semantics carry from flat to uneven terrain.
    * ``pitch``/``roll`` are gravity-referenced (rad): the commanded trunk
      attitude relative to the world horizontal. Sign convention: positive
      ``pitch`` tips the base ``+x`` axis DOWNWARD (projected-gravity x goes
      positive); positive ``roll`` tips ``+y`` downward.

    Sampling lanes per resample (in precedence order):

    1. ``rel_default_envs`` pinned to the nominal pose ``(default_height, 0, 0)``.
    2. Of the rest, ``rel_level_envs`` get zero pitch/roll (pure height cmd).
    3. The remainder sample all three uniformly from ``ranges``.
    """

    cfg: UniformBasePoseCommandCfg

    def __init__(self, cfg: UniformBasePoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # command[:, 0] is a DEVIATION from cfg.default_height (nominal); 0 = nominal.
        self.pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_orientation"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            f"UniformBasePoseCommand:\n"
            f"\theight range: {self.cfg.ranges.height} (default {self.cfg.default_height})\n"
            f"\tpitch range: {self.cfg.ranges.pitch}\n"
            f"\troll range: {self.cfg.ranges.roll}"
        )

    @property
    def command(self) -> torch.Tensor:
        """The commanded base pose ``[N, 3] = (height, pitch, roll)``."""
        return self.pose_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pitch)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.roll)
        # Lane 2: zero pitch/roll (pure height commands).
        level = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_level_envs
        self.pose_command_b[env_ids[level], 1:] = 0.0
        # Lane 1: pinned nominal pose.
        nominal = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_default_envs
        nominal_ids = env_ids[nominal]
        self.pose_command_b[nominal_ids, 0] = 0.0  # 0 deviation = nominal height
        self.pose_command_b[nominal_ids, 1:] = 0.0

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        # v6 (docs/V5_ISSUES.md G0 / N7): the pose lane only at low speed. A height / attitude command at dash speed is
        # ignored (held at the nominal pose) above zero_above_vx; deploy does the same (deploy.yaml pose_command).
        v = getattr(self.cfg, "zero_above_vx", None)
        if v is not None:
            try:
                tw = self._env.command_manager.get_command("twist")
            except Exception:  # noqa: BLE001  no twist command in this env
                return
            fast = tw[:, 0].abs() >= float(v)
            if bool(fast.any()):
                self.pose_command_b[fast] = 0.0

    def _update_metrics(self) -> None:
        # Terrain-relative height from the base clearance sensor; world z is
        # the flat-ground-exact fallback.
        base_z = self.robot.data.root_link_pos_w[:, 2]
        if self.cfg.height_sensor_name is not None:
            sensor = self._env.scene[self.cfg.height_sensor_name]
            height = sensor.data.heights.mean(dim=1)
        else:
            height = base_z
        # command[:, 0] is a deviation; target height = nominal + deviation.
        target_h = self.cfg.default_height + self.pose_command_b[:, 0]
        self.metrics["error_height"] = torch.abs(height - target_h)
        # Projected gravity vs the commanded-attitude gravity target
        # (derivation in mdp.rewards.orientation_command).
        pitch_cmd, roll_cmd = self.pose_command_b[:, 1], self.pose_command_b[:, 2]
        g_target_x = torch.sin(pitch_cmd)
        g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
        g = self.robot.data.projected_gravity_b
        self.metrics["error_orientation"] = torch.sqrt(
            torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)
        )


@dataclass(kw_only=True)
class UniformBasePoseCommandCfg(CommandTermCfg):
    """Config for :class:`UniformBasePoseCommand`."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        height: tuple[float, float] = (0.20, 0.45)
        """Height command bounds [m] — a DEVIATION from ``default_height``
        (see :attr:`height_is_deviation`); 0 = the nominal stance height."""
        pitch: tuple[float, float] = (-0.3, 0.3)
        """Pitch command bounds [rad]; positive tips +x downward."""
        roll: tuple[float, float] = (-0.2, 0.2)
        """Roll command bounds [rad]; positive tips +y downward."""

    ranges: Ranges = field(default_factory=Ranges)

    default_height: float = 0.38
    """Nominal terrain-relative stance height [m] the height command deviates
    from. NOT itself a command value — the nominal command is 0."""

    rel_default_envs: float = 0.3
    """Fraction of envs pinned to the nominal pose each resample."""

    rel_level_envs: float = 0.5
    """Fraction of non-pinned envs with zero pitch/roll (pure height cmd)."""

    height_sensor_name: str | None = None
    """``TerrainHeightSensor`` used for the measured-height metric (terrain-
    relative). None falls back to world z — exact on flat ground."""

    zero_above_vx: float | None = None
    """v6: hold the nominal pose (command 0) while |twist vx| >= this (pose lane at low speed only). None = off."""

    def build(self, env: ManagerBasedRlEnv) -> UniformBasePoseCommand:
        return UniformBasePoseCommand(self, env)


class XTerraVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command + commanded-net-displacement metrics.

    Accumulates the WORLD-frame displacement the command stream asked for:
    ``expected_net_{dx,dy} += R(yaw_t) @ cmd_xy * dt`` each step (raw metres,
    unlike the normalized ``error_vel_*`` metrics); the tracking curriculum's
    traversal exam compares actual net displacement against it. Uses the
    ACTUAL yaw, so circling or spinning collapses the expected net toward
    zero. Zeroed per episode by the standard metric reset; the curriculum
    reads pre-zero values.
    """

    def __init__(self, cfg: "XTerraVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()
        # Per-step tracking-error accumulators for the speed curriculum's gate.
        # MOVING excludes standing/low-command steps so a standing leg cannot
        # deflate the promotion signal. BAND accumulators are PER AXIS: a step
        # enters axis a's band when |cmd_a| is near THAT axis's own cap, and only
        # the axis-a error component is scored. Both an error sum and a
        # COMMAND-MAGNITUDE sum are kept so the curriculum forms a pooled
        # RELATIVE error (sum|err| / sum|cmd|); an absolute threshold silently
        # tightens as the cap grows (0.35 m/s is 36% at cap 1.0, 22% at cap 1.7).
        # Divided in mdp.curriculums.speed_levels; zeroed per episode by the
        # standard metric reset (the curriculum reads pre-zero values).
        self.metrics["moving_err_sum"] = z()
        self.metrics["moving_cnt"] = z()
        # TWO bands per axis. The HIGH band feeds the promotion gate. Each band
        # carries its own error statistic and its own std coefficient (see
        # mdp.curriculums), so slow-speed tracking sets the std used for slow
        # commands instead of inheriting one fitted on 3-4 m/s behaviour.
        for _a in ("x", "y", "yaw"):
            for _b in ("band", "lo"):
                self.metrics[f"{_b}_{_a}_err"] = z()
                self.metrics[f"{_b}_{_a}_mag"] = z()
                self.metrics[f"{_b}_{_a}_cnt"] = z()
        # STRAIGHT x band: the high x band restricted to straight-line commands (|wz| <= 0.05, |vy| <= 0.15). The
        # pooled band also takes turning / strafing envs, whose forward-speed loss is legitimate (speed retention
        # >= 0.78) and inflated P2B's pooled error to 0.155-0.17 while real speed lagged the cap. Gate option
        # ``gate="straight"`` in plan_a.speed_by_tracking; always logged.
        for _k in ("err", "mag", "cnt"):
            self.metrics[f"bandst_x_{_k}"] = z()
        # PROBE lane (E2): a small fraction of envs get a command ABOVE their own
        # cap on ONE axis. They train normally but never certify (excluded from
        # every band accumulator below), so the cap is not a hard ceiling on
        # experience. Bounded by ``probe_gain``/``probe_abs``; one axis per env,
        # so probing cannot walk the box to a 3-axis corner.
        self.is_probe_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_lowspeed_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_yawlane_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_inplace_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.steps_since_resample = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        if float(getattr(cfg, "rel_probe_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if float(getattr(cfg, "rel_atcap_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Same desync: the at-cap lane rewrites vel_command_b after super()
            # seeded the root velocity from the pre-pin command.
            raise ValueError(
                "XTerraVelocityCommand: rel_atcap_envs and init_velocity_prob "
                "cannot both be enabled."
            )

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, broadcast to ``[num_envs]``.

        One ceiling for the whole fleet: the curriculum (``commands_vel``)
        widens ``cfg.ranges`` on a step schedule.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        return (
            one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _update_command(self) -> None:
        self._update_command_base()
        if self._v8_frac() > 0.0:
            self._v8_slew()
        self._v14_paycap_step()   # v14 payload cap follows the interval-redrawn payload (no-op when off)

    def _update_command_base(self) -> None:
        """Heading controller (base class), then -- when ``clamp_heading_lat_acc`` -- the same
        grip limit the direct-yaw lanes get: |wz| <= max_lat_acc / max(|vx|, 0.5). Without it the
        heading envs (30 %) could ask 2 rad/s at 6 m/s = 12 m/s^2 of sideways grip (falls at
        high lateral acceleration, ACTIVE_ISSUES Issue 7)."""
        super()._update_command()
        if not getattr(self.cfg, "clamp_heading_lat_acc", False):
            return
        ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        ceil = float(self.cfg.max_lat_acc) / self.vel_command_b[ids, 0].abs().clamp(min=0.5)
        wz = self.vel_command_b[ids, 2]
        self.vel_command_b[ids, 2] = torch.sign(wz) * torch.minimum(wz.abs(), ceil)

    def reset(self, env_ids: torch.Tensor | None = None):
        """Flags resamples made by an episode reset (the robot is standing still), for ``brake_mid_only``."""
        self._xt_in_reset = True
        try:
            return super().reset(env_ids)
        finally:
            self._xt_in_reset = False

    def _resample(self, env_ids: torch.Tensor) -> None:
        """P2-H/Scratch-6: mid_switch_frac share of new commands lasts only U(mid_switch_s),
        so command changes happen at speed (dash -> turn, turn -> stop, ...)."""
        super()._resample(env_ids)
        frac = float(getattr(self.cfg, "mid_switch_frac", 0.0) or 0.0)
        if frac <= 0.0 or len(env_ids) == 0:
            return
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = env_ids[torch.rand(env_ids.numel(), device=self.device) < frac]
        if ids.numel():
            lo, hi = getattr(self.cfg, "mid_switch_s", (3.0, 8.0))
            self.time_left[ids] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)

    # v8 (XT_V8_RAMP_FRAC > 0, training only): that share of envs OBSERVES the forward command slewed at U(2, 4) m/s^2
    # instead of stepped, so the policy copes with either, whatever the robot's controller does (xTerra owns it).
    # The lanes write the target into vel_command_b at each resample; _update_command keeps the observed value.
    def _v8_frac(self) -> float:
        return float(os.environ.get("XT_V8_RAMP_FRAC", "0") or 0)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if self._v8_frac() <= 0.0:
            return self._resample_command_all(env_ids)
        if not hasattr(self, "_v8_target"):
            z = torch.zeros(self.num_envs, device=self.device)
            self._v8_target, self._v8_obs, self._v8_a = z.clone(), z.clone(), z.clone() + 3.0
            self._v8_ramp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        shown = self.vel_command_b[env_ids, 0].clone()   # what the policy was seeing
        self._resample_command_all(env_ids)
        n = len(self._v8_target[env_ids])
        self._v8_target[env_ids] = self.vel_command_b[env_ids, 0]
        self._v8_obs[env_ids] = shown
        self._v8_ramp[env_ids] = torch.rand(n, device=self.device) < self._v8_frac()
        self._v8_a[env_ids] = 2.0 + 2.0 * torch.rand(n, device=self.device)
        self.vel_command_b[env_ids, 0] = torch.where(self._v8_ramp[env_ids], shown, self._v8_target[env_ids])

    def _v8_slew(self) -> None:
        if not hasattr(self, "_v8_target"):
            return
        target = torch.where(self.is_standing_env, torch.zeros_like(self._v8_target), self._v8_target)
        fresh = self._env.episode_length_buf <= 1
        obs = torch.where(fresh, self.robot.data.root_link_lin_vel_b[:, 0], self._v8_obs)
        step = self._v8_a * float(self._env.step_dt)
        obs = obs + torch.clamp(target - obs, -step, step)
        self._v8_obs = torch.where(self._v8_ramp, obs, target)
        self.vel_command_b[:, 0] = torch.where(self._v8_ramp, self._v8_obs, self.vel_command_b[:, 0])

    def _resample_command_all(self, env_ids: torch.Tensor) -> None:
        if hasattr(self, "steps_since_resample"):
            self.steps_since_resample[env_ids] = 0
        prev = self.vel_command_b[env_ids].clone()
        self._resample_command_lanes(env_ids)
        self._apply_flat_sprint_reserve(env_ids)
        self._apply_v5_lanes(env_ids, prev)
        if getattr(self.cfg, "clamp_heading_lat_acc", False) and env_ids.numel() > 0:
            # final grip clamp after EVERY lane (the probe lane runs after the lane clamp above)
            ids = env_ids[~self.is_heading_env[env_ids]]
            ceil = float(self.cfg.max_lat_acc) / self.vel_command_b[ids, 0].abs().clamp(min=0.5)
            wz = self.vel_command_b[ids, 2]
            self.vel_command_b[ids, 2] = torch.sign(wz) * torch.minimum(wz.abs(), ceil)
            self.vel_command_w[ids, 2] = self.vel_command_b[ids, 2]
            # strafe tapers with forward speed: full +-vy_max at standstill (the evaluator's strafe
            # tests run at vx = 0), down to vy_at_speed from |vx| >= vy_taper_vx. Keeps "6 m/s + 1.4
            # m/s sideways" out of the at-cap band the speed curriculum certifies on.
            vy_max = float(self.cfg.ranges.lin_vel_y[1])
            vy_lo = float(getattr(self.cfg, "vy_at_speed", vy_max))
            if vy_lo < vy_max:
                vx = self.vel_command_b[env_ids, 0].abs()
                frac = (vx / float(getattr(self.cfg, "vy_taper_vx", 4.0))).clamp(max=1.0)
                cap_y = vy_max - (vy_max - vy_lo) * frac
                vy = self.vel_command_b[env_ids, 1]
                self.vel_command_b[env_ids, 1] = torch.sign(vy) * torch.minimum(vy.abs(), cap_y)
                self.vel_command_w[env_ids, 1] = self.vel_command_b[env_ids, 1]
        self._apply_v5_unclamped_turns(env_ids)
        self._apply_v14_payload_cap(env_ids)

    def _v14_payload_kg(self) -> torch.Tensor:
        """Applied payload [kg] per env: the base body's live mass above its pristine (pre-DR) value, signed (same reading
        as observations.payload_system_privileged). Zeros when the base mass is not randomized per env."""
        row = getattr(self, "_v14_base_row", None)
        if row is None:
            local = list(self.robot.body_names).index("base")
            row = int(self.robot.indexing.body_ids[local])
            self._v14_base_row = row
            self._v14_base_m0 = float(self._env.sim.get_default_field("body_mass")[row])
        bm = self._env.sim.model.body_mass
        if bm.dim() < 2:
            return torch.zeros(self.num_envs, device=self.device)
        return bm[:, row] - self._v14_base_m0

    def _apply_v14_payload_cap(self, env_ids: torch.Tensor) -> None:
        """v14 payload-aware forward cap, resample side (cfg ``v14_pay_cap`` = (m0, m1, v), env XT_V14_PAY_CAP="m0:m1:v";
        docs/V14_STATE.md "v14f"). Stores the forward command every lane produced (probe / over-cap lanes included) as the
        env's SAMPLED command, then applies the cap (_v14_paycap_step, also run every control step: P2DMid re-draws the
        payload every 4-6 s as an interval event, so an env turns loaded / light mid-episode and gets min(sampled, limit) /
        its sampled command back). TRK (flat-gated cap 5.0 -> 5.5) rolled at 10 kg from it 600 while H (cap 5.0) never did:
        loaded envs stay where the stride held, light ones keep climbing (tracking to 6)."""
        pc = getattr(self.cfg, "v14_pay_cap", None)
        if not pc or env_ids.numel() == 0:
            return
        if "v14_paycap" not in self.metrics:
            z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
            self.metrics["v14_paycap"], self.metrics["v14_heavy"] = z(), z()
            self._v14_heavy_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._v14_vx_set = z()
        self._v14_vx_set[env_ids] = self.vel_command_b[env_ids, 0]
        self._v14_paycap_step(env_ids)

    def _v14_paycap_step(self, env_ids: torch.Tensor | None = None) -> None:
        """Forward command = min(sampled, limit) for envs above m0 kg (limit: the curriculum cap at m0, v from m1 kg up),
        the sampled command for light ones. Standing and world-frame envs (0 % in P2DMid) are left alone. Envs above m0
        never certify the x cap (_update_metrics), so the governor follows the light robots."""
        pc = getattr(self.cfg, "v14_pay_cap", None)
        if not pc or not hasattr(self, "_v14_vx_set"):
            return
        m0, m1, v = (float(x) for x in pc)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        pay = self._v14_payload_kg()[ids]
        frac = ((pay - m0) / max(m1 - m0, 1e-6)).clamp(0.0, 1.0)
        cap = float(self.cfg.ranges.lin_vel_x[1])
        lim = cap - frac * max(cap - v, 0.0)
        loaded = pay > m0
        sel = ~self.is_standing_env[ids]
        if hasattr(self, "is_world_env"):
            sel &= ~self.is_world_env[ids]
        vset = self._v14_vx_set[ids]
        want = torch.where(loaded, torch.minimum(vset, lim), vset)
        self.vel_command_b[ids, 0] = torch.where(sel, want, self.vel_command_b[ids, 0])
        hit = sel & loaded & (vset > lim + 1e-6)
        self.is_atcap_env[ids] = self.is_atcap_env[ids] & ~hit
        self._v14_heavy_env[ids] = loaded
        self.metrics["v14_paycap"][ids] = torch.maximum(self.metrics["v14_paycap"][ids], hit.float())
        self.metrics["v14_heavy"][ids] = torch.maximum(self.metrics["v14_heavy"][ids], loaded.float())

    def _apply_v5_unclamped_turns(self, env_ids: torch.Tensor) -> None:
        """v5 (docs/V5_PLAN.md 2.6, opt-in): a ``rel_unclamped_turn_envs`` share of forward-moving envs (vx > 1) gets a
        raw yaw command up to the full ang_vel_z range AFTER every grip clamp, so "6 m/s + 1.5 rad/s" (what a driver
        can send) is trained; the speed reward then slows the robot to its grip limit before the turn (v5.vref_wrapped)."""
        frac = float(getattr(self.cfg, "rel_unclamped_turn_envs", 0.0) or 0.0)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        sel = (torch.rand(env_ids.numel(), device=self.device) < frac) & (self.vel_command_b[env_ids, 0] > 1.0)
        sel &= ~self.is_standing_env[env_ids]
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        wmax = float(self.cfg.ranges.ang_vel_z[1])
        mag = 0.3 + torch.rand(ids.numel(), device=self.device) * max(wmax - 0.3, 0.0)
        self.vel_command_b[ids, 2] = mag * torch.where(torch.rand_like(mag) < 0.5, -1.0, 1.0)
        self.vel_command_w[ids, 2] = self.vel_command_b[ids, 2]
        self.is_heading_env[ids] = False

    def _apply_v5_lanes(self, env_ids: torch.Tensor, prev: torch.Tensor) -> None:
        """v5 (docs/V5_PLAN.md 0.1, 2.5; opt-in, defaults change nothing):
        * lateral lane (``rel_lateral_envs``): |vy| in ``lateral_range`` (random sign), vx uniform in
          [0, lateral_vx_max], |wz| <= lateral_wz_max. v4 lost sideways tracking entirely.
        * braking lane (``rel_brake_envs``): envs whose PREVIOUS command was faster than ``brake_vmin`` forward get a
          full stop (0, 0, 0): stops from speed, including from the dash ("brake well after the 100 m")."""
        n = env_ids.numel()
        if n == 0:
            return
        lat = float(getattr(self.cfg, "rel_lateral_envs", 0.0) or 0.0)
        taken = torch.zeros(n, dtype=torch.bool, device=self.device)
        if lat > 0.0:
            sel = (torch.rand(n, device=self.device) < lat) & ~self.is_standing_env[env_ids] & ~self.is_atcap_env[env_ids]
            if hasattr(self, "is_inplace_env"):   # lanes disjoint: keep the in-place yaw lane's commands (2026-11-25)
                sel &= ~self.is_inplace_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                m = ids.numel()
                lo, hi = (float(v) for v in getattr(self.cfg, "lateral_range", (0.3, 1.5)))
                vy = (lo + torch.rand(m, device=self.device) * (hi - lo)) * torch.where(
                    torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                vx = torch.rand(m, device=self.device) * float(getattr(self.cfg, "lateral_vx_max", 1.5))
                wz = (torch.rand(m, device=self.device) * 2 - 1) * float(getattr(self.cfg, "lateral_wz_max", 0.3))
                self.vel_command_b[ids, 0], self.vel_command_b[ids, 1], self.vel_command_b[ids, 2] = vx, vy, wz
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_heading_env[ids] = False
                self.is_forward_env[ids] = False
                taken |= sel
        brk = float(getattr(self.cfg, "rel_brake_envs", 0.0) or 0.0)
        # v9: brake_mid_only = never at a reset (the previous command belongs to the last episode; the robot stands)
        if brk > 0.0 and not (getattr(self.cfg, "brake_mid_only", False) and getattr(self, "_xt_in_reset", False)):
            sel = (prev[:, 0] > float(getattr(self.cfg, "brake_vmin", 3.0))) & ~taken
            sel &= torch.rand(n, device=self.device) < brk
            ids = env_ids[sel]
            if ids.numel() > 0:
                self.vel_command_b[ids] = 0.0
                self.vel_command_w[ids] = 0.0
                self.is_heading_env[ids] = False
                self.is_atcap_env[ids] = False
                self.is_standing_env[ids] = True

    def _apply_flat_sprint_reserve(self, env_ids: torch.Tensor) -> None:
        """Scratch-6: a ``rel_flat_sprint_reserve`` share of non-standing envs always gets a
        straight sprint in [max(0.8 cap, 5), cap] (ACTIVE_ISSUES Issue 2: hard-terrain stages must
        keep practising the dash). Applied AFTER every other lane so none overwrites it."""
        frac = float(getattr(self.cfg, "rel_flat_sprint_reserve", 0.0) or 0.0)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        sel = (torch.rand(env_ids.numel(), device=self.device) < frac) & ~self.is_standing_env[env_ids]
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        cap_x = self._axis_caps()[0][ids]
        vmin = torch.minimum(torch.maximum(0.8 * cap_x, torch.full_like(cap_x, 5.0)), cap_x)
        vx = vmin + torch.rand_like(cap_x) * (cap_x - vmin)
        self.vel_command_b[ids] = 0.0
        self.vel_command_b[ids, 0] = vx
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_heading_env[ids] = False
        self.is_probe_env[ids] = False

    def _resample_command_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        # Forward-lane envs are the evaluator's command (vx, 0, 0). The base class
        # draws heading envs independently, and a heading env's yaw command is
        # overwritten every step by the heading controller, so half the forward
        # lane was really "turn toward a random heading".
        if getattr(self.cfg, "forward_no_heading", False):
            self.is_heading_env[env_ids] &= ~self.is_forward_env[env_ids]
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- log-uniform forward speed (Branch C2) ----
        # Uniform sampling thins the slow band as the cap grows. A share of the FORWARD
        # (vx > 0) non-standing envs re-draw |vx| log-uniformly in [log_speed_min, cap], so
        # 0.2-2 m/s is covered as densely as 3-6. Reverse envs are left alone.
        # Runs BEFORE the yaw lane so the lateral-acceleration cap sees the final vx.
        if getattr(self.cfg, "log_uniform_speed", False):
            frac_log = float(getattr(self.cfg, "log_uniform_frac", 0.5))
            vx_now = self.vel_command_b[env_ids, 0]
            sel_log = (
                (vx_now > 0.0)
                & ~self.is_standing_env[env_ids]
                & (torch.rand(n, device=self.device) < frac_log)
            )
            ids_log = env_ids[sel_log]
            if ids_log.numel() > 0:
                vmin = float(getattr(self.cfg, "log_speed_min", 0.2))
                cap_i = caps[0][ids_log].clamp(min=vmin * 1.01)
                u = torch.rand(ids_log.numel(), device=self.device)
                vx_new = vmin * torch.pow(cap_i / vmin, u)  # log-uniform on [vmin, cap_i]
                self.vel_command_b[ids_log, 0] = vx_new
                self.vel_command_w[ids_log, 0] = vx_new

        # ---- forward yaw lane (Branch C) ----
        # Direct yaw for forward-lane envs, no heading takeover. The |wz| ceiling
        # max_lat_acc / vx is re-applied after the at-cap lane (which rewrites vx).
        self.is_yawlane_env[env_ids] = False
        yaw_fwd_rng = getattr(self.cfg, "yaw_in_forward_range", None)
        if yaw_fwd_rng is not None:
            fwd_sel = self.is_forward_env[env_ids] & ~self.is_standing_env[env_ids]
            frac = float(getattr(self.cfg, "yaw_in_forward_frac", 1.0))
            fwd_sel &= torch.rand(env_ids.numel(), device=self.device) < frac
            fwd_ids = env_ids[fwd_sel]
            if fwd_ids.numel() > 0:
                self.is_heading_env[fwd_ids] = False
                lo, hi = float(yaw_fwd_rng[0]), float(yaw_fwd_rng[1])
                r_yaw = lo + torch.rand(fwd_ids.numel(), device=self.device) * (hi - lo)
                sign = torch.where(torch.rand_like(r_yaw) < 0.5, -1.0, 1.0)
                self.vel_command_b[fwd_ids, 2] = r_yaw * sign
                self.vel_command_w[fwd_ids, 2] = self.vel_command_b[fwd_ids, 2]
                self.is_yawlane_env[fwd_ids] = True

        # ---- at-cap lane ----
        # Uniform sampling on (-x_reverse_abs, +cap_x) barely reaches the forward
        # edge the promotion gate certifies: at cap 5 with reverse 2 only ~7% of
        # samples land above 0.9*cap. This lane pins a fixed share of
        # non-standing envs to +cap_x each resample. Forward x only (the reverse
        # edge is fixed at -x_reverse_abs and does not ramp); y and yaw keep
        # their sampled values. These envs DO certify (unlike probe envs): they
        # sit inside the high band. ``atcap_band_frac`` widens the lane from the
        # cap point to uniform on [(1-f)*cap_x, cap_x] so the policy cannot learn
        # a point solution with a hole just beneath it; f=0 pins the cap exactly.
        self.is_atcap_env[env_ids] = False
        cap_frac = float(getattr(self.cfg, "rel_atcap_envs", 0.0))
        if cap_frac > 0.0:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                cap_ids = caps[0][ids]
                band = float(getattr(self.cfg, "atcap_band_frac", 0.0))
                if band > 0.0:
                    u = torch.rand_like(cap_ids)
                    self.vel_command_b[ids, 0] = cap_ids * (1.0 - band * u)
                else:
                    self.vel_command_b[ids, 0] = cap_ids
                # v4 (opt-in; defaults change nothing): the dash itself. A share of at-cap envs becomes a straight
                # sprint (vy = wz = 0, no heading takeover); the rest keep their lateral draw but have |wz| capped to
                # pilot-size corrections. Chain E measured only 12 % of at-cap steps straight.
                st_frac = float(getattr(self.cfg, "atcap_straight_frac", 0.0) or 0.0)
                if st_frac > 0.0:
                    straight = torch.rand(ids.numel(), device=self.device) < st_frac
                    sid = ids[straight]
                    self.vel_command_b[sid, 1:] = 0.0
                    self.is_heading_env[sid] = False
                    # they ARE the evaluator's (vx, 0, 0) command: flag them so the forward-lane drift terms
                    # (yaw_rate_straight, yaw_drift_window) act on them
                    self.is_forward_env[sid] = True
                yaw_max = getattr(self.cfg, "atcap_yaw_max", None)
                if yaw_max is not None:
                    wz = self.vel_command_b[ids, 2]
                    if getattr(self.cfg, "atcap_yaw_logu", False):
                        # v5 2026-11-25: log-uniform |wz| in [0.03, yaw_max] on the non-straight envs (sign kept). The clip
                        # put ~85 % of them at exactly +-yaw_max (base wz uniform +-2), so the small top-speed corrections the
                        # benchmark steers with (0.1 / 0.2 rad/s) were almost never trained
                        ns = wz.abs() > 1e-6
                        lo = min(0.03, float(yaw_max))
                        mag = lo * torch.pow(torch.tensor(float(yaw_max) / lo, device=self.device), torch.rand_like(wz))
                        self.vel_command_b[ids, 2] = torch.where(ns, torch.sign(wz) * mag, wz)
                    else:
                        self.vel_command_b[ids, 2] = torch.sign(wz) * torch.minimum(wz.abs(), torch.full_like(wz, float(yaw_max)))
                    self.is_heading_env[ids] = False
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_atcap_env[ids] = True

        # ---- low-speed lane ----
        # Commands are uniform on [-cap, cap], so the slow band THINS OUT as the
        # curriculum widens: |cmd_x| < 0.5 is 50% of samples at cap 1.0, 12% at
        # cap 4.1, 5.7% at cap 7. This lane holds a fixed share of envs in the
        # slow band regardless of cap, rescaling the xy MAGNITUDE only (direction
        # preserved), so the forward-only and heading lanes keep their contracts.
        self.is_lowspeed_env[env_ids] = False
        lo_frac = float(getattr(self.cfg, "rel_lowspeed_envs", 0.0))
        if lo_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= lo_frac) & ~self.is_standing_env[
                env_ids
            ]
            sel &= ~self.is_atcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        # ---- speed-scaled yaw ceiling for the forward yaw lane ----
        # |wz| <= max_lat_acc / max(|vx|, 0.5): a_lat = v * wz stays feasible at sprint speed
        # (at-cap envs had their vx rewritten above, so this must run after that lane).
        # Applies to every env whose yaw is a direct command (not heading-controlled).
        yl = env_ids[~self.is_heading_env[env_ids]]
        if yl.numel() > 0:
            max_acc = float(getattr(self.cfg, "max_lat_acc", 3.0))
            ceil = max_acc / self.vel_command_b[yl, 0].abs().clamp(min=0.5)
            wz = self.vel_command_b[yl, 2]
            wz = torch.sign(wz) * torch.minimum(wz.abs(), ceil)
            self.vel_command_b[yl, 2] = wz
            self.vel_command_w[yl, 2] = wz

        # ---- in-place / crawl yaw lane (Branch C2: kills the 0 m/s yaw deadband) ----
        # Envs here get a DIRECT yaw command (log-uniform |wz|, small values included) with
        # vx, vy forced to 0 (in place) or to a crawl, so the policy is trained on exactly the
        # "turn on the spot / turn while barely moving" commands a joystick produces.
        # Excludes forward-only, at-cap and low-speed lanes (lanes stay disjoint).
        self.is_inplace_env[env_ids] = False
        ip_frac = float(getattr(self.cfg, "rel_yaw_in_place_envs", 0.0))
        if ip_frac > 0.0:
            sel_ip = (
                (torch.rand(n, device=self.device) < ip_frac)
                & ~self.is_forward_env[env_ids]
                & ~self.is_atcap_env[env_ids]
                & ~self.is_lowspeed_env[env_ids]
            )
            ids_ip = env_ids[sel_ip]
            if ids_ip.numel() > 0:
                m = ids_ip.numel()
                lo_w, hi_w = (float(v) for v in getattr(self.cfg, "yaw_in_place_range", (0.03, 1.5)))
                lo_w = max(lo_w, 1e-3)
                wz_mag = lo_w * torch.pow(torch.tensor(hi_w / lo_w, device=self.device),
                                          torch.rand(m, device=self.device))
                sgn = torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                crawl = torch.rand(m, device=self.device) < float(getattr(self.cfg, "yaw_in_place_crawl_frac", 0.3))
                vcr = 0.1 * torch.pow(torch.tensor(10.0, device=self.device), torch.rand(m, device=self.device))  # 0.1-1.0
                self.vel_command_b[ids_ip, 0] = torch.where(crawl, vcr, torch.zeros_like(vcr))
                self.vel_command_b[ids_ip, 1] = 0.0
                self.vel_command_b[ids_ip, 2] = wz_mag * sgn
                self.vel_command_w[ids_ip] = self.vel_command_b[ids_ip]
                self.is_heading_env[ids_ip] = False
                self.is_standing_env[ids_ip] = False   # a commanded turn is not "standing"
                self.is_inplace_env[ids_ip] = True

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_probe_envs", 0.0))
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
        sel &= ~self.is_inplace_env[env_ids]
        axis = torch.randint(0, 3, (n,), device=self.device)
        # Forward-only envs zero y and yaw, so only an x probe survives them.
        sel &= ~(self.is_forward_env[env_ids] & (axis != 0))
        # Heading envs' yaw command is overwritten every step by the heading
        # controller, so a yaw probe there is discarded.
        sel &= ~(self.is_heading_env[env_ids] & (axis == 2))
        ids, ax = env_ids[sel], axis[sel]
        if ids.numel() == 0:
            return
        cap_sel = torch.stack([c[ids] for c in caps], dim=1).gather(
            1, ax.unsqueeze(1)
        ).squeeze(1)
        hi = torch.minimum(
            float(self.cfg.probe_gain) * cap_sel, cap_sel + float(self.cfg.probe_abs)
        )
        lo = torch.minimum(cap_sel, hi)
        mag = lo + torch.rand_like(lo) * (hi - lo)
        # v6 (docs/V5_ISSUES.md A4 / N4): a share of the forward probes is commanded anywhere up to the deploy maximum.
        # Above the trained range A froze; the speed terms judge these against the stage's reachable speed
        # (v5._vref overcap_margin = probe_abs), i.e. an over-cap command means "your fastest".
        oc = float(getattr(self.cfg, "overcap_frac", 0.0) or 0.0)
        vmax = getattr(self.cfg, "overcap_vx_max", None)
        if oc > 0.0 and vmax is not None:
            sel_oc = (ax == 0) & (torch.rand_like(mag) < oc) & (float(vmax) > hi)
            if bool(sel_oc.any()):
                top = torch.full_like(hi, float(vmax))
                mag = torch.where(sel_oc, hi + torch.rand_like(hi) * (top - hi), mag)
        # keep the forward lane's positive-x contract
        # x probes stay FORWARD: a reverse probe at ~-1.15*cap (-7 m/s at cap 6) is not a real command
        neg = (torch.rand_like(mag) < 0.5) & (ax != 0)
        mag = torch.where(neg, -mag, mag)
        self.vel_command_b[ids] = self.vel_command_b[ids].scatter(
            1, ax.unsqueeze(1), mag.unsqueeze(1)
        )
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = ax

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.steps_since_resample += 1
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * vx - s * vy) * dt
        self.metrics["expected_net_dy"] += (s * vx + c * vy) * dt
        # moving-only 2-D error (fleet health signal, not a gate)
        v_xy = self.robot.data.root_link_lin_vel_b[:, :2]
        cmd_xy = self.vel_command_b[:, :2]
        err = torch.norm(cmd_xy - v_xy, dim=1)
        moving = torch.norm(cmd_xy, dim=1) > 0.1
        zero = torch.zeros_like(err)
        self.metrics["moving_err_sum"] += torch.where(moving, err, zero)
        self.metrics["moving_cnt"] += moving.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        certifies = ~self.is_probe_env
        heavy = getattr(self, "_v14_heavy_env", None)   # v14 payload cap: the x cap is certified by the light envs only
        for name, cmd_a, v_a, cap_a, ok in (
            ("x", self.vel_command_b[:, 0], v_xy[:, 0], cap_x, certifies if heavy is None else certifies & ~heavy),
            ("y", self.vel_command_b[:, 1], v_xy[:, 1], cap_y, certifies),
            (
                "yaw",
                self.vel_command_b[:, 2],
                self.robot.data.root_link_ang_vel_b[:, 2],
                cap_yaw,
                # DIRECT-yaw envs only: a heading-controlled env's yaw command is
                # a closed-loop chase of a decaying heading error and enters the
                # yaw band only during the swing transient. Mixing it in pinned
                # rel_err_ema_yaw at 0.365, never near the 0.25 bar, freezing
                # cap_yaw at its floor.
                certifies & ~self.is_heading_env,
            ),
        ):
            err_a = (cmd_a - v_a).abs()
            mag_a = cmd_a.abs()
            # High-band threshold: 0.75*cap, floored at 0.5 so relative error
            # stays meaningful, CAPPED at 0.9*cap so the band stays reachable.
            # Without the ceiling an axis with cap <= 0.5 (e.g. cap_y at its 0.5
            # floor) has a threshold at or above its own cap: the band is never
            # entered, band_exposure pins at 0, and the cap never takes its exam.
            thr_a = torch.minimum(
                torch.clamp(0.75 * cap_a, min=0.5), 0.9 * cap_a
            )
            # Exclude startup acceleration transient (e.g. first 3s / 150 steps at 50 Hz)
            # from both episode reset and command resample, so curriculum scores genuine steady-state.
            steady = (self._env.episode_length_buf >= self.cfg.transient_steps) & (
                self.steps_since_resample >= self.cfg.transient_steps
            )
            if name == "x" and getattr(self.cfg, "band_steady_vref", False):
                vref = getattr(self._env, "_xt_v5_vref", None)
                if vref is not None and vref.shape == cmd_a.shape:
                    steady = steady & ((vref - cmd_a).abs() <= 0.05 * mag_a + 0.05)
            hi = (mag_a > thr_a) & ok & steady
            fs = getattr(self.cfg, "band_flat_sensor", None)   # v12 flat gate: score the x cap on flat ground only
            if name == "x" and fs and fs in self._env.scene.sensors:
                from xterra_loco.mjlab.tasks.velocity.mdp.scratch6 import terrain_flat
                hi = hi & (terrain_flat(self._env, fs, 0.03).squeeze(-1) > 0.5)
            # LOW band: slow but genuinely moving. The floor keeps out near-zero
            # commands; the ceiling keeps it disjoint from the high band at any cap.
            lo = (
                (mag_a > self.cfg.low_band_floor)
                & (mag_a < self.cfg.low_band_ceil)
                & ok
            )
            for tag, sel in (("band", hi), ("lo", lo)):
                self.metrics[f"{tag}_{name}_err"] += torch.where(sel, err_a, zero)
                self.metrics[f"{tag}_{name}_mag"] += torch.where(sel, mag_a, zero)
                self.metrics[f"{tag}_{name}_cnt"] += sel.float()
            if name == "x":
                st = hi & (self.vel_command_b[:, 2].abs() <= 0.05) & (self.vel_command_b[:, 1].abs() <= 0.15)
                self.metrics["bandst_x_err"] += torch.where(st, err_a, zero)
                self.metrics["bandst_x_mag"] += torch.where(st, mag_a, zero)
                self.metrics["bandst_x_cnt"] += st.float()


@dataclass(kw_only=True)
class XTerraVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` bound to :class:`XTerraVelocityCommand`."""

    transient_steps: int = 0
    """Number of simulation steps after reset during which startup acceleration
    tracking error is discarded from curriculum band accumulation (0 = disabled)."""
    v14_pay_cap: tuple[float, float, float] | None = None
    """v14 payload-aware forward cap (m0 kg, m1 kg, v m/s): above m0 kg of payload the forward command is capped,
    linearly from the curriculum cap at m0 to v at m1 and up; those envs never certify the x cap. None = off."""
    forward_no_heading: bool = False
    """Exclude forward-lane envs (vx > 0, vy = wz = 0) from heading control, so
    their yaw command stays exactly 0 like the evaluator's."""
    yaw_in_forward_frac: float = 1.0
    """Fraction of forward-lane envs that receive a yaw command from ``yaw_in_forward_range``."""
    yaw_in_forward_range: tuple[float, float] | None = None
    """Direct |wz| range [rad/s] sampled in the forward lane without heading control (Branch C)."""
    max_lat_acc: float = 3.0
    clamp_heading_lat_acc: bool = False
    vy_at_speed: float = 1.0e9
    """Scratch-6: |vy| ceiling at |vx| >= vy_taper_vx (linear taper from ranges.lin_vel_y at vx 0)."""
    vy_taper_vx: float = 4.0
    """Also clamp heading-controller yaw to max_lat_acc / |vx| (Scratch-6; off for older tasks)."""
    """Maximum lateral acceleration [m/s^2] to clamp forward-lane yaw: |wz| <= max_lat_acc / vx."""
    rel_yaw_in_place_envs: float = 0.0
    """Fraction of envs given direct in-place/low-speed yaw commands without heading takeover."""
    yaw_in_place_range: tuple[float, float] = (0.03, 1.5)
    """Direct in-place yaw |wz| range [rad/s], sampled log-uniformly."""
    yaw_in_place_crawl_frac: float = 0.3
    """Share of in-place-lane envs that also crawl forward (0.1-1.0 m/s) instead of vx=0."""
    log_uniform_frac: float = 0.5
    """Share of forward non-standing envs whose |vx| is re-drawn log-uniformly."""
    log_uniform_speed: bool = False
    """Enable log-uniform speed magnitude sampling for better coverage."""
    log_speed_min: float = 0.2
    """Minimum positive speed for log-uniform sampling."""
    rel_probe_envs: float = 0.0
    """Fraction of non-standing envs commanded ABOVE their cap on one axis.

    Probe envs train but never certify (excluded from every band accumulator).
    0.0 disables the lane.
    """
    probe_gain: float = 1.2
    """Multiplicative reach of a probe command over the env's own cap."""
    probe_abs: float = 0.5
    """Absolute reach (m/s or rad/s) of a probe over the cap. The tighter of
    ``probe_gain*cap`` and ``cap+probe_abs`` wins, and the axis max clips both."""
    overcap_frac: float = 0.0
    """v6: share of FORWARD probes commanded U(probe top, overcap_vx_max) ("your fastest"; never certify). 0 = off."""
    overcap_vx_max: float | None = None
    """v6: top of the over-cap forward commands (the deploy maximum)."""
    band_steady_vref: bool = False
    """v6 (3h PA3 / N17): the x high band certifies only once the launch reference (v5._vref) has reached the command
    (|vref - cmd| <= 5 % + 0.05), so launches after resets do not count as tracking error."""

    rel_atcap_envs: float = 0.0
    """Fraction of non-standing envs pinned to the TOP of the forward envelope
    each resample — ``+cap_x``, or the top ``atcap_band_frac`` slice of it.

    x only (the reverse edge does not ramp); y and yaw keep their sampled
    values. Unlike the probe lane these envs DO certify. 0.0 disables the lane."""
    atcap_band_frac: float = 0.0
    """Width of the at-cap lane as a FRACTION of ``cap_x``, sampled uniformly on
    ``[(1 - f) * cap_x, cap_x]``. 0.0 pins every lane env to the cap exactly.

    Every lane env still certifies at every ``f``: the band floor
    ``(1-f)*cap_x`` stays inside the high band ``|cmd_x| > max(0.75*cap_x, 0.5)``
    for any ``f <= 0.25``."""

    rel_lowspeed_envs: float = 0.0
    """Fraction of non-standing envs held in the SLOW band regardless of cap
    (the band thins out as the envelope widens). 0.0 disables the lane."""
    lowspeed_range: tuple[float, float] = (0.15, 0.5)
    """Commanded ``||cmd_xy||`` range for the low-speed lane (m/s)."""
    low_band_floor: float = 0.15
    """Lower edge of the LOW measurement band (below this a relative error is
    meaningless)."""
    low_band_ceil: float = 0.5
    """Upper edge of the LOW band [m/s] -- ABSOLUTE, not a fraction of the cap.
    Disjoint from the high band at every cap because that band carries its own
    0.5 absolute floor (``max(0.75*cap, 0.5)``)."""

    rel_lateral_envs: float = 0.0
    """v5 lateral lane share (see _apply_v5_lanes); lateral_range |vy|, lateral_vx_max, lateral_wz_max."""
    lateral_range: tuple[float, float] = (0.3, 1.5)
    lateral_vx_max: float = 1.5
    lateral_wz_max: float = 0.3
    rel_unclamped_turn_envs: float = 0.0
    """v5: share of forward envs given a raw (grip-unclamped) yaw command; see _apply_v5_unclamped_turns."""
    rel_brake_envs: float = 0.0
    """v5 braking lane: share of envs whose previous forward command exceeded brake_vmin that get a full stop."""
    brake_vmin: float = 3.0
    brake_mid_only: bool = False
    """Apply the braking lane to mid-episode resamples only (mid_switch_frac supplies them)."""
    mid_switch_frac: float = 0.0
    """Share of commands that are replaced after U(mid_switch_s) s instead of lasting the
    resampling time, so command changes happen at speed."""
    mid_switch_s: tuple[float, float] = (3.0, 8.0)
    rel_flat_sprint_reserve: float = 0.0
    """Share of envs pinned to straight forward sprints (preventing curriculum collapse in late stages)."""
    atcap_straight_frac: float = 0.0
    """v4: share of at-cap-lane envs given a straight sprint (vy = wz = 0, not heading-controlled). 0 = off."""
    atcap_yaw_max: float | None = None
    atcap_yaw_logu: bool = False
    """v5: draw the at-cap lane's |wz| log-uniform in [0.03, atcap_yaw_max] instead of clipping (which piles at the cap)."""
    """v4: |wz| cap [rad/s] for the remaining at-cap-lane envs (pilot-size corrections; not heading-controlled). None = off."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


def upgrade_twist_command_cfg(env_cfg) -> None:
    """Swap an inherited ``UniformVelocityCommandCfg`` twist term for the XTerra
    subclass IN PLACE, preserving every configured field. The subclass's own
    fields (the probe lane) keep their defaults. Idempotent."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    if isinstance(old, XTerraVelocityCommandCfg):
        return
    env_cfg.commands["twist"] = XTerraVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}
    )
