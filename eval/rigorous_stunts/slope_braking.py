"""Stationary slope holding with zero velocity command throughout."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .slope_stop_restart import StopRestartSpec, StopRestartMonitor
from .steep_ramps import RampSpec


@dataclass(frozen=True)
class SlopeBrakingSpec(StopRestartSpec):
    speed_mps: float = 0.
    hold_s: float = 3.
    duration_s: float = 25.
    observation_s: float = 6.
    stable_tilt_deg: float = 20.

    def __post_init__(self):
        if self.speed_mps != 0 or self.direction not in ('up', 'down') or not 0 < self.angle_deg < 75:
            raise ValueError('stationary slope test requires zero command and a valid slope')
        if any(not math.isfinite(v) or v <= 0 for v in (self.hold_s, self.duration_s, self.sim_dt, self.stop_speed_threshold_mps)):
            raise ValueError('timing and stop threshold must be positive')
        if not math.isfinite(self.observation_s) or self.observation_s < self.hold_s:
            raise ValueError('observation must allow the full stable hold')
        if not math.isfinite(self.stable_tilt_deg) or not 0 < self.stable_tilt_deg < 60:
            raise ValueError('invalid stable tilt')

    @property
    def rid(self):
        return f'slope_braking_{self.angle_deg:g}deg_{self.direction}_stationary_s{self.seed}'

    def ramp(self):
        # Preserve the existing six-metre slope geometry.
        return RampSpec(angle_deg=self.angle_deg, direction=self.direction,
            speed_mps=6.5, slope_length_m=6., duration_s=self.duration_s,
            sim_dt=self.sim_dt, seed=self.seed)


class SlopeBrakingMonitor(StopRestartMonitor):
    def __init__(self, context, spec, out):
        super().__init__(context, spec, out)
        self.stable_since = None
        self.stable_duration = 0.
        self.stop_x = None
        self.max_stop_drift = 0.

    def command(self, cmd, t):
        x = float(self.c.data.xpos[self.base, 0])
        r = self.s.ramp()
        if self.stop_t is None:
            self.stop_t, self.stop_x, self.phase = t, x, 'braking'
            self.events.append(dict(event='STOP_COMMAND', t_s=t, x_m=x))
        cmd[:] = [0., 0., 0.]

    def sample(self):
        ended = super().sample()
        if self.stop_t is None:
            return ended
        d = self.c.data
        t = float(d.time)
        x = float(d.xpos[self.base, 0])
        r = self.s.ramp()
        self.max_stop_drift = max(self.max_stop_drift, abs(x-self.stop_x))
        # Physical, force-bearing wheel contacts on the incline itself.
        supported = set()
        import mujoco
        for i in range(d.ncon):
            q = d.contact[i]
            if q.efc_address < 0:
                continue
            a, b = int(q.geom1), int(q.geom2)
            if self.ramp not in (a, b):
                continue
            wheel = b if a == self.ramp else a
            if wheel in self.wheels:
                mujoco.mj_contactForce(self.c.model, d, i, self.force)
                if abs(self.force[0]) > 1e-6:
                    supported.add(wheel)
        from .steep_ramps import relative_attitude
        tilt = relative_attitude(d.xmat[self.base].reshape(3,3), r.surface(x)[1])
        speed = float(np.linalg.norm(d.qvel[self.c.base_dof_adr:self.c.base_dof_adr+2]))
        stable = (r.runup_m < x < r.end_x and len(supported) >= 2 and
            speed <= self.s.stop_speed_threshold_mps and tilt <= self.s.stable_tilt_deg)
        if stable and self.stable_since is None:
            self.stable_since = t
        if not stable:
            self.stable_since = None
        self.stable_duration = 0. if self.stable_since is None else t-self.stable_since
        return ended or t-self.stop_t >= self.s.observation_s

    def result(self):
        r = super().result()
        observed = self.stop_t is not None and float(self.c.data.time)-self.stop_t >= self.s.observation_s-1e-6
        passed = observed and self.stable_duration >= self.s.hold_s and not self.failure and not self.self_steps
        reason = self.failure or ('Stable stop maintained on incline' if passed else
            'Stop command not reached' if self.stop_t is None else
            'Observation ended early' if not observed else 'Continuous stable hold on incline not achieved')
        r.update(status=self.failure or ('PASS' if passed else 'INCOMPLETE'), spec=asdict(self.s),
            hold_passed=passed, stable_hold_s=self.stable_duration,
            braking_observation_complete=observed, max_stop_drift_m=self.max_stop_drift,
            reason=reason, restart_s=None, restart_completed=False)
        return r
