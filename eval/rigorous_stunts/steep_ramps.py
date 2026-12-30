"""Exact planar ramp geometry and independent, terrain-relative evaluation."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XMLS = ROOT / 'xterra_loco/mjlab/assets/dhav1w/xmls'


@dataclass(frozen=True)
class RampSpec:
    angle_deg: float = 15.
    direction: str = 'up'
    speed_mps: float = 6.5
    runup_m: float = 10.
    slope_length_m: float = 6.
    runout_m: float = 8.
    width_m: float = 6.
    friction: float = .8
    duration_s: float = 15.
    seed: int = 0
    sim_dt: float = .0005

    def __post_init__(self):
        if self.direction not in ('up', 'down'):
            raise ValueError('direction must be up or down')
        for name, value in asdict(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
        if not 0 < self.angle_deg < 75:
            raise ValueError('angle must be in (0,75) degrees')
        if min(self.speed_mps, self.runup_m, self.slope_length_m, self.runout_m,
               self.width_m, self.friction, self.duration_s, self.sim_dt) <= 0:
            raise ValueError('dimensions, speed, friction and timing must be positive')
        if self.runup_m < 2 or self.runout_m < 4 or self.width_m < 2:
            raise ValueError('need runup >= 2 m, runout >= 4 m, width >= 2 m')

    @property
    def signed_angle(self):
        return math.radians(self.angle_deg) * (1 if self.direction == 'up' else -1)

    @property
    def rise(self):
        return self.slope_length_m * math.sin(math.radians(self.angle_deg))

    @property
    def start_height(self):
        return 0. if self.direction == 'up' else self.rise

    @property
    def end_x(self):
        return self.runup_m + self.slope_length_m * math.cos(math.radians(self.angle_deg))

    @property
    def end_height(self):
        return self.rise if self.direction == 'up' else 0.

    @property
    def rid(self):
        return f'ramp_{self.angle_deg:g}deg_{self.direction}_s{self.seed}'

    def surface(self, x):
        """(surface height, signed tangent angle), both in world coordinates."""
        if x < self.runup_m:
            return self.start_height, 0.
        if x > self.end_x:
            return self.end_height, 0.
        return self.start_height + (x-self.runup_m)*math.tan(self.signed_angle), self.signed_angle


def relative_attitude(rotation, slope):
    """Body attitude in the uphill/downhill surface frame; no world-pitch fall test."""
    c, s = math.cos(slope), math.sin(slope)
    terrain = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
    local = terrain.T @ np.asarray(rotation).reshape(3, 3)
    tilt = math.acos(float(np.clip(local[2, 2], -1., 1.)))
    return math.degrees(tilt)


def scene_xml(spec: RampSpec):
    """Convex solid wedge + two horizontal decks; no hidden floor under the slope."""
    import sys
    if str(ROOT/'scripts') not in sys.path:
        sys.path.insert(0, str(ROOT/'scripts'))
    from _scene_builder import _scene_header, _SCENE_LIGHT
    x0, x1, z0, z1 = spec.runup_m, spec.end_x, spec.start_height, spec.end_height
    w, bottom = spec.width_m/2, -.5
    vertices = [(x, y, z) for x, z in ((x0,z0),(x1,z1),(x0,bottom),(x1,bottom)) for y in (-w,w)]
    vertex = ' '.join(f'{v:.12g}' for point in vertices for v in point)
    # Priority 2 makes the configured friction win over wheel priority 1.
    material = f'friction="{spec.friction} 0.02 0.01" priority="2" condim="6" contype="1" conaffinity="1"'
    return (_scene_header(f'regrous_{spec.rid}') +
        f'<asset><mesh name="ramp_mesh" vertex="{vertex}"/></asset>\n'
        '<worldbody>\n'+_SCENE_LIGHT+
        f'<geom name="approach" type="box" pos="{(x0-8)/2} 0 {z0-.25}" '
        f'size="{(x0+8)/2} {w} .25" rgba="0.25 0.35 0.4 1" {material}/>'
        f'<geom name="steep_ramp" type="mesh" mesh="ramp_mesh" rgba="0.7 0.43 0.16 1" {material}/>'
        f'<geom name="exit_deck" type="box" pos="{x1+spec.runout_m/2} 0 {z1-.25}" '
        f'size="{spec.runout_m/2} {w} .25" rgba="0.25 0.45 0.35 1" {material}/>'
        # A non-colliding finish stripe, three metres after the ramp.
        f'<geom name="finish_marker" type="box" pos="{x1+3} 0 {z1+.002}" size=".035 {w} .001" '
        'rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>'
        '</worldbody></mujoco>\n')


def ensure_scene(spec):
    xml = scene_xml(spec)
    digest = hashlib.sha256(xml.encode()).hexdigest()[:12]
    path = XMLS/f'scene_regrous_{spec.rid}_{digest}.xml'
    if not path.exists():
        # Each case writes a different content-addressed file; no shared mutable scene.
        path.write_text(xml, encoding='utf-8')
    return path


class RampMonitor:
    """Read-only observer. Contact/failure checks every sim step, trace at 50 Hz."""
    def __init__(self, context, spec, out):
        import mujoco
        self.ctx, self.spec, self.out = context, spec, Path(out)
        self.base = context.base_id
        m = context.model
        self.robot = m.geom_bodyid != 0
        self.wheel_gids = {m.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
        self.ramp_gid = m.geom('steep_ramp').id
        self.names = [mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g) for g in range(m.ngeom)]
        self.rows, self.events, self.pairs = [], [], {}
        self.failure, self.first_failure_t = None, None
        self.entered_t = self.cleared_t = self.completed_t = None
        self.tip_since = self.body_since = None
        self.next_trace = 0.
        self.max_x = self.max_tilt = self.max_world_pitch = self.max_contact_force = 0.
        self.self_steps = self.contact_steps = self.steps = 0
        self.entry_speed = None
        self.max_leg_ratio = 0.
        self._force = np.zeros(6)

    def event(self, name, **values):
        self.events.append(dict(t_s=float(self.ctx.data.time), event=name, **values))

    def fail(self, reason):
        if self.failure is None:
            self.failure, self.first_failure_t = reason, float(self.ctx.data.time)
            self.event(reason)

    def sample(self):
        import mujoco
        c, sp = self.ctx, self.spec
        m, d = c.model, c.data
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or (self.rows and d.time < self.rows[-1]['t_s']):
            self.fail('NUMERICAL_ERROR')
            return True
        t = float(d.time)
        x,y,z = map(float,d.xpos[self.base])
        height, slope = sp.surface(x)
        rotation = d.xmat[self.base].reshape(3,3)
        tilt = relative_attitude(rotation,slope)
        world_pitch = math.degrees(math.asin(float(np.clip(-rotation[2,0],-1.,1.))))
        speed = float(d.qvel[c.base_dof_adr])
        contacted, ramp_contact, body_contact, self_contact = set(), False, False, False
        for i in range(d.ncon):
            contact = d.contact[i]
            a,b = int(contact.geom1),int(contact.geom2)
            # Contacts with no active constraint are not treated as physical impacts.
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(m,d,i,self._force)
            normal = abs(float(self._force[0]))
            if normal <= 1e-6:
                continue
            self.max_contact_force = max(self.max_contact_force,normal)
            if self.robot[a] and self.robot[b]:
                self_contact = True
                pair = ' | '.join(sorted((self.names[a],self.names[b])))
                self.pairs[pair] = self.pairs.get(pair,0)+1
            elif bool(self.robot[a]) != bool(self.robot[b]):
                robot_g = a if self.robot[a] else b
                ground_g = b if self.robot[a] else a
                if robot_g in self.wheel_gids:
                    contacted.add(robot_g)
                    ramp_contact |= ground_g == self.ramp_gid
                if m.geom_bodyid[robot_g] == self.base:
                    body_contact = True
        self.steps += 1
        self.self_steps += int(self_contact)
        self.contact_steps += int(body_contact)
        if self_contact and not self.pairs.get('_event_logged'):
            self.event('FIRST_SELF_CONTACT')
            self.pairs['_event_logged'] = 1
        if ramp_contact and self.entered_t is None:
            self.entered_t, self.entry_speed = t, speed
            self.event('ENTERED_RAMP', actual_world_vx_mps=speed)
        wheel_x = [float(d.geom_xpos[g,0]) for g in self.wheel_gids]
        if self.entered_t is not None and min(wheel_x) > sp.end_x+.1 and self.cleared_t is None:
            self.cleared_t=t
            self.event('ALL_WHEELS_CLEARED_RAMP')
        self.max_x, self.max_tilt = max(self.max_x,x), max(self.max_tilt,tilt)
        self.max_world_pitch = max(self.max_world_pitch,abs(world_pitch))
        self.tip_since = (t if self.tip_since is None else self.tip_since) if tilt > 60. else None
        self.body_since = (t if self.body_since is None else self.body_since) if body_contact else None
        if self.tip_since is not None and t-self.tip_since >= .2:
            self.fail('FALL_TERRAIN_RELATIVE')
        if self.body_since is not None and t-self.body_since >= .05:
            self.fail('TRUNK_GROUND_CONTACT')
        if abs(y) > sp.width_m/2-.25 or x < -4:
            self.fail('LEFT_COURSE')
        if z < height-.05:
            self.fail('BASE_BELOW_SURFACE')
        dq=np.asarray(d.qvel[c.dof_idx])
        leg = np.asarray([i%4!=3 for i in range(16)])
        no_load = c.actuator.v_nl_net
        leg_speed_ratio = float(np.max(np.abs(dq[leg])/no_load[leg]))
        self.max_leg_ratio=max(self.max_leg_ratio,leg_speed_ratio)
        if t+1e-8 >= self.next_trace:
            self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,world_vx_mps=speed,
                surface_z_m=height,surface_angle_deg=math.degrees(slope),
                relative_tilt_deg=tilt,world_pitch_deg=world_pitch,
                wheel_contacts=len(contacted),ramp_contact=int(ramp_contact),
                trunk_contact=int(body_contact),self_contact=int(self_contact),
                leg_no_load_ratio=leg_speed_ratio))
            self.next_trace=t+.02
        if self.cleared_t is not None and x > sp.end_x+3 and len(contacted)>=2 and tilt < 30 and self.failure is None:
            self.completed_t=t
            self.event('COMPLETED')
            return True
        # Keep 0.75 s after first failure so the validation video shows what happened.
        return self.first_failure_t is not None and t-self.first_failure_t >= .75

    def result(self):
        status = self.failure
        if status is None:
            if self.completed_t is not None:
                status = 'COMPLETED_WITH_SELF_CONTACT' if self.self_steps else 'PASS'
            elif self.entered_t is None:
                status = 'DID_NOT_REACH_RAMP'
            else:
                recent = [r for r in self.rows if r['t_s'] >= self.rows[-1]['t_s']-2]
                status = 'STALLED_OR_SLID_BACK' if recent and recent[-1]['x_m']-recent[0]['x_m'] < .25 else 'INCOMPLETE'
        on_slope=[r for r in self.rows if self.spec.runup_m+.5 < r['x_m'] < self.spec.end_x-.5]
        return dict(status=status, valid=status!='NUMERICAL_ERROR',spec=asdict(self.spec),
            simulated_s=float(self.ctx.data.time), ramp_entry_s=self.entered_t,
            entry_world_vx_mps=self.entry_speed,cleared_s=self.cleared_t,completed_s=self.completed_t,
            failure_s=self.first_failure_t,max_x_m=self.max_x,
            max_slope_progress_fraction=float(np.clip((self.max_x-self.spec.runup_m)/(self.spec.end_x-self.spec.runup_m),0,1)),
            mean_slope_world_vx_mps=float(np.mean([r['world_vx_mps'] for r in on_slope])) if on_slope else None,
            max_relative_tilt_deg=self.max_tilt,max_world_pitch_deg=self.max_world_pitch,
            max_contact_normal_force_n=self.max_contact_force,
            self_contact_sim_steps=self.self_steps,trunk_contact_sim_steps=self.contact_steps,
            self_contact_pairs={k:v for k,v in self.pairs.items() if k!='_event_logged'},
            max_leg_no_load_ratio=self.max_leg_ratio,
            note='PASS means traversal without detected self-contact/fall, not actuator safety certification.')

    def write(self, result):
        if self.rows:
            with (self.out/'trace.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2))
        (self.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
