"""Cruise- or stillness-triggered horizontal COM force pulses and diagnostics."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
XMLS=ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls'
DIRECTION_NAMES={0:'forward',45:'forward_left',90:'left',135:'back_left',
                 180:'backward',225:'back_right',270:'right',315:'forward_right'}


@dataclass(frozen=True)
class PushSpec:
    motion: str='cruise'
    force_n: float=500.
    direction_deg: float=90.
    pulse_s: float=.1
    speed_mps: float=6.5
    friction: float=.8
    sim_dt: float=.0005
    seed: int=0
    earliest_push_s: float=2.
    cruise_fraction: float=.8
    cruise_hold_s: float=.5
    trigger_timeout_s: float=10.
    observation_s: float=5.
    recovery_hold_s: float=1.
    recovery_speed_fraction: float=.2
    recovery_heading_deg: float=10.
    recovery_tilt_deg: float=15.
    recovery_yaw_rate: float=.2
    recovery_lateral_mps: float=.3
    yaw_rate_filter_tau_s: float=.1
    standing_speed_mps: float=.1
    standing_yaw_rate: float=.1
    standing_tilt_deg: float=10.
    standing_hold_s: float=1.

    def __post_init__(self):
        for name,value in asdict(self).items():
            if isinstance(value,float) and not math.isfinite(value):raise ValueError(f'{name} must be finite')
        if self.motion not in ('cruise','standing'):raise ValueError('motion must be cruise or standing')
        if (self.motion=='standing' and self.speed_mps!=0) or (self.motion=='cruise' and self.speed_mps<=0):
            raise ValueError('standing requires zero speed command; cruise requires positive speed')
        positive=[v for k,v in asdict(self).items() if k not in ('motion','speed_mps','seed','direction_deg','earliest_push_s')]
        if min(positive)<=0 or self.earliest_push_s<0:raise ValueError('timing, force and thresholds must be positive')
        if not 0<=self.direction_deg<360:raise ValueError('direction must be in [0,360)')
        if not 0<self.cruise_fraction<=1 or self.recovery_speed_fraction>=1:raise ValueError('invalid speed fractions')
        hold=self.standing_hold_s if self.motion=='standing' else self.cruise_hold_s
        if self.trigger_timeout_s<=self.earliest_push_s+hold:raise ValueError('insufficient trigger window')
        if self.observation_s<self.recovery_hold_s:raise ValueError('insufficient recovery observation')
        n=round(self.pulse_s/self.sim_dt)
        if n<1 or not math.isclose(n*self.sim_dt,self.pulse_s,abs_tol=1e-10):
            raise ValueError('pulse duration must be a positive integer number of simulation steps')

    @property
    def rid(self):
        prefix='standing_push' if self.motion=='standing' else 'push'
        return f'{prefix}_{self.force_n:g}N_{self.direction_deg:g}deg_s{self.seed}'

    @property
    def direction_name(self):return DIRECTION_NAMES.get(self.direction_deg,f'{self.direction_deg:g}deg')


def wrap_angle(x):return math.atan2(math.sin(x),math.cos(x))


def rate_average(previous,value,dt,tau):
    return value if previous is None else previous+(1-math.exp(-dt/tau))*(value-previous)


def world_force(force_n,direction_deg,yaw):
    angle=math.radians(direction_deg)+yaw
    return force_n*np.array([math.cos(angle),math.sin(angle),0.])


def recovery_condition(spec,forward,lateral,yaw_rate,tilt,heading_error,entry_speed):
    if spec.motion=='standing':
        return (math.hypot(forward,lateral)<=spec.standing_speed_mps and abs(yaw_rate)<=spec.standing_yaw_rate
                and tilt<=spec.recovery_tilt_deg and abs(heading_error)<=spec.recovery_heading_deg)
    return (abs(forward-entry_speed)<=spec.recovery_speed_fraction*entry_speed and
            abs(lateral)<=spec.recovery_lateral_mps and abs(yaw_rate)<=spec.recovery_yaw_rate and
            tilt<=spec.recovery_tilt_deg and abs(heading_error)<=spec.recovery_heading_deg)


class ForcePulse:
    """Only writes external COM force; does not edit position, velocity or controls."""
    def __init__(self,spec):
        self.spec=spec;self.steps=round(spec.pulse_s/spec.sim_dt)
        self.applied=0;self.force=None;self.impulse=np.zeros(3);self.active=False

    def start(self,yaw):
        if self.force is not None:raise RuntimeError('pulse can only start once')
        self.force=world_force(self.spec.force_n,self.spec.direction_deg,yaw)

    def apply(self,data,base_id):
        data.xfrc_applied[base_id,:]=0.
        self.active=self.force is not None and self.applied<self.steps
        if self.active:
            data.xfrc_applied[base_id,:3]=self.force
            self.applied+=1

    def record_applied_step(self,data,base_id):
        # Read the force MuJoCo actually received for this step, not F*requested_time.
        self.impulse+=np.asarray(data.xfrc_applied[base_id,:3])*self.spec.sim_dt


def ensure_scene(spec):
    sys.path.insert(0,str(ROOT/'scripts')) if str(ROOT/'scripts') not in sys.path else None
    from _scene_builder import build_flat_scene
    root=ET.fromstring(build_flat_scene())
    root.set('model','regrous_horizontal_push_flat')
    floor=root.find("./worldbody/geom[@name='floor']")
    floor.set('friction',f'{spec.friction} 0.02 0.01');floor.set('priority','2');floor.set('condim','6')
    xml=ET.tostring(root,encoding='unicode')
    path=XMLS/f'scene_regrous_push_flat_{hashlib.sha256(xml.encode()).hexdigest()[:12]}.xml'
    if not path.exists():path.write_text(xml,encoding='utf-8')
    return path


class PushTrial:
    """Force controller before integration; independent measurements afterwards."""
    def __init__(self,context,spec,out):
        import mujoco
        self.ctx,self.spec,self.out=context,spec,Path(out)
        self.base=context.base_id;self.pulse=ForcePulse(spec)
        self.push_t=self.entry_speed=self.reference_yaw=None
        self.origin=None;self.cruise_since=None;self.recovery_since=self.recovered_t=None
        self.failure=self.failure_t=None;self.tip_since=self.body_since=None
        self.rows=[];self.events=[];self.next_trace=0.;self.pairs={}
        self.self_steps=0;self.max_tilt=self.max_heading=self.max_drift=self.max_leg_ratio=0.
        self.min_forward=None;self.last_time=-1.
        self.filtered_yaw_rate=None
        self.max_displacement=0.
        self.robot=context.model.geom_bodyid!=0
        self.names=[mujoco.mj_id2name(context.model,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g)
                    for g in range(context.model.ngeom)]
        self._force=np.zeros(6)

    def event(self,name,**kw):self.events.append(dict(t_s=float(self.ctx.data.time),event=name,**kw))

    def state(self):
        c=self.ctx;d=c.data;r=d.xmat[self.base].reshape(3,3)
        yaw=math.atan2(float(r[1,0]),float(r[0,0]))
        v=d.qvel[c.base_dof_adr:c.base_dof_adr+3]
        forward=float(np.dot(v[:2],[math.cos(yaw),math.sin(yaw)]))
        lateral=float(np.dot(v[:2],[-math.sin(yaw),math.cos(yaw)]))
        tilt=math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        return yaw,forward,lateral,float(d.cvel[self.base,2]),tilt

    def before_step(self):
        d=self.ctx.data;sp=self.spec;t=float(d.time)
        yaw,forward,lateral,yaw_rate,tilt=self.state()
        if self.push_t is None and self.failure is None:
            measured_yaw=yaw_rate if self.filtered_yaw_rate is None else self.filtered_yaw_rate
            if sp.motion=='standing':
                cruising=(math.hypot(forward,lateral)<=sp.standing_speed_mps and
                    abs(measured_yaw)<=sp.standing_yaw_rate and tilt<=sp.standing_tilt_deg)
                hold=sp.standing_hold_s
            else:
                cruising=(forward>=sp.cruise_fraction*sp.speed_mps and abs(lateral)<=.3 and
                          abs(measured_yaw)<=.2 and tilt<=15.)
                hold=sp.cruise_hold_s
            self.cruise_since=(t if self.cruise_since is None else self.cruise_since) if cruising else None
            if (t>=sp.earliest_push_s and self.cruise_since is not None and
                t-self.cruise_since>=hold and t<sp.trigger_timeout_s):
                self.push_t,self.entry_speed,self.reference_yaw=t,forward,yaw
                self.origin=d.xpos[self.base,:2].copy()
                self.pulse.start(yaw)
                self.event('PUSH_START',motion=sp.motion,entry_forward_mps=forward,
                    entry_planar_speed_mps=math.hypot(forward,lateral),body_direction_deg=sp.direction_deg,
                    force_world_n=self.pulse.force.tolist(),application='base COM; pure force, zero torque')
        was_active=self.pulse.active
        self.pulse.apply(d,self.base)
        if was_active and not self.pulse.active:
            self.event('PUSH_END',steps=self.pulse.applied,impulse_world_ns=self.pulse.impulse.tolist())

    def fail(self,name):
        if self.failure is None:
            self.failure,self.failure_t=name,float(self.ctx.data.time);self.event(name)

    def sample(self):
        import mujoco
        c=self.ctx;d=c.data;m=c.model;sp=self.spec;t=float(d.time)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or t<self.last_time:
            self.fail('NUMERICAL_ERROR');return True
        self.last_time=t
        self.pulse.record_applied_step(d,self.base)
        yaw,forward,lateral,yaw_rate,tilt=self.state()
        self.filtered_yaw_rate=rate_average(self.filtered_yaw_rate,yaw_rate,sp.sim_dt,sp.yaw_rate_filter_tau_s)
        body_contact=self_contact=False
        for i in range(d.ncon):
            con=d.contact[i];a,b=int(con.geom1),int(con.geom2)
            if con.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self._force)
            if abs(self._force[0])<=1e-6:continue
            if self.robot[a] and self.robot[b]:
                self_contact=True
                pair=' | '.join(sorted((self.names[a],self.names[b])))
                self.pairs[pair]=self.pairs.get(pair,0)+1
            elif bool(self.robot[a])!=bool(self.robot[b]):
                robot_g=a if self.robot[a] else b
                body_contact |= m.geom_bodyid[robot_g]==self.base
        self.self_steps+=int(self_contact)
        self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>60 else None
        self.body_since=(t if self.body_since is None else self.body_since) if body_contact else None
        if self.tip_since is not None and t-self.tip_since>=.2:self.fail('FALL')
        if self.body_since is not None and t-self.body_since>=.05:self.fail('TRUNK_GROUND_CONTACT')
        heading=drift=0.
        if self.push_t is not None:
            heading=math.degrees(wrap_angle(yaw-self.reference_yaw))
            delta=d.xpos[self.base,:2]-self.origin
            drift=float(np.dot(delta,[-math.sin(self.reference_yaw),math.cos(self.reference_yaw)]))
            self.max_tilt=max(self.max_tilt,tilt);self.max_heading=max(self.max_heading,abs(heading))
            self.max_drift=max(self.max_drift,abs(drift))
            self.max_displacement=max(self.max_displacement,float(np.linalg.norm(delta)))
            self.min_forward=forward if self.min_forward is None else min(self.min_forward,forward)
            if t>=self.push_t+sp.pulse_s:
                good=recovery_condition(sp,forward,lateral,self.filtered_yaw_rate,tilt,heading,self.entry_speed)
                self.recovery_since=(t if self.recovery_since is None else self.recovery_since) if good else None
                if not good:self.recovered_t=None
                if self.recovery_since is not None and t-self.recovery_since>=sp.recovery_hold_s and self.recovered_t is None:
                    self.recovered_t=t;self.event('RECOVERY_BAND_HELD',hold_s=sp.recovery_hold_s)
        dq=d.qvel[c.dof_idx];leg=np.arange(16)%4!=3
        ratio=float(np.max(np.abs(dq[leg])/c.actuator.v_nl_net[leg]))
        self.max_leg_ratio=max(self.max_leg_ratio,ratio)
        if t+1e-8>=self.next_trace:
            self.rows.append(dict(t_s=t,x_m=float(d.xpos[self.base,0]),y_m=float(d.xpos[self.base,1]),
                forward_mps=forward,lateral_mps=lateral,planar_speed_mps=math.hypot(forward,lateral),yaw_rate=yaw_rate,
                averaged_yaw_rate=self.filtered_yaw_rate,tilt_deg=tilt,
                heading_error_deg=heading,lateral_drift_m=drift,
                force_x_n=float(d.xfrc_applied[self.base,0]),force_y_n=float(d.xfrc_applied[self.base,1]),
                force_z_n=float(d.xfrc_applied[self.base,2]),self_contact=int(self_contact),
                trunk_contact=int(body_contact),leg_no_load_ratio=ratio))
            self.next_trace=t+.02
        if self.failure_t is not None and t-self.failure_t>=.75:return True
        if self.push_t is None:return t>=sp.trigger_timeout_s
        return t>=self.push_t+sp.pulse_s+sp.observation_s

    def decorate(self,scene):
        """Visual-only force arrow, offset 0.25 m above the application point."""
        if not self.pulse.active or scene.ngeom>=scene.maxgeom:return
        import mujoco
        end=self.ctx.data.xipos[self.base].copy()+np.array([0.,0.,.25])
        start=end-self.pulse.force/self.spec.force_n*(self.spec.force_n/400.)
        g=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),
                           np.eye(3).reshape(-1),np.array([1.,.1,.05,1.],dtype=np.float32))
        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.035,start,end)
        scene.ngeom+=1

    def result(self):
        sp=self.spec
        expected=np.zeros(3) if self.pulse.force is None else self.pulse.force*sp.pulse_s
        verified=(self.push_t is not None and self.pulse.applied==self.pulse.steps and
                  np.allclose(self.pulse.impulse,expected,atol=1e-7,rtol=1e-7))
        if self.failure:status=self.failure
        elif self.push_t is None:status='ENTRY_CONDITION_NOT_REACHED'
        elif not verified:status='INVALID_FORCE_PULSE'
        elif self.recovery_since is None or self.recovered_t is None:status='SURVIVED_NOT_RECOVERED'
        elif self.self_steps:status='RECOVERED_WITH_SELF_CONTACT'
        else:status='PASS'
        return dict(status=status,valid=status not in ('NUMERICAL_ERROR','INVALID_FORCE_PULSE'),
            eligible=self.push_t is not None,pulse_verified=verified,spec=asdict(sp),
            simulated_s=float(self.ctx.data.time),push_start_s=self.push_t,entry_speed_mps=self.entry_speed,
            actual_force_world_n=None if self.pulse.force is None else self.pulse.force.tolist(),
            pulse_steps=self.pulse.applied,actual_pulse_s=self.pulse.applied*sp.sim_dt,
            actual_impulse_world_ns=self.pulse.impulse.tolist(),
            actual_impulse_magnitude_ns=float(np.linalg.norm(self.pulse.impulse)),
            recovery_confirmed_s=self.recovered_t,
            recovery_delay_after_pulse_s=None if self.recovered_t is None else self.recovered_t-self.push_t-sp.pulse_s,
            failure_s=self.failure_t,max_tilt_after_push_deg=self.max_tilt,
            max_heading_error_deg=self.max_heading,max_lateral_drift_m=self.max_drift,
            max_displacement_from_push_m=self.max_displacement,
            final_planar_speed_mps=math.hypot(self.state()[1],self.state()[2]),
            min_forward_after_push_mps=self.min_forward,max_leg_no_load_ratio=self.max_leg_ratio,
            self_contact_steps=self.self_steps,self_contact_pairs=self.pairs,
            note='One deterministic screening trial; PASS is recovery, not actuator safety certification.')

    def write(self,result):
        if self.rows:
            with (self.out/'trace.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2))
        (self.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
