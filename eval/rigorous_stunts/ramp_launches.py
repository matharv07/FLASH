"""Launch wedges ending at a drop, with contact-based flight and recovery scoring."""
from dataclasses import asdict,dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from .steep_ramps import ROOT,XMLS

@dataclass(frozen=True)
class LaunchSpec:
    angle_deg: float=20.
    crest_height_m: float=.4
    speed_mps: float=6.5
    runup_m: float=10.
    width_m: float=6.
    friction: float=.8
    sim_dt: float=.0005
    duration_s: float=10.
    seed: int=0
    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in asdict(self).values() if isinstance(v,float)):
            raise ValueError('All dimensions, speed and timing must be finite and positive')
        if not 0<self.angle_deg<75:raise ValueError('Invalid launch angle')
    @property
    def end_x(self):return self.runup_m+self.crest_height_m/math.tan(math.radians(self.angle_deg))
    @property
    def rid(self):return f'launch_{self.angle_deg:g}deg_{self.crest_height_m*100:g}cm_s{self.seed}'

def scene_xml(spec):
    sys.path.insert(0,str(ROOT/'scripts'))
    from _scene_builder import _scene_header,_SCENE_LIGHT
    x0,x1,w=spec.runup_m,spec.end_x,spec.width_m/2
    vertices=[(x,y,z) for x,z in ((x0,0.),(x1,spec.crest_height_m),(x0,-.2),(x1,-.2)) for y in (-w,w)]
    vertex=' '.join(f'{v:.12g}' for point in vertices for v in point)
    material=f'friction="{spec.friction} 0.02 0.01" priority="2" condim="6"'
    return (_scene_header(f'regrous_{spec.rid}')+
        f'<asset><mesh name="launch_wedge_mesh" vertex="{vertex}"/></asset><worldbody>'+_SCENE_LIGHT+
        f'<geom name="landing_ground" type="plane" size="60 15 .1" rgba=".25 .4 .35 1" {material}/>'+
        f'<geom name="launch_ramp" type="mesh" mesh="launch_wedge_mesh" rgba=".8 .45 .15 1" {material}/>'+
        # Noncolliding marker only: no elevated exit deck to suppress flight.
        f'<geom name="crest_marker" type="box" pos="{x1-.015} 0 {spec.crest_height_m+.002}" size=".015 {w} .002" contype="0" conaffinity="0" rgba="1 1 1 1"/>'+
        '</worldbody></mujoco>')

def ensure_scene(spec):
    xml=scene_xml(spec);path=XMLS/f'scene_regrous_{spec.rid}_{hashlib.sha256(xml.encode()).hexdigest()[:12]}.xml'
    if not path.exists():path.write_text(xml)
    return path

class FlightTracker:
    """Reject gait hops: require ramp contact, all wheels past crest and 20 ms without any ground contact."""
    def __init__(self):
        self.ramp_t=None;self.entry_speed=None;self.pending=None;self.takeoff=None;self.landing=None
        self.takeoff_x=None;self.takeoff_v=None;self.landing_x=None;self.landing_v=None
        self.max_height=None;self.peak_landing_force=0.;self.recovery_since=None;self.recovered=None
    def update(self,t,ramp_contact,ground_contact,all_past,x,z,vx,vz,normal_force,stable):
        if ramp_contact and self.ramp_t is None:self.ramp_t=t;self.entry_speed=vx
        if self.takeoff is None:
            airborne=self.ramp_t is not None and not ground_contact
            if not airborne:self.pending=None
            elif self.pending is None:self.pending=(t,x,z,vx,vz)
            elif all_past and t-self.pending[0]>=.02:
                self.takeoff,self.takeoff_x,self.max_height,vx0,vz0=self.pending
                self.takeoff_v=[vx0,vz0]
        if self.takeoff is not None and self.landing is None:
            self.max_height=max(self.max_height,z)
            if ground_contact:
                self.landing=t;self.landing_x=x;self.landing_v=[vx,vz]
        if self.landing is not None:
            if t-self.landing<=.25:self.peak_landing_force=max(self.peak_landing_force,normal_force)
            self.recovery_since=(t if self.recovery_since is None else self.recovery_since) if stable else None
            if self.recovery_since is None:self.recovered=None
            elif t-self.recovery_since>=1.:self.recovered=t

class LaunchMonitor:
    def __init__(self,context,spec,out):
        self.ctx,self.spec,self.out=context,spec,Path(out);self.flight=FlightTracker()
        m=context.model
        self.ramp=m.geom('launch_ramp').id;self.base=context.base_id
        self.wheels={m.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
        self.rows=[];self.events=[];self.failure=None;self.failure_t=None;self.last_time=-1.
        self.tip_since=self.trunk_since=None;self.next_trace=0.;self.self_steps=0
        self.force=np.zeros(6);self.peak_force=0.;self.max_tilt=0.
    def sample(self):
        import mujoco
        c=self.ctx;d=c.data;m=c.model;sp=self.spec;t=float(d.time)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or t<self.last_time:
            self.fail('NUMERICAL_ERROR');return True
        self.last_time=t
        x,y,z=map(float,d.xpos[self.base]);vx,vy,vz=map(float,d.qvel[c.base_dof_adr:c.base_dof_adr+3])
        tilt=math.degrees(math.acos(float(np.clip(d.xmat[self.base].reshape(3,3)[2,2],-1,1))))
        contacts=set();ground=trunk=ramp=self_contact=False;total_force=0.
        for i in range(d.ncon):
            con=d.contact[i]
            if con.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force);normal=abs(float(self.force[0]))
            if normal<=1e-6:continue
            a,b=int(con.geom1),int(con.geom2);ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
            if ba and bb:self_contact=True
            elif bool(ba)!=bool(bb):
                robot_g,terrain_g=(a,b) if ba else (b,a)
                ground=True;total_force+=normal;trunk |= m.geom_bodyid[robot_g]==self.base
                if robot_g in self.wheels:contacts.add(robot_g);ramp |= terrain_g==self.ramp
        self.self_steps+=int(self_contact);self.peak_force=max(self.peak_force,total_force);self.max_tilt=max(self.max_tilt,tilt)
        self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>60 else None
        self.trunk_since=(t if self.trunk_since is None else self.trunk_since) if trunk else None
        if self.tip_since is not None and t-self.tip_since>=.2:self.fail('FALL')
        if self.trunk_since is not None and t-self.trunk_since>=.05:self.fail('TRUNK_GROUND_CONTACT')
        if abs(y)>sp.width_m/2-.25:self.fail('LEFT_COURSE')
        all_past=min(d.geom_xpos[g,0]-.086 for g in self.wheels)>sp.end_x
        stable=len(contacts)>=2 and tilt<=20 and vx>=.8*sp.speed_mps and abs(vy)<=.3 and not self_contact
        before=(self.flight.ramp_t,self.flight.takeoff,self.flight.landing,self.flight.recovered)
        if self.failure is None:self.flight.update(t,ramp,ground,all_past,x,z,vx,vz,total_force,stable)
        after=(self.flight.ramp_t,self.flight.takeoff,self.flight.landing,self.flight.recovered)
        for name,old,new in zip(('RAMP_ENTRY','TAKEOFF','LANDING','RECOVERY_HELD'),before,after):
            if old is None and new is not None:self.events.append(dict(event=name,t_s=new))
        phase='approach' if self.flight.ramp_t is None else 'ramp'
        if self.flight.takeoff is not None:phase='airborne'
        if self.flight.landing is not None:phase='landing_recovery'
        if self.failure is not None:phase=self.failure
        if t+1e-8>=self.next_trace:
            self.rows.append(dict(t_s=t,phase=phase,x_m=x,y_m=y,z_m=z,vx_mps=vx,vz_mps=vz,
                tilt_deg=tilt,wheel_contacts=len(contacts),any_ground_contact=int(ground),self_contact=int(self_contact),normal_force_n=total_force))
            self.next_trace=t+.02
        return (self.failure_t is not None and t-self.failure_t>=.75) or (self.flight.recovered is not None and t-self.flight.landing>=2.)
    def fail(self,reason):
        if self.failure is None:self.failure,self.failure_t=reason,float(self.ctx.data.time);self.events.append(dict(event=reason,t_s=self.failure_t))
    def result(self):
        f=self.flight
        status=self.failure or ('PASS' if f.recovered is not None and not self.self_steps else
            'RECOVERED_WITH_SELF_CONTACT' if f.recovered is not None else 'LANDED_NO_RECOVERY' if f.landing is not None else
            'NO_LANDING' if f.takeoff is not None else 'NO_CONFIRMED_LAUNCH')
        return dict(status=status,valid=status!='NUMERICAL_ERROR',spec=asdict(self.spec),simulated_s=float(self.ctx.data.time),
            failure_s=self.failure_t,ramp_entry_s=f.ramp_t,entry_speed_mps=f.entry_speed,takeoff_s=f.takeoff,landing_s=f.landing,
            airtime_s=None if f.landing is None else f.landing-f.takeoff,
            flight_distance_m=None if f.landing is None else f.landing_x-f.takeoff_x,
            takeoff_vx_vz_mps=f.takeoff_v,landing_vx_vz_mps=f.landing_v,max_airborne_base_height_m=f.max_height,
            peak_landing_normal_force_n=f.peak_landing_force,recovered_s=f.recovered,max_tilt_deg=self.max_tilt,
            peak_total_contact_normal_force_n=self.peak_force,self_contact_steps=self.self_steps)
    def write(self,result):
        with (self.out/'trace.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2))
        (self.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
