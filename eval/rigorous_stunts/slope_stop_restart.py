"""Commanded stop, one-second hold and restart while traversing a slope."""
from dataclasses import dataclass,asdict
import math,csv,json
from pathlib import Path
import numpy as np
from .steep_ramps import RampSpec,ensure_scene,relative_attitude

@dataclass(frozen=True)
class StopRestartSpec:
    angle_deg:float=15.
    direction:str='up'
    speed_mps:float=6.5
    hold_s:float=1.
    stop_speed_threshold_mps:float=.2
    duration_s:float=12.
    sim_dt:float=.0005
    seed:int=0
    def __post_init__(self):
        if self.direction not in ('up','down') or not 0<self.angle_deg<75:raise ValueError('invalid slope case')
        if any(not math.isfinite(v) or v<=0 for v in (self.speed_mps,self.hold_s,self.stop_speed_threshold_mps,self.duration_s,self.sim_dt)):raise ValueError('speed and timing must be finite and positive')
    @property
    def rid(self):return f'slope_stop_{self.angle_deg:g}deg_{self.direction}_{self.speed_mps:g}mps_s{self.seed}'
    def ramp(self):return RampSpec(angle_deg=self.angle_deg,direction=self.direction,speed_mps=self.speed_mps,duration_s=self.duration_s,sim_dt=self.sim_dt,seed=self.seed)

class StopRestartMonitor:
    def __init__(self,c,s,out):
        import mujoco
        self.c,self.s,self.out=c,s,Path(out);m=c.model;self.base=c.base_id
        self.wheels={m.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
        self.ramp=m.geom('steep_ramp').id;self.support={self.ramp,m.geom('approach').id,m.geom('exit_deck').id};self.robot=m.geom_bodyid!=0
        self.names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g) for g in range(m.ngeom)]
        self.phase='approach';self.stop_t=self.restart_t=self.hold_t=None;self.hold_v=[];self.hold_planar_v=[];self.rows=[];self.events=[];self.failure=self.failure_t=None;self.tip=self.body=None;self.force=np.zeros(6);self.next=0.;self.self_steps=0;self.max_tilt=0.;self.max_force=0.;self.completed=False
    def command(self,cmd,t):
        x=float(self.c.data.xpos[self.base,0]);r=self.s.ramp();mid=r.runup_m+(r.end_x-r.runup_m)*.58
        speed=float(np.linalg.norm(self.c.data.qvel[self.c.base_dof_adr:self.c.base_dof_adr+2]))
        if self.phase=='approach' and x>=mid:self.phase='braking';self.stop_t=t;self.events.append(dict(event='STOP_COMMAND',t_s=t,x_m=x))
        self.track_hold(t,x,speed)
        if self.phase=='hold' and t-self.hold_t+1e-9>=self.s.hold_s:self.phase='restart';self.restart_t=t;self.events.append(dict(event='RESTART_COMMAND',t_s=t,x_m=x))
        cmd[:]=[0. if self.phase in ('braking','hold') else self.s.speed_mps,0.,0.]
    def track_hold(self,t,x,speed):
        if self.phase=='hold' and speed>self.s.stop_speed_threshold_mps:
            self.phase='braking';self.hold_t=None;self.hold_v.clear();self.hold_planar_v.clear();self.events.append(dict(event='HOLD_RESET',t_s=t,x_m=x,speed_mps=speed))
        if self.phase=='braking' and speed<=self.s.stop_speed_threshold_mps:
            self.phase='hold';self.hold_t=t;self.events.append(dict(event='HOLD_STARTED',t_s=t,x_m=x,speed_mps=speed))
    def sample(self):
        import mujoco
        c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[self.base]);r=self.s.ramp();surf,slope=r.surface(x);rot=d.xmat[self.base].reshape(3,3);tilt=relative_attitude(rot,slope)
        contacts=set();selfcontact=trunk=False;normal=0.
        for i in range(d.ncon):
            q=d.contact[i]
            if q.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force);f=abs(float(self.force[0]))
            if f<=1e-6:continue
            a,b=int(q.geom1),int(q.geom2)
            if self.robot[a] and self.robot[b]:selfcontact=True
            elif bool(self.robot[a])!=bool(self.robot[b]):
                g=a if self.robot[a] else b;other=b if self.robot[a] else a;normal+=f
                if g in self.wheels and other in self.support:contacts.add(g)
                trunk|=m.geom_bodyid[g]==self.base
        self.self_steps+=int(selfcontact);self.max_force=max(self.max_force,normal);self.max_tilt=max(self.max_tilt,tilt)
        self.tip=(t if self.tip is None else self.tip) if tilt>60 else None
        self.body=(t if self.body is None else self.body) if trunk else None
        if self.failure is None and self.tip is not None and t-self.tip>=.2:self.failure,self.failure_t='FALL',t
        if self.failure is None and self.body is not None and t-self.body>=.05:self.failure,self.failure_t='TRUNK_CONTACT',t
        vx=float(d.qvel[c.base_dof_adr]);
        planar_speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]))
        self.track_hold(t,x,planar_speed)
        if self.phase=='hold':self.hold_v.append(abs(vx));self.hold_planar_v.append(planar_speed)
        if t>=self.next:
            self.rows.append(dict(t_s=t,phase=self.phase,x_m=x,z_m=z,surface_z_m=surf,slope_deg=math.degrees(slope),vx_mps=vx,planar_speed_mps=planar_speed,relative_tilt_deg=tilt,wheel_contacts=len(contacts),self_contact=int(selfcontact),normal_force_n=normal));self.next=t+.02
        self.completed=self.phase=='restart' and x>r.end_x+2 and len(contacts)>=2
        return (self.failure_t is not None and t-self.failure_t>=.75) or t>=self.s.duration_s or self.completed
    def result(self):
        hmean=float(np.mean(self.hold_v)) if self.hold_v else None
        planar_mean=float(np.mean(self.hold_planar_v)) if self.hold_planar_v else None
        held_s=0. if self.hold_t is None else max(0.,float(self.restart_t if self.restart_t is not None else self.c.data.time)-self.hold_t)
        hold_passed=self.restart_t is not None and held_s+1e-9>=self.s.hold_s and planar_mean is not None and planar_mean<=self.s.stop_speed_threshold_mps
        complete=self.phase=='restart' and self.restart_t is not None
        status=self.failure or ('PASS' if self.completed and complete and hold_passed and not self.self_steps else 'INCOMPLETE')
        return dict(status=status,valid=True,spec=asdict(self.s),simulated_s=float(self.c.data.time),failure_s=self.failure_t,stop_s=self.stop_t,hold_started_s=self.hold_t,hold_duration_s=held_s,restart_s=self.restart_t,hold_mean_abs_vx_mps=hmean,hold_mean_planar_speed_mps=planar_mean,hold_passed=hold_passed,restart_completed=self.completed,max_tilt_deg=self.max_tilt,max_contact_force_n=self.max_force,self_contact_steps=self.self_steps,phase=self.phase)
    def write(self,r):
        if self.rows:
            with (self.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2));(self.out/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False))
