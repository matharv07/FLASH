"""Cross-slope and diagonal ditch scenarios, with physical contact diagnostics."""
from dataclasses import dataclass, asdict
from pathlib import Path
import csv, hashlib, json, math
import numpy as np
from .steep_ramps import XMLS

@dataclass(frozen=True)
class TerrainSpec:
    family: str = 'cross_slope'
    angle_deg: float = 15.
    width_m: float = .4
    depth_m: float = .2
    speed_mps: float = 2.
    duration_s: float = 12.
    runup_m: float = 10.
    @property
    def rid(self):
        return f'cross_slope_{self.angle_deg:g}deg' if self.family == 'cross_slope' else f'ditch_w{self.width_m:g}_d{self.depth_m:g}'
    def surface(self, x, y):
        if self.family == 'cross_slope': return 4. + y * math.tan(math.radians(self.angle_deg))
        u=(x+y)/math.sqrt(2)
        return 1. if abs(u)>self.width_m/2 else 1.-self.depth_m

def ensure_scene(s):
    from scripts._scene_builder import _scene_header, _SCENE_LIGHT
    parts=[_scene_header('regrous_'+s.family),'<worldbody>',_SCENE_LIGHT,
           '<geom name="safety_floor" type="plane" size="50 50 .1" friction=".8 .02 .01"/>']
    def box(name,pos,size,quat='1 0 0 0',color='.45 .50 .55 1'):
        parts.append(f'<geom name="{name}" type="box" pos="{pos}" size="{size}" quat="{quat}" friction=".8 .02 .01" priority="2" condim="6" rgba="{color}"/>')
    if s.family=='cross_slope':
        a=math.radians(s.angle_deg)
        # Top face z=4+y*tan(a), with 20 m usable longitudinal run.
        box('cross_slope',f'0 {math.sin(a)*.15} {4-math.cos(a)*.15}', '10 5 .15', f'{math.cos(a/2)} {math.sin(a/2)} 0 0')
    else:
        # A rotated trench crosses the travel direction at 45 degrees.
        q=f'{math.cos(math.pi/8)} 0 0 {math.sin(math.pi/8)}'
        for sign in (-1,1):
            u=sign*(10+s.width_m/4)
            box('bank_'+str(sign),f'{u/math.sqrt(2)} {u/math.sqrt(2)} .5',f'{10-s.width_m/4} 16 .5',q)
        box('ditch_floor',f'0 0 {(1-s.depth_m)/2}',f'{s.width_m/2} 16 {(1-s.depth_m)/2}',q,'.65 .40 .22 1')
    parts.append('</worldbody></mujoco>')
    xml=''.join(parts);p=XMLS/f'scene_regrous_{s.family}_{hashlib.sha256(xml.encode()).hexdigest()[:10]}.xml';p.write_text(xml);return p

class TerrainMonitor:
    def __init__(self,c,s,out):
        self.c,self.s,self.out=c,s,Path(out);self.rows=[];self.events=[];self.phase='traverse';self.turn_t=self.hold_t=None;self.hold_origin=None;self.failure=None;self.failure_t=None;self.tip_since=self.body_since=None;self.next=0.;self.complete=False
        self.max_tilt=0.;self.max_force=0.;self.self_steps=0;self.hold_speed=[];self.hold_drift=0.;self.min_wheels=4;self.wheels={c.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')};self.force=np.zeros(6);self.crossed=False
    def command(self,cmd,t):
        x,y,z=map(float,self.c.data.xpos[self.c.base_id])
        if self.s.family=='cross_slope':
            if self.phase=='traverse' and x>=1.:
                self.phase='turn';self.turn_t=t;self.events.append(dict(event='TURN',t_s=t))
            if self.phase=='turn' and t-self.turn_t>=1.:
                self.phase='hold';self.hold_t=t;self.hold_origin=np.array([x,y]);self.events.append(dict(event='STOP_HOLD',t_s=t))
            cmd[:]=[0. if self.phase=='hold' else self.s.speed_mps,0.,.6 if self.phase=='turn' else 0.]
        else:
            far=min((float(self.c.data.geom_xpos[g,0]+self.c.data.geom_xpos[g,1])/math.sqrt(2) for g in self.wheels))>self.s.width_m/2+.3
            if far and not self.crossed:
                self.crossed=True;self.hold_t=t;self.phase='recovery';self.events.append(dict(event='ALL_WHEELS_CLEARED',t_s=t))
            cmd[:]=[0. if self.crossed else self.s.speed_mps,0.,0.]
    def sample(self):
        import mujoco
        c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);r=d.xmat[c.base_id].reshape(3,3)
        normal=np.array([0.,-math.sin(math.radians(self.s.angle_deg)),math.cos(math.radians(self.s.angle_deg))]) if self.s.family=='cross_slope' else np.array([0.,0.,1.])
        tilt=math.degrees(math.acos(float(np.clip(r[:,2]@normal,-1,1))));self.max_tilt=max(self.max_tilt,tilt)
        wheels=set();selfcontact=body=False;force=0.
        for i in range(d.ncon):
            q=d.contact[i]
            if q.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force);f=abs(float(self.force[0]))
            if f<1e-6:continue
            a,b=int(q.geom1),int(q.geom2);ra=m.geom_bodyid[a]!=0;rb=m.geom_bodyid[b]!=0
            if ra and rb:selfcontact=True
            elif ra!=rb:
                g=a if ra else b;force+=f
                if g in self.wheels:wheels.add(g)
                if m.geom_bodyid[g]==c.base_id:body=True
        self.self_steps+=int(selfcontact);self.max_force=max(self.max_force,force);self.min_wheels=min(self.min_wheels,len(wheels))
        self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>60 else None
        self.body_since=(t if self.body_since is None else self.body_since) if body else None
        if not self.failure:
            if self.tip_since is not None and t-self.tip_since>.2:self.failure='FALL'
            elif self.body_since is not None and t-self.body_since>.05:self.failure='TRUNK_CONTACT'
            if self.failure:self.failure_t=t
        vx,vy=map(float,d.qvel[c.base_dof_adr:c.base_dof_adr+2]);speed=math.hypot(vx,vy)
        if self.hold_t is not None and t-self.hold_t>.5:
            self.hold_speed.append(speed)
            if self.hold_origin is not None:self.hold_drift=max(self.hold_drift,float(np.linalg.norm(np.array([x,y])-self.hold_origin)))
        if t>=self.next:
            self.rows.append(dict(t_s=t,phase=self.phase,x_m=x,y_m=y,z_m=z,speed_mps=speed,relative_tilt_deg=tilt,wheel_contacts=len(wheels),self_contact=int(selfcontact),normal_force_n=force));self.next=t+.02
        self.complete=self.hold_t is not None and t-self.hold_t>=2.
        return self.complete or t>=self.s.duration_s or (self.failure_t is not None and t-self.failure_t>=.75)
    def result(self):
        speed=float(np.mean(self.hold_speed)) if self.hold_speed else None
        hold_ok=speed is not None and speed<=.2 and (self.s.family!='cross_slope' or self.hold_drift<=.5)
        return dict(status=self.failure or ('PASS' if self.complete and hold_ok and self.self_steps==0 else 'INCOMPLETE'),valid=True,spec=asdict(self.s),completed=self.complete,hold_passed=hold_ok,hold_mean_speed_mps=speed,hold_max_drift_m=self.hold_drift,max_relative_tilt_deg=self.max_tilt,min_wheel_contacts=self.min_wheels,self_contact_steps=self.self_steps,max_normal_force_n=self.max_force,simulated_s=float(self.c.data.time))
    def write(self,r):
        with (self.out/'trace.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2));(self.out/'result.json').write_text(json.dumps(r,indent=2))
