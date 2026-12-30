"""Moving approach followed by a sharp ledge drop onto lower ground."""
from dataclasses import dataclass,asdict
import math,hashlib,sys,csv,json
from pathlib import Path
import numpy as np
from .heavy_payload import PayloadTrial
from .stationary_drops import StationaryRecovery
from .steep_ramps import ROOT,XMLS

@dataclass(frozen=True)
class MovingLedgeSpec:
    height_m:float=.3
    speed_mps:float=4.875
    edge_x:float=0.
    spawn_x:float=-8.
    width_m:float=8.
    duration_s:float=8.
    friction:float=.8
    sim_dt:float=.0005
    seed:int=0
    def __post_init__(self):
        if self.height_m<=0 or self.speed_mps<=0 or self.duration_s<=0:raise ValueError('height, speed and duration must be positive')
    @property
    def rid(self):return f'ledge_{self.height_m*100:g}cm_{self.speed_mps:g}mps_s{self.seed}'

def ensure_scene(spec):
    import xml.etree.ElementTree as ET
    sys.path.insert(0,str(ROOT/'scripts'))
    from _scene_builder import _scene_header,_SCENE_LIGHT
    material=f'friction="{spec.friction} 0.02 0.01" priority="2" condim="6"'
    xml=(_scene_header('regrous_'+spec.rid)+'<worldbody>'+_SCENE_LIGHT+
      f'<geom name="floor" type="plane" pos="0 0 0" size="80 20 .1" {material} rgba=".25 .4 .35 1"/>'+
      f'<geom name="ledge_platform" type="box" pos="{spec.edge_x-6} 0 {spec.height_m-.2}" size="6 {spec.width_m/2} .2" {material} rgba=".35 .4 .45 1"/>'+
      f'<geom name="edge_marker" type="box" pos="{spec.edge_x-.01} 0 {spec.height_m+.003}" size=".01 {spec.width_m/2} .003" contype="0" conaffinity="0" rgba="1 .7 .1 1"/>'+
      '</worldbody></mujoco>')
    path=XMLS/f'scene_regrous_{spec.rid}_{hashlib.sha256(xml.encode()).hexdigest()[:12]}.xml'
    if not path.exists():path.write_text(xml)
    return path

class MovingLedgeMonitor(PayloadTrial):
    def __init__(self,ctx,spec,out):
        super().__init__(ctx,spec,out);self.spec=spec
        m=ctx.model;self.floor=m.geom('floor').id;self.platform=m.geom('ledge_platform').id
        self.wheels={m.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
        self.edge_t=self.landing_t=None;self.impact_vz=None;self.prev_vz=0.;self.recovery=StationaryRecovery()
        self.peak_land_force=0.;self.edge_speed=None;self.takeoff_t=None;self.takeoff_x=None
    def update_command(self,cmd,t):
        x=float(self.ctx.data.xpos[self.ctx.base_id,0]);wheelx=[float(self.ctx.data.geom_xpos[g,0]) for g in self.wheels]
        if self.edge_t is None and min(wheelx)>self.spec.edge_x:
            self.edge_t=float(t);self.edge_speed=float(self.ctx.data.qvel[self.ctx.base_dof_adr]);self.takeoff_t=float(t);self.takeoff_x=x
            self.events.append(dict(event='ALL_WHEELS_CLEARED_LEDGE',t_s=t,speed_mps=self.edge_speed))
        cmd[:]=[self.spec.speed_mps,0.,0.] if self.edge_t is None else [0.,0.,0.]
        self.phase='approach' if self.edge_t is None else 'falling' if self.landing_t is None else 'landing_recovery'
    def sample(self):
        import mujoco
        old=len(self.rows);stop=super().sample();c=self.ctx;m,d=c.model,c.data;t=float(d.time)
        if self.failure=='NUMERICAL_ERROR':return True
        floor_contact=False;platform_contact=False;wheel_floor=set();force=0.
        for i in range(d.ncon):
            ct=d.contact[i]
            if ct.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force);n=abs(float(self.force[0]))
            if n<1e-6:continue
            a,b=int(ct.geom1),int(ct.geom2)
            if self.floor in (a,b):
                floor_contact=True;force+=n;g=b if a==self.floor else a
                if g in self.wheels:wheel_floor.add(g)
            if self.platform in (a,b):platform_contact=True
        if self.edge_t is not None and self.landing_t is None and floor_contact:
            self.landing_t=t;self.impact_vz=self.prev_vz;self.events.append(dict(event='LOWER_GROUND_CONTACT',t_s=t,pre_contact_vz_mps=self.impact_vz))
        self.prev_vz=float(d.qvel[c.base_dof_adr+2])
        if self.landing_t is not None and t-self.landing_t<=.25:self.peak_land_force=max(self.peak_land_force,force)
        r=d.xmat[c.base_id].reshape(3,3);tilt=math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        planar=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]))
        good=self.failure is None and len(wheel_floor)>=3 and tilt<=15 and planar<=.1 and abs(self.filtered_yaw or 0.)<=.1
        self.recovery.update(t,self.landing_t is not None,good)
        if len(self.rows)>old:
            row=self.rows[-1];row.update(phase=self.phase,ledge_edge_x_m=self.spec.edge_x,floor_wheel_contacts=len(wheel_floor),
                platform_contact=int(platform_contact),floor_normal_force_n=force)
        return stop or (self.failure_t is not None and t-self.failure_t>=.75) or (self.recovery.recovered is not None and t-self.landing_t>=2.)
    def result(self):
        f=self.recovery.recovered is not None
        return dict(status=self.failure or ('PASS' if f and not self.self_steps else 'RECOVERED_WITH_SELF_CONTACT' if f else 'LANDED_NO_RECOVERY' if self.landing_t is not None else 'NO_LANDING'),
          valid=self.failure!='NUMERICAL_ERROR',spec=asdict(self.spec),simulated_s=float(self.ctx.data.time),failure_s=self.failure_t,
          ledge_clear_s=self.edge_t,approach_speed_at_edge_mps=self.edge_speed,landing_s=self.landing_t,
          pre_contact_vertical_velocity_mps=self.impact_vz,peak_landing_normal_force_n=self.peak_land_force,
          recovery_s=self.recovery.recovered,max_tilt_deg=self.max_tilt,min_base_height_m=self.min_height,
          self_contact_steps=self.self_steps)
    def write(self,result):
        super().write(result)
