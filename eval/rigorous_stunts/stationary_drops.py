"""Zero-command releases from measured wheel-ground clearance, with landing recovery."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from .heavy_payload import PayloadTrial
from .horizontal_pushes import wrap_angle

@dataclass(frozen=True)
class DropSpec:
    height_m: float=.1
    friction: float=.8
    sim_dt: float=.0005
    duration_s: float=8.
    seed: int=0
    def __post_init__(self):
        for name,value in asdict(self).items():
            if isinstance(value,float) and (not math.isfinite(value) or value<=0):raise ValueError(f'Invalid {name}')
    @property
    def rid(self):return f'stationary_drop_{self.height_m*100:g}cm_s{self.seed}'

def release_from_rest(context,height_m):
    """Translate the normal stance so the lowest wheel has exactly this clearance."""
    import mujoco
    if not math.isfinite(height_m) or height_m<=0:raise ValueError('Drop height must be positive and finite')
    m,d=context.model,context.data
    floor=m.geom('floor').id
    wheels=[m.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')]
    mujoco.mj_forward(m,d)
    clearance=lambda:min(mujoco.mj_geomDistance(m,d,g,floor,10.,None) for g in wheels)
    initial=float(clearance());joint=m.joint('floating_base');q=int(joint.qposadr[0])
    d.qpos[q+2]+=height_m-initial;d.qvel[:]=0.;mujoco.mj_forward(m,d)
    actual=float(clearance())
    if abs(actual-height_m)>1e-7:raise RuntimeError('Incorrect physical release clearance')
    return dict(requested_wheel_clearance_m=height_m,actual_wheel_clearance_m=actual,
        default_stance_clearance_m=initial,release_base_height_m=float(d.xpos[context.base_id,2]),
        release_max_abs_velocity=float(np.max(np.abs(d.qvel))))

class StationaryRecovery:
    def __init__(self):self.since=None;self.recovered=None
    def update(self,t,landed,good):
        self.since=(t if self.since is None else self.since) if landed and good else None
        self.recovered=t if self.since is not None and t-self.since>=1. else None

class DropMonitor(PayloadTrial):
    """Reuse the physical fall/contact checks, replacing payload commands and scoring."""
    def __init__(self,context,spec,out):
        super().__init__(context,spec,out)
        self.wheels={context.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
        self.landing_t=None;self.impact_vz=None;self.previous_vz=0.;self.recovery=StationaryRecovery()
        self.peak_landing_force=0.;self.peak_contact_force=0.;self.max_drift=0.;self.max_heading=0.
        self.origin=context.data.xpos[context.base_id,:2].copy()
        r=context.data.xmat[context.base_id].reshape(3,3);self.initial_yaw=math.atan2(r[1,0],r[0,0])
    def update_command(self,command,t):
        command[:]=0.
        self.phase='airborne' if self.landing_t is None else 'landing_recovery'
    def sample(self):
        import mujoco
        previous_count=len(self.rows);stop=super().sample()
        if self.failure=='NUMERICAL_ERROR':return True
        c=self.ctx;m,d=c.model,c.data;t=float(d.time);ground=False;self_contact=False;wheels=set();normal_sum=0.
        for i in range(d.ncon):
            con=d.contact[i]
            if con.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force);normal=abs(float(self.force[0]))
            if normal<=1e-6:continue
            a,b=int(con.geom1),int(con.geom2);ba,bb=m.geom_bodyid[a],m.geom_bodyid[b]
            self_contact |= bool(ba) and bool(bb)
            if bool(ba)!=bool(bb):
                ground=True;normal_sum+=normal;robot_g=a if ba else b
                if robot_g in self.wheels:wheels.add(robot_g)
        if self.landing_t is None and ground and self.failure is None:
            self.landing_t=t;self.impact_vz=self.previous_vz
            self.events.append(dict(event='FIRST_GROUND_CONTACT',t_s=t,pre_contact_vz_mps=self.impact_vz))
        self.previous_vz=float(d.qvel[c.base_dof_adr+2])
        self.peak_contact_force=max(self.peak_contact_force,normal_sum)
        if self.landing_t is not None and t-self.landing_t<=.25:self.peak_landing_force=max(self.peak_landing_force,normal_sum)
        r=d.xmat[c.base_id].reshape(3,3);yaw=math.atan2(r[1,0],r[0,0])
        heading=abs(math.degrees(wrap_angle(yaw-self.initial_yaw)))
        drift=float(np.linalg.norm(d.xpos[c.base_id,:2]-self.origin))
        self.max_drift=max(self.max_drift,drift);self.max_heading=max(self.max_heading,heading)
        row=self.rows[-1] if self.rows else None
        tilt=math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        planar=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]))
        good=(self.failure is None and not self_contact and len(wheels)>=3 and tilt<=15 and planar<=.1 and
              abs(self.filtered_yaw or 0.)<=.1 and heading<=10 and drift<=.25)
        was_recovered=self.recovery.recovered
        self.recovery.update(t,self.landing_t is not None,good)
        if was_recovered is None and self.recovery.recovered is not None:
            self.events.append(dict(event='STATIONARY_RECOVERY_HELD',t_s=t))
        if len(self.rows)>previous_count:
            row.update(phase=self.failure or ('airborne' if self.landing_t is None else 'landing_recovery'),
                wheel_contacts=len(wheels),total_normal_force_n=normal_sum,world_vz_mps=self.previous_vz,
                planar_drift_m=drift,heading_error_deg=heading,stationary_band=int(good))
        return stop or (self.recovery.recovered is not None and t-self.landing_t>=2.)
    def result(self):
        status=self.failure or ('PASS' if self.recovery.recovered is not None and not self.self_steps else
            'RECOVERED_WITH_SELF_CONTACT' if self.recovery.recovered is not None else
            'LANDED_NO_STATIONARY_RECOVERY' if self.landing_t is not None else 'NO_LANDING')
        return dict(status=status,valid=status!='NUMERICAL_ERROR',spec=asdict(self.spec),simulated_s=float(self.ctx.data.time),
            failure_s=self.failure_t,first_contact_s=self.landing_t,pre_contact_vertical_velocity_mps=self.impact_vz,
            peak_landing_normal_force_n=self.peak_landing_force,peak_total_normal_force_n=self.peak_contact_force,
            stationary_recovery_s=self.recovery.recovered,max_tilt_deg=self.max_tilt,min_base_height_m=self.min_height,
            max_planar_drift_m=self.max_drift,max_heading_error_deg=self.max_heading,
            self_contact_steps=self.self_steps,max_joint_torque_nm=self.max_torque)
