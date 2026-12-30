"""Rigid heavy-payload protocol and independent rollout measurements."""
from dataclasses import dataclass, asdict
import csv
import json
import math
from pathlib import Path
import numpy as np
from .horizontal_pushes import rate_average

PHASES = [('standing',0.,2.,0.,0.), ('cruise',2.,5.,6.5,0.),
          ('left_turn',5.,7.,6.5,1.5), ('right_turn',7.,9.,6.5,-1.5),
          ('recovery_straight',9.,11.,6.5,0.), ('brake_hold',11.,14.,0.,0.)]

@dataclass(frozen=True)
class PayloadSpec:
    payload_kg: float
    friction: float = .8
    sim_dt: float = .0005
    seed: int = 0
    def __post_init__(self):
        if not math.isfinite(self.payload_kg) or self.payload_kg <= 0:
            raise ValueError('Payload must be finite and positive')

def command_at(t):
    for name,start,end,vx,wz in PHASES:
        if t < end:return name,vx,wz
    return 'brake_hold',0.,0.

def phase_metrics(rows):
    result={}
    for name,start,end,vx,wz in PHASES:
        selected=[r for r in rows if r['phase']==name]
        complete=bool(selected and selected[-1]['t_s']>=end-.03)
        steady=[r for r in selected if r['t_s']>=start+(1. if name=='cruise' else .5)]
        mean=lambda key:float(np.mean([r[key] for r in steady])) if steady else None
        speed,yaw=mean('forward_mps'),mean('yaw_rad_s')
        metric=dict(reached=bool(selected),complete=complete,mean_forward_mps=speed,mean_yaw_rad_s=yaw)
        if vx:
            metric['speed_passed']=bool(complete and speed is not None and speed>=.8*vx)
        if wz:
            metric['yaw_ratio']=None if yaw is None else yaw/wz
            metric['yaw_passed']=bool(complete and yaw is not None and .7<=yaw/wz<=1.3)
        if not vx:
            # Require the final continuous second to be still, not merely an earlier stop.
            tail=[r for r in selected if r['t_s']>=end-1.]
            metric['hold_passed']=bool(complete and len(tail)>=48 and all(
                math.hypot(r['forward_mps'],r['lateral_mps'])<=.1 and
                abs(r['averaged_yaw_rad_s'])<=.1 and r['tilt_deg']<=15 for r in tail))
        result[name]=metric
    # A stalled robot cannot earn a successful braking result.
    entry=[r for r in rows if 10.8<=r['t_s']<11.]
    entry_speed=float(np.mean([math.hypot(r['forward_mps'],r['lateral_mps']) for r in entry])) if entry else None
    result['brake_hold']['entry_speed_mps']=entry_speed
    result['brake_hold']['braking_eligible']=bool(entry_speed is not None and entry_speed>=.5)
    result['brake_hold']['braking_passed']=result['brake_hold']['braking_eligible'] and result['brake_hold']['hold_passed']
    braking=[r for r in rows if r['phase']=='brake_hold']
    result['brake_hold']['travel_distance_m']=sum(math.hypot(b['x_m']-a['x_m'],b['y_m']-a['y_m']) for a,b in zip(braking,braking[1:])) if braking else None
    return result

class PayloadTrial:
    def __init__(self,context,spec,out):
        self.ctx,self.spec,self.out=context,spec,Path(out)
        self.rows=[];self.events=[];self.phase=None;self.next_trace=0.;self.last_time=-1.
        self.failure=None;self.failure_t=None;self.tip_since=None;self.body_since=None
        self.filtered_yaw=None;self.self_steps=0;self.max_tilt=0.;self.max_torque=0.
        self.min_height=float('inf');self.force=np.zeros(6)
    def update_command(self,command,t):
        phase,vx,wz=command_at(t);command[:]=[vx,0.,wz]
        if phase!=self.phase:self.events.append(dict(t_s=float(t),phase=phase,command_vx=vx,command_wz=wz))
        self.phase=phase
    def fail(self,reason):
        if self.failure is None:self.failure,self.failure_t=reason,float(self.ctx.data.time)
    def sample(self):
        import mujoco
        c=self.ctx;d=c.data;m=c.model;t=float(d.time);base=c.base_id
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or t<self.last_time:
            self.fail('NUMERICAL_ERROR');return True
        self.last_time=t
        r=d.xmat[base].reshape(3,3);yaw=math.atan2(r[1,0],r[0,0])
        v=d.qvel[c.base_dof_adr:c.base_dof_adr+3]
        forward=float(np.dot(v[:2],[math.cos(yaw),math.sin(yaw)]))
        lateral=float(np.dot(v[:2],[-math.sin(yaw),math.cos(yaw)]))
        rate=float(d.cvel[base,2]);tilt=math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        self.filtered_yaw=rate_average(self.filtered_yaw,rate,self.spec.sim_dt,.1)
        trunk=self_contact=False
        for i in range(d.ncon):
            contact=d.contact[i]
            if contact.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self.force)
            if abs(self.force[0])<=1e-6:continue
            a,b=(int(m.geom_bodyid[g]) for g in (contact.geom1,contact.geom2))
            self_contact |= a!=0 and b!=0
            trunk |= (a==base and b==0) or (b==base and a==0)
        self.self_steps+=int(self_contact)
        self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>60 else None
        self.body_since=(t if self.body_since is None else self.body_since) if trunk else None
        if self.tip_since is not None and t-self.tip_since>=.2:self.fail('FALL')
        if self.body_since is not None and t-self.body_since>=.05:self.fail('TRUNK_GROUND_CONTACT')
        self.max_tilt=max(self.max_tilt,tilt);self.min_height=min(self.min_height,float(d.xpos[base,2]))
        self.max_torque=max(self.max_torque,float(np.max(np.abs(d.qfrc_actuator[c.dof_idx]))))
        if t+1e-8>=self.next_trace:
            self.rows.append(dict(t_s=t,phase=self.phase,x_m=float(d.xpos[base,0]),y_m=float(d.xpos[base,1]),
                height_m=float(d.xpos[base,2]),forward_mps=forward,lateral_mps=lateral,yaw_rad_s=rate,
                averaged_yaw_rad_s=self.filtered_yaw,tilt_deg=tilt,self_contact=int(self_contact)))
            self.next_trace=t+.02
        return t>=14. or (self.failure_t is not None and t-self.failure_t>=.75)
    def result(self):
        # Post-failure footage is retained, but cannot establish maneuver coverage.
        phases=phase_metrics([r for r in self.rows if self.failure_t is None or r['t_s']<=self.failure_t])
        passed=all(p['complete'] and all(v for k,v in p.items() if k.endswith('_passed')) for p in phases.values())
        status=self.failure or ('PASS' if passed and not self.self_steps else 'SURVIVED_DEGRADED_PERFORMANCE')
        return dict(payload_kg=self.spec.payload_kg,status=status,valid=self.failure!='NUMERICAL_ERROR',
            failure_s=self.failure_t,simulated_s=float(self.ctx.data.time),phases=phases,
            max_tilt_deg=self.max_tilt,min_base_height_m=self.min_height,
            max_joint_torque_nm=self.max_torque,self_contact_steps=self.self_steps,
            self_contact_duration_s=self.self_steps*self.spec.sim_dt)
    def write(self,result):
        with (self.out/'trace.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2))
        (self.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
