"""Selected wheel motors lose powered torque together after measured cruise."""
from __future__ import annotations

import csv
from dataclasses import asdict,dataclass
import json
import math
from pathlib import Path

import numpy as np

from .horizontal_pushes import rate_average,wrap_angle


@dataclass(frozen=True)
class WheelFailureSpec:
    wheel: str='FL'
    additional_wheels: tuple[str,...]=()
    maneuver: str='straight'
    turn_rate_rad_s: float=1.5
    fault_straight_s: float=1.
    turn_hold_s: float=2.
    final_straight_s: float=2.
    speed_mps: float=6.5
    friction: float=.8
    sim_dt: float=.0005
    seed: int=0
    earliest_failure_s: float=2.
    cruise_hold_s: float=.5
    cruise_fraction: float=.8
    trigger_timeout_s: float=10.
    observation_s: float=6.
    recovery_hold_s: float=1.

    def __post_init__(self):
        object.__setattr__(self,'additional_wheels',tuple(self.additional_wheels))
        if any(w not in ('FL','FR','RL','RR') for w in self.failed_wheels):raise ValueError('Unknown wheel')
        if len(set(self.failed_wheels))!=len(self.failed_wheels):raise ValueError('Duplicate wheel selection')
        if self.maneuver not in ('straight','hard_turns'):raise ValueError('Unknown maneuver')
        for name,value in asdict(self).items():
            if isinstance(value,float) and (not math.isfinite(value) or value<=0):
                raise ValueError(f'{name} must be finite and positive')
        if not 0<self.cruise_fraction<=1:raise ValueError('invalid cruise fraction')
        if self.trigger_timeout_s<=self.earliest_failure_s+self.cruise_hold_s:raise ValueError('invalid trigger timing')
        if self.observation_s<self.recovery_hold_s:raise ValueError('invalid observation timing')
        if self.final_straight_s<self.recovery_hold_s:raise ValueError('Final straight phase must allow recovery hold')

    @property
    def failed_wheels(self):return (self.wheel,*self.additional_wheels)

    @property
    def rid(self):
        suffix='_hard_turns' if self.maneuver=='hard_turns' else ''
        return f'wheel_failure_{"_".join(self.failed_wheels)}{suffix}_s{self.seed}'

    @property
    def post_fault_duration_s(self):
        return self.fault_straight_s+2*self.turn_hold_s+self.final_straight_s if self.maneuver=='hard_turns' else self.observation_s


def maneuver_phase(spec,elapsed):
    if spec.maneuver=='straight':return 'fault_straight',0.
    if elapsed<spec.fault_straight_s:return 'fault_straight',0.
    if elapsed<spec.fault_straight_s+spec.turn_hold_s:return 'hard_left',spec.turn_rate_rad_s
    if elapsed<spec.fault_straight_s+2*spec.turn_hold_s:return 'hard_right',-spec.turn_rate_rad_s
    return 'final_straight',0.


def turn_metrics(rows,spec,entry_speed):
    results={}
    for phase,command in (('hard_left',spec.turn_rate_rad_s),('hard_right',-spec.turn_rate_rad_s)):
        phase_rows=[r for r in rows if r.get('phase')==phase]
        reached=bool(phase_rows)
        span=phase_rows[-1]['t_s']-phase_rows[0]['t_s'] if reached else 0.
        complete=span>=spec.turn_hold_s-.05
        steady=[r for r in phase_rows if r['t_s']>=phase_rows[0]['t_s']+.3] if reached else []
        actual=float(np.mean([r['yaw_rate'] for r in steady])) if steady else None
        speed=float(np.mean([r['forward_mps'] for r in steady])) if steady else None
        ratio=None if actual is None else actual/command
        yaw_passed=bool(complete and ratio is not None and .7<=ratio<=1.3)
        speed_passed=bool(complete and speed is not None and speed>=.8*entry_speed)
        passed=yaw_passed and speed_passed
        results[phase]=dict(reached=reached,complete_phase=complete,samples=len(steady),command_yaw_rad_s=command,
            achieved_mean_yaw_rad_s=actual,yaw_ratio=ratio,mean_forward_mps=speed,
            yaw_tracking_passed=yaw_passed,speed_retention_passed=speed_passed,passed=passed)
    return results


class ZeroTorqueFault:
    """Override only one motor control, after the driver's normal torque computation."""
    def __init__(self,model,actuator_id,dof_id):
        import mujoco
        if not 0<=actuator_id<model.nu or not 0<=dof_id<model.nv:raise ValueError('Invalid actuator/DOF')
        if model.actuator_trntype[actuator_id]!=int(mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError('Wheel must have a direct joint actuator')
        joint=model.actuator_trnid[actuator_id,0]
        if model.jnt_dofadr[joint]!=dof_id:raise ValueError('Actuator does not drive selected DOF')
        self.actuator_id,self.dof_id=int(actuator_id),int(dof_id)
        self.requested_ctrl=0.;self.steps=0;self.max_actual_torque=0.

    def apply(self,data):
        self.requested_ctrl=float(data.ctrl[self.actuator_id])
        data.ctrl[self.actuator_id]=0.
        self.steps+=1

    def verify(self,data):
        values=np.array([data.ctrl[self.actuator_id],data.actuator_force[self.actuator_id],
                         data.qfrc_actuator[self.dof_id]])
        self.max_actual_torque=max(self.max_actual_torque,abs(float(values[2])))
        return bool(np.isfinite(values).all() and np.abs(values).max()<=1e-8)


class WheelTorqueFaults:
    """All selected overrides run before the same physics step: simultaneous loss."""
    def __init__(self,model,mapping):
        if not mapping:raise ValueError('Need at least one wheel')
        self.faults={leg:ZeroTorqueFault(model,*indices) for leg,indices in mapping.items()}
        self.primary=next(iter(self.faults.values()))
        self.actuator_id,self.dof_id=self.primary.actuator_id,self.primary.dof_id

    @property
    def requested_ctrl(self):return self.primary.requested_ctrl
    @property
    def steps(self):return self.primary.steps
    @property
    def max_actual_torque(self):return max(f.max_actual_torque for f in self.faults.values())

    def apply(self,data):
        for fault in self.faults.values():fault.apply(data)

    def verify(self,data):
        checks=[fault.verify(data) for fault in self.faults.values()]
        return all(checks)


class WheelFailureTrial:
    def __init__(self,context,spec,out):
        import mujoco
        self.ctx,self.spec,self.out=context,spec,Path(out)
        self.base=context.base_id
        self.slot=list(context.actuator.names).index(f'{spec.wheel}_wheel_joint')
        self.slots={leg:list(context.actuator.names).index(f'{leg}_wheel_joint') for leg in spec.failed_wheels}
        self.fault=WheelTorqueFaults(context.model,{leg:(context.act_idx[i],context.dof_idx[i]) for leg,i in self.slots.items()})
        self.wheel_geoms=[context.model.geom(f'{leg}_wheel_collision').id for leg in spec.failed_wheels]
        self.active=False;self.fault_t=self.entry_speed=self.reference_yaw=None
        self.origin=None;self.cruise_since=None;self.band_since=None;self.controlled_t=None
        self.failure=self.failure_t=None;self.tip_since=self.body_since=None
        self.filtered_yaw=None;self.last_time=-1.;self.next_trace=0.
        self.rows=[];self.events=[];self.self_steps=0;self.pairs={}
        self.max_heading=self.max_tilt=self.max_drift=self.max_other_wheel_torque=0.
        self.min_speed=None;self.verified=True
        self.phase='healthy_approach';self.last_command_phase=None;self.target_heading=None
        m=context.model;self.robot=m.geom_bodyid!=0;self._force=np.zeros(6)
        self.names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g) for g in range(m.ngeom)]

    def event(self,name,**kw):self.events.append(dict(t_s=float(self.ctx.data.time),event=name,**kw))

    def state(self):
        d=self.ctx.data;r=d.xmat[self.base].reshape(3,3)
        yaw=math.atan2(float(r[1,0]),float(r[0,0]));v=d.qvel[self.ctx.base_dof_adr:self.ctx.base_dof_adr+3]
        forward=float(np.dot(v[:2],[math.cos(yaw),math.sin(yaw)]))
        lateral=float(np.dot(v[:2],[-math.sin(yaw),math.cos(yaw)]))
        tilt=math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        return yaw,forward,lateral,float(d.cvel[self.base,2]),tilt

    def before_step(self):
        d=self.ctx.data;sp=self.spec;t=float(d.time)
        yaw,forward,lateral,rate,tilt=self.state()
        if not self.active and self.failure is None:
            rate=rate if self.filtered_yaw is None else self.filtered_yaw
            good=forward>=sp.cruise_fraction*sp.speed_mps and abs(lateral)<=.3 and abs(rate)<=.2 and tilt<=15
            self.cruise_since=(t if self.cruise_since is None else self.cruise_since) if good else None
            if (t>=sp.earliest_failure_s and self.cruise_since is not None and
                t-self.cruise_since>=sp.cruise_hold_s and t<sp.trigger_timeout_s):
                self.active=True;self.fault_t=t;self.entry_speed=forward;self.reference_yaw=yaw
                self.origin=d.xpos[self.base,:2].copy()
                self.target_heading=yaw
                self.event('WHEEL_POWER_LOSS',wheels=list(sp.failed_wheels),simultaneous=True,entry_forward_mps=forward,
                           actuator_ids={leg:f.actuator_id for leg,f in self.fault.faults.items()},
                           dof_ids={leg:f.dof_id for leg,f in self.fault.faults.items()})
        if self.active:self.fault.apply(d)

    def update_command(self,command,t):
        phase,rate=maneuver_phase(self.spec,t-self.fault_t) if self.active else ('healthy_approach',0.)
        command[:]=[self.spec.speed_mps,0.,rate]
        self.phase=phase
        if phase!=self.last_command_phase:
            self.event('COMMAND_PHASE',phase=phase,cmd_forward_mps=float(command[0]),cmd_yaw_rad_s=float(command[2]))
            self.last_command_phase=phase

    def fail(self,name):
        if self.failure is None:self.failure,self.failure_t=name,float(self.ctx.data.time);self.event(name)

    def sample(self):
        import mujoco
        c=self.ctx;d=c.data;m=c.model;sp=self.spec;t=float(d.time)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or t<self.last_time:
            self.fail('NUMERICAL_ERROR');return True
        self.last_time=t
        yaw,forward,lateral,rate,tilt=self.state()
        self.filtered_yaw=rate_average(self.filtered_yaw,rate,sp.sim_dt,.1)
        self_contact=body_contact=False
        for i in range(d.ncon):
            con=d.contact[i];a,b=int(con.geom1),int(con.geom2)
            if con.efc_address<0:continue
            mujoco.mj_contactForce(m,d,i,self._force)
            if abs(self._force[0])<=1e-6:continue
            if self.robot[a] and self.robot[b]:
                self_contact=True;pair=' | '.join(sorted((self.names[a],self.names[b])))
                self.pairs[pair]=self.pairs.get(pair,0)+1
            elif bool(self.robot[a])!=bool(self.robot[b]):
                g=a if self.robot[a] else b;body_contact |= m.geom_bodyid[g]==self.base
        self.self_steps+=int(self_contact)
        self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>60 else None
        self.body_since=(t if self.body_since is None else self.body_since) if body_contact else None
        if self.tip_since is not None and t-self.tip_since>=.2:self.fail('FALL')
        if self.body_since is not None and t-self.body_since>=.05:self.fail('TRUNK_GROUND_CONTACT')
        heading=drift=0.
        wheel_torque=[float(d.qfrc_actuator[c.dof_idx[i]]) for i in (3,7,11,15)]
        if self.active:
            self.verified &= self.fault.verify(d)
            if not self.verified:self.fail('INVALID_FAULT_INJECTION')
            self.target_heading+=float(c.cmd_vel[2])*sp.sim_dt
            heading=math.degrees(wrap_angle(yaw-self.target_heading))
            drift=float(np.dot(d.xpos[self.base,:2]-self.origin,[-math.sin(self.reference_yaw),math.cos(self.reference_yaw)]))
            self.max_heading=max(self.max_heading,abs(heading));self.max_tilt=max(self.max_tilt,tilt)
            self.max_drift=max(self.max_drift,abs(drift));self.min_speed=forward if self.min_speed is None else min(self.min_speed,forward)
            disabled_slots={slot//4 for slot in self.slots.values()}
            others=[abs(wheel_torque[i]) for i in range(4) if i not in disabled_slots]
            self.max_other_wheel_torque=max(self.max_other_wheel_torque,max(others,default=0.))
            good=(abs(forward-self.entry_speed)<=.2*self.entry_speed and abs(lateral)<=.3 and
                  abs(self.filtered_yaw)<=.2 and tilt<=15 and abs(heading)<=10)
            if sp.maneuver=='hard_turns':good=good and self.phase=='final_straight'
            self.band_since=(t if self.band_since is None else self.band_since) if good else None
            if not good:self.controlled_t=None
            if self.band_since is not None and t-self.band_since>=sp.recovery_hold_s and self.controlled_t is None:
                self.controlled_t=t;self.event('CONTROL_BAND_HELD')
        if t+1e-8>=self.next_trace:
            row=dict(t_s=t,x_m=float(d.xpos[self.base,0]),y_m=float(d.xpos[self.base,1]),
                forward_mps=forward,lateral_mps=lateral,yaw_rate=rate,averaged_yaw_rate=self.filtered_yaw,
                phase=self.phase,command_vx_mps=float(c.cmd_vel[0]),command_wz_rad_s=float(c.cmd_vel[2]),
                tilt_deg=tilt,heading_error_deg=heading,lateral_drift_m=drift,fault_active=int(self.active),
                failed_wheel_rad_s=float(d.qvel[self.fault.dof_id]),
                requested_motor_ctrl=self.fault.requested_ctrl if self.active else float(d.ctrl[self.fault.actuator_id]),
                applied_motor_ctrl=float(d.ctrl[self.fault.actuator_id]),
                actual_failed_motor_torque_nm=float(d.qfrc_actuator[self.fault.dof_id]),
                failed_wheel_passive_torque_nm=float(d.qfrc_passive[self.fault.dof_id]),
                self_contact=int(self_contact),trunk_contact=int(body_contact))
            row.update({f'{leg}_wheel_torque_nm':wheel_torque[i] for i,leg in enumerate(('FL','FR','RL','RR'))})
            for leg,fault in self.fault.faults.items():
                row.update({f'{leg}_requested_ctrl':fault.requested_ctrl if self.active else float(d.ctrl[fault.actuator_id]),
                    f'{leg}_applied_ctrl':float(d.ctrl[fault.actuator_id]),
                    f'{leg}_wheel_rad_s':float(d.qvel[fault.dof_id]),
                    f'{leg}_passive_torque_nm':float(d.qfrc_passive[fault.dof_id])})
            self.rows.append(row);self.next_trace=t+.02
        if self.failure_t is not None and t-self.failure_t>=.75:return True
        if not self.active:return t>=sp.trigger_timeout_s
        return t>=self.fault_t+sp.post_fault_duration_s

    def decorate(self,scene):
        if not self.active:return
        import mujoco
        for gid in self.wheel_geoms:
            if scene.ngeom>=scene.maxgeom:break
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.115,.115,.115]),
                self.ctx.data.geom_xpos[gid],np.eye(3).reshape(-1),np.array([1.,.05,.05,.4],dtype=np.float32))
            scene.ngeom+=1

    def result(self):
        turns=turn_metrics(self.rows,self.spec,self.entry_speed) if self.active and self.spec.maneuver=='hard_turns' else {}
        if self.failure:status=self.failure
        elif not self.active:status='ENTRY_CONDITION_NOT_REACHED'
        elif turns and not all(p['passed'] for p in turns.values()):
            status='SURVIVED_REDUCED_TURN_SPEED' if all(p['yaw_tracking_passed'] for p in turns.values()) else 'SURVIVED_FAILED_TURN_TRACKING'
        elif self.controlled_t is None:status='SURVIVED_DEGRADED_CONTROL'
        elif self.self_steps:status='CONTROLLED_WITH_SELF_CONTACT'
        else:status='PASS_CONTROLLED_MOTION'
        recent=[r for r in self.rows if self.active and r['t_s']>=max(self.fault_t,self.ctx.data.time-1)]
        mean=float(np.mean([r['forward_mps'] for r in recent])) if recent else None
        return dict(status=status,valid=status not in ('NUMERICAL_ERROR','INVALID_FAULT_INJECTION'),
            eligible=self.active,spec=asdict(self.spec),fault_start_s=self.fault_t,entry_speed_mps=self.entry_speed,
            failed_wheels=list(self.spec.failed_wheels),failure_count=len(self.spec.failed_wheels),
            maneuver=self.spec.maneuver,turning_metrics=turns,
            verified_zero_powered_torque=self.active and self.verified,
            max_failed_motor_torque_after_fault_nm=self.fault.max_actual_torque,
            max_failed_motor_torque_by_wheel_nm={leg:f.max_actual_torque for leg,f in self.fault.faults.items()},
            max_other_wheel_torque_after_fault_nm=self.max_other_wheel_torque,
            controlled_motion_confirmed_s=self.controlled_t,simulated_s=float(self.ctx.data.time),failure_s=self.failure_t,
            mean_forward_final_second_mps=mean,
            retained_speed_fraction=None if mean is None else mean/self.entry_speed,
            min_forward_after_fault_mps=self.min_speed,max_heading_error_deg=self.max_heading,
            max_lateral_drift_m=self.max_drift,max_tilt_deg=self.max_tilt,
            self_contact_steps=self.self_steps,self_contact_pairs=self.pairs,
            fault_steps=self.fault.steps,
            note='Selected motors fail simultaneously. Zero powered torque; passive damping/friction and wheel rotation remain.')

    def write(self,result):
        if self.rows:
            with (self.out/'trace.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        (self.out/'events.json').write_text(json.dumps(self.events,indent=2))
        (self.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
