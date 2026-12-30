#!/usr/bin/env python3
"""Run one selected wheel OR one simultaneously failing wheel group."""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from RegrousBenchmark.wheel_failure import WheelFailureSpec,WheelFailureTrial
from RegrousBenchmark.horizontal_pushes import ensure_scene


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def video(directory,spec,result):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',15)
    except OSError:font=ImageFont.load_default()
    reader=io.get_reader(directory/'simulation.mp4');fps=reader.get_meta_data()['fps'];preview=False
    trace=np.genfromtxt(directory/'trace.csv',delimiter=',',names=True)
    with io.get_writer(directory/'video.mp4',fps=fps,codec='libx264',macro_block_size=1,quality=7) as writer:
        phases=json.loads((directory/'events.json').read_text()) if (directory/'events.json').exists() else []
        for i,frame in enumerate(reader):
            t=i/fps;active=result['fault_start_s'] is not None and t>=result['fault_start_s']
            picture=Image.fromarray(frame);draw=ImageDraw.Draw(picture)
            label='+'.join(spec.failed_wheels);count=len(spec.failed_wheels)
            phase=f'{label} POWER OFF | passive wheel rotation remains' if active else 'ESTABLISHING CRUISE | all motors powered'
            commands=[p for p in phases if p['event']=='COMMAND_PHASE' and p['t_s']<=t]
            if commands:
                current=commands[-1]
                phase=f"{current['phase'].upper()} | yaw command {current['cmd_yaw_rad_s']:+.1f} rad/s | motors stay OFF" if active else phase
            if result['failure_s'] is not None and t>=result['failure_s']:phase=result['status']
            row=trace[max(0,min(len(trace)-1,int(np.searchsorted(trace['t_s'],t,side='right')-1)))]
            draw.rectangle((0,0,640,74),fill=(15,23,32))
            for j,line in enumerate([f'{count}-WHEEL FAILURE | {label} | command {spec.speed_mps:g} m/s',
                f"t={t:.2f}s | actual vx={row['forward_mps']:.2f} m/s | actual yaw={row['yaw_rate']:+.2f} rad/s",phase]):
                draw.text((10,3+23*j),line,font=font,fill=(255,100,80) if active else 'white')
            draw.rectangle((508,78,639,221),fill=(15,23,32));draw.text((515,81),'BODY TOP VIEW',font=font,fill='white')
            draw.rectangle((560,115,586,182),outline='white',width=2)
            for leg,(x,y) in {'FL':(542,127),'FR':(605,127),'RL':(542,170),'RR':(605,170)}.items():
                color=(255,60,40) if active and leg in spec.failed_wheels else (100,220,140)
                draw.ellipse((x-6,y-6,x+6,y+6),fill=color)
                draw.text((x-10,y-23),leg,font=font,fill='white')
            draw.text((516,199),f'{count if active else 0} motors OFF',font=font,fill='white')
            writer.append_data(np.asarray(picture))
            if not preview and active and t>=result['fault_start_s']+.2:picture.save(directory/'preview.png');preview=True
        if not preview and 'picture' in locals():picture.save(directory/'preview.png')
    reader.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path,required=True);parser.add_argument('--deploy',type=Path)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--wheel',choices=['FL','FR','RL','RR'],help='Exactly one wheel; default FL')
    selection.add_argument('--wheels',choices=['FL','FR','RL','RR'],nargs='+',help='Selected motors fail simultaneously')
    parser.add_argument('--speed',type=float,default=6.5);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--maneuver',choices=['straight','hard_turns'],default='straight')
    parser.add_argument('--turn-rate',type=float,default=1.5)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/single_wheel_failure')
    parser.add_argument('--force',action='store_true');parser.add_argument('--no-video',action='store_true')
    args=parser.parse_args()
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    for k in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE','XT_EST_RESIDUAL_DIAGNOSTICS_OUT'):os.environ.pop(k,None)
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'benchmark'))
    from spec import load_submission
    sub=load_submission(args.submission);deploy=(args.deploy or sub.deploy).resolve()
    import yaml
    deploy_cfg=yaml.safe_load(deploy.read_text())
    if args.speed>float(deploy_cfg['twist_command']['lin_vel_x'][1]):parser.error('speed exceeds envelope')
    yaw_limits=deploy_cfg['twist_command']['ang_vel_z']
    if args.maneuver=='hard_turns' and not (float(yaw_limits[0])<=-args.turn_rate and args.turn_rate<=float(yaw_limits[1])):
        parser.error('hard turn rate exceeds declared yaw envelope')
    wheels=args.wheels or [args.wheel or 'FL']
    spec=WheelFailureSpec(wheel=wheels[0],additional_wheels=tuple(wheels[1:]),speed_mps=args.speed,seed=args.seed,
                         maneuver=args.maneuver,turn_rate_rad_s=args.turn_rate)
    out=args.out.resolve();directory=out/'runs'/spec.rid;directory.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'RegrousBenchmark/wheel_failure.py',ROOT/'RegrousBenchmark/horizontal_pushes.py',
        ROOT/'scripts/sim2sim_mujoco_dhav1w.py',ROOT/'scripts/_actuator.py',ROOT/'scripts/_scene_load.py',
        ROOT/'scripts/_scene_builder.py',ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml',
        ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py']
    test='single_wheel_failure' if len(spec.failed_wheels)==1 else 'multi_wheel_failure'
    manifest=dict(test=test,spec=asdict(spec),policy=str(sub.policy),policy_sha256=sha(sub.policy),
        deploy=str(deploy),deploy_sha256=sha(deploy),sources={str(p.relative_to(ROOT)):sha(p) for p in files},
        python=sys.executable,video=not args.no_video,motor_curve='hardware')
    agent=sub.policy.parent/'params/agent.yaml'
    if not agent.is_file():agent=sub.policy.parent/'agent.yaml'
    if agent.is_file():manifest['agent_sha256']=sha(agent)
    manifest['case_key']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    path=directory/'result.json';cached=False
    if path.exists() and not args.force:
        old=json.loads(path.read_text());cached=old.get('case_key')==manifest['case_key'] and old.get('valid') and (args.no_video or (directory/'video.mp4').exists())
    if cached:result=old;print('Cached:',spec.rid)
    else:
        for name in ('result.json','video.mp4','simulation.mp4','preview.png'):(directory/name).unlink(missing_ok=True)
        (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
        (directory/'command.json').write_text(json.dumps([sys.executable,*sys.argv],indent=2))
        print('Running simultaneous wheel group:','+'.join(spec.failed_wheels),flush=True)
        with (directory/'log.txt').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            context=None;trial=None
            try:
                sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
                scene=ensure_scene(spec)
                cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(deploy),
                    '--cmd-vel',str(spec.speed_mps),'0','0','--duration',str(spec.trigger_timeout_s+spec.post_fault_duration_s+1),
                    '--sim-timestep',str(spec.sim_dt),'--seed',str(spec.seed),'--motor-curve','hardware','--derate','off',
                    '--cam-mode','static','--cam-distance','3.5','--cam-azimuth','110','--cam-elevation','-24']
                if not args.no_video:cli+=['--video-out',str(directory/'simulation.mp4'),'--video-width','640','--video-height','368']
                context=driver.build_context(driver._build_parser().parse_args(cli));trial=WheelFailureTrial(context,spec,directory)
                m=context.model;dof=trial.fault.dof_id
                passive={k:getattr(m,k).copy() for k in ('dof_damping','dof_frictionloss','dof_armature')}
                manifest['runtime']=dict(robot_mass_kg=float(m.body_subtreemass[context.base_id]),
                    actuator_names=list(context.actuator.names),failed_actuator_id=trial.fault.actuator_id,failed_dof_id=dof,
                    failed_joint_damping=float(m.dof_damping[dof]),failed_joint_frictionloss=float(m.dof_frictionloss[dof]),
                    failed_joint_armature=float(m.dof_armature[dof]),sim_dt_s=float(m.opt.timestep),
                    failed_motors={leg:dict(actuator_id=f.actuator_id,dof_id=f.dof_id,
                        damping=float(m.dof_damping[f.dof_id]),frictionloss=float(m.dof_frictionloss[f.dof_id]),
                        armature=float(m.dof_armature[f.dof_id])) for leg,f in trial.fault.faults.items()},
                    effort_limits_nm=context.actuator.effort.tolist(),no_load_rad_s=context.actuator.v_nl_net.tolist())
                (directory/'spec.json').write_text(json.dumps(manifest,indent=2));(directory/'scene.xml').write_text(scene.read_text())
                driver._rollout(**vars(context),scenario_monitor=trial,scenario_controller=trial,scenario_command=trial.update_command)
                result=trial.result()
                result['passive_parameters_unchanged']=all(np_equal(getattr(m,k),v) for k,v in passive.items())
                if not result['passive_parameters_unchanged']:result.update(valid=False,status='INVALID_PASSIVE_PARAMETERS')
                trial.write(result)
                if not args.no_video:video(directory,spec,result)
            except Exception as error:
                traceback.print_exc();result=dict(status='ERROR',valid=False,eligible=False,error=str(error),spec=asdict(spec))
            finally:
                result.update(case_key=manifest['case_key'],policy_sha256=manifest['policy_sha256'],
                    video='video.mp4' if (directory/'video.mp4').exists() else None)
                if trial is not None:trial.write(result)
                else:path.write_text(json.dumps(result,indent=2))
                if context is not None and context.renderer is not None:context.renderer.close()
    (out/'summary.json').write_text(json.dumps(dict(test=test,results=[result]),indent=2))
    link=f'runs/{spec.rid}/video.mp4'
    lines=['# Wheel power-loss validation','',f'Wheels disabled together: **{" + ".join(spec.failed_wheels)}**. Result: **{result["status"]}**.',
        '',f'[Full video]({link})','',f'- Command: {spec.speed_mps:g} m/s; no autopilot, no external push.',
        f'- Trigger time: {result.get("fault_start_s")} s; actual entry speed: {result.get("entry_speed_mps")} m/s.',
        f'- Verified zero powered torque: {result.get("verified_zero_powered_torque")}.',
        f'- Final-second mean speed: {result.get("mean_forward_final_second_mps")} m/s.',
        f'- Peak heading deviation: {result.get("max_heading_error_deg")} degrees.',
        f'- Peak lateral drift: {result.get("max_lateral_drift_m")} m.',
        '', 'Passive damping/friction and wheel rotation remain; this is not a locked-wheel test.']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2));print(f'Results: {out}')
    if not result['valid']:raise SystemExit(1)


def np_equal(a,b):
    import numpy as np
    return bool(np.array_equal(a,b))


if __name__=='__main__':main()
