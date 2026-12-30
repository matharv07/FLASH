#!/usr/bin/env python3
"""Moving pushes: 500/700/900 N; shared runner also supports the separate standing test."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from RegrousBenchmark.horizontal_pushes import PushSpec,PushTrial,ensure_scene


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotate_video(directory,spec,result):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',15)
    except OSError:font=ImageFont.load_default()
    reader=imageio.get_reader(directory/'simulation.mp4');fps=reader.get_meta_data()['fps']
    preview=False;start=result['push_start_s']
    with imageio.get_writer(directory/'video.mp4',fps=fps,codec='libx264',macro_block_size=1,quality=7) as writer:
        for i,frame in enumerate(reader):
            t=i/fps;picture=Image.fromarray(frame);draw=ImageDraw.Draw(picture)
            active=start is not None and start<=t<start+spec.pulse_s
            waiting='WAITING FOR STILLNESS' if spec.motion=='standing' else 'ESTABLISHING CRUISE'
            phase=waiting if start is None or t<start else ('PUSH ACTIVE' if active else 'RECOVERY OBSERVATION')
            if result.get('failure_s') is not None and t>=result['failure_s']:phase=result['status']
            draw.rectangle((0,0,picture.width,74),fill=(15,23,32))
            mode='STANDING' if spec.motion=='standing' else 'MOVING'
            lines=[f'{mode} | {spec.force_n:g} N | {spec.direction_deg:g} deg ({spec.direction_name})',
                f't={t:.2f}s | {spec.pulse_s:g}s COM pulse | command {spec.speed_mps:g} m/s',phase]
            for j,line in enumerate(lines):draw.text((10,3+j*23),line,font=font,fill=(255,100,80) if active else 'white')
            # Top view in the body frame AT pulse start, not a world-camera arrow.
            draw.rectangle((510,78,638,221),fill=(15,23,32))
            draw.text((518,80),'BODY TOP VIEW',font=font,fill='white')
            cx,cy=574,155;draw.rounded_rectangle((cx-10,cy-22,cx+10,cy+22),radius=4,outline='white',width=2)
            draw.text((cx-8,103),'F',font=font,fill='white')
            a=math.radians(spec.direction_deg)
            end=(cx-48*math.sin(a),cy-48*math.cos(a))
            color=(255,60,40) if active else (255,185,70)
            draw.line((cx,cy,*end),fill=color,width=4)
            for offset in (-.5,.5):
                tail=(end[0]+12*math.sin(a+offset),end[1]+12*math.cos(a+offset))
                draw.line((*end,*tail),fill=color,width=3)
            draw.text((517,199),'push direction',font=font,fill=color)
            writer.append_data(np.asarray(picture))
            if not preview and active:
                picture.save(directory/'preview.png');preview=True
        if not preview and 'picture' in locals():picture.save(directory/'preview.png')
    reader.close()


def run_case(path):
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    for key in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE','XT_EST_RESIDUAL_DIAGNOSTICS_OUT'):
        os.environ.pop(key,None)
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'scripts'))
    import sim2sim_mujoco_dhav1w as driver
    manifest=json.loads(path.read_text());spec=PushSpec(**manifest['spec']);directory=path.parent
    scene=ensure_scene(spec)
    duration=spec.trigger_timeout_s+spec.pulse_s+spec.observation_s+1
    cli=['--model',str(scene),'--policy',manifest['policy'],'--deploy-cfg',manifest['deploy'],
        '--cmd-vel',str(spec.speed_mps),'0','0','--duration',str(duration),
        '--sim-timestep',str(spec.sim_dt),'--seed',str(spec.seed),'--motor-curve',manifest['motor_curve'],
        '--derate','off','--cam-mode','static','--cam-distance','3.5','--cam-azimuth','110','--cam-elevation','-24']
    if manifest['video']:cli+=['--video-out',str(directory/'simulation.mp4'),'--video-width','640','--video-height','368']
    context=driver.build_context(driver._build_parser().parse_args(cli))
    trial=PushTrial(context,spec,directory)
    m=context.model
    manifest['runtime']=dict(robot_mass_kg=float(m.body_subtreemass[context.base_id]),
        sim_dt_s=float(m.opt.timestep),policy_dt_s=float(context.policy_dt),
        actuator_names=list(context.actuator.names),effort_limits_nm=context.actuator.effort.tolist(),
        no_load_rad_s=context.actuator.v_nl_net.tolist(),
        floor_friction=m.geom_friction[m.geom('floor').id].tolist(),
        force_application='mjData.xfrc_applied[base,:3], world axes at body COM; no external torque',
        direction_frame='body heading at trigger; fixed world vector throughout pulse')
    path.write_text(json.dumps(manifest,indent=2));(directory/'scene.xml').write_text(scene.read_text())
    try:
        driver._rollout(**vars(context),scenario_monitor=trial,scenario_controller=trial)
        result=trial.result()
        if manifest['video']:annotate_video(directory,spec,result)
    except Exception as error:
        result=dict(status='ERROR',valid=False,eligible=False,error=str(error),spec=asdict(spec))
        traceback.print_exc();raise
    finally:
        context.data.xfrc_applied[context.base_id,:]=0.
        if 'result' in locals():
            result.update(case_key=manifest['case_key'],policy_sha256=manifest['policy_sha256'],
                video='video.mp4' if (directory/'video.mp4').is_file() else None)
            trial.write(result)
        if context.renderer is not None:context.renderer.close()


def summarize(out,manifests):
    results=[json.loads((out/'runs'/PushSpec(**m['spec']).rid/'result.json').read_text()) for m in manifests]
    standing=results[0]['spec'].get('motion')=='standing'
    test='standing_pushes' if standing else 'horizontal_pushes'
    (out/'summary.json').write_text(json.dumps(dict(test=test,results=results),indent=2))
    rows=[]
    for r in results:
        sp=PushSpec(**r['spec']);rows.append(dict(force_n=sp.force_n,direction_deg=sp.direction_deg,
            direction=sp.direction_name,status=r['status'],eligible=r.get('eligible',False),
            impulse_ns=r.get('actual_impulse_magnitude_ns'),entry_mps=r.get('entry_speed_mps'),
            recovery_delay_s=r.get('recovery_delay_after_pulse_s'),max_drift_m=r.get('max_lateral_drift_m'),
            max_displacement_m=r.get('max_displacement_from_push_m'),final_planar_speed_mps=r.get('final_planar_speed_mps'),
            max_heading_deg=r.get('max_heading_error_deg'),self_contact_steps=r.get('self_contact_steps'),
            video=f'runs/{sp.rid}/video.mp4' if r.get('video') else ''))
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    distance_label='Max displacement' if standing else 'Max lateral drift'
    lines=['# '+('Standing push validation' if standing else 'Moving horizontal push validation'),'',
        'One deterministic screen per case; force pulse and eligibility are verified independently of the robot outcome.',
        'PASS requires recovery bands held for the final second, with no detected fall/trunk/self-contact.',
        'Actuator speed violations are separate diagnostics, not included in this PASS.','',
        f'| Force | Direction | Result | Impulse | Recovery after pulse | {distance_label} | Video |',
        '|---|---|---|---|---|---|---|']
    for r in rows:
        fmt=lambda v:'--' if v is None else f'{v:.2f}'
        link=f"[video]({r['video']})" if r['video'] else '--'
        distance=r['max_displacement_m'] if standing else r['max_drift_m']
        lines.append(f"| {r['force_n']:g} N | {r['direction']} | {r['status']} | {fmt(r['impulse_ns'])} N s | "
            f"{fmt(r['recovery_delay_s'])} s | {fmt(distance)} m | {link} |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    return results


def main(motion='cruise'):
    standing=motion=='standing'
    test='standing_pushes' if standing else 'horizontal_pushes'
    parser=argparse.ArgumentParser(description='Standing pushes from a verified stationary state.' if standing else __doc__)
    parser.add_argument('--submission',type=Path);parser.add_argument('--deploy',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark'/test)
    parser.add_argument('--forces',type=float,nargs='+',default=[500,700,900])
    parser.add_argument('--directions',type=float,nargs='+',default=[0,45,90,135])
    parser.add_argument('--speed',type=float,default=0. if standing else 6.5);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--motor-curve',choices=['hardware','linear'],default='hardware')
    parser.add_argument('--no-video',action='store_true');parser.add_argument('--force',action='store_true')
    parser.add_argument('--_case',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args._case:run_case(args._case);return
    if args.submission is None:parser.error('--submission is required')
    if standing and args.speed!=0:parser.error('standing test requires --speed 0')
    sys.path.insert(0,str(ROOT/'benchmark'))
    from spec import load_submission
    sub=load_submission(args.submission);deploy=(args.deploy or sub.deploy).resolve()
    import yaml
    if args.speed>float(yaml.safe_load(deploy.read_text())['twist_command']['lin_vel_x'][1]):
        parser.error('speed exceeds deployment envelope')
    sources=[Path(__file__),ROOT/'RegrousBenchmark/run_standing_pushes.py',ROOT/'RegrousBenchmark/horizontal_pushes.py',ROOT/'scripts/sim2sim_mujoco_dhav1w.py',
        ROOT/'scripts/_actuator.py',ROOT/'scripts/_scene_load.py',ROOT/'scripts/_scene_builder.py',
        ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml',ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py',
        ROOT/'xterra_loco/mjlab/rl/plan_a_model.py',ROOT/'xterra_loco/mjlab/rl/latent_residual.py']
    identity=dict(test=test,policy=str(sub.policy),deploy=str(deploy),policy_sha256=sha(sub.policy),deploy_sha256=sha(deploy),
        sources={str(p.relative_to(ROOT)):sha(p) for p in sources},motor_curve=args.motor_curve,
        python=sys.executable,video=not args.no_video)
    agent=sub.policy.parent/'params/agent.yaml'
    if not agent.is_file():agent=sub.policy.parent/'agent.yaml'
    if agent.is_file():identity['agent_sha256']=sha(agent)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);manifests=[]
    for force in dict.fromkeys(args.forces):
        for direction in dict.fromkeys(args.directions):
            spec=PushSpec(motion=motion,force_n=force,direction_deg=direction,speed_mps=args.speed,seed=args.seed)
            manifest={**identity,'spec':asdict(spec)}
            manifest['case_key']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
            directory=out/'runs'/spec.rid;directory.mkdir(parents=True,exist_ok=True)
            result=directory/'result.json';cached=False
            if result.exists() and not args.force:
                old=json.loads(result.read_text())
                cached=(old.get('case_key')==manifest['case_key'] and old.get('valid') and
                        (args.no_video or (directory/'video.mp4').is_file()))
            if cached:print('Cached:',spec.rid,flush=True)
            else:
                for name in ('result.json','video.mp4','simulation.mp4','preview.png'):(directory/name).unlink(missing_ok=True)
                (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
                cmd=[sys.executable,str(Path(__file__).resolve()),'--_case',str(directory/'spec.json')]
                (directory/'command.json').write_text(json.dumps(cmd,indent=2))
                print('Running:',spec.rid,flush=True)
                with (directory/'log.txt').open('w') as log:
                    try:rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
                    except subprocess.TimeoutExpired:rc=-9
                if rc!=0 or not result.exists():
                    error=(directory/'log.txt').read_text(errors='replace')[-2000:]
                    result.write_text(json.dumps(dict(status='ERROR',valid=False,eligible=False,
                        spec=asdict(spec),case_key=manifest['case_key'],returncode=rc,error=error),indent=2))
                    print(error[-1000:],flush=True)
                print(json.loads(result.read_text())['status'],flush=True)
            manifests.append(manifest);results=summarize(out,manifests)
    print(f'Results: {out}',flush=True)
    if any(not r['valid'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
