#!/usr/bin/env python3
"""Steep ramps ONLY. Full benchmark/report implementation awaits user validation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from RegrousBenchmark.steep_ramps import RampSpec, RampMonitor, ensure_scene


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotate_video(directory, spec, result):
    """Label the recorded simulation, streaming frames to bound extra memory."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    directory=Path(directory)
    raw=directory/'simulation.mp4'
    if not raw.is_file():
        raise RuntimeError('Video requested but no simulation.mp4 was produced')
    font=ImageFont.truetype('arial.ttf',16) if os.name=='nt' else ImageFont.load_default()
    reader=imageio.get_reader(raw)
    fps=reader.get_meta_data()['fps']
    wrote_preview=False
    with imageio.get_writer(directory/'video.mp4',fps=fps,macro_block_size=1,codec='libx264',quality=7) as writer:
        for i,frame in enumerate(reader):
            picture=Image.fromarray(frame); draw=ImageDraw.Draw(picture)
            t=i/fps
            lines=[f'RegrousBenchmark | {spec.angle_deg:g} deg {spec.direction.upper()} | command {spec.speed_mps:g} m/s',
                   f'V9/selected policy | mu={spec.friction:g} | t={t:.2f}s | unmodified actuator model']
            if result.get('failure_s') is not None and t>=result['failure_s']:
                lines.append(result['status'])
            elif result.get('ramp_entry_s') is not None and t>=result['ramp_entry_s']:
                lines.append('RAMP CONTACT / TRAVERSAL')
            else:
                lines.append('FLAT APPROACH')
            draw.rectangle((0,0,picture.width,76),fill=(15,23,32))
            for j,line in enumerate(lines):draw.text((10,5+23*j),line,font=font,fill='white')
            import numpy as np
            writer.append_data(np.asarray(picture))
            when=result.get('ramp_entry_s')
            if not wrote_preview and when is not None and t>=when+.2:
                picture.save(directory/'preview.png');wrote_preview=True
        if not wrote_preview and 'picture' in locals():picture.save(directory/'preview.png')
    reader.close()


def run_case(path):
    # These assignments precede torch/MuJoCo import in the shared driver.
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    for name in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE','XT_EST_RESIDUAL_DIAGNOSTICS_OUT'):
        os.environ.pop(name,None)
    os.environ['XTERRA_MIRROR_AVG']='0'
    os.environ['XT_EVAL_SAG']='0'
    os.environ['XT_EVAL_DERATE']='off'
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'scripts'))
    import sim2sim_mujoco_dhav1w as driver
    manifest=json.loads(Path(path).read_text())
    spec=RampSpec(**manifest['spec'])
    directory=Path(path).parent
    scene=ensure_scene(spec)
    cli=['--model',str(scene),'--policy',manifest['policy'],'--deploy-cfg',manifest['deploy'],
         '--cmd-vel',str(spec.speed_mps),'0','0','--duration',str(spec.duration_s),
         '--spawn-surface-z',str(spec.start_height),'--sim-timestep',str(spec.sim_dt),
         '--seed',str(spec.seed),'--motor-curve',manifest['motor_curve'],'--derate','off',
         '--cam-mode','static','--cam-distance','5.5','--cam-azimuth','110','--cam-elevation','-18']
    if manifest['video']:
        cli+=['--video-out',str(directory/'simulation.mp4'),'--video-width','640','--video-height','368']
    args=driver._build_parser().parse_args(cli)
    context=driver.build_context(args)
    monitor=RampMonitor(context,spec,directory)
    # Archive actual applied physics, not just nominal XML constants.
    manifest['runtime']=dict(robot_mass_kg=float(context.model.body_subtreemass[context.base_id]),
        sim_dt_s=float(context.model.opt.timestep),policy_dt_s=float(context.policy_dt),
        actuator_names=list(context.actuator.names),effort_limits_nm=context.actuator.effort.tolist(),
        no_load_rad_s=context.actuator.v_nl_net.tolist(),
        ramp_friction=context.model.geom_friction[context.model.geom('steep_ramp').id].tolist())
    (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
    (directory/'scene.xml').write_text(scene.read_text())
    try:
        driver._rollout(**vars(context),scenario_monitor=monitor)
        result=monitor.result()
        if manifest['video']:annotate_video(directory,spec,result)
    except Exception as error:
        result=dict(status='ERROR',valid=False,error=str(error),spec=asdict(spec))
        traceback.print_exc()
        raise
    finally:
        if 'result' in locals():
            result.update(case_key=manifest['case_key'],policy_sha256=manifest['policy_sha256'],
                video='video.mp4' if (directory/'video.mp4').is_file() else None)
            monitor.write(result)
        if context.renderer is not None:context.renderer.close()


def summarize(out, manifests):
    import csv
    results=[]
    for manifest in manifests:
        path=out/'runs'/RampSpec(**manifest['spec']).rid/'result.json'
        result=json.loads(path.read_text()) if path.exists() else dict(status='ERROR',valid=False,spec=manifest['spec'])
        results.append(result)
    (out/'summary.json').write_text(json.dumps(dict(test='steep_ramps',results=results),indent=2))
    rows=[]
    for result in results:
        s=result['spec']; rows.append(dict(angle_deg=s['angle_deg'],direction=s['direction'],
            status=result['status'],entry_speed=result.get('entry_world_vx_mps'),
            progress=result.get('max_slope_progress_fraction'),max_relative_tilt=result.get('max_relative_tilt_deg'),
            self_contact_steps=result.get('self_contact_sim_steps'),
            video=f"runs/{RampSpec(**s).rid}/video.mp4" if result.get('video') else ''))
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Steep ramp validation results','',
           'Only the first test family is implemented. No full benchmark/report verdict is implied.','',
           '| Angle | Direction | Result | Slope progress | Entry world vx | Video |',
           '|---|---|---|---|---|---|']
    for r in rows:
        progress='--' if r['progress'] is None else f"{r['progress']:.1%}"
        speed='--' if r['entry_speed'] is None else f"{r['entry_speed']:.2f} m/s"
        link=f"[video]({r['video']})" if r['video'] else '--'
        lines.append(f"| {r['angle_deg']:g} | {r['direction']} | {r['status']} | {progress} | {speed} | {link} |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    for row in rows:print(f"{row['angle_deg']:g} deg {row['direction']:4s} {row['status']}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path)
    parser.add_argument('--deploy',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/steep_ramps')
    parser.add_argument('--angles',type=float,nargs='+',default=[15,20,25,30])
    parser.add_argument('--directions',choices=['up','down'],nargs='+',default=['up','down'])
    parser.add_argument('--speed',type=float,default=6.5)
    parser.add_argument('--duration',type=float,default=15.)
    parser.add_argument('--slope-length',type=float,default=RampSpec().slope_length_m,
                        help='Ramp surface length in metres; rise = length*sin(angle).')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--motor-curve',choices=['hardware','linear'],default='hardware')
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--_case',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args._case:
        run_case(args._case);return
    if args.submission is None:parser.error('--submission is required')
    sys.path.insert(0,str(ROOT/'benchmark'))
    from spec import load_submission
    sub=load_submission(args.submission)
    deploy=(args.deploy or sub.deploy).resolve()
    import yaml
    cfg=yaml.safe_load(deploy.read_text())
    if args.speed>float(cfg['twist_command']['lin_vel_x'][1]):
        parser.error('--speed exceeds deployment command envelope')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(__file__),ROOT/'RegrousBenchmark/steep_ramps.py',ROOT/'scripts/sim2sim_mujoco_dhav1w.py',
                  ROOT/'scripts/_actuator.py',ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py',
                  XML_ROBOT,ROOT/'scripts/_scene_builder.py',ROOT/'scripts/_scene_load.py',
                  ROOT/'xterra_loco/mjlab/rl/plan_a_model.py',ROOT/'xterra_loco/mjlab/rl/latent_residual.py']
    identity=dict(policy=str(sub.policy),policy_sha256=sha(sub.policy),deploy=str(deploy),deploy_sha256=sha(deploy),
        sources={str(p.relative_to(ROOT)):sha(p) for p in source_files},
        motor_curve=args.motor_curve,video=not args.no_video,python=sys.executable)
    agent=sub.policy.parent/'params/agent.yaml'
    if not agent.is_file():agent=sub.policy.parent/'agent.yaml'
    if agent.is_file():identity['agent_sha256']=sha(agent)
    manifests=[]
    for angle in dict.fromkeys(args.angles):
        for direction in dict.fromkeys(args.directions):
            spec=RampSpec(angle_deg=angle,direction=direction,speed_mps=args.speed,
                slope_length_m=args.slope_length,duration_s=args.duration,seed=args.seed)
            manifest={**identity,'spec':asdict(spec)}
            manifest['case_key']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
            directory=out/'runs'/spec.rid;directory.mkdir(parents=True,exist_ok=True)
            result_path=directory/'result.json'
            if result_path.exists() and not args.force:
                old=json.loads(result_path.read_text())
                if old.get('case_key')==manifest['case_key'] and old.get('valid') and (args.no_video or (directory/'video.mp4').is_file()):
                    print('Cached:',spec.rid,flush=True);manifests.append(manifest);continue
            result_path.unlink(missing_ok=True)
            # Prevent a failed rerun from claiming a stale video as its own.
            for name in ('video.mp4','simulation.mp4','preview.png'):(directory/name).unlink(missing_ok=True)
            (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
            cmd=[sys.executable,str(Path(__file__).resolve()),'--_case',str(directory/'spec.json')]
            (directory/'command.json').write_text(json.dumps(cmd,indent=2))
            print('Running:',spec.rid,flush=True)
            with (directory/'log.txt').open('w') as log:
                try:
                    completed=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                        timeout=max(180,spec.duration_s*40))
                    rc=completed.returncode
                except subprocess.TimeoutExpired:rc=-9
            if rc!=0 or not result_path.exists():
                error=(directory/'log.txt').read_text(errors='replace')[-2000:]
                result_path.write_text(json.dumps(dict(status='ERROR',valid=False,spec=asdict(spec),
                    case_key=manifest['case_key'],returncode=rc,error=error),indent=2))
                print('ERROR:',error[-700:],flush=True)
            else:print(json.loads(result_path.read_text())['status'],flush=True)
            manifests.append(manifest)
            summarize(out,manifests)
    print(f'Results: {out}',flush=True)
    if any(not json.loads((out/'runs'/RampSpec(**m['spec']).rid/'result.json').read_text())['valid'] for m in manifests):
        raise SystemExit(1)


XML_ROBOT=ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml'
if __name__=='__main__':main()
