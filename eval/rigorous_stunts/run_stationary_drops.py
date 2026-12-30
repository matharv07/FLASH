"""Stationary drop suite: release from 10/20/30/40 cm wheel-ground clearance."""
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
from RegrousBenchmark.stationary_drops import DropSpec,DropMonitor,release_from_rest
from RegrousBenchmark.horizontal_pushes import ensure_scene

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def annotate_video(directory,spec,result):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',16)
    except OSError:font=ImageFont.load_default()
    trace=np.genfromtxt(directory/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    reader=io.get_reader(directory/'simulation.mp4');preview=False
    with io.get_writer(directory/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
        for i,frame in enumerate(reader):
            t=i/25;row=trace[max(0,min(len(trace)-1,int(np.searchsorted(trace['t_s'],t,side='right')-1)))]
            image=Image.fromarray(frame);draw=ImageDraw.Draw(image);draw.rectangle((0,0,640,74),fill=(15,23,32))
            for j,line in enumerate([f'STATIONARY DROP | clearance {spec.height_m*100:g} cm | command ZERO',
                f"t={t:.2f}s | {row['phase']} | height={row['height_m']:.2f} m",
                f"tilt={row['tilt_deg']:.1f} deg | normal force={row['total_normal_force_n']:.0f} N"]):
                draw.text((10,3+23*j),line,font=font,fill='white')
            writer.append_data(np.asarray(image))
            if not preview and result['first_contact_s'] is not None and t>=result['first_contact_s']:
                image.save(directory/'preview.png');preview=True
        if not preview:image.save(directory/'preview.png')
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
    spec=DropSpec(**manifest['spec'])
    directory=Path(path).parent
    scene=ensure_scene(spec)
    cli=['--model',str(scene),'--policy',manifest['policy'],'--deploy-cfg',manifest['deploy'],
         '--cmd-vel','0','0','0','--duration',str(spec.duration_s),
         '--sim-timestep',str(spec.sim_dt),
         '--seed',str(spec.seed),'--motor-curve',manifest['motor_curve'],'--derate','off',
         '--cam-mode','static','--cam-distance','2.8','--cam-azimuth','110','--cam-elevation','-20']
    if manifest['video']:
        cli+=['--video-out',str(directory/'simulation.mp4'),'--video-width','640','--video-height','368']
    args=driver._build_parser().parse_args(cli)
    context=driver.build_context(args)
    release=release_from_rest(context,spec.height_m)
    monitor=DropMonitor(context,spec,directory)
    # Archive actual applied physics, not just nominal XML constants.
    manifest['runtime']=dict(robot_mass_kg=float(context.model.body_subtreemass[context.base_id]),
        sim_dt_s=float(context.model.opt.timestep),policy_dt_s=float(context.policy_dt),
        actuator_names=list(context.actuator.names),effort_limits_nm=context.actuator.effort.tolist(),
        no_load_rad_s=context.actuator.v_nl_net.tolist(),
        ground_friction=context.model.geom_friction[context.model.geom('floor').id].tolist(),release=release)
    (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
    (directory/'scene.xml').write_text(scene.read_text())
    try:
        driver._rollout(**vars(context),scenario_monitor=monitor)
        result=monitor.result()
        monitor.write(result)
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

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path);parser.add_argument('--deploy',type=Path)
    parser.add_argument('--heights-cm',type=float,nargs='+',default=[30,60,100,150,200])
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/stationary_drops')
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--_case',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args._case:run_case(args._case);return
    if args.submission is None:parser.error('--submission required')
    sys.path.insert(0,str(ROOT/'benchmark'))
    from spec import load_submission
    sub=load_submission(args.submission);deploy=(args.deploy or sub.deploy).resolve()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);results=[]
    sources=[Path(__file__),ROOT/'RegrousBenchmark/stationary_drops.py',ROOT/'RegrousBenchmark/heavy_payload.py',
        ROOT/'RegrousBenchmark/horizontal_pushes.py',ROOT/'scripts/sim2sim_mujoco_dhav1w.py',ROOT/'scripts/_actuator.py',
        ROOT/'scripts/_scene_builder.py',ROOT/'scripts/_scene_load.py',
        ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml',ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py']
    for height in dict.fromkeys(args.heights_cm):
        spec=DropSpec(height_m=height/100,seed=args.seed)
        directory=out/'runs'/spec.rid;directory.mkdir(parents=True,exist_ok=True)
        manifest=dict(test='stationary_drops',spec=asdict(spec),policy=str(sub.policy),policy_sha256=sha(sub.policy),
            deploy=str(deploy),deploy_sha256=sha(deploy),python=sys.executable,motor_curve='hardware',video=not args.no_video,
            sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
        agent=sub.policy.parent/'agent.yaml'
        if agent.is_file():manifest['agent_sha256']=sha(agent)
        manifest['case_key']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
        for name in ('result.json','video.mp4','simulation.mp4','preview.png'):(directory/name).unlink(missing_ok=True)
        command=[sys.executable,str(Path(__file__).resolve()),'--_case',str(directory/'spec.json')]
        (directory/'command.json').write_text(json.dumps(command,indent=2));print('Running:',spec.rid,flush=True)
        with (directory/'log.txt').open('w') as log:
            try:rc=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:rc=-9
        result=json.loads((directory/'result.json').read_text()) if rc==0 and (directory/'result.json').exists() else dict(
            status='ERROR',valid=False,spec=asdict(spec),error=(directory/'log.txt').read_text(errors='replace')[-2500:])
        results.append(result);print(result['status'],flush=True)
        (out/'summary.json').write_text(json.dumps(dict(test='stationary_drops',results=results),indent=2))
    fmt=lambda v:'--' if v is None else f'{v:.3f}'
    lines=['# Stationary drops','',
        'Release at t=0 from rest in the policy default stance, with measured lowest-wheel clearance. Commands remain zero; controller remains active during flight and landing.',
        'PASS requires landing without fall/self-contact, then >=1 s with >=3 wheel contacts, planar speed <=0.1 m/s, averaged yaw rate <=0.1 rad/s, tilt <=15 deg, heading error <=10 deg and drift <=0.25 m. Observe at least 2 s after landing, at most 8 s from release.',
        'Force is summed normal robot-ground contact force, not an inferred material strength limit.','',
        '| Height cm | Result | First contact s | Pre-contact vz m/s | Peak landing force N | Recovery held s | Video |',
        '|---|---|---|---|---|---|---|']
    for r in results:
        sp=DropSpec(**r['spec'])
        lines.append(f'| {sp.height_m*100:g} | {r["status"]} | {fmt(r.get("first_contact_s"))} | {fmt(r.get("pre_contact_vertical_velocity_mps"))} | {fmt(r.get("peak_landing_normal_force_n"))} | {fmt(r.get("stationary_recovery_s"))} | [video](runs/{sp.rid}/video.mp4) |')
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if not args.no_video and all(r['valid'] for r in results):
        import imageio.v2 as io
        import numpy as np
        from PIL import Image,ImageDraw
        frames=0;chapters=[];sheet=Image.new('RGB',(320*len(results),184))
        with io.get_writer(out/'stationary_drops_review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
            for i,r in enumerate(results):
                spec=DropSpec(**r['spec']);directory=out/'runs'/spec.rid
                chapters.append(dict(case=spec.rid,start_s=frames/25,status=r['status'],mode='real_time'))
                reader=io.get_reader(directory/'video.mp4')
                try:
                    for frame in reader:writer.append_data(frame);frames+=1
                    chapters.append(dict(case=spec.rid,start_s=frames/25,mode='quarter_speed_first_second'))
                    for j in range(min(25,reader.count_frames())):
                        picture=Image.fromarray(reader.get_data(j));draw=ImageDraw.Draw(picture)
                        draw.rectangle((0,338,640,368),fill=(15,23,32));draw.text((10,345),'0.25x SLOW-MOTION REPLAY: first second after release',fill='white')
                        for _ in range(4):writer.append_data(np.asarray(picture));frames+=1
                finally:reader.close()
                with Image.open(directory/'preview.png') as picture:sheet.paste(picture.resize((320,184)),(320*i,0))
        sheet.save(out/'stationary_drops_contact_sheet.png');(out/'video_chapters.json').write_text(json.dumps(chapters,indent=2))
    print('Results:',out,flush=True)
    if any(not r['valid'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
