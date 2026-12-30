"""Independent ramp-launch test: 15/20/30 degrees x 40/60/70/100 cm, maximum approach command."""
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
from RegrousBenchmark.ramp_launches import LaunchSpec,LaunchMonitor,ensure_scene

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def annotate_video(directory,spec,result):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',16)
    except OSError:font=ImageFont.load_default()
    reader=io.get_reader(directory/'simulation.mp4');preview=False
    trace=np.genfromtxt(directory/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    with io.get_writer(directory/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
        for i,frame in enumerate(reader):
            t=i/25;row=trace[max(0,min(len(trace)-1,int(np.searchsorted(trace['t_s'],t,side='right')-1)))]
            image=Image.fromarray(frame);draw=ImageDraw.Draw(image);draw.rectangle((0,0,640,74),fill=(15,23,32))
            for j,line in enumerate([f'RAMP LAUNCH | {spec.angle_deg:g} deg | crest {spec.crest_height_m*100:g} cm | command {spec.speed_mps:g} m/s',
                f"t={t:.2f}s | {row['phase']} | vx={row['vx_mps']:.2f} m/s",
                f"height={row['z_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | wheel contacts={row['wheel_contacts']}"]):
                draw.text((10,3+23*j),line,font=font,fill='white')
            writer.append_data(np.asarray(image))
            if not preview and result['takeoff_s'] is not None and t>=result['takeoff_s']+.1:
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
    spec=LaunchSpec(**manifest['spec'])
    directory=Path(path).parent
    scene=ensure_scene(spec)
    cli=['--model',str(scene),'--policy',manifest['policy'],'--deploy-cfg',manifest['deploy'],
         '--cmd-vel',str(spec.speed_mps),'0','0','--duration',str(spec.duration_s),
         '--sim-timestep',str(spec.sim_dt),
         '--seed',str(spec.seed),'--motor-curve',manifest['motor_curve'],'--derate','off',
         '--cam-mode','static','--cam-distance','5.5','--cam-azimuth','110','--cam-elevation','-18']
    if manifest['video']:
        cli+=['--video-out',str(directory/'simulation.mp4'),'--video-width','640','--video-height','368']
    args=driver._build_parser().parse_args(cli)
    context=driver.build_context(args)
    monitor=LaunchMonitor(context,spec,directory)
    # Archive actual applied physics, not just nominal XML constants.
    manifest['runtime']=dict(robot_mass_kg=float(context.model.body_subtreemass[context.base_id]),
        sim_dt_s=float(context.model.opt.timestep),policy_dt_s=float(context.policy_dt),
        actuator_names=list(context.actuator.names),effort_limits_nm=context.actuator.effort.tolist(),
        no_load_rad_s=context.actuator.v_nl_net.tolist(),
        ramp_friction=context.model.geom_friction[context.model.geom('launch_ramp').id].tolist())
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
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/ramp_launches')
    parser.add_argument('--angles',type=float,nargs='+',default=[15,20,30])
    parser.add_argument('--heights-cm',type=float,nargs='+',default=[40,60,70,100])
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--_case',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args._case:run_case(args._case);return
    if args.submission is None:parser.error('--submission required')
    sys.path.insert(0,str(ROOT/'benchmark'))
    from spec import load_submission
    import yaml
    sub=load_submission(args.submission);deploy=(args.deploy or sub.deploy).resolve()
    speed=float(yaml.safe_load(deploy.read_text())['twist_command']['lin_vel_x'][1])
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);results=[]
    sources=[Path(__file__),ROOT/'RegrousBenchmark/ramp_launches.py',ROOT/'scripts/sim2sim_mujoco_dhav1w.py',
        ROOT/'scripts/_scene_builder.py',ROOT/'scripts/_scene_load.py',ROOT/'scripts/_actuator.py',
        ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml',ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py']
    for angle in dict.fromkeys(args.angles):
        for height in dict.fromkeys(args.heights_cm):
            spec=LaunchSpec(angle_deg=angle,crest_height_m=height/100,speed_mps=speed,seed=args.seed)
            directory=out/'runs'/spec.rid;directory.mkdir(parents=True,exist_ok=True)
            manifest=dict(test='ramp_launches',spec=asdict(spec),policy=str(sub.policy),policy_sha256=sha(sub.policy),
                deploy=str(deploy),deploy_sha256=sha(deploy),motor_curve='hardware',video=not args.no_video,
                sources={str(p.relative_to(ROOT)):sha(p) for p in sources},python=sys.executable)
            agent=sub.policy.parent/'agent.yaml'
            if agent.is_file():manifest['agent_sha256']=sha(agent)
            manifest['case_key']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
            (directory/'spec.json').write_text(json.dumps(manifest,indent=2))
            for name in ('result.json','video.mp4','simulation.mp4','preview.png'):(directory/name).unlink(missing_ok=True)
            command=[sys.executable,str(Path(__file__).resolve()),'--_case',str(directory/'spec.json')]
            (directory/'command.json').write_text(json.dumps(command,indent=2))
            print('Running:',spec.rid,flush=True)
            with (directory/'log.txt').open('w') as log:
                try:rc=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
                except subprocess.TimeoutExpired:rc=-9
            result=json.loads((directory/'result.json').read_text()) if rc==0 and (directory/'result.json').exists() else dict(
                status='ERROR',valid=False,spec=asdict(spec),error=(directory/'log.txt').read_text(errors='replace')[-2500:])
            results.append(result);print(result['status'],flush=True)
            (out/'summary.json').write_text(json.dumps(dict(test='ramp_launches',results=results),indent=2))
    fmt=lambda x:'--' if x is None else f'{x:.3f}'
    lines=['# Ramp launches','',f'Maximum approach command: {speed:g} m/s. No payload, push, motor fault or autopilot.',
        'Each solid wedge ends at a vertical drop to flat ground. Flight requires ramp contact, all wheels clearing the crest and >=20 ms with no robot-ground contact.',
        'PASS requires confirmed flight, landing, no fall/self-contact, then >=1 s with >=2 wheel contacts, tilt <=20 deg, forward speed >=80% command and lateral speed <=0.3 m/s. Observe at least 2 s after landing.',
        'Contact-force metrics are solver-dependent; they are not structural certification.','',
        '| Angle | Crest cm | Result | Entry m/s | Airtime s | Flight distance m | Video |',
        '|---|---|---|---|---|---|---|']
    for r in results:
        sp=LaunchSpec(**r['spec'])
        lines.append(f'| {sp.angle_deg:g} | {sp.crest_height_m*100:g} | {r["status"]} | {fmt(r.get("entry_speed_mps"))} | {fmt(r.get("airtime_s"))} | {fmt(r.get("flight_distance_m"))} | [video](runs/{sp.rid}/video.mp4) |')
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if not args.no_video and all(r['valid'] for r in results):
        import imageio.v2 as io
        from PIL import Image
        sheet=Image.new('RGB',(320*len(results),184));frames=0;chapters=[]
        with io.get_writer(out/'ramp_launches_review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
            for i,r in enumerate(results):
                spec=LaunchSpec(**r['spec']);directory=out/'runs'/spec.rid
                chapters.append(dict(case=spec.rid,start_s=frames/25,status=r['status']))
                reader=io.get_reader(directory/'video.mp4')
                try:
                    for frame in reader:writer.append_data(frame);frames+=1
                finally:reader.close()
                with Image.open(directory/'preview.png') as image:sheet.paste(image.resize((320,184)),(320*i,0))
        sheet.save(out/'ramp_launches_contact_sheet.png');(out/'video_chapters.json').write_text(json.dumps(chapters,indent=2))
    print('Results:',out,flush=True)
    if any(not r['valid'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
