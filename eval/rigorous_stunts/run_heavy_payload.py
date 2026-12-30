"""Rigid heavy-payload cases with full command sequences and video evidence."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from RegrousBenchmark.heavy_payload import PayloadSpec,PayloadTrial
from RegrousBenchmark.horizontal_pushes import ensure_scene

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def annotate(out,result):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',16)
    except OSError:font=ImageFont.load_default()
    trace=np.genfromtxt(out/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    reader=io.get_reader(out/'simulation.mp4')
    with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
        for i,frame in enumerate(reader):
            t=i/25;row=trace[max(0,min(len(trace)-1,int(np.searchsorted(trace['t_s'],t,side='right')-1)))]
            image=Image.fromarray(frame);draw=ImageDraw.Draw(image);draw.rectangle((0,0,640,72),fill=(15,23,32))
            phase=row['phase']
            if result['failure_s'] is not None and t>=result['failure_s']:phase=result['status']
            mount=f"SLIDING PAYLOAD {result['payload_kg']:g} kg +/-{result['travel_limit_m']*100:g} cm" if 'travel_limit_m' in result else f"RIGID PAYLOAD {result['payload_kg']:g} kg"
            details=f"yaw={row['yaw_rad_s']:+.2f} rad/s | tilt={row['tilt_deg']:.1f} deg"
            if 'travel_limit_m' in result:details+=f" | load y={row['payload_y_m']*100:+.1f} cm"
            for j,line in enumerate([mount,
                f"t={t:.2f}s | {phase} | vx={row['forward_mps']:.2f} m/s",
                details]):
                draw.text((10,3+23*j),line,font=font,fill='white')
            writer.append_data(np.asarray(image))
            if i==min(25,max(0,int(result['simulated_s']*25)-2)):image.save(out/'preview.png')
    reader.close()

def run_case(args,out):
    travel=getattr(args,'case_travel_cm',None)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    for key in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE','XT_EST_RESIDUAL_DIAGNOSTICS_OUT'):os.environ.pop(key,None)
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'benchmark'));sys.path.insert(0,str(ROOT/'scripts'))
    from spec import load_submission
    import sim2sim_mujoco_dhav1w as driver
    import mujoco
    import yaml
    sub=load_submission(args.submission);deploy=args.deploy or sub.deploy
    cfg=yaml.safe_load(Path(deploy).read_text())
    if float(cfg['twist_command']['lin_vel_x'][1])<6.5:raise ValueError('Policy envelope does not support 6.5 m/s')
    limits=cfg['twist_command']['ang_vel_z']
    if float(limits[0])>-1.5 or float(limits[1])<1.5:raise ValueError('Policy envelope does not support +/-1.5 rad/s')
    spec=PayloadSpec(args.case,seed=args.seed);scene=ensure_scene(spec)
    bare=mujoco.MjModel.from_xml_path(str(scene))
    if travel is not None:
        from RegrousBenchmark.sliding_payload import ensure_scene as sliding_scene
        scene=sliding_scene(spec,travel/100)
    manifest=dict(test='sliding_payload' if travel is not None else 'heavy_payload',payload_kg=args.case,seed=args.seed,policy=str(sub.policy),policy_sha256=sha(sub.policy),
        deploy=str(deploy),deploy_sha256=sha(deploy),python=sys.executable,
        payload_mount=dict(type='rigid_noncolliding_child',com_base_m=[0,0,.20],half_size_m=[.20,.15,.10]),
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'RegrousBenchmark/heavy_payload.py',
            ROOT/'RegrousBenchmark/horizontal_pushes.py',ROOT/'scripts/sim2sim_mujoco_dhav1w.py',
            ROOT/'scripts/_scene_load.py',ROOT/'scripts/_actuator.py',ROOT/'scripts/_scene_builder.py',
            ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml',ROOT/'xterra_loco/mjlab/assets/dhav1w/motor_model.py']})
    agent=sub.policy.parent/'agent.yaml'
    if agent.is_file():manifest['agent_sha256']=sha(agent)
    if travel is not None:
        manifest['payload_mount'].update(type='passive_lateral_slide',travel_limit_m=travel/100,damping_ns_m=5.,stiffness_n_m=0.)
        manifest['sources']['RegrousBenchmark/sliding_payload.py']=sha(ROOT/'RegrousBenchmark/sliding_payload.py')
    (out/'spec.json').write_text(json.dumps(manifest,indent=2));(out/'scene.xml').write_text(scene.read_text())
    cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(deploy),'--cmd-vel','0','0','0',
        '--duration','14.1','--sim-timestep',str(spec.sim_dt),'--seed',str(args.seed),'--motor-curve','hardware','--derate','off',
        '--payload-kg',str(args.case),'--payload-com-z','.20','--payload-half-size','.20','.15','.10',
        '--cam-mode','static','--cam-distance','3.5','--cam-azimuth','110','--cam-elevation','-24']
    if travel is not None:cli[cli.index('--payload-kg')+1]='0' # Payload is already physically in the sliding scene.
    if not args.no_video:cli+=['--video-out',str(out/'simulation.mp4'),'--video-width','640','--video-height','368']
    context=None
    with (out/'log.txt').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            context=driver.build_context(driver._build_parser().parse_args(cli));m=context.model
            body=m.body('eval_payload').id
            extra=int(travel is not None)
            if (m.nq,m.nv,m.nu)!=(bare.nq+extra,bare.nv+extra,bare.nu):raise RuntimeError('Unexpected payload DOFs')
            for name in context.actuator.names:
                joint=m.joint(name);original=bare.joint(name)
                if (int(joint.qposadr[0]),int(joint.dofadr[0]))!=(int(original.qposadr[0]),int(original.dofadr[0])):
                    raise RuntimeError('Payload shifted a policy joint index')
            actual=float(m.body_mass[body]);difference=float(m.body_mass.sum()-bare.body_mass.sum())
            if abs(actual-args.case)>1e-8 or abs(difference-args.case)>1e-8:raise RuntimeError('Incorrect physical payload mass')
            manifest['runtime']=dict(actual_payload_kg=actual,total_robot_kg=float(m.body_subtreemass[context.base_id]),
                payload_inertia_kg_m2=m.body_inertia[body].tolist(),sim_dt_s=float(m.opt.timestep),
                effort_limits_nm=context.actuator.effort.tolist(),no_load_rad_s=context.actuator.v_nl_net.tolist(),
                policy_dofs_unchanged=True,extra_passive_payload_dofs=extra)
            (out/'spec.json').write_text(json.dumps(manifest,indent=2))
            if travel is None:trial=PayloadTrial(context,spec,out)
            else:
                from RegrousBenchmark.sliding_payload import SlidingPayloadTrial
                trial=SlidingPayloadTrial(context,spec,out,travel/100)
            driver._rollout(**vars(context),scenario_monitor=trial,scenario_command=trial.update_command)
            result=trial.result();result.update(manifest['runtime']);result['policy_sha256']=manifest['policy_sha256']
            trial.write(result)
            if not args.no_video:annotate(out,result)
        finally:
            if context is not None and context.renderer is not None:context.renderer.close()
    return result

def main(sliding=False):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path,required=True);parser.add_argument('--deploy',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/heavy_payload')
    parser.add_argument('--weights',type=float,nargs='+',default=[10,15,17.5,20] if sliding else [20,30,40,50,60,80])
    if sliding:parser.add_argument('--travel-cm',type=float,nargs='+',default=[5,15])
    parser.add_argument('--case-travel-cm',type=float,help=argparse.SUPPRESS)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--case',type=float,help=argparse.SUPPRESS)
    parser.add_argument('--no-video',action='store_true');args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.case is not None:
        result=run_case(args,out);print(json.dumps(result,indent=2));return
    results=[]
    cases=[(w,t) for w in dict.fromkeys(args.weights) for t in (dict.fromkeys(args.travel_cm) if sliding else [None])]
    for weight,travel in cases:
        PayloadSpec(weight)
        folder=f'payload_{weight:g}kg'+(f'_travel_{travel:g}cm' if travel is not None else '')
        directory=out/folder;directory.mkdir(exist_ok=True)
        command=[sys.executable,str(Path(__file__).resolve()),'--submission',str(args.submission.resolve()),
            '--out',str(directory),'--case',str(weight),'--seed',str(args.seed)]
        if args.deploy:command+=['--deploy',str(args.deploy.resolve())]
        if args.no_video:command+=['--no-video']
        if travel is not None:command+=['--case-travel-cm',str(travel)]
        (directory/'command.json').write_text(json.dumps(command,indent=2))
        print(f'Running {weight:g} kg'+(f', +/-{travel:g} cm' if travel is not None else ''),flush=True)
        with (directory/'launcher.log').open('w') as log:
            try:rc=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:rc=-9
        if rc:result=dict(payload_kg=weight,status='ERROR',valid=False,error=(directory/'launcher.log').read_text(errors='replace')[-3000:])
        else:result=json.loads((directory/'result.json').read_text())
        result['case_folder']=folder
        results.append(result);print(result['status'],flush=True)
        (out/'summary.json').write_text(json.dumps(dict(test='sliding_payload' if sliding else 'heavy_payload',results=results),indent=2))
    lines=['# Sliding-payload validation' if sliding else '# Heavy-payload validation','',
        ('Passive lateral slide, +/-5 or +/-15 cm limits. Zero spring, damping 5 Ns/m. ' if sliding else 'Rigid centered ')+
        '40 x 30 x 20 cm ballast, COM 20 cm above base origin. All robot motors powered.',
        'Standing 0-2 s; 6.5 m/s cruise 2-5 s; hard left/right at 6.5 m/s and +/-1.5 rad/s 5-9 s; straight recovery 9-11 s; brake/hold 11-14 s.',
        'PASS requires all phases complete, >=80% commanded speed, yaw ratio 0.7-1.3, final continuous 1 s stillness in each hold, eligible braking and no self-contact/fall.',
        'Payload is noncolliding; mounting damage and chassis strength are not simulated. Discrete loads do not establish a certified maximum payload.','',
        '| Payload kg | Travel cm | Status | Cruise m/s | Left/right yaw ratio | Video |','|---|---|---|---|---|---|']
    for r in results:
        p=r.get('phases',{});fmt=lambda v:'--' if v is None else f'{v:.2f}'
        folder=r['case_folder'];travel=r.get('travel_limit_m',0)*100
        lines.append(f"| {r['payload_kg']:g} | +/-{travel:g} | {r['status']} | {fmt(p.get('cruise',{}).get('mean_forward_mps'))} | "
            f"{fmt(p.get('left_turn',{}).get('yaw_ratio'))} / {fmt(p.get('right_turn',{}).get('yaw_ratio'))} | [video]({folder}/video.mp4) |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if not args.no_video and all(r['status']!='ERROR' for r in results):
        import imageio.v2 as io
        from PIL import Image
        sheet=Image.new('RGB',(320*len(results),184))
        chapters=[];frames=0
        with io.get_writer(out/('sliding_payload_review.mp4' if sliding else 'heavy_payload_review.mp4'),fps=25,codec='libx264',macro_block_size=1,quality=7) as writer:
            for i,r in enumerate(results):
                directory=out/r['case_folder']
                chapters.append(dict(payload_kg=r['payload_kg'],travel_limit_m=r.get('travel_limit_m'),start_s=frames/25,status=r['status']))
                reader=io.get_reader(directory/'video.mp4')
                try:
                    for frame in reader:writer.append_data(frame);frames+=1
                finally:reader.close()
                with Image.open(directory/'preview.png') as image:sheet.paste(image.resize((320,184)),(i*320,0))
        sheet.save(out/'heavy_payload_contact_sheet.png');(out/'video_chapters.json').write_text(json.dumps(chapters,indent=2))
    print('Results:',out,flush=True)
    if any(not r['valid'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
