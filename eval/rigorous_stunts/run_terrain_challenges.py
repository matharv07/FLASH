"""Run cross-slope traverse/turn/hold or diagonal ditch crossing with videos."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from RegrousBenchmark.terrain_challenges import TerrainSpec, TerrainMonitor, ensure_scene

def case(path):
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    for k in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE'):os.environ.pop(k,None)
    import torch;torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
    meta=json.loads(path.read_text());s=TerrainSpec(**meta['spec']);out=path.parent;scene=ensure_scene(s);x=-s.runup_m if s.family=='diagonal_ditch' else -4.;z=s.surface(x,0)
    cli=['--model',str(scene),'--policy',meta['policy'],'--deploy-cfg',meta['deploy'],'--cmd-vel',str(s.speed_mps),'0','0','--spawn-x',str(x),'--spawn-surface-z',str(z),'--duration',str(s.duration_s),'--sim-timestep','.0005','--motor-curve','hardware','--derate','off','--cam-mode','static','--cam-distance','7','--cam-azimuth','120','--cam-elevation','-25','--video-out',str(out/'simulation.mp4'),'--video-width','640','--video-height','368']
    c=driver.build_context(driver._build_parser().parse_args(cli));mon=TerrainMonitor(c,s,out)
    # Align the chassis to the cross-slope surface before release from rest.
    if s.family=='cross_slope':
        import mujoco,math
        adr=c.model.jnt_qposadr[c.model.joint('floating_base').id];a=math.radians(s.angle_deg)
        c.data.qpos[adr+3:adr+7]=[math.cos(a/2),math.sin(a/2),0,0];mujoco.mj_forward(c.model,c.data)
    (out/'scene.xml').write_text(scene.read_text());meta['runtime']={'gravity':c.model.opt.gravity.tolist(),'sim_dt_s':float(c.model.opt.timestep),'spawn_x_m':x,'spawn_surface_z_m':z,'initial_velocity':'zero'};path.write_text(json.dumps(meta,indent=2))
    try:
        driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command);r=mon.result();mon.write(r)
        import imageio.v2 as io,numpy as np
        from PIL import Image,ImageDraw
        tr=np.atleast_1d(np.genfromtxt(out/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8'));rd=io.get_reader(out/'simulation.mp4')
        with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
            for i,fr in enumerate(rd):
                row=tr[max(0,min(len(tr)-1,int(np.searchsorted(tr['t_s'],i/25,side='right')-1)))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,65),fill=(15,23,32))
                for j,line in enumerate([s.rid+' | '+r['status'],f"t={i/25:.2f}s | {row['phase']} | speed={row['speed_mps']:.2f} m/s",f"tilt={row['relative_tilt_deg']:.1f} deg | wheel contacts={row['wheel_contacts']}"]):draw.text((8,4+20*j),line,fill='white')
                w.append_data(np.asarray(im))
        rd.close();r['video']='video.mp4';r['policy_sha256']=meta['policy_sha256'];mon.write(r);return r
    finally:
        if c.renderer:c.renderer.close()

def main(family=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path);p.add_argument('--family',choices=['cross_slope','diagonal_ditch'],default=family or 'cross_slope');p.add_argument('--_case',type=Path);a=p.parse_args()
    if a._case:print(json.dumps(case(a._case)));return
    if a.submission is None:p.error('--submission required')
    sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
    sub=load_submission(a.submission);out=(a.out or ROOT/'reports/RegrousBenchmark'/a.family).resolve();out.mkdir(parents=True,exist_ok=True);results=[]
    cases=[TerrainSpec(angle_deg=ang) for ang in (15,20,25,30)] if a.family=='cross_slope' else [TerrainSpec(family='diagonal_ditch',width_m=w,depth_m=d,speed_mps=6.5,duration_s=18.) for w in (.4,.6) for d in (.2,.4)]
    for s in cases:
        dest=out/'runs'/s.rid;dest.mkdir(parents=True,exist_ok=True);meta={'test':s.family,'spec':s.__dict__,'policy':str(sub.policy),'deploy':str(sub.deploy),'policy_sha256':hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};f=dest/'spec.json';f.write_text(json.dumps(meta,indent=2));cmd=[sys.executable,str(Path(__file__).resolve()),'--_case',str(f)];(dest/'command.json').write_text(json.dumps(cmd,indent=2));print('Running',s.rid,flush=True)
        with (dest/'log.txt').open('w') as log:rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
        r=json.loads((dest/'result.json').read_text()) if rc==0 else {'status':'ERROR','valid':False,'spec':s.__dict__,'error':(dest/'log.txt').read_text()[-2000:]};r['folder']=s.rid;results.append(r);print(r['status'],flush=True);(out/'summary.json').write_text(json.dumps({'test':a.family,'results':results},indent=2))
    lines=['# '+a.family.replace('_',' '),'','| Case | Result | Hold mean speed m/s | Max tilt deg | Min wheel contacts | Video |','|---|---|---:|---:|---:|---|']
    for r in results:lines.append(f"| {r['folder']} | {r['status']} | {r.get('hold_mean_speed_mps')} | {r.get('max_relative_tilt_deg')} | {r.get('min_wheel_contacts')} | [video](runs/{r['folder']}/video.mp4) |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
    import imageio.v2 as io
    with io.get_writer(out/'review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
        for r in results:
            rd=io.get_reader(out/'runs'/r['folder']/'video.mp4')
            for fr in rd:w.append_data(fr)
            rd.close()
    print('Results:',out)
if __name__=='__main__':main()
