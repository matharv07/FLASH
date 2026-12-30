"""Uphill/downhill stop-hold-restart trials on four ramp angles."""
import argparse,contextlib,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from RegrousBenchmark.slope_stop_restart import StopRestartSpec,StopRestartMonitor
from RegrousBenchmark.steep_ramps import ensure_scene

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run_case(file):
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    import torch;torch.set_num_threads(1);sys.path.insert(0,str(ROOT/'scripts'))
    import sim2sim_mujoco_dhav1w as driver
    meta=json.loads(Path(file).read_text());s=StopRestartSpec(**meta['spec']);out=Path(file).parent;r=s.ramp();scene=ensure_scene(r)
    x=(r.runup_m-4.) if s.direction=='up' else (r.runup_m+1.2);surf,_=r.surface(x)
    cli=['--model',str(scene),'--policy',meta['policy'],'--deploy-cfg',meta['deploy'],'--cmd-vel',str(s.speed_mps),'0','0','--spawn-x',str(x),'--spawn-surface-z',str(surf),'--duration',str(s.duration_s),'--sim-timestep',str(s.sim_dt),'--seed',str(s.seed),'--motor-curve','hardware','--derate','off','--cam-mode','static','--cam-distance','5.5','--cam-azimuth','110','--cam-elevation','-18','--video-out',str(out/'simulation.mp4'),'--video-width','640','--video-height','368']
    c=driver.build_context(driver._build_parser().parse_args(cli));m=StopRestartMonitor(c,s,out);meta['runtime']={'spawn_x_m':x,'spawn_surface_z_m':surf,'policy_dt_s':float(c.policy_dt),'friction':c.model.geom_friction[c.model.geom('steep_ramp').id].tolist()};(out/'spec.json').write_text(json.dumps(meta,indent=2));(out/'scene.xml').write_text(scene.read_text())
    try:
      driver._rollout(**vars(c),scenario_monitor=m,scenario_command=m.command);res=m.result();m.write(res)
      import imageio.v2 as io,numpy as np
      from PIL import Image,ImageDraw,ImageFont
      try:font=ImageFont.truetype('arial.ttf',15)
      except OSError:font=ImageFont.load_default()
      trace=np.genfromtxt(out/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8');rd=io.get_reader(out/'simulation.mp4')
      with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
       for i,fr in enumerate(rd):
        t=i/25;row=trace[max(0,min(len(trace)-1,int(np.searchsorted(trace['t_s'],t,side='right')-1)))];im=Image.fromarray(fr);d=ImageDraw.Draw(im);d.rectangle((0,0,640,74),fill=(15,23,32))
        for j,line in enumerate([f'SLOPE {s.direction.upper()} | {s.angle_deg:g} deg | v={s.speed_mps:g} m/s',f"t={t:.2f}s | {row['phase']} | vx={row['vx_mps']:.2f} m/s",f"x={row['x_m']:.2f} m | tilt relative slope={row['relative_tilt_deg']:.1f} deg"]):d.text((8,4+23*j),line,font=font,fill='white')
        w.append_data(np.asarray(im))
      rd.close();res.update(video='video.mp4',policy_sha256=meta['policy_sha256']);m.write(res)
    finally:
      if c.renderer:c.renderer.close()
    return res

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/slope_stop_restart');p.add_argument('--_case',type=Path);p.add_argument('--speeds',type=float,nargs='+',default=[3.5,6.5]);a=p.parse_args()
 if a._case:print(json.dumps(run_case(a._case)));return
 if a.submission is None:p.error('--submission required')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);results=[]
 for speed in a.speeds:
  for ang in (15,20,25,30):
   for direction in ('up','down'):
    s=StopRestartSpec(angle_deg=ang,direction=direction,speed_mps=speed);d=out/'runs'/s.rid;d.mkdir(parents=True,exist_ok=True);meta={'test':'slope_stop_restart','spec':s.__dict__,'policy':str(sub.policy),'policy_sha256':sha(sub.policy),'deploy':str(sub.deploy)};f=d/'spec.json';f.write_text(json.dumps(meta,indent=2));cmd=[sys.executable,str(Path(__file__).resolve()),'--_case',str(f)];(d/'command.json').write_text(json.dumps(cmd,indent=2));print('Running',s.rid,flush=True)
    with (d/'log.txt').open('w') as log:rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
    r=json.loads((d/'result.json').read_text()) if rc==0 else {'status':'ERROR','valid':False,'spec':s.__dict__,'error':(d/'log.txt').read_text()[-1500:]};r['folder']=s.rid;results.append(r);print(r['status'],flush=True);(out/'summary.json').write_text(json.dumps({'test':'slope_stop_restart','results':results},indent=2))
 lines=['# Slope stop-hold-restart','', 'Command the selected speed (default 3.5 and 6.5 m/s) uphill or downhill. At 58% of ramp horizontal run, command zero, wait for planar speed <=0.2 m/s, hold below that threshold continuously for 1 s, then restart at the same selected speed. Braking time is additional; any renewed motion resets the hold timer. If stopping fails, remain at zero command until the case ends.','', '| Speed m/s | Angle | Direction | Result | Stop s | Restart s | Mean hold speed | Hold passed | Restart complete | Video |','|---:|---:|---|---|---:|---:|---:|---|---|---|']
 for r in results:
  s=r['spec'];fmt=lambda x:'--' if x is None else f'{x:.3f}';lines.append(f"| {s['speed_mps']} | {s['angle_deg']} | {s['direction']} | {r['status']} | {fmt(r.get('stop_s'))} | {fmt(r.get('restart_s'))} | {fmt(r.get('hold_mean_abs_vx_mps'))} | {r.get('hold_passed')} | {r.get('restart_completed')} | [video](runs/{r['folder']}/video.mp4) |")
 (out/'results.md').write_text('\n'.join(lines)+'\n')
 import imageio.v2 as io
 with io.get_writer(out/'slope_stop_restart_review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
  for r in results:
   rd=io.get_reader(out/'runs'/r['folder']/'video.mp4')
   for fr in rd:w.append_data(fr)
   rd.close()
 print('Results:',out)
if __name__=='__main__':main()
