"""Run 30/60/100 cm moving ledge drops at 4.875 and 6.5 m/s."""
import argparse,contextlib,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from RegrousBenchmark.moving_ledge_drops import MovingLedgeSpec,MovingLedgeMonitor,ensure_scene

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def case(path):
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
    os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
    import torch;torch.set_num_threads(1);sys.path.insert(0,str(ROOT/'scripts'))
    import sim2sim_mujoco_dhav1w as driver
    meta=json.loads(Path(path).read_text());s=MovingLedgeSpec(**meta['spec']);out=Path(path).parent;scene=ensure_scene(s)
    cli=['--model',str(scene),'--policy',meta['policy'],'--deploy-cfg',meta['deploy'],'--cmd-vel',str(s.speed_mps),'0','0','--spawn-x',str(s.spawn_x),'--spawn-surface-z',str(s.height_m),'--duration',str(s.duration_s),'--sim-timestep',str(s.sim_dt),'--motor-curve','hardware','--derate','off','--cam-mode','static','--cam-distance','4.5','--cam-azimuth','110','--cam-elevation','-20','--video-out',str(out/'simulation.mp4'),'--video-width','640','--video-height','368']
    c=driver.build_context(driver._build_parser().parse_args(cli));mon=MovingLedgeMonitor(c,s,out)
    meta['runtime']={'robot_mass_kg':float(c.model.body_subtreemass[c.base_id]),'sim_dt_s':float(c.model.opt.timestep),'speed_command_mps':s.speed_mps,'drop_height_m':s.height_m}
    (out/'spec.json').write_text(json.dumps(meta,indent=2));(out/'scene.xml').write_text(scene.read_text())
    try:
        driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.update_command);r=mon.result();mon.write(r)
        import imageio.v2 as io,numpy as np
        from PIL import Image,ImageDraw,ImageFont
        try:font=ImageFont.truetype('arial.ttf',15)
        except OSError:font=ImageFont.load_default()
        tr=np.genfromtxt(out/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf-8');reader=io.get_reader(out/'simulation.mp4')
        with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
            for i,fr in enumerate(reader):
                t=i/25;row=tr[max(0,min(len(tr)-1,int(np.searchsorted(tr['t_s'],t,side='right')-1)))];im=Image.fromarray(fr);d=ImageDraw.Draw(im);d.rectangle((0,0,640,72),fill=(15,23,32))
                for j,line in enumerate([f'MOVING LEDGE DROP | {s.height_m*100:g} cm | approach {s.speed_mps:g} m/s',f"t={t:.2f}s | {row['phase']} | vx={row['forward_mps']:.2f} m/s",f"z={row['height_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | floor force={row['floor_normal_force_n']:.0f} N"]):d.text((8,4+22*j),line,font=font,fill='white')
                w.append_data(np.asarray(im))
        reader.close();r.update(video='video.mp4',policy_sha256=meta['policy_sha256']);mon.write(r)
    finally:
        if c.renderer:c.renderer.close()
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/moving_ledge_drops');p.add_argument('--_case',type=Path);a=p.parse_args()
    if a._case:print(json.dumps(case(a._case)));return
    if a.submission is None:p.error('--submission required')
    sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
    sub=load_submission(a.submission);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);results=[]
    for h in (30,60,100):
      for v in (4.875,6.5):
        s=MovingLedgeSpec(h/100,v);d=out/'runs'/s.rid;d.mkdir(parents=True,exist_ok=True)
        meta={'test':'moving_ledge_drops','spec':s.__dict__,'policy':str(sub.policy),'policy_sha256':sha(sub.policy),'deploy':str(sub.deploy),'motor_curve':'hardware','video':True,'sources':{'runner':sha(Path(__file__))}}
        f=d/'spec.json';f.write_text(json.dumps(meta,indent=2));cmd=[sys.executable,str(Path(__file__).resolve()),'--_case',str(f)]
        (d/'command.json').write_text(json.dumps(cmd,indent=2));print('Running',s.rid,flush=True)
        with (d/'log.txt').open('w') as log:rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
        r=json.loads((d/'result.json').read_text()) if rc==0 else {'status':'ERROR','valid':False,'spec':s.__dict__,'error':(d/'log.txt').read_text()[-2000:]}
        r['case_folder']=s.rid;results.append(r);print(r['status'],flush=True);(out/'summary.json').write_text(json.dumps({'test':'moving_ledge_drops','results':results},indent=2))
    lines=['# Moving ledge drops','','A 10 m elevated platform ends at an abrupt ledge; lower ground is at z=0. Approach command continues until all wheel centers clear the edge, then command is zero during fall/landing recovery.','', '| Height cm | Approach m/s | Result | Edge clear s | Landing s | Impact vz m/s | Peak landing N | Video |','|---:|---:|---|---:|---:|---:|---:|---|']
    for r in results:
      s=r['spec'];fmt=lambda x:'--' if x is None else f'{x:.3f}';lines.append(f"| {s['height_m']*100:g} | {s['speed_mps']:g} | {r['status']} | {fmt(r.get('ledge_clear_s'))} | {fmt(r.get('landing_s'))} | {fmt(r.get('pre_contact_vertical_velocity_mps'))} | {fmt(r.get('peak_landing_normal_force_n'))} | [video](runs/{r['case_folder']}/video.mp4) |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
    import imageio.v2 as io
    with io.get_writer(out/'moving_ledge_review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=7) as w:
      for r in results:
        rd=io.get_reader(out/'runs'/r['case_folder']/'video.mp4')
        for fr in rd:w.append_data(fr)
        rd.close()
    print('Results:',out)
if __name__=='__main__':main()
