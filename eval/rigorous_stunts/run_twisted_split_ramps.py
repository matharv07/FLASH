"""Twisted and split ramp trials built as physical heightfields."""
import argparse,csv,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

def surface(x,y,kind,level):
 # Ramp from x=0 to 10; a short transition returns to level terrain at exit.
 rise=np.clip(x,0,10)
 if kind=='twisted':
  roll=np.radians(level)*np.clip(x/10,0,1)
  roll*=1-np.clip((x-10)/3,0,1)
  return 3+rise*math.tan(math.radians(15))+y*np.tan(roll)
 left=math.tan(math.radians(15+level/2));right=math.tan(math.radians(15-level/2))
 blend=(1+np.tanh(y/.12))/2
 difference=(left-right)*(blend-.5)
 fade=1-np.clip((x-10)/3,0,1)
 return 3+rise*((left+right)/2+difference*fade)

class Monitor:
 def __init__(self,c):self.c=c;self.rows=[];self.next=0.;self.fall=None;self.tip=None;self.exit=None;self.done=False;self.drift=0.;self.max_tilt=0.
 def command(self,cmd,t):cmd[:]=[0. if self.exit is not None or self.fall is not None else 6.5,0.,0.]
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.drift=max(self.drift,abs(y));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>6.):self.fall=t
  if self.exit is None and min(float(d.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>14:self.exit=t
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.exit is not None and t-self.exit>=2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,tilt_deg=tilt,speed_mps=speed));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=15

class StraightConstraint:
 def __init__(self,c):self.c=c
 def before_step(self):
  import mujoco
  c=self.c;d=c.data;adr=c.model.jnt_qposadr[c.model.joint('floating_base').id]
  q=d.qpos[adr+3:adr+7].copy();matrix=np.zeros(9);mujoco.mju_quat2Mat(matrix,q);rot=matrix.reshape(3,3)
  yaw=math.atan2(rot[1,0],rot[0,0]);correction=np.array([math.cos(yaw/2),0.,0.,-math.sin(yaw/2)]);out=np.zeros(4);mujoco.mju_mulQuat(out,correction,q)
  d.qpos[adr+1]=0.;d.qpos[adr+3:adr+7]=out;d.qvel[c.base_dof_adr+1]=0.
  # Free-joint angular velocity is expressed in body coordinates.
  omega=d.qvel[c.base_dof_adr+3:c.base_dof_adr+6];vertical=rot.T@np.array([0.,0.,1.]);omega-=vertical*float(omega@vertical)
  mujoco.mj_forward(c.model,d)
 def decorate(self,scene):pass

def case(path):
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 info=json.loads(path.read_text());kind,level=info['kind'],info['level'];out=path.parent
 xs=np.linspace(-5,22,541);ys=np.linspace(-6,6,481);xx,yy=np.meshgrid(xs,ys);z=surface(xx,yy,kind,level);lo=float(z.min());span=float(z.max()-lo);elev=' '.join(f'{v:.6f}' for v in ((z-lo)/span).ravel())
 header=_scene_header('ramp_challenge').replace('</asset>',f'<hfield name="ramp" nrow="481" ncol="541" size="13.5 6 {span} .2" elevation="{elev}"/></asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+f'<geom name="ramp_surface" type="hfield" hfield="ramp" pos="8.5 0 {lo}" friction=".8 .02 .002" rgba=".47 .48 .50 1"/>'
 for x in np.linspace(0,14,29):
  for y in (-5.5,5.5):xml+=f'<geom type="sphere" size=".045" pos="{x} {y} {float(surface(np.array(x),np.array(y),kind,level))+.045}" rgba=".95 .7 .12 1" contype="0" conaffinity="0"/>'
 xml+='</worldbody></mujoco>';scene=XMLS/f'scene_{kind}_{level}.xml';scene.write_text(xml)
 cli=['--model',str(scene),'--policy',info['policy'],'--deploy-cfg',info['deploy'],'--spawn-x','-3','--spawn-surface-z','3','--cmd-vel','6.5','0','0','--duration','15','--motor-curve','hardware','--cam-mode','static','--cam-distance','3.5','--cam-azimuth','150','--cam-elevation','-38','--video-out',str(out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command,scenario_controller=StraightConstraint(c) if info.get("straight_only") else None)
  r=dict(kind=kind,level_deg=level,straight_only=info.get("straight_only",False),status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'INCOMPLETE',max_tilt_deg=mon.max_tilt,max_lateral_drift_m=mon.drift,exit_time_s=mon.exit,command_mps=6.5)
  (out/'result.json').write_text(json.dumps(r,indent=2));(out/'scene.xml').write_text(xml)
  with (out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(out/'simulation.mp4')
  with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(23,25,30));draw.text((10,8),f'{kind.upper()} RAMP | level {level} deg | command 6.5 m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | lateral={row['y_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg",fill='white');wr.append_data(np.asarray(im))
  rd.close();return r
 finally:
  if c.renderer:c.renderer.close()

def main(default_family='twisted', default_straight=False):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--straight-only',action='store_true',default=default_straight);p.add_argument('--family',choices=['twisted','split'],default=default_family);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark'/('split_ramp_straight_test' if default_family=='split' else 'twisted_ramp_test'));p.add_argument('--_case',type=Path);a=p.parse_args()
 if a._case:print(json.dumps(case(a._case)));return
 if not a.submission:p.error('--submission required')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);a.out.mkdir(parents=True,exist_ok=True);results=[]
 for kind in (a.family,):
  for level in ((10,20,30) if kind=='twisted' else (2,3,5)):
   out=(a.out/f'{kind}_{level}').resolve();out.mkdir(parents=True,exist_ok=True);f=out/'spec.json';f.write_text(json.dumps(dict(kind=kind,level=level,straight_only=a.straight_only,policy=str(sub.policy),deploy=str(sub.deploy)),indent=2));print('Running',kind,level,flush=True)
   with (out/'log.txt').open('w') as log:rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--_case',str(f)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,timeout=300).returncode
   r=json.loads((out/'result.json').read_text()) if rc==0 else dict(kind=kind,level_deg=level,status='ERROR');results.append(r);print(r['status'],flush=True);(a.out/'summary.json').write_text(json.dumps(results,indent=2))
 lines=['# Twisted and split ramps','','| Ramp | Level deg | Result | Max drift m | Video |','|---|---:|---|---:|---|']
 for r in results:lines.append(f"| {r['kind']} | {r['level_deg']} | {r['status']} | {r.get('max_lateral_drift_m')} | [video]({r['kind']}_{r['level_deg']}/video.mp4) |")
 (a.out/'results.md').write_text('\n'.join(lines))
 if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
 import imageio.v2 as io
 with io.get_writer(a.out/'review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
  for r in results:
   rd=io.get_reader(a.out/f"{r['kind']}_{r['level_deg']}"/'video.mp4')
   for fr in rd:wr.append_data(fr)
   rd.close()
if __name__=='__main__':main()
