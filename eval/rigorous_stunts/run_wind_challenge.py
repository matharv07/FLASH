"""Crosswind and stylized vortex trials at three air speeds."""
import argparse,csv,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

class Monitor:
 def __init__(self,c,kind,speed):self.c=c;self.kind=kind;self.speed=speed;self.rows=[];self.next=0.;self.fall=None;self.tip=None;self.wind=np.zeros(3);self.force=np.zeros(3);self.max_force=0.;self.max_drift=0.;self.max_tilt=0.
 def command(self,cmd,t):cmd[:]=[0 if self.fall is not None else 6.5,0,0]
 def before_step(self):
  c=self.c;t=float(c.data.time);p=c.data.xpos[c.base_id];self.wind[:]=0
  # Smooth onset avoids an instantaneous aerodynamic force discontinuity.
  envelope=min(1.,max(0.,(t-1.5)/.5))
  if self.kind=='crosswind':self.wind[:]=[0,self.speed*envelope,0]
  else:
   center=np.array([5.+3.*(t-2),0.]);delta=p[:2]-center;r=float(np.linalg.norm(delta));core=2.
   tangent=np.array([-delta[1],delta[0]])/max(r,.01)
   profile=(r/core)*math.exp(1-r/core)
   self.wind[:2]=self.speed*envelope*profile*(tangent-.15*delta/max(r,.01))
   self.wind[2]=.20*self.speed*envelope*math.exp(-(r/core)**2)
  relative=self.wind-c.data.qvel[c.base_dof_adr:c.base_dof_adr+3]
  # Lumped aerodynamic drag, Cd*A=0.25 m^2; no fluid solver.
  self.force=.5*1.225*.25*float(np.linalg.norm(relative))*relative
  c.data.xfrc_applied[c.base_id,:]=0;c.data.xfrc_applied[c.base_id,:3]=self.force
  self.max_force=max(self.max_force,float(np.linalg.norm(self.force)))
 def decorate(self,scene):
  import mujoco
  if np.linalg.norm(self.wind)<1 or scene.ngeom>=scene.maxgeom:return
  p=self.c.data.xpos[self.c.base_id]+np.array([0,0,.9]);end=p+self.wind/max(self.speed,1)*1.5
  g=scene.geoms[scene.ngeom];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.ones(3),np.zeros(3),np.eye(3).ravel(),np.array([.3,.75,1.,.9]));mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.04,p,end);scene.ngeom+=1
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_drift=max(self.max_drift,abs(y))
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and self.tip is not None and t-self.tip>.2:self.fall=t
  if t>=self.next:
   self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,tilt_deg=tilt,wind_x=float(self.wind[0]),wind_y=float(self.wind[1]),wind_z=float(self.wind[2]),force_x=float(self.force[0]),force_y=float(self.force[1]),force_z=float(self.force[2])));self.next=t+.02
  return t>=8 or (self.fall is not None and t-self.fall>.75)

def case(meta):
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 info=json.loads(meta.read_text());out=meta.parent
 xml=_scene_header('wind_challenge')+'<worldbody>'+_SCENE_LIGHT+'<geom type="plane" size="100 100 .1" friction=".8 .02 .002" rgba=".25 .35 .24 1"/>'
 for y in (-1.5,0,1.5):xml+=f'<geom type="box" pos="20 {y} .002" size="40 .015 .002" rgba=".8 .8 .7 1" contype="0" conaffinity="0"/>'
 xml+='</worldbody></mujoco>';scene=XMLS/'scene_wind_challenge.xml';scene.write_text(xml)
 cli=['--model',str(scene),'--policy',info['policy'],'--deploy-cfg',info['deploy'],'--spawn-x','-5','--cmd-vel','6.5','0','0','--duration','8','--motor-curve','hardware','--cam-mode','static','--cam-distance','5','--cam-azimuth','120','--cam-elevation','-20','--video-out',str(out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c,info['kind'],info['speed'])
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  r=dict(kind=info['kind'],air_speed_mps=info['speed'],status='FALL' if mon.fall is not None else 'SURVIVED',fall_s=mon.fall,max_lateral_drift_m=mon.max_drift,max_tilt_deg=mon.max_tilt,max_air_force_n=mon.max_force,command_mps=6.5,air_density_kg_m3=1.225,drag_area_m2=.25,note='Lumped aerodynamic drag at body COM. Vortex is prescribed airflow, not a CFD tornado simulation.')
  (out/'result.json').write_text(json.dumps(r,indent=2));(out/'scene.xml').write_text(xml)
  with (out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(out/'simulation.mp4')
  with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(15,25,35));draw.text((10,8),f"{info['kind'].upper()} | air {info['speed']} m/s | robot command 6.5 m/s | t={i/25:.2f}s",fill='white');draw.text((10,32),f"drift={row['y_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | blue arrow = airflow",fill='white');wr.append_data(np.asarray(im))
  rd.close();return r
 finally:
  if c.renderer:c.renderer.close()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/wind_challenge');p.add_argument('--_case',type=Path);a=p.parse_args()
 if a._case:print(json.dumps(case(a._case)));return
 if not a.submission:p.error('--submission required')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);a.out.mkdir(parents=True,exist_ok=True);results=[]
 for kind in ('crosswind','vortex'):
  for speed in (10,20,30):
   out=(a.out/f'{kind}_{speed}').resolve();out.mkdir(parents=True,exist_ok=True);meta=out/'spec.json';meta.write_text(json.dumps(dict(kind=kind,speed=speed,policy=str(sub.policy),deploy=str(sub.deploy)),indent=2));print('Running',kind,speed,flush=True)
   with (out/'log.txt').open('w') as f:rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--_case',str(meta)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,timeout=300).returncode
   r=json.loads((out/'result.json').read_text()) if rc==0 else dict(kind=kind,air_speed_mps=speed,status='ERROR');results.append(r);print(r['status'],flush=True);(a.out/'summary.json').write_text(json.dumps(results,indent=2))
 lines=['# Wind challenge','','| Flow | Air speed m/s | Result | Max drift m | Video |','|---|---:|---|---:|---|']
 for r in results:lines.append(f"| {r['kind']} | {r['air_speed_mps']} | {r['status']} | {r.get('max_lateral_drift_m')} | [video]({r['kind']}_{r['air_speed_mps']}/video.mp4) |")
 (a.out/'results.md').write_text('\n'.join(lines))
 if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
 import imageio.v2 as io
 with io.get_writer(a.out/'review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as w:
  for r in results:
   rd=io.get_reader(a.out/f"{r['kind']}_{r['air_speed_mps']}"/'video.mp4')
   for fr in rd:w.append_data(fr)
   rd.close()
if __name__=='__main__':main()
