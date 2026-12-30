"""Shallow muddy-water basin with immersion-dependent resistance."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
DEPTH_MEAN=.28
DEPTH_AMP=.04
WHEEL_DAMPING=.70
MUD_FRICTION=1.4
YIELD_TORQUE=3.

def height(x,y):
 # Wide basin, with gentle banks and uneven submerged bottom.
 enter=np.clip(x/2,0,1);leave=1-np.clip((x-22)/2,0,1)
 wet=enter*leave
 return .5-wet*(.22+.025*np.sin(1.5*x)*np.cos(1.2*y))

class Monitor:
 def __init__(self,c):self.c=c;self.rows=[];self.next=0.;self.tip=None;self.fall=None;self.clear=None;self.done=False;self.max_tilt=0.
 def before_step(self):
  c=self.c;d=c.data;d.qfrc_applied[:]=0;d.xfrc_applied[c.base_id,:]=0
  submerged=0.
  for leg in ('FL','FR','RL','RR'):
   gid=c.model.geom(f'{leg}_wheel_collision').id;pos=d.geom_xpos[gid]
   if not 0<pos[0]<24 or abs(pos[1])>3:continue
   fraction=float(np.clip((.5-(pos[2]-.086))/.172,0,1));submerged+=fraction
   jid=c.model.joint(f'{leg}_wheel_joint').id;adr=c.model.jnt_dofadr[jid];omega=float(d.qvel[adr])
   d.qfrc_applied[adr]=fraction*(-.7*omega-4.*math.tanh(omega/.5))
  # Aggregate dissipative translation drag; no velocity edits or imposed sinking.
  velocity=d.qvel[c.base_dof_adr:c.base_dof_adr+2]
  d.xfrc_applied[c.base_id,:2]=-35.*submerged*velocity
 def decorate(self,scene):pass
 def command(self,cmd,t):cmd[:]=[0. if self.clear is not None or self.fall is not None else 6.5,0.,0.]
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt)
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and self.tip is not None and t-self.tip>.2:self.fall=t
  if self.clear is None and min(float(d.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>24.5:self.clear=t
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.clear is not None and t-self.clear>2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=25

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--shallow',action='store_true');p.add_argument('--wheel-damping',type=float,default=.70);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/muddy_water_crossing');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 global DEPTH_MEAN,DEPTH_AMP,WHEEL_DAMPING,MUD_FRICTION,YIELD_TORQUE
 WHEEL_DAMPING=a.wheel_damping
 if a.shallow:DEPTH_MEAN,DEPTH_AMP,MUD_FRICTION,YIELD_TORQUE=.17,.025,1.,1.5
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from spec import load_submission
 import sim2sim_mujoco_dhav1w as driver
 xs=np.linspace(-4,30,1135);ys=np.linspace(-3,3,301);xx,yy=np.meshgrid(xs,ys);z=height(xx,yy);lo=float(z.min());span=float(z.max()-lo);data=' '.join(f'{v:.6f}' for v in ((z-lo)/span).ravel())
 from PIL import Image,ImageDraw,ImageFilter
 rng=np.random.default_rng(12);res=1024
 coarse=Image.fromarray(np.uint8(rng.uniform(0,255,(48,48)))).resize((res,res)).filter(ImageFilter.GaussianBlur(10));patch=np.asarray(coarse,dtype=float)/255
 noise=rng.normal(0,5,(res,res));rgb=np.empty((res,res,3))
 for k,(base,scale) in enumerate(((48,50),(32,35),(18,22))):rgb[:,:,k]=base+scale*patch+noise
 im=Image.fromarray(np.uint8(np.clip(rgb,0,255)));draw=ImageDraw.Draw(im)
 for _ in range(9000):
  px,py=map(int,rng.integers(0,res,2));v=int(rng.integers(0,18));draw.line((px,py,px+int(rng.integers(2,14)),py+1),fill=(65+v,45+v,27+v))
 texture=XMLS/'mud_ruts_texture.png';im.save(texture)
 header=_scene_header('muddy_water_crossing').replace('</asset>',f'<hfield name="ruts" nrow="301" ncol="1135" size="17 3 {span} .3" elevation="{data}"/><texture name="mud" type="2d" file="{texture.as_posix()}"/><material name="mud_surface" texture="mud" texrepeat="1 1" specular=".45" shininess=".5" texuniform="false"/></asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+f'<geom name="mud_ground" type="hfield" hfield="ruts" pos="13 0 {lo}" material="mud_surface" friction=".8 .06 .05" condim="6"/><geom name="muddy_water_surface" type="box" pos="12 0 .495" size="12 3 .005" rgba=".24 .17 .08 .48" contype="0" conaffinity="0"/></worldbody></mujoco>';scene=XMLS/'scene_muddy_water.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-3','--spawn-surface-z','.5','--cmd-vel','6.5','0','0','--duration','25','--motor-curve','hardware','--cam-mode','static','--cam-distance','3','--cam-azimuth','130','--cam-elevation','-25','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 # Lift only enough to clear the uneven rut bottoms before release from rest.
 import mujoco
 correction=0.
 for leg in ('FL','FR','RL','RR'):
  gid=c.model.geom(f'{leg}_wheel_collision').id;pos=c.data.geom_xpos[gid]
  correction=max(correction,float(height(np.array(pos[0]),np.array(pos[1])))-float(pos[2]-.086)+.004)
 adr=c.model.jnt_qposadr[c.model.joint('floating_base').id];c.data.qpos[adr+2]+=correction;mujoco.mj_forward(c.model,c.data)
 initial=[]
 for leg in ('FL','FR','RL','RR'):
  pos=c.data.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id];initial.append(dict(wheel=leg,center=pos.tolist(),surface_z=float(height(np.array(pos[0]),np.array(pos[1])))))
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command,scenario_controller=mon)
  result=dict(status='ESCAPED' if mon.done else 'FALL' if mon.fall is not None else 'TIMEOUT',clear_time_s=mon.clear,fall_time_s=mon.fall,max_tilt_deg=mon.max_tilt,command_mps=6.5,friction=.8,initial_wheel_positions=initial,mud_wheel_viscous_nm_per_rad_s=.7,mud_yield_torque_nm=4.,basin_length_m=24,water_depth_m=[.195,.245],drag_n_per_mps_per_submerged_wheel=35.,note='Shallow muddy-water approximation: fixed basin, immersion-weighted wheel resistance and dissipative planar drag. No fluid flow or deformable soil.')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'scene.xml').write_text(xml)
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(28,20,12));draw.text((10,8),f'MUDDY WATER | 24 m crossing | depth 20-25 cm | command 6.5 m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Muddy water crossing\n\n'+json.dumps(result,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
