"""Grass descent with a winding route, bumps, pits and a flat recovery zone."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

def height(x,y):
 # Smooth 10-degree descent, eased into horizontal entry and landing.
 slope=math.tan(math.radians(9));u=np.clip((x-1)/32,0,1)
 drop=slope*32*(u-np.sin(2*np.pi*u)/(2*np.pi))/2
 z=4.-drop
 center=1.2*np.sin(np.pi*np.clip(x,0,36)/36)
 # Compact features with broad shoulders; confined to the travel corridor.
 for xc,amp in ((5,-.12),(8,.07),(11,-.18),(14,-.25),(17,-.15),(20,.09),(23,-.20),(26,-.30),(30,-.15)):
  yc=1.2*math.sin(math.pi*xc/36)
  z=z+amp*np.exp(-((x-xc)/3.8)**2-((y-yc)/2.4)**2)
 # Low-amplitude surface roughness gives uneven grass ground, not a rigid ramp.
 z=z+.002*np.sin(11*x)*np.sin(9*y)*(x>1)*(x<33)
 # Final downhill section eases to a 30-degree maximum, then levels out.
 terminal=np.clip((x-34)/8,0,1)
 z-=math.tan(math.radians(30))*8*(terminal-np.sin(2*np.pi*terminal)/(2*np.pi))/2
 return z

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/grass_descent');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 import sim2sim_mujoco_dhav1w as driver
 from spec import load_submission
 nx,ny=1161,251;x=np.linspace(-3,55,nx);y=np.linspace(-6,6,ny);xx,yy=np.meshgrid(x,y);z=height(xx,yy);lo=float(z.min());span=float(z.max()-lo)
 gy,gx=np.gradient(z,y,x);max_surface_angle=float(np.degrees(np.arctan(np.hypot(gx,gy))).max())
 main_angle=float(np.degrees(np.arctan(np.hypot(gx,gy)))[:,x<33].max())
 if main_angle>=15:raise ValueError(f'Main terrain angle {main_angle} exceeds limit')
 elevation=' '.join(f'{v:.6f}' for v in ((z-lo)/span).ravel())
 # Header already defines assets; inject the height field there.
 header=_scene_header('grass_descent')
 asset=f'<hfield name="grass_field" nrow="{ny}" ncol="{nx}" size="29 6 {span} .3" elevation="{elevation}"/>'
 # Multi-scale color variation and fine grass strokes, deterministic per run.
 from PIL import Image,ImageDraw
 rng=np.random.default_rng(42);res=2048
 tx,ty=np.meshgrid(np.linspace(-3,55,res),np.linspace(-6,6,res))
 variation=8*np.sin(.7*tx)*np.cos(1.3*ty)+6*np.sin(2.3*tx+.8*ty)
 dry=np.zeros_like(tx);pits=np.zeros_like(tx)
 for xc,amp in ((5,-.12),(8,.07),(11,-.18),(14,-.25),(17,-.15),(20,.09),(23,-.20),(26,-.30),(30,-.15)):
  yc=1.2*math.sin(math.pi*xc/36);patch=np.exp(-((tx-xc)/3.8)**2-((ty-yc)/2.4)**2)
  if amp>0:dry+=patch
  else:pits+=patch
 noise=rng.normal(0,7,(res,res));rgb=np.empty((res,res,3))
 for k,base in enumerate((48,100,30)):rgb[:,:,k]=base+variation+noise
 rgb+=dry[:,:,None]*np.array([58,30,8]);rgb+=np.minimum(pits,1)[:,:,None]*np.array([135,95,0])
 image=Image.fromarray(np.uint8(np.clip(rgb,0,255)));draw=ImageDraw.Draw(image)
 for _ in range(180000):
  px,py=map(int,rng.integers(0,res,2));v=int(rng.integers(-12,15));color=(72+v,119+v,39+v)
  draw.line((px,py,px+int(rng.integers(-2,3)),py-int(rng.integers(2,6))),fill=color)
 texture=XMLS/'grass_descent_turf.png';image.save(texture)
 asset+=f'<texture name="descent_grass" type="2d" file="{texture.as_posix()}"/><material name="descent_grass_mat" texture="descent_grass" texuniform="false" texrepeat="1 1" reflectance="0"/>'
 header=header.replace('</asset>',asset+'</asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+f'<geom name="grass_ground" type="hfield" hfield="grass_field" pos="26 0 {lo}" friction=".9 .025 .003" condim="6" material="descent_grass_mat"/>'
 # Thin noncolliding route markers follow the curve; all physical support is terrain.
 for t in np.linspace(0,36,75):
  cy=1.2*math.sin(math.pi*t/36)
  for side in (-1,1):
   sy=cy+side*1.5;zz=float(height(np.array(t),np.array(sy)))
   xml+=f'<geom type="sphere" size=".045" pos="{t} {sy} {zz+.045}" rgba=".85 .8 .2 1" contype="0" conaffinity="0"/>'
 # Abrupt obstacle sequence: full-width block, offset boulders and staggered steps.
 # Dense deterministic stone field, staggered across the curved travel corridor.
 obstacle_rng=np.random.default_rng(81)
 obstacles=[]
 for j,ox in enumerate(np.linspace(4.,33.,24)):
  center=1.2*math.sin(math.pi*ox/36)
  for lane in (-1,0,1):
   oy=center+lane*.85+float(obstacle_rng.uniform(-.2,.2))
   kind='block' if (j+lane)%5==0 else 'rock'
   h=.09 if j%6==0 and lane==0 else float(obstacle_rng.uniform(.04,.085))
   hx=float(obstacle_rng.uniform(.16,.38));hy=float(obstacle_rng.uniform(.18,.40))
   obstacles.append((kind,float(ox+obstacle_rng.uniform(-.25,.25)),oy,h,hx,hy))

 for i,(kind,ox,oy,h,hx,hy) in enumerate(obstacles):
  reach=math.hypot(hx,hy);px,py=np.meshgrid(np.linspace(ox-reach,ox+reach,41),np.linspace(oy-reach,oy+reach,41));ground=float(height(px,py).min())
  if kind=='block':
   xml+=f'<geom name="hard_block_{i}" type="box" pos="{ox} {oy} {ground+h/2}" size="{hx} {hy} {h/2}" friction=".85 .03 .005" rgba=".37 .35 .30 1"/>'
  else:
   xml+=f'<geom name="hard_rock_{i}" type="ellipsoid" pos="{ox} {oy} {ground-.05}" size="{hx} {hy} {h+.05}" euler="0 0 .3" friction=".9 .03 .005" rgba=".43 .42 .38 1"/>'
 xml+='</worldbody></mujoco>' ;scene=XMLS/'scene_grass_descent.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-1','--spawn-surface-z',str(float(height(np.array(-1),np.array(0)))),'--cmd-vel','6.5','0','0','--duration','20','--motor-curve','hardware','--cam-mode','static','--cam-distance','6','--cam-azimuth','120','--cam-elevation','-25','--video-out',str(a.out/'video.mp4')]
 c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  result=dict(status='PASS' if mon.finished and not mon.fell else 'FALL' if mon.fell else 'INCOMPLETE',max_tilt_deg=mon.max_tilt,base_slope_max_deg=9,bumps_m=[.07,.09],pits_m=[.12,.18,.25,.15,.20,.30,.15],abrupt_obstacles_count=len(obstacles),obstacle_heights_m=[round(o[3],3) for o in obstacles],landing_zone_x_m=[42,50],terminal_slope_max_deg=30,terminal_section_x_m=[34,42],pit_width_scale_m=3.8,command_speed_mps=6.5,max_sampled_surface_angle_deg=max_surface_angle,main_surface_max_angle_deg=main_angle,path_length_m=45,note='Main descent below 15 degrees; final downhill reaches 30 degrees. Wider pits highlighted yellow. No flexible grass blades.',video='video.mp4')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'scene.xml').write_text(xml)
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  (a.out/'results.md').write_text('# Grass descent\n\n'+json.dumps(result,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()

class Monitor:
 def __init__(self,c):self.c=c;self.rows=[];self.max_tilt=0.;self.fell=False;self.finished=False;self.stop_t=None;self.next=0.;self.tip_t=None
 def command(self,cmd,t):
  d=self.c.data;x,y,_=d.xpos[self.c.base_id];look=min(36.,x+3.);target=1.2*math.sin(math.pi*max(0.,look)/36);rot=d.xmat[self.c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);err=math.atan2(target-y,3.)-yaw;err=(err+math.pi)%(2*math.pi)-math.pi
  cmd[:]=[6.5,0.,float(np.clip(err,-.7,.7))]
 def sample(self):
  d=self.c.data;t=float(d.time);x,y,z=map(float,d.xpos[self.c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[self.c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt)
  self.tip_t=(t if self.tip_t is None else self.tip_t) if tilt>65 else None
  if self.tip_t is not None and t-self.tip_t>.2:self.fell=True
  speed=float(np.linalg.norm(d.qvel[self.c.base_dof_adr:self.c.base_dof_adr+2]));self.finished=x>=44.
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt));self.next=t+.02
  return self.finished or self.fell or t>=20
if __name__=='__main__':main()
