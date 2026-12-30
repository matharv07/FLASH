"""Eroded hillside traverse: side slopes, gullies and washed-out shoulders."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

def route(x):return .45*np.sin(np.pi*np.clip(x,0,30)/30)
def height(x,y):
 active=np.clip(x/2,0,1)*(1-np.clip((x-28)/3,0,1))
 bank=np.radians(12+5*np.sin(np.pi*np.clip(x,0,30)/30))
 z=3.+.035*np.clip(x,0,30)+active*y*np.tan(bank)
 # Diagonal drainage cuts cross the traverse, with varying depth and width.
 for xc,depth,width in ((6.,.10,.45),(12.,.15,.40),(19.,.18,.5),(25.,.12,.4)):
  z-=depth*np.exp(-((x+.6*y-xc)/width)**2)
 # Local erosion removes support predominantly below one wheel lane.
 for xc,yc,depth in ((9.,-.35,.16),(16.,.5,.20),(23.,-.4,.18)):
  z-=depth*np.exp(-((x-xc)/.9)**2-((y-yc)/.38)**2)
 return z

class Monitor:
 def __init__(self,c,speed_mps=2.5):self.c=c;self.speed_mps=speed_mps;self.rows=[];self.events=[];self.next=0.;self.tip=None;self.fall=None;self.hold=None;self.done=False;self.max_tilt=0.;self.max_error=0.;self.min_wheels=4;self.wheels={c.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')};self.force=np.zeros(6)
 def command(self,cmd,t):
  c=self.c;x,y,_=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);look=min(30.,x+1.5);err=math.atan2(float(route(look))-y,1.5)-yaw;err=(err+math.pi)%(2*math.pi)-math.pi
  if x>=31 and self.hold is None:self.hold=t;self.events.append(dict(event='FINISH_STOP',t_s=t))
  cmd[:]=[self.speed_mps if self.speed_mps>=6.5 else self.speed_mps*max(0.,math.cos(err)),0.,float(np.clip(err,-.8,.8))]
  if self.hold is not None or self.fall is not None:cmd[:]=[0,0,0]
 def sample(self):
  import mujoco
  c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);error=abs(y-float(route(x)));self.max_error=max(self.max_error,error)
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>4.5):self.fall=t;self.events.append(dict(event='FALL_OR_OFF_COURSE',t_s=t))
  wheels=set()
  for i in range(d.ncon):
   q=d.contact[i];a,b=int(q.geom1),int(q.geom2)
   if q.efc_address<0:continue
   mujoco.mj_contactForce(m,d,i,self.force)
   if self.force[0]<=1e-6:continue
   if a in self.wheels and m.geom_bodyid[b]==0:wheels.add(a)
   if b in self.wheels and m.geom_bodyid[a]==0:wheels.add(b)
  if t>.5:self.min_wheels=min(self.min_wheels,len(wheels))
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.hold is not None and t-self.hold>2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,path_error_m=error,wheel_contacts=len(wheels)));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=30

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--speed-mps',type=float,default=2.5);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/eroded_hillside');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from PIL import Image,ImageDraw
 xs=np.linspace(-5,39,881);ys=np.linspace(-5,5,401);xx,yy=np.meshgrid(xs,ys);zz=height(xx,yy);lo=float(zz.min());span=float(zz.max()-lo);elev=' '.join(f'{v:.6f}' for v in ((zz-lo)/span).ravel())
 tx,ty=np.meshgrid(np.linspace(-5,39,2048),np.linspace(-5,5,1024));rng=np.random.default_rng(49);noise=rng.normal(0,5,tx.shape);cuts=np.zeros_like(tx)
 for xc,depth,width in ((6.,.10,.45),(12.,.15,.40),(19.,.18,.5),(25.,.12,.4)):cuts+=np.exp(-((tx+.6*ty-xc)/(width*1.5))**2)
 rgb=np.empty((*tx.shape,3))
 for ch,base in enumerate((101,106,57)):rgb[:,:,ch]=base+noise-18*np.minimum(cuts,1)+8*np.sin(.8*tx)*np.cos(1.3*ty)
 texture=XMLS/'eroded_hill_soil.png';Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(texture)
 asset=f'<hfield name="hillside" nrow="401" ncol="881" size="22 5 {span} .3" elevation="{elev}"/><texture name="hill_soil" type="2d" file="{texture.as_posix()}"/><material name="hill_soil" texture="hill_soil" texrepeat="1 1" specular=".04"/>'
 xml=_scene_header('eroded_hillside').replace('</asset>',asset+'</asset>')+'<worldbody>'+_SCENE_LIGHT+f'<geom name="hillside_ground" type="hfield" hfield="hillside" pos="17 0 {lo}" material="hill_soil" priority="2" friction=".7 .02 .003" condim="6"/>'
 for x in np.linspace(0,32,50):
  for side in (-1,1):
   y=float(route(x))+side*1.2;z=float(height(np.array(x),np.array(y)))
   xml+=f'<geom type="sphere" pos="{x} {y} {z+.04}" size=".04" rgba=".75 .63 .3 1" contype="0" conaffinity="0"/>'
 xml+='</worldbody></mujoco>';scene=XMLS/'scene_eroded_hillside.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-3','--spawn-surface-z','3','--cmd-vel',str(a.speed_mps),'0','0','--duration','30','--motor-curve','hardware','--cam-mode','static','--cam-distance','3.5','--cam-azimuth','240','--cam-elevation','-35','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c,a.speed_mps)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=mon.max_tilt,max_path_error_m=mon.max_error,min_loaded_wheels_after_settling=mon.min_wheels,drainage_grooves=4,washouts=3,base_side_slope_range_deg=[12,17],speed_command_mps=a.speed_mps,note='Fixed erosion geometry with normal robot dynamics. No active erosion, landslide or deformable soil.')
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(xml)
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(27,29,18));draw.text((10,8),f'ERODED HILLSIDE | command {a.speed_mps:g} m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | loaded wheels={row['wheel_contacts']}",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Eroded hillside\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
