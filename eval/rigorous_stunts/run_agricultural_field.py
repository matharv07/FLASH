"""Agricultural field: diagonal row crossing, muddy headland turn and return."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
WAYPOINTS=[(18.,3.),(23.,5.),(25.,0.),(22.,-5.),(17.,-3.),(-2.,3.)]

def height(x,y):
 rows=np.clip(x/1.5,0,1)*(1-np.clip((x-17)/1.5,0,1))
 z=.5+rows*.07*np.cos(2*np.pi*x/1.1)
 mud=np.clip((x-18)/1.5,0,1)
 z-=mud*(.025+.025*np.sin(.7*y)**2)
 z-=mud*.035*np.exp(-((np.sqrt((x-22)**2+y*y)-4)/.25)**2)
 return z

def mud_resistance(omega):return -.15*omega-.8*np.tanh(omega/.5)

class Monitor:
 def __init__(self,c):self.c=c;self.index=0;self.rows=[];self.events=[];self.next=0.;self.tip=None;self.fall=None;self.hold=None;self.done=False;self.max_tilt=0.;self.max_y=0.
 def before_step(self):
  c=self.c;d=c.data;d.qfrc_applied[:]=0;x=float(d.xpos[c.base_id,0]);gid=c.model.geom('farm_ground').id;c.model.geom_friction[gid,0]=.35 if x>18 else .75
  for leg in ('FL','FR','RL','RR'):
   g=c.model.geom(f'{leg}_wheel_collision').id;p=d.geom_xpos[g]
   if p[0]>18 and p[2]-.086-float(height(np.array(p[0]),np.array(p[1])))<.04:
    jid=c.model.joint(f'{leg}_wheel_joint').id;adr=c.model.jnt_dofadr[jid];d.qfrc_applied[adr]=float(mud_resistance(d.qvel[adr]))
 def decorate(self,scene):pass
 def command(self,cmd,t):
  c=self.c;p=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0])
  if self.index<len(WAYPOINTS):
   target=np.array(WAYPOINTS[self.index]);delta=target-p[:2]
   if np.linalg.norm(delta)<1.0:
    self.events.append(dict(event='WAYPOINT_REACHED',index=self.index,t_s=t));self.index+=1
    if self.index==len(WAYPOINTS):self.hold=t
    else:target=np.array(WAYPOINTS[self.index]);delta=target-p[:2]
   err=(math.atan2(delta[1],delta[0])-yaw+math.pi)%(2*math.pi)-math.pi
   speed=(1.5 if p[0]>18 else 3.25)*max(0.,math.cos(err))
   cmd[:]=[speed,0.,float(np.clip(1.5*err,-1.,1.))]
  if self.hold is not None or self.fall is not None:cmd[:]=[0,0,0]
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_y=max(self.max_y,abs(y));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>11 or x>30 or x<-6):self.fall=t
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.hold is not None and t-self.hold>2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,waypoints_reached=self.index,sector='muddy_headland' if x>18 else 'furrows'));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=50

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/agricultural_field');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from PIL import Image,ImageDraw
 xs=np.linspace(-6,32,761);ys=np.linspace(-12,12,481);xx,yy=np.meshgrid(xs,ys);z=height(xx,yy);lo=float(z.min());span=float(z.max()-lo);elev=' '.join(f'{v:.6f}' for v in ((z-lo)/span).ravel())
 tx,ty=np.meshgrid(np.linspace(-6,32,2048),np.linspace(-12,12,1024));rng=np.random.default_rng(26);noise=rng.normal(0,5,tx.shape);ridge=.5+.5*np.cos(2*np.pi*tx/1.1);wet=np.clip((tx-18)/1.5,0,1);rgb=np.zeros((*tx.shape,3))
 for ch,(dry,mud) in enumerate(((101,66),(75,46),(40,26))):rgb[:,:,ch]=(dry+ridge*18)*(1-wet)+mud*wet+noise
 texture=XMLS/'farm_soil.png';Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(texture)
 asset=f'<hfield name="farm" nrow="481" ncol="761" size="19 12 {span} .2" elevation="{elev}"/><texture name="soil" type="2d" file="{texture.as_posix()}"/><material name="soil" texture="soil" texrepeat="1 1" specular=".12" shininess=".12"/>'
 header=_scene_header('agricultural_field').replace('</asset>',asset+'</asset>');xml=header+'<worldbody>'+_SCENE_LIGHT+f'<geom name="farm_ground" type="hfield" hfield="farm" pos="13 0 {lo}" material="soil" priority="2" friction=".75 .02 .003" condim="6"/>'
 # Crop stubble at outer margins is decorative; furrows are physical terrain.
 for x in np.arange(.2,18,1.1):
  for y in np.linspace(-10,10,30):
   if abs(y)<7:continue
   h=float(height(np.array(x),np.array(y)))
   xml+=f'<geom type="capsule" fromto="{x} {y} {h} {x+.03} {y} {h+.22}" size=".018" rgba=".38 .43 .12 1" contype="0" conaffinity="0"/>'
 for i,(x,y) in enumerate(WAYPOINTS):xml+=f'<geom type="sphere" pos="{x} {y} {float(height(np.array(x),np.array(y)))+.07}" size=".07" rgba=".9 .75 .15 1" contype="0" conaffinity="0"/>'
 xml+='</worldbody></mujoco>';scene=XMLS/'scene_agricultural_field.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-3','--spawn-y','-3','--spawn-surface-z','.5','--cmd-vel','3.25','0','0','--duration','50','--motor-curve','hardware','--cam-mode','static','--cam-distance','4','--cam-azimuth','145','--cam-elevation','-35','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),waypoints_reached=mon.index,waypoints_total=len(WAYPOINTS),max_tilt_deg=mon.max_tilt,row_spacing_m=1.1,ridge_to_furrow_height_m=.14,field_friction=.75,mud_friction=.35,waypoints=WAYPOINTS,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),note='Fixed physical furrows; muddy headland approximated by reduced friction and dissipative wheel resistance. No deformable soil.')
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(xml);(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(29,25,15));draw.text((10,8),f"AGRICULTURAL FIELD | {row['sector']} | t={i/25:.2f}s",fill='white');draw.text((10,32),f"speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg | waypoints={row['waypoints_reached']}/6",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Agricultural field\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
