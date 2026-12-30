"""Coastal shingle: fixed rounded pebble bed and independent loose stones."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
TERRAIN="flat"

def base_height(x,y):
 if TERRAIN in ("slope","downhill","mobile_incline"):
  u=np.clip((x-1)/28,0,1)
  rise=math.tan(math.radians(12))*28*(u-np.sin(2*np.pi*u)/(2*np.pi))/2
  return 14*math.tan(math.radians(12))-rise if TERRAIN=="downhill" else rise
 return np.zeros_like(x,dtype=float)

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from PIL import Image
 rng=np.random.default_rng(121);noise=rng.normal(0,7,(512,512));rgb=np.stack([np.clip(v+noise,0,255) for v in (109,108,99)],axis=-1).astype('uint8');texture=XMLS/f'shingle_base_{TERRAIN}.png';Image.fromarray(rgb).save(texture)
 asset=f'<texture name="shingle" type="2d" file="{texture.as_posix()}"/><material name="shingle" texture="shingle" texrepeat="12 4" specular=".2" shininess=".3"/>'
 xs=np.linspace(-5,42,941);ys=np.linspace(-4,4,201);xx,yy=np.meshgrid(xs,ys);zz=base_height(xx,yy);lo=float(zz.min());span=max(.01,float(zz.max()-lo));elev=' '.join(f'{v:.6f}' for v in ((zz-lo)/span).ravel())
 asset+=f'<hfield name="bed" nrow="201" ncol="941" size="23.5 4 {span} .2" elevation="{elev}"/>'
 xml=_scene_header('coastal_shingle').replace('</asset>',asset+'</asset>')+'<worldbody>'+_SCENE_LIGHT+f'<geom name="shore_base" type="hfield" hfield="bed" pos="18.5 0 {lo}" material="shingle" friction=".65 .01 .001"/>'
 # Closely spaced rounded stones are embedded in the base, avoiding unstable
 # overlap between thousands of dynamic particles.
 for i,x in enumerate(np.linspace(0,30,121) if TERRAIN!="mobile_incline" else []):
  for j,y in enumerate(np.linspace(-2,2,17)):
   px=float(rng.uniform(0,30));py=float(rng.uniform(-2,2));rx=float(rng.uniform(.09,.14));ry=float(rng.uniform(.07,.12));rz=float(rng.uniform(.025,.10));shade=float(rng.uniform(.28,.58))
   xml+=f'<geom name="bed_pebble_{i}_{j}" type="ellipsoid" pos="{px} {py} {float(base_height(np.array(px),np.array(py)))}" size="{rx} {ry} {rz}" euler="0 0 {rng.uniform(-3,3)}" friction=".65 .01 .002" rgba="{shade} {shade*.98} {shade*.9} 1"/>'
 for i in range(0 if TERRAIN=="mobile_incline" else 20):
  x=float(rng.uniform(1,29));y=float(rng.uniform(-.9,.9));xml+=f'<geom name="large_stone_{i}" type="ellipsoid" pos="{x} {y} {float(base_height(np.array(x),np.array(y)))}" size=".25 .20 {rng.uniform(.09,.14)}" friction=".7 .02 .003" rgba=".35 .36 .34 1"/>'
 # Loose stones occupy spaces between fixed rows; start clear, settle by gravity.
 for i in range(700 if TERRAIN=="mobile_incline" else 60):
  if TERRAIN=="mobile_incline":
   # Spaced jittered grid prevents overlapping free bodies at initialization.
   x=.3+(i//10)*.425+float(rng.uniform(-.025,.025));y=-1.53+(i%10)*.34+float(rng.uniform(-.025,.025));r=float(rng.uniform(.045,.065))
   z=float(base_height(np.array(x),np.array(y)))+r+.008
  else:
   x=float(rng.uniform(.2,29.8));y=float(rng.uniform(-.8,.8));r=float(rng.uniform(.045,.065));z=float(base_height(np.array(x),np.array(y)))+.25
  xml+=f'<body name="loose_pebble_{i}" pos="{x} {y} {z}"><freejoint/><geom name="loose_pebble_geom_{i}" type="sphere" size="{r}" mass="{2600*4*math.pi*r**3/3}" friction=".5 .003 .001" solref=".008 1" rgba=".46 .43 .37 1"/></body>'
 # Distant water is noncolliding decoration, outside the measured crossing.
 xml+='<geom name="sea" type="box" pos="8 -15 -.08" size="45 9 .02" rgba=".20 .40 .51 .85" contype="0" conaffinity="0"/></worldbody></mujoco>'
 p=XMLS/f'scene_coastal_shingle_{TERRAIN}.xml';p.write_text(xml);return p

class Monitor:
 def __init__(self,c):
  self.c=c;self.rows=[];self.events=[];self.next=0.;self.tip=None;self.fall=None;self.hold=None;self.done=False;self.max_tilt=0.;self.max_error=0.;self.loose={i:c.data.xpos[i].copy() for i in range(c.model.nbody) if (c.model.body(i).name or '').startswith('loose_pebble_')};self.max_pebble_move=0.;self.contact_steps=0;self.wheels={c.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')};self.force=np.zeros(6)
 def command(self,cmd,t):
  c=self.c;x,y,_=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);err=math.atan2(-y,2)-yaw;err=(err+math.pi)%(2*math.pi)-math.pi
  if min(float(c.data.geom_xpos[g,0]) for g in self.wheels)>31 and self.hold is None:self.hold=t;self.events.append(dict(event='EXIT_STOP',t_s=t))
  cmd[:]=[6.5,0.,float(np.clip(err,-.8,.8))]
  if self.hold is not None or self.fall is not None:cmd[:]=[0,0,0]
 def sample(self):
  import mujoco
  c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_error=max(self.max_error,abs(y));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>2):self.fall=t
  loaded=set();loose_contact=False
  for i in range(d.ncon):
   q=d.contact[i];a,b=int(q.geom1),int(q.geom2)
   if q.efc_address<0:continue
   mujoco.mj_contactForce(m,d,i,self.force)
   if self.force[0]<1e-6:continue
   ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
   if a in self.wheels and (bb==0 or bb in self.loose):loaded.add(a)
   if b in self.wheels and (ba==0 or ba in self.loose):loaded.add(b)
   loose_contact|=(ba in self.loose and bb not in self.loose and bb!=0) or (bb in self.loose and ba not in self.loose and ba!=0)
  self.contact_steps+=int(loose_contact);self.max_pebble_move=max(self.max_pebble_move,max(float(np.linalg.norm(d.xpos[i]-p)) for i,p in self.loose.items()))
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.hold is not None and t-self.hold>2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,wheel_contacts=len(loaded),robot_loose_pebble_contact=int(loose_contact)));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=30

def main(default_terrain="flat"):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--terrain',choices=['flat','slope','downhill','mobile_incline'],default=default_terrain);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/coastal_shingle');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 global TERRAIN
 TERRAIN=a.terrain
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-surface-z',str(float(base_height(np.array(-3.),np.array(0.)))),'--spawn-x','-3','--cmd-vel','6.5','0','0','--duration','30','--motor-curve','hardware','--cam-mode','static','--cam-distance','3.5','--cam-azimuth','145','--cam-elevation','-35','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli))
 import mujoco
 c.renderer.close();c.renderer=mujoco.Renderer(c.model,height=540,width=960,max_geom=c.model.ngeom+500)
 mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=mon.max_tilt,max_path_error_m=mon.max_error,terrain=TERRAIN,bed_length_m=30,exit_line_x_m=31,incline_max_deg=(-12 if TERRAIN=="downhill" else 12 if TERRAIN in ("slope","mobile_incline") else 0),embedded_pebbles=(0 if TERRAIN=="mobile_incline" else 2057),embedded_height_range_m=[.025,.10],layout="seeded random positions",larger_stones=(0 if TERRAIN=="mobile_incline" else 20),loose_pebbles=len(mon.loose),max_loose_pebble_displacement_m=mon.max_pebble_move,robot_loose_pebble_contact_steps=mon.contact_steps,command_mps=6.5,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),note=('700 free spherical stones on a fixed incline, a sparse mobile covering rather than a continuous granular layer.' if TERRAIN=='mobile_incline' else 'Rounded fixed bed plus 60 free particles. Sea is visual only.'))
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(23,29,30));draw.text((10,8),f'{TERRAIN.upper()} SHINGLE | command 6.5 m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg | loaded wheels={row['wheel_contacts']}",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Coastal shingle\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
