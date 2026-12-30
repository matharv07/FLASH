"""Diagonal crossing of five steel rails, concrete sleepers and loose ballast."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from RegrousBenchmark.run_coastal_shingle import Monitor as StoneMonitor
THETA=math.radians(35)
RAILS=np.arange(-2,3)*1.435
CENTER=8.
BED_Z=.18
TRENCH=(.32,1.115)
LOOSE_COUNT=288
EMBEDDED_COUNT=2400
def world(s,t):return CENTER+s*math.cos(THETA)-t*math.sin(THETA),s*math.sin(THETA)+t*math.cos(THETA)
def normal_coordinate(x,y):return (x-CENTER)*math.cos(THETA)+y*math.sin(THETA)
def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from RegrousBenchmark.natural_materials import ASSETS,prepare
 if not (ASSETS/'mud_albedo.png').exists():prepare()
 rng=np.random.default_rng(515)
 assets=f'<texture name="rail_soil" type="2d" file="{(ASSETS/"mud_albedo.png").as_posix()}"/><material name="rail_soil" texture="rail_soil" texuniform="true" texrepeat="1 1"/><material name="steel" rgba=".38 .42 .44 1" specular=".8" shininess=".7"/><material name="rust" rgba=".35 .20 .12 1" specular=".15"/>'
 stones=[]
 # Angular ballast is convex geometry with six unequal vertex directions.
 for i in range(LOOSE_COUNT):
  row=i//24;col=i%24;s=-2.4+(row%6)*.95;t=-3.45+col*.3+(row//6)*.1
  s+=float(rng.uniform(-.025,.025));t+=float(rng.uniform(-.025,.025));
  if TRENCH[0]-.1<s<TRENCH[1]+.1:s-=.65
  if min(abs(s-RAILS))<.12:s+=.2
  x,y=world(s,t);r=float(rng.uniform(.025,.045));verts=[]
  for axis in range(3):
   for sign in (-1,1):
    v=rng.uniform(-.15,.15,3)*r;v[axis]=sign*r*float(rng.uniform(.85,1.15));verts.extend(v)
  assets+=f'<mesh name="ballast_mesh_{i}" vertex="'+ ' '.join(map(str,verts))+'"/>'
  # Between sleepers (0.6 m pitch), at most 9 cm total stone span.
  stones.append(f'<body name="loose_pebble_{i}" pos="{x} {y} {BED_Z+r+.08}"><freejoint/><geom name="ballast_{i}" type="mesh" mesh="ballast_mesh_{i}" mass="{2600*4*r**3/3}" friction=".7 .015 .003" solref=".008 1" rgba=".4 .41 .38 1"/></body>')
 xml=[_scene_header('railway_crossing').replace('</asset>',assets+'</asset>'),'<worldbody>',_SCENE_LIGHT,'<geom name="railway_ground" type="plane" pos="0 0 -.12" size="40 30 .1" material="rail_soil" friction=".8 .02 .003"/>']
 # Raised ballast beds are separated by a real open trench, with no sleepers bridging it.
 for j,(s0,s1) in enumerate(((-3.7,TRENCH[0]),(TRENCH[1],3.7))):
  x,y=world((s0+s1)/2,0);xml.append(f'<geom name="ballast_bed_{j}" type="box" pos="{x} {y} .03" size="{(s1-s0)/2} 8 .15" euler="0 0 {THETA}" rgba=".36 .37 .35 1" friction=".75 .01 .002"/>')
 # Continuous cosine-shaped dip, level at both bed edges and at its centre.
 # Shallower than the old hole: 12 cm deep, with no vertical entry/exit faces.
 dip_s=np.linspace(TRENCH[0],TRENCH[1],33)
 dip_z=BED_Z-.12*np.sin(np.pi*(dip_s-TRENCH[0])/(TRENCH[1]-TRENCH[0]))**2
 for j in range(len(dip_s)-1):
  vertices=[]
  for ss,zz in ((dip_s[j],dip_z[j]),(dip_s[j+1],dip_z[j+1])):
   for tt in (-8.,8.):
    x,y=world(ss,tt);vertices.extend((x,y,zz,x,y,-.3))
  mesh=f'<mesh name="dip_mesh_{j}" vertex="'+ ' '.join(map(str,vertices))+'"/>'
  xml[0]=xml[0].replace('</asset>',mesh+'</asset>');xml.append(f'<geom name="smooth_dip_{j}" type="mesh" mesh="dip_mesh_{j}" rgba=".38 .39 .36 1" friction=".75 .01 .002"/>')
 # Broad approach/exit shoulders rise from surrounding ground to the ballast.
 for j,(s0,s1,z0,z1) in enumerate(((-4.5,-3.7,-.12,BED_Z),(3.7,4.5,BED_Z,-.12))):
  vertices=[]
  for ss,zz in ((s0,z0),(s1,z1)):
   for tt in (-8.,8.):
    x,y=world(ss,tt);vertices.extend((x,y,zz,x,y,-.3))
  mesh=f'<mesh name="shoulder_{j}" vertex="'+ ' '.join(map(str,vertices))+'"/>'
  xml[0]=xml[0].replace('</asset>',mesh+'</asset>');xml.append(f'<geom name="ballast_shoulder_{j}" type="mesh" mesh="shoulder_{j}" rgba=".38 .39 .36 1" friction=".75 .01 .002"/>')
 for i,t in enumerate(np.arange(-7.8,7.81,.6)):
  for j,(s0,s1) in enumerate(((-3.5,TRENCH[0]),(TRENCH[1],3.5))):
   x,y=world((s0+s1)/2,float(t));xml.append(f'<geom name="sleeper_{i}_{j}" type="box" pos="{x} {y} {BED_Z-.025}" size="{(s1-s0)/2} .12 .055" euler="0 0 {THETA}" rgba=".56 .54 .49 1" friction=".8 .01 .002"/>')
 for i,s in enumerate(RAILS):
  x,y=world(float(s),0)
  for label,z,hx,hz,mat in [('foot',.045,.075,.015,'rust'),('web',.09,.009,.03,'rust'),('head',.135,.035,.015,'steel')]:
   xml.append(f'<geom name="rail_{i}_{label}" type="box" pos="{x} {y} {z+BED_Z}" size="{hx} 8 {hz}" euler="0 0 {THETA}" material="{mat}" priority="2" friction=".45 .005 .001"/>')
 # Fixed small stones fill the visual bed without particle-particle cost everywhere.
 for i in range(EMBEDDED_COUNT):
  s=float(rng.uniform(-3.4,3.4));t=float(rng.uniform(-7.7,7.7))
  if TRENCH[0]-.04<s<TRENCH[1]+.04 or min(abs(s-RAILS))<.06:continue
  x,y=world(s,t);r=float(rng.uniform(.015,.035));shade=float(rng.uniform(.3,.57));xml.append(f'<geom name="embedded_ballast_{i}" type="ellipsoid" pos="{x} {y} {BED_Z+.015}" size="{r*1.3} {r} {r}" rgba="{shade} {shade} {shade*.95} 1" friction=".7 .01 .002"/>')
 xml.extend(stones);xml.append('</worldbody></mujoco>');p=XMLS/f'scene_railway_crossing_{os.getpid()}.xml';p.write_text(''.join(xml));return p
class Monitor(StoneMonitor):
 def __init__(self,c,speed=3.25):super().__init__(c);self.speed=speed;self.crossed=0;self.stable=None
 def command(self,cmd,t):
  c=self.c;x,y,_=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);err=(math.atan2(-y,2)-yaw+math.pi)%(2*math.pi)-math.pi
  rear=min(normal_coordinate(c.data.geom_xpos[g,0],c.data.geom_xpos[g,1]) for g in self.wheels)
  crossed=int(np.sum(rear>RAILS+.12))
  if crossed>self.crossed:self.events.append(dict(event='RAIL_CLEARED',rail=crossed,t_s=t));self.crossed=crossed
  if self.crossed==5 and min(c.data.geom_xpos[g,0] for g in self.wheels)>14 and self.hold is None:self.hold=t;self.events.append(dict(event='EXIT_STOP',t_s=t))
  cmd[:]=[self.speed,0,float(np.clip(err,-.8,.8))]
  if self.hold is not None or self.fall is not None:cmd[:]=0
 def sample(self):
  result=super().sample();d=self.c.data;t=float(d.time);speed=float(np.linalg.norm(d.qvel[self.c.base_dof_adr:self.c.base_dof_adr+2]))
  if self.hold is not None:self.stable=(t if self.stable is None else self.stable) if speed<.2 else None
  self.done=self.stable is not None and t-self.stable>=2 and self.fall is None
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=30

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--speed-mps',type=float,choices=[3.25,6.5],default=3.25);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/railway_crossing');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-surface-z','-.12','--spawn-x','-3','--cmd-vel',str(a.speed_mps),'0','0','--duration','30','--motor-curve','hardware','--cam-mode','static','--cam-distance','4.5','--cam-azimuth','145','--cam-elevation','-35','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli))
 import mujoco
 c.renderer.close();c.renderer=mujoco.Renderer(c.model,height=540,width=960,max_geom=c.model.ngeom+500)
 mon=Monitor(c,a.speed_mps)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),rails_crossed=mon.crossed,rail_count=5,rail_spacing_m=1.435,rail_height_m=.15,rail_head_width_m=.07,crossing_angle_to_rails_deg=55,sleepers=54,loose_ballast=LOOSE_COUNT,embedded_ballast_count=sum((c.model.geom(i).name or "").startswith("embedded_ballast_") for i in range(c.model.ngeom)),trench_width_m=TRENCH[1]-TRENCH[0],trench_depth_below_bed_m=.12,trench_profile="smooth cosine dip",dip_max_grade_deg=math.degrees(math.atan(.12*math.pi/(TRENCH[1]-TRENCH[0]))),raised_bed_height_m=.3,ballast_contact_steps=mon.contact_steps,max_ballast_displacement_m=mon.max_pebble_move,max_tilt_deg=mon.max_tilt,max_path_error_m=mon.max_error,command_mps=a.speed_mps,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),note='Five parallel rigid rails, a synthetic five-rail obstacle array rather than a conventional two-rail track. Simplified steel I profiles, concrete sleepers, embedded gravel and independent angular convex ballast pieces. No railway vehicle or deformable ballast bed.')
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(23,29,30));draw.text((10,8),f'RAILWAY CROSSING | five diagonal rails | command {a.speed_mps} m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg | loaded wheels={row['wheel_contacts']}",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Railway crossing\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
