"""Mixed terrain journey with a winding route, stones, bumps, pits and a flat summit."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
BASE_ANGLE=9.

def route(x):return 1.4*np.sin(2*np.pi*np.clip(x,0,75)/75)

def height(x,y):
 # Four connected sectors with no simulation resets.
 z=np.ones_like(x,dtype=float)
 grass=np.clip((x-4)/1.5,0,1)*(1-np.clip((x-13)/1.5,0,1))
 z+=grass*(.025*np.sin(3*x)*np.cos(4*y)+.012*np.sin(7*x+2*y))
 center=route(x)
 for xc,amp in ((7,.07),(10,-.10),(12,.09)):
  yc=float(route(xc))
  z+=amp*np.exp(-((x-xc)/.9)**2-((y-yc)/1.0)**2)
 rut=np.clip((x-14)/1.2,0,1)*(1-np.clip((x-23)/1.2,0,1))
 for side in (-1,1):
  depth=.10+.025*np.sin(2*x+side)
  z-=rut*depth*np.exp(-((y-center-side*.22)/.18)**4)
 # A smooth 20-degree maximum climb after the rut exit.
 u=np.clip((x-25)/12,0,1)
 z+=math.tan(math.radians(20))*12*(u-np.sin(2*np.pi*u)/(2*np.pi))/2
 # Alternating wheel-height corridor with a diagonal depression.
 alternate=np.clip((x-41)/1,0,1)*(1-np.clip((x-51)/1,0,1))
 z+=alternate*.08*np.sin(2.2*x)*np.tanh((y-route(x))/.15)
 z-=.16*np.exp(-((x+.7*(y-route(x))-47)/.32)**4)
 # Side slope rises and eases away smoothly, then downhill returns toward start height.
 bank=np.sin(np.pi*np.clip((x-52)/10,0,1))**2
 z+=bank*(y-route(x))*math.tan(math.radians(15))
 down=np.clip((x-62)/10,0,1)
 z-=math.tan(math.radians(20))*10*(down-np.sin(2*np.pi*down)/(2*np.pi))/2
 return z

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--physical-grass',action='store_true');p.add_argument('--duration',type=float,default=45.);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/mixed_terrain_journey');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 import sim2sim_mujoco_dhav1w as driver
 from spec import load_submission
 nx,ny=1761,251;x=np.linspace(-3,85,nx);y=np.linspace(-6,6,ny);xx,yy=np.meshgrid(x,y);z=height(xx,yy);lo=float(z.min());span=float(z.max()-lo)
 gy,gx=np.gradient(z,y,x);max_surface_angle=float(np.degrees(np.arctan(np.hypot(gx,gy))).max())
 main_angle=float(np.degrees(np.arctan(np.hypot(gx,gy)))[:,x<33].max())
 if not np.isfinite(z).all():raise ValueError('Invalid terrain heights')
 elevation=' '.join(f'{v:.6f}' for v in ((z-lo)/span).ravel())
 # Header already defines assets; inject the height field there.
 header=_scene_header('mixed_terrain_journey')
 asset=f'<hfield name="grass_field" nrow="{ny}" ncol="{nx}" size="44 6 {span} .3" elevation="{elevation}"/>'
 from RegrousBenchmark.natural_materials import terrain
 from PIL import Image
 texture=XMLS/'mixed_terrain_natural_albedo.png'
 material_dir=terrain(texture)
 asset+=f'<texture name="uphill_grass" type="2d" file="{texture.as_posix()}"/><material name="uphill_grass_mat" texture="uphill_grass" texuniform="false" texrepeat="1 1" specular=".08" shininess=".08" reflectance="0"/>'
 for name,tile,spec,shine in (('course_stone','mud',.10,.12),('course_bark','bark',.06,.08),('course_leaf','foliage',.12,.18)):
  file=material_dir/f'{tile}_albedo.png'
  asset+=f'<texture name="{name}" type="2d" file="{file.as_posix()}"/><material name="{name}_mat" texture="{name}" texrepeat="2 2" specular="{spec}" shininess="{shine}"/>'
 header=header.replace('</asset>',asset+'</asset>')
 header=header.replace('rgb1="0.3 0.5 0.7" rgb2="0 0 0"','rgb1=".38 .60 .82" rgb2=".82 .87 .88"')
 header=header.replace('diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"','diffuse=".35 .34 .31" ambient=".45 .45 .43"')

 xml=header+'<worldbody>'+_SCENE_LIGHT+f'<geom name="grass_ground" type="hfield" hfield="grass_field" pos="41 0 {lo}" friction=".9 .025 .003" condim="6" priority="2" material="uphill_grass_mat"/>'
 # Thin noncolliding route markers follow the curve; all physical support is terrain.
 for t in np.linspace(0,78,125):
  cy=float(route(t))
  for side in (-1,1):
   sy=cy+side*1.5;zz=float(height(np.array(t),np.array(sy)))
   xml+=f'<geom type="sphere" size=".045" pos="{t} {sy} {zz+.045}" rgba=".85 .8 .2 1" contype="0" conaffinity="0"/>'
 # Abrupt obstacle sequence: full-width block, offset boulders and staggered steps.
 # Dense deterministic stone field, staggered across the curved travel corridor.
 obstacle_rng=np.random.default_rng(81)
 obstacles=[]
 for j,ox in enumerate(np.linspace(5.5,73.,36)):
  center=float(route(ox))
  for lane in (-1,0,1):
   oy=center+lane*.85+float(obstacle_rng.uniform(-.2,.2))
   kind='block' if (j+lane)%5==0 else 'rock'
   h=.09 if j%6==0 and lane==0 else float(obstacle_rng.uniform(.04,.08))
   hx=float(obstacle_rng.uniform(.22,.45));hy=float(obstacle_rng.uniform(.24,.48))
   obstacles.append((kind,float(ox+obstacle_rng.uniform(-.25,.25)),oy,h,hx,hy))

 for i,(kind,ox,oy,h,hx,hy) in enumerate(obstacles):
  reach=math.hypot(hx,hy);px,py=np.meshgrid(np.linspace(ox-reach,ox+reach,41),np.linspace(oy-reach,oy+reach,41));ground=float(height(px,py).min())
  if kind=='block':
   xml+=f'<geom name="hard_block_{i}" type="box" pos="{ox} {oy} {ground+h/2}" size="{hx} {hy} {h/2}" friction="1.1 .04 .008" material="course_stone_mat"/>'
  else:
   xml+=f'<geom name="hard_rock_{i}" type="ellipsoid" pos="{ox} {oy} {ground-.05}" size="{hx} {hy} {h+.05}" euler="0 0 .3" friction="1.1 .04 .008" material="course_stone_mat"/>'
 log_z=float(height(np.array(40.),np.array(float(route(40.)))))+.102
 xml+=f'<body name="transition_log" pos="40 {float(route(40.))} {log_z}" quat=".70710678 .70710678 0 0"><freejoint/><geom name="transition_log_collision" type="cylinder" size=".10 1.2" mass="8" friction=".7 .005 .001" material="course_bark_mat"/></body>'
 # Decorative scenery is massless and noncolliding, outside the travel corridor.
 scenery=np.random.default_rng(181)
 def visual(kind,pos,size,color,material=None):
  mat=f' material="{material}"' if material else ''
  return f'<geom type="{kind}" pos="{pos}" size="{size}" rgba="{color}"{mat} contype="0" conaffinity="0" group="2"/>'
 xml+=visual('plane','0 0 -1','200 200 .1','.27 .35 .22 1')
 for side in (-1,1):
  for tx in np.linspace(-2,83,30):
   ty=side*float(scenery.uniform(4.5,5.8));tz=float(height(np.array(tx),np.array(ty)));h=float(scenery.uniform(1.3,2.2))
   xml+=visual('cylinder',f'{tx} {ty} {tz+h/2}',f'.09 {h/2}','1 1 1 1','course_bark_mat')
   for dz,r in ((.0,.85),(.6,.65),(1.1,.4)):
    xml+=visual('ellipsoid',f'{tx} {ty} {tz+h+dz}',f'{r} {r} {.65*r}','1 1 1 1','course_leaf_mat')
   for _ in range(3):
    bx=tx+float(scenery.uniform(-1,1));by=ty+float(scenery.uniform(-.3,.3));bz=float(height(np.array(bx),np.array(by)))
    xml+=visual('ellipsoid',f'{bx} {by} {bz+.12}', '.35 .28 .23','1 1 1 1','course_leaf_mat')
 for tx in np.linspace(-15,95,9):
  for side in (-1,1):xml+=visual('ellipsoid',f'{tx} {side*22} -1','14 10 4','.30 .39 .27 1')
 # Compliant grass blades: real collision geometry and passive spring joints.
 grass_joints=[]
 if a.physical_grass:
  grass_rng=np.random.default_rng(381)
  for tuft,tx in enumerate(np.linspace(4.5,13.,18)):
   for lane in (-1,1):
    ty=float(route(tx))+lane*.22
    for blade in range(3):
     bx=float(tx+grass_rng.uniform(-.12,.12));by=float(ty+grass_rng.uniform(-.10,.10));bz=float(height(np.array(bx),np.array(by)))+.005
     length=float(grass_rng.uniform(.12,.20));name=f'grass_{tuft}_{lane}_{blade}'
     grass_joints.extend([name+'_x',name+'_y'])
     xml+=f'<body name="{name}" pos="{bx} {by} {bz}"><joint name="{name}_x" type="hinge" axis="1 0 0" stiffness=".003" damping=".0003" solreflimit=".003 1" armature=".000001" limited="true" range="-1.48353 1.48353"/><joint name="{name}_y" type="hinge" axis="0 1 0" stiffness=".003" damping=".0003" solreflimit=".003 1" armature=".000001" limited="true" range="-1.48353 1.48353"/><geom name="{name}_blade" type="capsule" fromto="0 0 0 0 0 {length}" size=".003" mass=".0008" friction=".3 .001 .0001" contype="2" conaffinity="1" rgba="{grass_rng.uniform(.18,.30)} {grass_rng.uniform(.35,.5)} .10 1"/></body>'
 xml+='</worldbody></mujoco>'  ;scene=XMLS/f'scene_mixed_terrain_journey_{BASE_ANGLE:g}.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-1','--spawn-surface-z',str(float(height(np.array(-1),np.array(0)))),'--cmd-vel','6.5','0','0','--duration',str(a.duration),'--motor-curve','hardware','--cam-mode','static','--cam-distance','4','--cam-azimuth','150','--cam-elevation','-35','--video-out',str(a.out/'video.mp4')]
 c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command,scenario_controller=mon)
  grass_peak=max((r.get("grass_max_bend_deg",0.) for r in mon.rows),default=0.)
  result=dict(physical_grass=a.physical_grass,physical_blades=len(grass_joints)//2,max_grass_bend_deg=grass_peak,status='PASS' if mon.finished and not mon.fell else 'FALL' if mon.fell else 'INCOMPLETE',max_tilt_deg=mon.max_tilt,base_slope_max_deg=20,bumps_m=[.07,.09],grass_pit_depth_m=.10,rut_depth_range_m=[.075,.125],abrupt_obstacles_count=len(obstacles),obstacle_heights_m=[round(o[3],3) for o in obstacles],finish_zone_x_m=[78,85],sectors_x_m=dict(flat=[-3,4],grass=[4,14],ruts=[14,25],incline=[25,38],log=[38,41],alternating_track_and_trench=[41,52],side_slope_wind=[52,62],slippery_downhill=[62,72],braking_zone=[78,85]),command_speed_mps=6.5,max_sampled_surface_angle_deg=max_surface_angle,main_surface_max_angle_deg=main_angle,path_length_m=79,note='Extended continuous challenge with 108 small obstacles, ruts, uphill, free rolling log, alternating wheel heights, diagonal trench, side slope and wind, slippery downhill, and stop recovery.',video='video.mp4')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'scene.xml').write_text(xml)
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import ImageDraw
  (a.out/'video.mp4').replace(a.out/'simulation.mp4')
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,frame in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(frame);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(17,28,19));draw.text((10,8),f"MIXED TERRAIN | {row['sector'].upper()} | command 6.5 m/s | t={i/25:.2f}s",fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | actual speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg",fill='white');wr.append_data(np.asarray(im))
  rd.close()
  (a.out/'results.md').write_text('# Mixed terrain journey\n\n'+json.dumps(result,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()

class Monitor:
 def __init__(self,c):self.c=c;self.rows=[];self.max_tilt=0.;self.fell=False;self.finished=False;self.stop_t=None;self.next=0.;self.tip_t=None;self.grass_dofs=[c.model.jnt_qposadr[i] for i in range(c.model.njnt) if (c.model.joint(i).name or "").startswith("grass_")]
 def before_step(self):
  c=self.c;d=c.data;d.qfrc_applied[:]=0
  ground=c.model.geom('grass_ground').id;x=float(d.xpos[c.base_id,0])
  c.model.geom_friction[ground,0]=.15 if 65<x<70 else .35 if 14<x<25 else .65 if 4<x<14 else .8
  d.xfrc_applied[c.base_id,:]=0
  if 54<x<60:d.xfrc_applied[c.base_id,1]=80.*math.sin(math.pi*(x-54)/6)
  for leg in ('FL','FR','RL','RR'):
   gid=c.model.geom(f'{leg}_wheel_collision').id;pos=d.geom_xpos[gid]
   if 14<pos[0]<25 and pos[2]-.086-float(height(np.array(pos[0]),np.array(pos[1])))<.03:
    jid=c.model.joint(f'{leg}_wheel_joint').id;adr=c.model.jnt_dofadr[jid];omega=float(d.qvel[adr]);d.qfrc_applied[adr]=-.15*omega-1.5*math.tanh(omega/.5)
 def decorate(self,scene):pass
 def command(self,cmd,t):
  d=self.c.data;x,y,_=d.xpos[self.c.base_id];look=min(75.,x+3.);target=float(route(look));rot=d.xmat[self.c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);err=math.atan2(target-y,3.)-yaw;err=(err+math.pi)%(2*math.pi)-math.pi
  if x>=78 and self.stop_t is None:self.stop_t=t
  cmd[:]=[0. if self.stop_t is not None else 6.5,0.,0. if self.stop_t is not None else float(np.clip(err,-.7,.7))]

 def sample(self):
  d=self.c.data;t=float(d.time);x,y,z=map(float,d.xpos[self.c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[self.c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt)
  self.tip_t=(t if self.tip_t is None else self.tip_t) if tilt>65 else None
  if self.tip_t is not None and t-self.tip_t>.2:self.fell=True
  speed=float(np.linalg.norm(d.qvel[self.c.base_dof_adr:self.c.base_dof_adr+2]));self.finished=self.stop_t is not None and t-self.stop_t>=2 and speed<.2
  if t>=self.next:self.rows.append(dict(grass_max_bend_deg=math.degrees(max((abs(float(d.qpos[q])) for q in self.grass_dofs),default=0.)),t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,sector='flat' if x<4 else 'grass' if x<14 else 'ruts' if x<25 else 'incline' if x<38 else 'rolling_log' if x<41 else 'alternating_track' if x<52 else 'cross_slope_wind' if x<62 else 'slippery_downhill' if x<72 else 'stop_zone'));self.next=t+.02
  return self.finished or self.fell or t>=45
if __name__=='__main__':main()
