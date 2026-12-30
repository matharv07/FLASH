"""High rocky mountain descent: start at rest directly on a 32-degree slope."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
ANGLE=32.;GRADE=math.tan(math.radians(ANGLE));USE_OBSTACLES=True
def route(x):return .55*np.sin(np.pi*np.clip(x,0,54)/54)
def height(x,y):
 x=np.asarray(x);y=np.asarray(y);u=np.clip((x-46)/8,0,1)
 z=np.where(x<46,GRADE*(50-x),GRADE*4*(1-u-np.sin(np.pi*u)/np.pi))
 active=np.clip((x-2)/3,0,1)*(1-np.clip((x-45)/6,0,1))
 z=z+active*(.025*np.sin(2.7*x+1.4*y)+.025*np.sin(5.1*x-.7*y))
 for xc,depth,width in ((10,.12,.45),(23,.18,.6),(36,.15,.5)):
  z-=active*depth*np.exp(-((x+.4*y-xc)/width)**2)
 flank=np.clip((np.abs(y)-4)/18,0,1)**1.4
 z+=flank*(12+5*np.sin(.22*x+1.1*np.sign(y))**2+3*np.sin(.75*x+.3*y)**2)
 return z

def frame_at(x,y):
 eps=.002;gx=float((height(x+eps,y)-height(x-eps,y))/(2*eps));gy=float((height(x,y+eps)-height(x,y-eps))/(2*eps));n=np.array([-gx,-gy,1.]);n/=np.linalg.norm(n);forward=np.array([1.,0.,gx]);forward/=np.linalg.norm(forward);left=np.cross(n,forward);return np.column_stack((forward,left,n))

def scene():
 from PIL import Image
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 assets=ROOT/'RegrousBenchmark/assets/rocky_mountain';assets.mkdir(parents=True,exist_ok=True)
 # Multiscale mineral colour, fracture veins and scree variation; no photo billboard.
 rng=np.random.default_rng(320);res=2048;field=np.zeros((res,res),dtype=np.float32)
 for size,weight in ((8,20),(24,14),(80,9),(256,6),(1024,3)):
  tile=Image.fromarray(np.uint8(rng.uniform(0,255,(size,size))));field+=(np.asarray(tile.resize((res,res),Image.Resampling.BICUBIC),dtype=np.float32)/255-.5)*weight
 tx,ty=np.meshgrid(np.linspace(0,40,res),np.linspace(0,40,res));vein=np.exp(-(np.sin(.9*tx+.3*ty+.35*np.sin(ty))/.075)**2)*12
 rgb=np.dstack([base+field-vein for base in (122,119,108)]);Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(assets/'mountain_rock.png')
 xs=np.linspace(-6,72,781);ys=np.linspace(-28,28,561);xx,yy=np.meshgrid(xs,ys);zz=height(xx,yy);lo=float(zz.min());span=float(zz.max()-lo);elev=' '.join(f'{v:.6f}' for v in ((zz[::-1]-lo)/span).ravel())
 asset=f'<texture name="mountain_rock" type="2d" file="{(assets/"mountain_rock.png").as_posix()}"/><material name="mountain_rock" texture="mountain_rock" texuniform="true" texrepeat=".35 .35" specular=".06" shininess=".08"/><hfield name="mountain" nrow="561" ncol="781" size="39 28 {span} 2" elevation="{elev}"/>'
 header=_scene_header('high_rocky_mountain').replace('</asset>',asset+'</asset>').replace('rgb1="0.3 0.5 0.7" rgb2="0 0 0"','rgb1=".35 .40 .46" rgb2=".73 .75 .75"').replace('diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"','diffuse=".45 .43 .4" ambient=".38 .39 .40"')
 xml=[header,'<worldbody>',_SCENE_LIGHT,f'<geom name="mountain_ground" type="hfield" hfield="mountain" pos="33 0 {lo}" material="mountain_rock" priority="2" friction=".8 .02 .003"/>'];obstacles=[]
 import mujoco
 for i in range(180 if USE_OBSTACLES else 0):
  x=float(rng.uniform(4,45));y=float(route(x)+rng.uniform(-3.3,3.3));rx=float(rng.uniform(.12,.4));ry=float(rng.uniform(.1,.3));exposed=float(rng.uniform(.1,.25));frame=frame_at(x,y);n=frame[:,2];pos=np.array([x,y,float(height(x,y))])-n*.04;quat=np.zeros(4);mujoco.mju_mat2Quat(quat,frame.ravel())
  if i%17==0:exposed=.3
  xml.append(f'<geom name="mountain_obstacle_{i}" type="ellipsoid" pos="'+ ' '.join(map(str,pos))+'" quat="'+ ' '.join(map(str,quat))+f'" size="{rx} {ry} {exposed+.04}" material="mountain_rock" priority="2" friction=".8 .02 .003"/>');obstacles.append(dict(x_m=x,y_m=y,normal_exposed_height_m=exposed))
 # Large irregular convex crags flank the descent; collision-enabled, outside the main corridor.
 for i in range(36):
  x=float(rng.uniform(-3,58));y=float(rng.choice([-1,1])*rng.uniform(8,24));z=float(height(x,y));w=float(rng.uniform(1.3,3));h=float(rng.uniform(3,10));verts=[]
  for j in range(7):
   a=2*math.pi*j/7;verts.extend((w*math.cos(a),w*math.sin(a),-.6))
  verts.extend((-.3*w,.1*w,h,.35*w,-.2*w,h*.7))
  # Asset insertion is deferred until all peaks are known.
  mesh=f'<mesh name="crag_{i}" vertex="'+ ' '.join(map(str,verts))+'"/>'
  xml[0]=xml[0].replace('</asset>',mesh+'</asset>');xml.append(f'<geom name="crag_geom_{i}" type="mesh" mesh="crag_{i}" pos="{x} {y} {z}" material="mountain_rock" priority="2" friction=".8 .02 .003"/>')
 xml.append('</worldbody></mujoco>');p=XMLS/f'scene_high_rocky_mountain_{ANGLE:g}_{int(USE_OBSTACLES)}.xml';p.write_text(''.join(xml));return p,obstacles

def place_on_slope(c,uphill=False):
 import mujoco
 d=c.data;m=c.model;j=m.joint('floating_base').id;adr=int(m.jnt_qposadr[j]);sx=44. if uphill else 0.;rot=frame_at(sx,0.);rot=rot@np.diag([-1.,-1.,1.]) if uphill else rot;quat=np.zeros(4);mujoco.mju_mat2Quat(quat,rot.ravel());d.qpos[adr:adr+3]=[sx,0,float(height(sx,0.))+.5];d.qpos[adr+3:adr+7]=quat;d.qvel[:]=0;mujoco.mj_forward(m,d)
 normal=rot[:,2];origin=np.array([sx,0,float(height(sx,0.))]);gaps=[]
 for leg in ('FL','FR','RL','RR'):
  gid=m.geom(f'{leg}_wheel_collision').id;axis=d.geom_xmat[gid].reshape(3,3)[:,2];dot=float(np.dot(normal,axis));radius=float(m.geom_size[gid,0]);halfwidth=float(m.geom_size[gid,1]);support=radius*math.sqrt(max(0.,1-dot*dot))+halfwidth*abs(dot);gaps.append(float(np.dot(d.geom_xpos[gid]-origin,normal))-support)
 d.qpos[adr:adr+3]+=normal*(.003-min(gaps));mujoco.mj_forward(m,d)
 return dict(base_xyz_m=d.xpos[c.base_id].tolist(),base_quat_wxyz=d.qpos[adr+3:adr+7].tolist(),wheel_normal_clearance_m=[g-min(gaps)+.003 for g in gaps],start_surface_z_m=float(height(sx,0.)),initial_speed_mps=0.)

class Monitor:
 def __init__(self,c,speed,uphill=False):self.uphill=uphill;self.stop_failed=False;self.c=c;self.speed=speed;self.rows=[];self.events=[];self.next=0.;self.tip=None;self.fall=None;self.hold=None;self.stable=None;self.done=False;self.max_tilt=0.;self.max_relative=0.;self.max_error=0.;self.max_speed=0.;self.min_z=1e9;self.force=np.zeros(6);self.chassis_time=None;self.wheels={c.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')}
 def command(self,cmd,t):
  c=self.c;x,y,_=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);yaw=math.atan2(rot[1,0],rot[0,0]);look=max(-3.,x-2) if self.uphill else min(54,x+2);dx=-2. if self.uphill else 2.;err=(math.atan2(float(route(look))-y,dx)-yaw+math.pi)%(2*math.pi)-math.pi
  if ((max(float(c.data.geom_xpos[g,0]) for g in self.wheels)<-2) if self.uphill else (min(float(c.data.geom_xpos[g,0]) for g in self.wheels)>58)) and self.hold is None:self.hold=t;self.events.append(dict(event='LANDING_STOP',t_s=t))
  cmd[:]=[self.speed,0.,float(np.clip(err,-.8,.8))]
  if self.hold is not None or self.fall is not None:cmd[:]=0
 def sample(self):
  import mujoco
  c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);up=d.xmat[c.base_id].reshape(3,3)[:,2];tilt=math.degrees(math.acos(float(np.clip(up[2],-1,1))));relative=math.degrees(math.acos(float(np.clip(np.dot(up,frame_at(x,y)[:,2]),-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_relative=max(self.max_relative,relative);error=abs(y-float(route(x)));self.max_error=max(self.max_error,error);self.min_z=min(self.min_z,z)
  self.tip=(t if self.tip is None else self.tip) if relative>65 or tilt>80 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or error>4):self.fall=t;self.events.append(dict(event='FALL_OR_OFF_COURSE',t_s=t))
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.max_speed=max(self.max_speed,speed)
  if self.hold is not None:self.stable=(t if self.stable is None else self.stable) if speed<.2 else None
  if self.uphill and self.hold is not None and t-self.hold>10 and self.stable is None:
   self.stop_failed=True
  self.done=self.stable is not None and t-self.stable>=2 and self.fall is None
  if t>=self.next:
   loaded=set();chassis=False
   for i in range(d.ncon):
    q=d.contact[i]
    if q.efc_address<0:continue
    mujoco.mj_contactForce(m,d,i,self.force)
    if self.force[0]<=1e-6:continue
    a,b=int(q.geom1),int(q.geom2)
    if a in self.wheels and m.geom_bodyid[b]==0:loaded.add(a)
    if b in self.wheels and m.geom_bodyid[a]==0:loaded.add(b)
    chassis|=(m.geom_bodyid[a]==c.base_id and m.geom_bodyid[b]==0) or (m.geom_bodyid[b]==c.base_id and m.geom_bodyid[a]==0)
   self.chassis_time=(t if self.chassis_time is None else self.chassis_time) if chassis else None
   if self.fall is None and self.chassis_time is not None and t-self.chassis_time>.2:self.fall=t;self.events.append(dict(event='CHASSIS_GROUNDED',t_s=t))
   self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,terrain_relative_tilt_deg=relative,path_error_m=error,wheel_contacts=len(loaded),chassis_contact=int(chassis)));self.next=t+.02
  return self.done or self.stop_failed or (self.fall is not None and t-self.fall>.75) or t>=(90 if self.uphill else 35)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--uphill',action='store_true');p.add_argument('--angle-deg',type=float,default=32.);p.add_argument('--no-obstacles',action='store_true');p.add_argument('--submission',type=Path,required=True);p.add_argument('--speed-mps',type=float,default=3.25);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/high_rocky_mountain');a=p.parse_args()
 global ANGLE,GRADE,USE_OBSTACLES
 ANGLE=a.angle_deg;GRADE=math.tan(math.radians(ANGLE));USE_OBSTACLES=not a.no_obstacles
 if not 5<=ANGLE<=45:p.error('angle must be in [5,45] degrees')
 if not 0<a.speed_mps<=6.5:p.error('speed must be in (0,6.5]')
 a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl');sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
 import mujoco,sim2sim_mujoco_dhav1w as driver
 from spec import load_submission
 sub=load_submission(a.submission);track,obstacles=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','0','--spawn-surface-z',str(float(height(0.,0.))),'--cmd-vel',str(a.speed_mps),'0','0','--duration',('90' if a.uphill else '35'),'--motor-curve','hardware','--cam-mode','static','--cam-distance','5.5','--cam-azimuth','130','--cam-elevation','-25','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));spawn=place_on_slope(c,a.uphill);c.model.vis.map.zfar=400;c.renderer.close();c.renderer=mujoco.Renderer(c.model,height=540,width=960,max_geom=c.model.ngeom+500);mon=Monitor(c,a.speed_mps,a.uphill)
 try:
  import imageio.v2 as io
  cam=mujoco.MjvCamera();cam.lookat[:]=[23,0,16];cam.distance=80;cam.azimuth=140;cam.elevation=-40;c.renderer.update_scene(c.data,camera=cam);io.imwrite(a.out/'overview.png',c.renderer.render())
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'STOP_NOT_ACHIEVED' if mon.stop_failed else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),direction=('uphill' if a.uphill else 'downhill'),slope_deg=ANGLE,start_elevation_m=spawn['start_surface_z_m'],target_surface_elevation_m=float(height(-2. if a.uphill else 58.,0.)),landing_elevation_m=float(height(58.,0.)),start=spawn,rocks=len(obstacles),obstacle_height_range_m=([.1,.3] if USE_OBSTACLES else []),obstacles_enabled=USE_OBSTACLES,command_mps=a.speed_mps,max_speed_mps=mon.max_speed,max_tilt_deg=mon.max_tilt,max_terrain_relative_tilt_deg=mon.max_relative,max_path_error_m=mon.max_error,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),note=('Natural rocky slope with erosion grooves; added path rocks enabled.' if USE_OBSTACLES else 'Natural rocky slope with erosion grooves; added path rocks disabled.')+' Stationary terrain-aligned start, no ongoing assistance. Physical side crags outside main corridor. No deformable scree.')
  for name,value in [('result.json',r),('events.json',mon.events),('command.json',cli),('obstacles.json',obstacles)]: (a.out/name).write_text(json.dumps(value,indent=2))
  (a.out/'scene.xml').write_text(track.read_text())
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(30,33,35));draw.text((10,8),f'HIGH ROCKY MOUNTAIN {"UPHILL" if a.uphill else "DOWNHILL"} | {ANGLE:g} deg | rocks={len(obstacles)} | start {spawn["start_surface_z_m"]:.1f} m | t={i/25:.2f}s',fill='white');draw.text((10,32),f"speed={row['speed_mps']:.2f} m/s | elevation={row['z_m']:.1f} m | loaded wheels={row['wheel_contacts']} | command {a.speed_mps} m/s",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# High rocky mountain descent\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:c.renderer.close()
if __name__=='__main__':main()
