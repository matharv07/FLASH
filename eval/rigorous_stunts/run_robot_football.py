"""Robot football: physical ball, goal-line scoring and normal policy control."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RADIUS=.66;GOAL_X=8.;GOAL_HALF_WIDTH=1.5;GOAL_HEIGHT=1.5

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 import numpy as np
 # Continuous, smooth turf relief: shallow irregular hollows and rises.
 xs=np.linspace(-12,18,501);ys=np.linspace(-10,10,335);xx,yy=np.meshgrid(xs,ys)
 relief=.012*np.sin(.85*xx+.4)*np.cos(1.1*yy)+.008*np.sin(1.7*xx-.7*yy)+.005*np.cos(.55*xx+1.8*yy)
 for xc,yc in ((-3.5,-.15),(-2.3,.2),(-1.1,-.15),(.8,.15),(2.,-.2),(3.2,.2),(4.5,-.15),(5.8,.15),(7.,0.)):
  relief+=.035*np.exp(-((xx-xc)/.55)**2-((yy-yc)/.7)**2)
 lo=float(relief.min());span=float(relief.max()-lo)
 elevation=' '.join(f'{v:.6f}' for v in ((relief-lo)/span).ravel())
 # Procedural turf bitmap: grass blades plus yellow highlights on raised areas.
 from PIL import Image,ImageDraw
 rng=np.random.default_rng(17);resolution=1024
 tx,ty=np.meshgrid(np.linspace(-12,18,resolution),np.linspace(-10,10,resolution))
 th=.012*np.sin(.85*tx+.4)*np.cos(1.1*ty)+.008*np.sin(1.7*tx-.7*ty)+.005*np.cos(.55*tx+1.8*ty)
 for xc,yc in ((-3.5,-.15),(-2.3,.2),(-1.1,-.15),(.8,.15),(2.,-.2),(3.2,.2),(4.5,-.15),(5.8,.15),(7.,0.)):
  th+=.035*np.exp(-((tx-xc)/.55)**2-((ty-yc)/.7)**2)
 raised=th>.011
 noise=rng.normal(0,9,(resolution,resolution))
 colors=np.zeros((resolution,resolution,3))
 for channel,base in enumerate((38,110,30)):colors[:,:,channel]=base+noise
 colors[raised]=np.array([185,163,38])+noise[raised,None]
 im=Image.fromarray(np.uint8(np.clip(colors,0,255)));draw=ImageDraw.Draw(im)
 for _ in range(45000):
  px,py=map(int,rng.integers(0,resolution,2));yellow=bool(raised[py,px]);color=(205,185,60) if yellow else (65,145,42)
  draw.line((px,py,px+int(rng.integers(-2,3)),py-int(rng.integers(2,6))),fill=color,width=1)
 texture=XMLS/'football_grass_texture.png';im.save(texture)
 header=_scene_header('robot_football').replace('</asset>',f'<hfield name="turf" nrow="335" ncol="501" size="15 10 {span} .2" elevation="{elevation}"/></asset>')
 parts=[header.replace('</asset>',f'<texture name="grass_visible" type="2d" file="{texture.as_posix()}"/><material name="grass_visible_material" texture="grass_visible" texrepeat="1 1" texuniform="false"/></asset>'),'<worldbody>',_SCENE_LIGHT,
 f'<geom name="pitch" type="hfield" hfield="turf" pos="3 0 {lo}" friction=".8 .02 .002" material="grass_visible_material"/>',
 '<body name="football" pos="0 0 .665"><freejoint name="football_free"/><geom name="football_collision" type="sphere" size=".66" mass=".7" friction=".45 .005 .001" rgba=".95 .95 .92 1" condim="6"/></body>']
 def box(name,pos,size,color='1 1 1 1',collide=True):
  parts.append(f'<geom name="{name}" type="box" pos="{pos}" size="{size}" rgba="{color}" contype="{1 if collide else 0}" conaffinity="{1 if collide else 0}"/>')
 for y in (-GOAL_HALF_WIDTH,GOAL_HALF_WIDTH):box('post_'+str(y),f'8 {y} .75','.05 .05 .75')
 box('crossbar','8 0 1.5','.05 1.55 .05')
 box('goal_back','9.2 0 .75','.035 1.55 .75','.65 .7 .8 .5')
 for y in (-1.55,1.55):box('net_side_'+str(y),f'8.6 {y} .75','.6 .025 .75','.65 .7 .8 .5')
 for x in (-7,8):box('line_'+str(x),f'{x} 0 .001','.025 5 .001',collide=False)
 for y in (-5,5):box('sideline_'+str(y),f'.5 {y} .001','7.5 .025 .001',collide=False)
 box('centerline','0 0 .001','.025 5 .001',collide=False)
 parts.append('</worldbody></mujoco>');p=XMLS/'scene_regrous_robot_football.xml';p.write_text(''.join(parts));return p

class FootballMonitor:
 def __init__(self,c):
  self.c=c;self.ball=c.model.body('football').id;self.ball_geom=c.model.geom('football_collision').id;self.rows=[];self.events=[];self.goal_t=None;self.touch_t=None;self.miss=False;self.next=0.;self.previous=None;self.max_speed=0.;self.final_hold=None;self.knocked_t=None;self.tip_since=None
 def command(self,cmd,t):
  import numpy as np
  c=self.c;b=c.data.xpos[self.ball];base=c.data.xpos[c.base_id];rot=c.data.xmat[c.base_id].reshape(3,3);heading=math.atan2(rot[1,0],rot[0,0]);delta=b[:2]-base[:2];distance=float(np.linalg.norm(delta));desired=math.atan2(delta[1],delta[0]);err=(desired-heading+math.pi)%(2*math.pi)-math.pi
  stop=self.goal_t is not None or self.miss or self.knocked_t is not None
  speed=0. if stop else 6.5
  cmd[:]=[speed,0.,0. if stop else float(np.clip(1.5*err,-.8,.8))]
 def sample(self):
  import numpy as np
  d=self.c.data;m=self.c.model;t=float(d.time);rot=d.xmat[self.c.base_id].reshape(3,3);tilt=math.degrees(math.acos(float(np.clip(rot[2,2],-1,1))));self.tip_since=(t if self.tip_since is None else self.tip_since) if tilt>65 else None
  if self.knocked_t is None and self.tip_since is not None and t-self.tip_since>=.2:
   self.knocked_t=t;self.events.append(dict(event='ROBOT_KNOCKED_OVER',t_s=t,tilt_deg=tilt))
  b=np.array(d.xpos[self.ball]);base=d.xpos[self.c.base_id];jid=m.joint('football_free').id;adr=m.jnt_dofadr[jid];v=d.qvel[adr:adr+3];speed=float(np.linalg.norm(v));self.max_speed=max(self.max_speed,speed)
  for i in range(d.ncon):
   q=d.contact[i];a,g=int(q.geom1),int(q.geom2)
   other=g if a==self.ball_geom else a if g==self.ball_geom else None
   if other is not None and m.geom_bodyid[other] not in (0,self.ball) and q.efc_address>=0 and self.touch_t is None:
    self.touch_t=t;self.events.append(dict(event='ROBOT_BALL_CONTACT',t_s=t))
  # Score only on forward crossing of the whole ball, after actual robot contact.
  line=GOAL_X+RADIUS
  if self.previous is not None and self.previous[0]<line<=b[0] and self.goal_t is None:
   u=(line-self.previous[0])/(b[0]-self.previous[0]);cross=self.previous+u*(b-self.previous)
   inside=abs(cross[1])+RADIUS<GOAL_HALF_WIDTH-.05 and cross[2]+RADIUS<GOAL_HEIGHT-.05
   if inside and self.touch_t is not None:self.goal_t=t;self.events.append(dict(event='GOAL',t_s=t,ball_xyz=cross.tolist()))
   else:self.miss=True;self.events.append(dict(event='MISSED_GOAL',t_s=t))
  if abs(b[1])>5 or b[0]<-7:self.miss=True
  self.previous=b.copy()
  if t>=self.next:
   self.rows.append(dict(t_s=t,robot_x=float(base[0]),robot_y=float(base[1]),ball_x=float(b[0]),ball_y=float(b[1]),ball_z=float(b[2]),ball_speed_mps=speed,robot_tilt_deg=tilt,knocked_over=int(self.knocked_t is not None),goal=int(self.goal_t is not None)));self.next=t+.02
  return (self.knocked_t is not None and t-self.knocked_t>=.75) or (self.goal_t is not None and t-self.goal_t>2) or t>=15

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/robot_football');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl');os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
 for k in ('XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE'):os.environ.pop(k,None)
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-5','--cmd-vel','6.5','0','0','--duration','15','--motor-curve','hardware','--cam-mode','static','--cam-distance','7','--cam-azimuth','120','--cam-elevation','-25','--video-out',str(a.out/'simulation.mp4'),'--video-width','960','--video-height','540'];c=driver.build_context(driver._build_parser().parse_args(cli));mon=FootballMonitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  result=dict(status='GOAL' if mon.goal_t is not None else 'KNOCKED_OVER' if mon.knocked_t is not None else 'MISS' if mon.miss else 'TIMEOUT',knocked_over_time_s=mon.knocked_t,turf_relief_max_amplitude_m=.060,route_bumps_count=9,route_bump_height_m=.035,goal_time_s=mon.goal_t,first_robot_contact_s=mon.touch_t,max_ball_speed_mps=mon.max_speed,ball_mass_kg=.7,ball_radius_m=RADIUS,goal_width_m=3.,goal_height_m=1.5,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),gravity=c.model.opt.gravity.tolist(),video='video.mp4')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io,numpy as np
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,frame in enumerate(rd):
    t=i/25;row=mon.rows[min(len(mon.rows)-1,int(t/.02))];im=Image.fromarray(frame);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(12,25,18));score=mon.goal_t is not None and t>=mon.goal_t
    draw.text((15,10),'ROBOT FOOTBALL | '+('KNOCKED OVER' if mon.knocked_t is not None and t>=mon.knocked_t else 'GOAL!  1 - 0' if score else '0 - 0')+f' | t={t:.2f}s',fill='white');draw.text((15,32),f"Ball speed {row['ball_speed_mps']:.2f} m/s | normal policy + physical ball",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Robot football\n\nResult: **'+result['status']+'**\n\nPhysical 0.7 kg ball, 1.32 m diameter (3x original), 3 m goal, normal policy from rest with a 6.5 m/s forward command until goal or miss. No proximity stop or approach slowdown. Whole-ball goal-line crossing required after robot contact.\n\n[Video](video.mp4)\n');print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
