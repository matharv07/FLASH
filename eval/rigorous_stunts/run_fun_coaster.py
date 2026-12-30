"""For-fun vertical loop with separate approach and exit lanes."""
import argparse,json,math,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 import numpy as np
 # Sideways displacement avoids driving into the back of the returning track.
 radius=2.;offset=4.;width=1.8;bottom=1.;thickness=.08;n=240
 parts=[_scene_header('fun_coaster'),'<worldbody>',_SCENE_LIGHT,'<geom name="floor" type="plane" size="50 50 .1"/>']
 def segment(name,a,b):
  a=np.array(a);b=np.array(b);t=(b-a)/np.linalg.norm(b-a);side=np.cross([0,0,1],t)
  # Choose a continuous transverse direction through vertical tangents.
  side=np.array([0.,1.,0.]);side-=t*np.dot(side,t);side/=np.linalg.norm(side);normal=np.cross(t,side)
  import mujoco
  quat=np.zeros(4);mujoco.mju_mat2Quat(quat,np.column_stack([t,side,normal]).ravel())
  center=(a+b)/2-normal*thickness
  fmt=lambda v:' '.join(map(str,v))
  parts.append(f'<geom name="{name}" type="box" pos="{fmt(center)}" quat="{fmt(quat)}" size="{np.linalg.norm(b-a)/2+.004} {width/2} {thickness}" friction=".8 .02 .01" rgba=".8 .4 .12 1"/>')
 def point(theta):
  # Zero lateral derivative at both ends makes entry/exit tangent to +x.
  u=theta/(2*math.pi);return [radius*math.sin(theta),offset*(u-math.sin(2*math.pi*u)/(2*math.pi)),bottom+radius*(1-math.cos(theta))]
 segment('approach',[-12,0,bottom],[0,0,bottom])
 for i in range(n):segment(f'loop_{i}',point(i*2*math.pi/n),point((i+1)*2*math.pi/n))
 segment('exit',[0,offset,bottom],[12,offset,bottom]);parts.append('</worldbody></mujoco>')
 p=XMLS/'scene_fun_coaster.xml';p.write_text(''.join(parts));return p

class Monitor:
 def __init__(self,c):self.c=c;self.entered=False;self.last=0.;self.angle=0.;self.maximum=0.;self.entry_speed=None;self.rows=[];self.max_leg_error=0.
 def sample(self):
  c=self.c;d=c.data;self.max_leg_error=max(self.max_leg_error,max(abs(float(d.qpos[c.qpos_idx[i]]-c.default_joint_pos[i])) for i in range(16) if i%4!=3));x,y,z=map(float,d.xpos[c.base_id]);theta=math.atan2(x,3.-z)
  if not self.entered and x>=0 and y<1:
   self.entered=True;self.last=theta;self.entry_speed=float((d.qvel[c.base_dof_adr:c.base_dof_adr+3]**2).sum()**.5)
  if self.entered:
   self.angle+=(theta-self.last+math.pi)%(2*math.pi)-math.pi;self.last=theta;self.maximum=max(self.maximum,self.angle)
  self.rows.append(dict(t=float(d.time),x=x,y=y,z=z,angle_deg=math.degrees(self.angle)))
  return bool(self.maximum>=2*math.pi-.05 and y>3.5 and x>2) or d.time>=8

class RollingController:
 """Fixed nominal leg targets and constant wheel-speed targets, torque limited."""
 def __init__(self,c):self.c=c
 def before_step(self):
  import numpy as np
  c=self.c;q=c.data.qpos[c.qpos_idx];dq=c.data.qvel[c.dof_idx]
  targets=np.array(c.default_joint_pos,copy=True)
  wheels=np.array([i % 4 == 3 for i in range(len(targets))])
  targets[wheels]=6.5/.086
  tau=np.where(wheels,c.kd_arr*(targets-dq),c.kp_arr*(targets-q)-c.kd_arr*dq)
  applied,_,_=c.actuator.clip(tau,dq)
  for i,aid in enumerate(c.act_idx):
   if aid>=0:c.data.ctrl[aid]=float(applied[i])
 def decorate(self,scene):pass

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/fun_coaster');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sub=load_submission(a.submission);track=scene()
 cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-1','--spawn-surface-z','1','--cmd-vel','6.5','0','0','--duration','8','--cam-mode','static','--cam-distance','10','--cam-azimuth','120','--cam-elevation','-15','--video-out',str(a.out/'video.mp4')]
 c=driver.build_context(driver._build_parser().parse_args(cli))
 # Rigid-leg stunt variant: joint limits constrain each leg to its nominal
 # angle. Wheels retain their original ranges, damping and torque model.
 locked=[]
 for i,adr in enumerate(c.qpos_idx):
  if i % 4 == 3:continue
  jid=int(c.model.dof_jntid[c.dof_idx[i]])
  angle=float(c.default_joint_pos[i])
  c.model.jnt_limited[jid]=True
  c.model.jnt_range[jid]=[angle-1e-6,angle+1e-6]
  c.model.jnt_solref[jid]=[.002,1.]
  locked.append((i,angle))

 # Explicit stunt launch: one-time 6 m/s initial velocity, no continuous forcing.
 c.data.qvel[c.base_dof_adr]=6.
 import mujoco;mujoco.mj_forward(c.model,c.data);mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=RollingController(c))
  result=dict(test='fun_coaster',initial_speed_mps=6.,command_speed_mps=6.5,max_leg_deviation_deg=math.degrees(mon.max_leg_error),entry_speed_mps=mon.entry_speed,max_rotation_deg=math.degrees(mon.maximum),complete=mon.maximum>=2*math.pi-.05 and mon.rows[-1]['y']>3.5 and mon.rows[-1]['x']>2,gravity=c.model.opt.gravity.tolist(),track_radius_m=2.,lane_offset_m=4.,note='Rigid-leg stunt: all 12 leg joints constrained at nominal angles; wheels target 6.5/0.086 rad/s through hardware torque limits. One-time initial velocity 6 m/s; gravity enabled; no continuous forcing.')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'trace.json').write_text(json.dumps(mon.rows));(a.out/'scene.xml').write_text(track.read_text());print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
