"""Loose-log crossing: fully dynamic cylinder with no anchoring or motion script."""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
RADIUS=.22;LENGTH=2.4;MASS=12.

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 header=_scene_header('loose_log')
 header=header.replace('</asset>','<texture name="bark" type="2d" builtin="checker" width="256" height="256" rgb1=".3 .16 .07" rgb2=".42 .26 .12"/><material name="log_bark" texture="bark" texrepeat="12 2"/></asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+'<geom name="ground" type="plane" size="30 15 .1" friction=".8 .02 .002" rgba=".25 .34 .2 1"/>'
 # Cylinder local z axis rotates onto world y; the free joint allows all six DOF.
 xml+=f'<body name="loose_log" pos="0 0 {RADIUS+.002}" quat=".7071067812 .7071067812 0 0"><freejoint name="log_free"/><geom name="log_collision" type="cylinder" size="{RADIUS} {LENGTH/2}" mass="{MASS}" friction=".7 .005 .001" condim="6" material="log_bark"/></body>'
 for x in (-3,3):xml+=f'<geom type="box" pos="{x} 0 .002" size=".025 2 .002" rgba=".9 .8 .2 1" contype="0" conaffinity="0"/>'
 xml+='</worldbody></mujoco>';p=XMLS/'scene_regrous_loose_log.xml';p.write_text(xml);return p

class Monitor:
 def __init__(self,c):
  self.c=c;self.log=c.model.body('loose_log').id;self.geom=c.model.geom('log_collision').id;self.wheels=[c.model.geom(f'{leg}_wheel_collision').id for leg in ('FL','FR','RL','RR')];self.rows=[];self.events=[];self.touch=None;self.clear=None;self.fall=None;self.tip=None;self.next=0.;self.last_angle=None;self.roll=0.;self.max_roll=0.;self.max_shift=0.;self.max_speed=0.;self.max_tilt=0.;self.complete=False
 def command(self,cmd,t):cmd[:]=[0. if self.clear is not None or self.fall is not None else 2.,0.,0.]
 def sample(self):
  c=self.c;d=c.data;m=c.model;t=float(d.time);p=d.xpos[self.log];base=d.xpos[c.base_id];rot=d.xmat[c.base_id].reshape(3,3);tilt=math.degrees(math.acos(float(np.clip(rot[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt)
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and self.tip is not None and t-self.tip>.2:self.fall=t;self.events.append(dict(event='FALL',t_s=t))
  jid=m.joint('log_free').id;adr=m.jnt_dofadr[jid];v=d.qvel[adr:adr+3];speed=float(np.linalg.norm(v));self.max_speed=max(self.max_speed,speed);self.max_shift=max(self.max_shift,float(np.linalg.norm(p[:2])))
  lr=d.xmat[self.log].reshape(3,3);angle=math.atan2(float(lr[2,0]),float(lr[0,0]))
  if self.last_angle is not None:self.roll+=(angle-self.last_angle+math.pi)%(2*math.pi)-math.pi
  self.last_angle=angle;self.max_roll=max(self.max_roll,abs(self.roll))
  contact=False
  for i in range(d.ncon):
   q=d.contact[i];a,b=int(q.geom1),int(q.geom2);other=b if a==self.geom else a if b==self.geom else None
   if other is not None and m.geom_bodyid[other] not in (0,self.log) and q.efc_address>=0:contact=True
  if contact and self.touch is None:self.touch=t;self.events.append(dict(event='ROBOT_LOG_CONTACT',t_s=t))
  # Require crossing the log's current footprint, not its original position.
  half_x=RADIUS+LENGTH/2*abs(float(lr[0,2]))
  all_clear=min(float(d.geom_xpos[g,0]) for g in self.wheels)>float(p[0])+half_x+.25
  if self.touch is not None and self.clear is None and all_clear and base[0]>1.:
   self.clear=t;self.events.append(dict(event='ALL_WHEELS_CLEAR',t_s=t))
  speed_robot=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.complete=self.clear is not None and t-self.clear>2 and speed_robot<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,robot_x=float(base[0]),robot_y=float(base[1]),robot_z=float(base[2]),tilt_deg=tilt,robot_speed_mps=speed_robot,log_x=float(p[0]),log_y=float(p[1]),log_z=float(p[2]),log_speed_mps=speed,log_roll_deg=math.degrees(self.roll),robot_log_contact=int(contact),wheels_clear=int(all_clear)));self.next=t+.02
  return self.complete or (self.fall is not None and t-self.fall>.75) or t>=18

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/rolling_log');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl');os.environ.update(XTERRA_MIRROR_AVG='0',XT_EVAL_SAG='0',XT_EVAL_DERATE='off')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-5','--cmd-vel','2','0','0','--duration','18','--motor-curve','hardware','--cam-mode','static','--cam-distance','4','--cam-azimuth','110','--cam-elevation','-20','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  result=dict(status='PASS' if mon.complete else 'FALL' if mon.fall is not None else 'INCOMPLETE',radius_m=RADIUS,length_m=LENGTH,mass_kg=MASS,command_mps=2.,first_contact_s=mon.touch,clear_s=mon.clear,fall_s=mon.fall,max_log_roll_deg=math.degrees(mon.max_roll),max_log_displacement_m=mon.max_shift,max_log_speed_mps=mon.max_speed,max_robot_tilt_deg=mon.max_tilt,policy_sha256=hashlib.sha256(Path(sub.policy).read_bytes()).hexdigest(),log_free_dofs=6,gravity=c.model.opt.gravity.tolist())
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(20,25,17));draw.text((10,8),f'LOOSE LOG | diameter 44 cm | mass 12 kg | 2 m/s approach | t={i/25:.2f}s',fill='white');draw.text((10,31),f"Log roll={row['log_roll_deg']:.1f} deg | log x={row['log_x']:.2f} m | robot tilt={row['tilt_deg']:.1f} deg",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Loose rolling log\n\n'+json.dumps(result,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
