"""Stylized blast-hazard field; prescribed disturbance pulses, not explosive modeling."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
# Seeded, irregular placement near the route; reproducible between runs.
_rng=np.random.default_rng(29)
HAZARD_POS=tuple((float(x+_rng.uniform(-.45,.45)),float(y+_rng.uniform(-.45,.45))) for x in np.linspace(0.,30.,10) for y in (-10.,-6.,-2.,.3,5.,10.))
HAZARD_FORCE=tuple(int(v) for v in _rng.integers(1800,2601,len(HAZARD_POS)))


class HazardMonitor:
 def __init__(self,c):self.c=c;self.rows=[];self.events=[];self.triggered=set();self.active=None;self.fall=None;self.tip=None;self.next=0.;self.finished=False;self.smoke=[]
 def command(self,cmd,t):cmd[:]=[0. if self.fall is not None else 6.5,0.,0.]
 def before_step(self):
  c=self.c;t=float(c.data.time);c.data.xfrc_applied[c.base_id,:]=0
  for i,pos in enumerate(HAZARD_POS):
   distance=float(np.linalg.norm(c.data.xpos[c.base_id,:2]-np.array(pos)))
   if i not in self.triggered and distance<=.9:
    self.triggered.add(i);self.events.append(dict(event='HAZARD_TRIGGER',index=i,t_s=t,position=list(pos),distance_m=distance));self.smoke.append((i,t))
    bid=c.model.body(f'bomb_visual_{i}').id;c.model.geom_rgba[c.model.geom_bodyid==bid,3]=0
  # Superpose simultaneous disturbances instead of replacing the previous one.
  for i,start in self.smoke:
   u=(t-start)/.12
   if 0<=u<=1:
    delta=c.data.xpos[c.base_id]-np.array([*HAZARD_POS[i],.12]);distance=float(np.linalg.norm(delta));attenuation=1/(1+(distance/.75)**2)
    c.data.xfrc_applied[c.base_id,:3]+=HAZARD_FORCE[i]*math.sin(math.pi*u)*attenuation*delta/max(distance,.01)
 def decorate(self,scene):
  import mujoco
  t=float(self.c.data.time)
  for i,start in self.smoke:
   age=t-start
   if age>1.6:continue
   radius=.25+age*.9;alpha=.55*(1-age/1.6)
   if scene.ngeom<scene.maxgeom:
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,np.array([radius,radius,radius*1.2]),np.array([*HAZARD_POS[i],.2+age*.5]),np.eye(3).ravel(),np.array([.025,.025,.025,alpha]));scene.ngeom+=1
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))))
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and self.tip is not None and t-self.tip>.2:self.fall=t;self.events.append(dict(event='FALL',t_s=t))
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,tilt_deg=tilt,force_x=float(d.xfrc_applied[c.base_id,0]),force_y=float(d.xfrc_applied[c.base_id,1]),force_z=float(d.xfrc_applied[c.base_id,2])));self.next=t+.005
  self.finished=(x>=32 or abs(y)>=13) and self.fall is None
  return self.finished or (self.fall is not None and t-self.fall>.75) or t>=25

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/blast_hazard_field');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'benchmark'))
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from spec import load_submission
 import sim2sim_mujoco_dhav1w as driver
 header=_scene_header('blast_hazards').replace('</asset>','<texture name="bomb_metal" type="2d" builtin="checker" width="128" height="128" rgb1=".10 .12 .08" rgb2=".16 .18 .12"/><material name="bomb_shell" texture="bomb_metal" texrepeat="6 4" specular=".65" shininess=".6"/></asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+'<geom name="ground" type="plane" size="40 15 .1" friction=".8 .02 .002" rgba=".25 .32 .18 1"/>'
 for i,(x,y) in enumerate(HAZARD_POS):
  # Visual props only: contact response still comes from the explicit pulse.
  xml+=f'<body name="bomb_visual_{i}" pos="{x} {y} 0"><geom type="sphere" pos="0 0 .12" size=".14" material="bomb_shell" contype="0" conaffinity="0"/><geom type="cylinder" pos="0 0 .12" size=".142 .018" rgba=".55 .44 .13 1" contype="0" conaffinity="0"/><geom type="cylinder" pos="0 0 .27" size=".04 .025" rgba=".22 .23 .18 1" contype="0" conaffinity="0"/><geom type="capsule" fromto="0 0 .29 .045 0 .38" size=".012" rgba=".48 .34 .18 1" contype="0" conaffinity="0"/></body>'
 xml+='</worldbody></mujoco>';scene=XMLS/'scene_blast_hazards.xml';scene.write_text(xml);sub=load_submission(a.submission)
 cli=['--model',str(scene),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-8','--cmd-vel','6.5','0','0','--duration','25','--motor-curve','hardware','--cam-mode','static','--cam-distance','5','--cam-azimuth','110','--cam-elevation','-20','--video-out',str(a.out/'video.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=HazardMonitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  result=dict(status='COMPLETE' if mon.finished else 'FALL' if mon.fall is not None else 'INCOMPLETE',command_mps=6.5,hazards_triggered=len(mon.triggered),hazard_positions=HAZARD_POS,peak_force_scales_n=HAZARD_FORCE,fall_s=mon.fall,note='Stylized 0.12 s radial pulses, attenuated by 1/(1+(distance/0.75)^2), triggered within 0.9 m. No validated explosive modeling.')
  (a.out/'result.json').write_text(json.dumps(result,indent=2));(a.out/'events.json').write_text(json.dumps(mon.events,indent=2));(a.out/'scene.xml').write_text(xml)
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  print(json.dumps(result,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
