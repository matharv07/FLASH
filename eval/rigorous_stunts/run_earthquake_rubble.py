"""Earthquake aftermath: rubble crossing on a prescribed shaking foundation."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
AMPLITUDE=.035;FREQUENCY=2.;SHAKE_START=1.5;SHAKE_END=9.

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from PIL import Image,ImageFilter
 noise_rng=np.random.default_rng(8);dust=noise_rng.normal(0,6,(512,512));pixels=np.stack([np.clip(base+dust,0,255) for base in (139,134,123)],axis=-1).astype('uint8');texture=XMLS/'cement_dust.png';Image.fromarray(pixels).save(texture)
 header=_scene_header('collapsed_building').replace('</asset>',f'<texture name="cement_dust" type="2d" file="{texture.as_posix()}"/><material name="cement" texture="cement_dust" texrepeat="12 4" specular=".02" shininess=".02"/></asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+'<geom name="safety_ground" type="plane" size="50 30 .1" rgba=".29 .28 .25 1" friction=".8 .02 .002"/>'
 # All foundation geometry is carried by a moving mocap frame. Its trajectory
 # represents prescribed ground motion, not structural fracture simulation.
 xml+='<body name="shaking_foundation" mocap="true" pos="0 0 0"><geom name="foundation" type="box" pos="10 0 .15" size="16 3 .15" material="cement" friction=".8 .02 .002"/>'
 rng=np.random.default_rng(91)
 # Large intact pieces with damaged edges, separated by lowered strips.
 for i,x in enumerate(np.arange(1.,21.,2.)):
  y=float(rng.uniform(-.15,.15));pitch=float(rng.uniform(-.07,.07));roll=float(rng.uniform(-.06,.06));h=float(rng.uniform(.08,.15))
  xml+=f'<geom name="broken_slab_{i}" type="box" pos="{x} {y} {.30+h/2}" size=".83 2.2 {h/2}" euler="{roll} {pitch} {rng.uniform(-.06,.06)}" friction=".85 .025 .003" material="cement"/>'
 for i in range(95):
  x=float(rng.uniform(.3,22));y=float(rng.uniform(-2.6,2.6));h=float(rng.uniform(.04,.16));r=float(rng.uniform(.10,.30))
  xml+=f'<geom name="rubble_{i}" type="box" pos="{x} {y} {.30+h/2}" size="{r} {r*.65} {h/2}" euler="0 0 {rng.uniform(-3,3)}" friction=".9 .03 .005" rgba="{rng.uniform(.35,.55)} .40 .36 1"/>'
 # Collidable low concrete barriers prevent lateral departure without yaw locks.
 for side in (-1,1):
  xml+=f'<geom name="barrier_{side}" type="box" pos="10 {side*2.9} .8" size="16 .12 .5" friction=".7 .03 .003" rgba=".48 .46 .42 1"/>'
 # Small solid fragments supplement the larger rubble; seeded independently.
 fine_rng=np.random.default_rng(190)
 for i in range(220):
  fx=float(fine_rng.uniform(0,23));fy=float(fine_rng.uniform(-2.6,2.6));fh=float(fine_rng.uniform(.015,.055));fw=float(fine_rng.uniform(.04,.10))
  xml+=f'<geom name="small_fragment_{i}" type="box" pos="{fx} {fy} {.30+fh/2}" size="{fw} {fw*.7} {fh/2}" euler="0 0 {fine_rng.uniform(-3,3)}" friction=".9 .03 .005" rgba=".58 .56 .52 1"/>'
 # Decorative ruined walls/columns have no contact with the route.
 for side in (-1,1):
  for i,x in enumerate(np.arange(0,24,3)):
   h=float(rng.uniform(.8,2.4))
   xml+=f'<geom type="box" pos="{x} {side*3.2} {h/2+.3}" size=".25 .3 {h/2}" euler="0 {side*.12} 0" rgba=".43 .40 .35 1" contype="0" conaffinity="0"/>'
 xml+='</body>'
 # Loose debris is independent of the shaking frame and responds dynamically.
 for i,x in enumerate((5.,9.,13.,17.)):
  xml+=f'<body name="loose_debris_{i}" pos="{x} {(-1)**i*.35} .65"><freejoint/><geom type="box" size=".35 .28 .08" mass="6" friction=".65 .02 .002" rgba=".62 .59 .52 1"/></body>'
 xml+='</worldbody></mujoco>';p=XMLS/'scene_earthquake_rubble.xml';p.write_text(xml);return p

class Monitor:
 def __init__(self,c):self.c=c;self.rows=[];self.next=0.;self.tip=None;self.fall=None;self.finished=False;self.max_tilt=0.;self.max_drift=0.;self.mocap=c.model.body_mocapid[c.model.body('shaking_foundation').id];self.offset=np.zeros(3)
 def command(self,cmd,t):cmd[:]=[0 if self.fall is not None else 6.5,0,0]
 def before_step(self):
  t=float(self.c.data.time);u=t-SHAKE_START
  envelope=min(1.,max(0.,u/.5))*min(1.,max(0.,(SHAKE_END-t)/.5))
  self.offset[:]=[AMPLITUDE*math.sin(2*math.pi*FREQUENCY*u)*envelope,.6*AMPLITUDE*math.sin(2*math.pi*1.6*u+.4)*envelope,0]
  self.c.data.mocap_pos[self.mocap]=self.offset
  # Fine cement is represented by texture and mild dissipative wheel torque,
  # not individual powder particles. Apply only near supporting surfaces.
  c=self.c;c.data.qfrc_applied[:]=0
  for leg in ('FL','FR','RL','RR'):
   gid=c.model.geom(f'{leg}_wheel_collision').id;pos=c.data.geom_xpos[gid]
   if 0<pos[0]<23 and .30<pos[2]<.65:
    jid=c.model.joint(f'{leg}_wheel_joint').id;adr=c.model.jnt_dofadr[jid];omega=float(c.data.qvel[adr]);c.data.qfrc_applied[adr]=-.025*omega-.25*math.tanh(omega/.5)
 def decorate(self,scene):pass
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_drift=max(self.max_drift,abs(y));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>3):self.fall=t
  self.finished=min(float(d.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>23
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,tilt_deg=tilt,speed_mps=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2])),ground_x_m=float(self.offset[0]),ground_y_m=float(self.offset[1])));self.next=t+.02
  return self.finished or (self.fall is not None and t-self.fall>.75) or t>=20

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/earthquake_rubble');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-3','--spawn-surface-z','.3','--cmd-vel','6.5','0','0','--duration','20','--motor-curve','hardware','--cam-mode','static','--cam-distance','4','--cam-azimuth','145','--cam-elevation','-30','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  r=dict(status='CLEARED' if mon.finished and mon.fall is None else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=mon.max_tilt,max_lateral_drift_m=mon.max_drift,command_mps=6.5,ground_amplitude_x_m=AMPLITUDE,ground_frequency_x_hz=FREQUENCY,ground_amplitude_y_m=.6*AMPLITUDE,ground_frequency_y_hz=1.6,shake_window_s=[SHAKE_START,SHAKE_END],loose_debris_count=4,fixed_rubble_count=95,small_fragment_count=220,physical_side_barriers=True,cement_powder_model="texture plus mild wheel resistance; no particle simulation",note='Prescribed shaking rigid foundation and rubble. No fracture, collapsing structure, or validated seismic/soil model.')
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(28,25,22));draw.text((10,8),f'EARTHQUAKE RUBBLE | command 6.5 m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | ground x={row['ground_x_m']:.3f} m",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Earthquake rubble crossing\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
