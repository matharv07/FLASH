"""Concrete debris dunes: dense rubble mounds, loose slabs and ground shaking."""
import argparse,csv,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
AMPLITUDE=.035;FREQUENCY=2.;SHAKE_START=1.5;SHAKE_END=9.

def mound_height(x,y):
 # One compact, broad collapse pile: 30 m diameter and 3.5 m summit rise.
 radius=np.sqrt(((x-15)/15)**2+(y/15)**2)
 dome=np.where(radius<1,.5*(1+np.cos(np.pi*np.clip(radius,0,1))),0.)
 # Low-amplitude irregularity vanishes at the edge and does not create extra dunes.
 return .30+3.5*dome+.035*dome*np.sin(1.3*x)*np.cos(1.1*y)

def scene():
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 from PIL import Image,ImageDraw
 rng=np.random.default_rng(97)
 xs=np.linspace(-6,40,921);ys=np.linspace(-17,17,681);xx,yy=np.meshgrid(xs,ys);zz=mound_height(xx,yy);lo=float(zz.min());span=float(zz.max()-lo)
 elevation=' '.join(f'{v:.6f}' for v in ((zz-lo)/span).ravel())
 # Fine crushed-concrete albedo; geometry below supplies actual relief.
 noise=rng.normal(0,8,(1024,1024));rgb=np.stack([np.clip(base+noise,0,255) for base in (142,137,128)],axis=-1).astype('uint8');texture=XMLS/'concrete_dunes_dust.png';im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
 for _ in range(18000):
  px,py=map(int,rng.integers(0,1024,2));radius=int(rng.integers(1,4));shade=int(rng.integers(105,165));draw.ellipse((px,py,px+radius,py+radius),fill=(shade,shade-3,shade-8))
 im.save(texture)
 asset=f'<hfield name="debris_mounds" nrow="681" ncol="921" size="23 17 {span} .3" elevation="{elevation}"/><texture name="crushed_concrete" type="2d" file="{texture.as_posix()}"/><material name="concrete" texture="crushed_concrete" texrepeat="16 4" specular=".02" shininess=".04"/>'
 # Shared irregular convex shard, rather than identical cubes everywhere.
 asset+='<mesh name="concrete_shard" vertex="-1 -.7 -.5  1 -.6 -.4  .8 .8 -.5  -.8 .6 -.4  -.5 -.4 .5  .7 -.3 .3  .2 .6 .5"/>'
 # Three sizes of irregular fragments, with shallow convex collision hulls.
 for name,scale in (('chip_small','.06 .045 .025'),('chip_medium','.11 .08 .04'),('chip_large','.16 .12 .055')):
  asset+=f'<mesh name="{name}" scale="{scale}" vertex="-1 -.7 -.5 1 -.6 -.4 .8 .8 -.5 -.8 .6 -.4 -.5 -.4 .5 .7 -.3 .3 .2 .6 .5"/>'
 header=_scene_header('single_building_collapse_pile').replace('</asset>',asset+'</asset>')
 xml=header+'<worldbody>'+_SCENE_LIGHT+'<geom name="lower_ground" type="plane" size="60 30 .1" rgba=".30 .29 .27 1" friction=".8 .02 .002"/>'
 xml+='<body name="shaking_foundation" mocap="true"><geom name="debris_bed" type="hfield" hfield="debris_mounds" pos="17 0 '+str(lo)+'" material="concrete" friction=".85 .03 .006"/>'
 # Predominantly fine chips and low pebbles, not a field of large blocks.
 for i in range(550):
  x=float(rng.uniform(.2,30));y=float(rng.uniform(-13.5,13.5));z=float(mound_height(np.array(x),np.array(y)));mesh=('chip_small','chip_medium','chip_large')[i%3]
  xml+=f'<geom name="fragment_{i}" type="mesh" mesh="{mesh}" pos="{x} {y} {z+.012}" euler="0 0 {rng.uniform(-3,3)}" material="concrete" friction=".9 .03 .006"/>'
 for i in range(850):
  x=float(rng.uniform(.2,30));y=float(rng.uniform(-13.5,13.5));z=float(mound_height(np.array(x),np.array(y)));r=float(rng.uniform(.008,.025))
  xml+=f'<geom name="fine_grain_{i}" type="ellipsoid" pos="{x} {y} {z}" size="{r} {r*.75} {r*.5}" material="concrete" friction=".85 .03 .005"/>'
 for i,x in enumerate(np.linspace(2,29,12)):
  y=float(rng.uniform(-2.5,2.5));z=float(mound_height(np.array(x),np.array(y)))
  xml+=f'<geom name="fractured_slab_{i}" type="box" pos="{x} {y} {z+.015}" size="{rng.uniform(.2,.4)} {rng.uniform(.15,.3)} .03" euler="0 0 {rng.uniform(-1,1)}" material="concrete" friction=".85 .03 .005"/>'
 # Extra broken blocks distributed over the same single mound.
 block_rng=np.random.default_rng(213)
 for i in range(90):
  x=float(block_rng.uniform(1.,29.));y=float(block_rng.uniform(-6.,6.));z=float(mound_height(np.array(x),np.array(y)))
  hx=float(block_rng.uniform(.12,.30));hy=float(block_rng.uniform(.10,.24));h=float(block_rng.uniform(.06,.14))
  xml+=f'<geom name="extra_broken_block_{i}" type="box" pos="{x} {y} {z+h/2}" size="{hx} {hy} {h/2}" euler="0 0 {block_rng.uniform(-3,3)}" material="concrete" friction=".85 .03 .005"/>'
 # Containment walls and ruined perimeter columns.
 for side in (-1,1):
  xml+=f'<geom name="containment_{side}" type="box" pos="17 {side*16.5} 1.0" size="23 .15 1.0" material="concrete"/>'
  for x in np.linspace(0,33,12):
   z=float(mound_height(np.array(x),np.array(side*16.3)));h=float(rng.uniform(.8,2.2))
   xml+=f'<geom type="box" pos="{x} {side*17} {z+h/2}" size=".2 .3 {h/2}" euler="0 {side*.18} 0" material="concrete" contype="0" conaffinity="0"/>'
 xml+='</body>'
 # Loose chunks are true free bodies, independent of foundation movement.
 for i,x in enumerate(np.linspace(3,28,8)):
  y=float(rng.uniform(-1.8,1.8));z=float(mound_height(np.array(x),np.array(y)))+.12
  xml+=f'<body name="loose_debris_{i}" pos="{x} {y} {z}"><freejoint/><geom type="box" size=".18 .14 .035" mass="2.5" material="concrete" friction=".65 .02 .003"/></body>'
 # A small number of free chips supplies actual mobile granular contacts.
 for i,x in enumerate(np.linspace(1,29,36)):
  y=float(rng.uniform(-2,2));z=float(mound_height(np.array(x),np.array(y)))+.09
  xml+=f'<body name="loose_chip_{i}" pos="{x} {y} {z}"><freejoint/><geom type="mesh" mesh="chip_small" mass=".12" material="concrete" friction=".65 .01 .001"/></body>'
 xml+='</worldbody></mujoco>';p=XMLS/'scene_single_building_collapse_pile.xml';p.write_text(xml);return p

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
   if 0<pos[0]<32 and pos[2]-.086-float(mound_height(np.array(pos[0]-self.offset[0]),np.array(pos[1]-self.offset[1])))<.08:
    jid=c.model.joint(f'{leg}_wheel_joint').id;adr=c.model.jnt_dofadr[jid];omega=float(c.data.qvel[adr]);c.data.qfrc_applied[adr]=-.025*omega-.25*math.tanh(omega/.5)
 def decorate(self,scene):pass
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt);self.max_drift=max(self.max_drift,abs(y));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or abs(y)>16.5):self.fall=t
  self.finished=min(float(d.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>32
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,tilt_deg=tilt,speed_mps=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2])),ground_x_m=float(self.offset[0]),ground_y_m=float(self.offset[1])));self.next=t+.02
  return self.finished or (self.fall is not None and t-self.fall>.75) or t>=45

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/single_building_collapse_pile');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);track=scene();cli=['--model',str(track),'--policy',str(sub.policy),'--deploy-cfg',str(sub.deploy),'--spawn-x','-3','--spawn-surface-z','.3','--cmd-vel','6.5','0','0','--duration','45','--motor-curve','hardware','--cam-mode','static','--cam-distance','4','--cam-azimuth','145','--cam-elevation','-30','--video-out',str(a.out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  r=dict(status='CLEARED' if mon.finished and mon.fall is None else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'TIMEOUT',time_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=mon.max_tilt,max_lateral_drift_m=mon.max_drift,command_mps=6.5,ground_amplitude_x_m=AMPLITUDE,ground_frequency_x_hz=FREQUENCY,ground_amplitude_y_m=.6*AMPLITUDE,ground_frequency_y_hz=1.6,shake_window_s=[SHAKE_START,SHAKE_END],loose_debris_count=8,loose_debris_mass_kg=2.5,loose_chip_count=36,fixed_fragment_count=550,fine_grain_count=850,fractured_slab_count=12,extra_broken_block_count=90,extra_block_height_range_m=[.06,.14],mound_count=1,mound_diameter_m=30,mound_summit_rise_m=3.5,field_size_m=[46,34],clearance_x_m=32,physical_side_barriers=True,cement_powder_model="texture plus mild wheel resistance; no particle simulation",note='Single 30 m diameter rubble pile with a 3.5 m rise, fine debris, free slabs and prescribed shaking; no granular flow, fracture or validated seismic model.')
  (a.out/'result.json').write_text(json.dumps(r,indent=2));(a.out/'scene.xml').write_text(track.read_text());(a.out/'command.json').write_text(json.dumps(cli,indent=2))
  with (a.out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(a.out/'simulation.mp4')
  with io.get_writer(a.out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(28,25,22));draw.text((10,8),f'SINGLE BUILDING COLLAPSE PILE | command 6.5 m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg | ground x={row['ground_x_m']:.3f} m",fill='white');wr.append_data(np.asarray(im))
  rd.close();(a.out/'results.md').write_text('# Concrete debris dunes\n\n'+json.dumps(r,indent=2)+'\n\n[Video](video.mp4)\n');print(json.dumps(r,indent=2))
 finally:
  if c.renderer:c.renderer.close()
if __name__=='__main__':main()
