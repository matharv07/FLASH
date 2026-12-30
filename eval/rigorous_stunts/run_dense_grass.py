"""Dense compliant grass traversal at 30/50/70 cm nominal blade heights."""
import argparse,csv,hashlib,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

STIFFNESS=.024
DAMPING=.003

def scene(cm):
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 from RegrousBenchmark.steep_ramps import XMLS
 header=_scene_header('dense_grass')
 xml=header+'<worldbody>'+_SCENE_LIGHT+'<geom name="ground" type="plane" size="40 20 .1" rgba=".30 .39 .13 1" friction=".8 .02 .002"/>'
 rng=np.random.default_rng(43);count=0
 for x in np.linspace(0,12,61):
  for y in np.linspace(-2,2,21):
   bx=x+rng.uniform(-.06,.06);by=y+rng.uniform(-.06,.06);length=cm/100 # identical placement/properties across heights
   color=f'{rng.uniform(.18,.3)} {rng.uniform(.32,.46)} .10 1'
   xml+=f'<body name="blade_{count}" pos="{bx} {by} .005"><joint name="blade_{count}_x" axis="1 0 0" stiffness="{STIFFNESS}" damping="{DAMPING}" armature=".000002" limited="true" range="-1.48 1.48" solreflimit=".003 1"/><joint name="blade_{count}_y" axis="0 1 0" stiffness="{STIFFNESS}" damping="{DAMPING}" armature=".000002" limited="true" range="-1.48 1.48" solreflimit=".003 1"/><geom name="blade_geom_{count}" type="capsule" fromto="0 0 0 0 0 {length}" size=".003" mass="{.004*length}" contype="2" conaffinity="1" friction=".35 .001 .0001" rgba="{color}"/>'
   # Broad flat visual leaves move with the physical stem; no added contacts/mass.
   for leaf in range(8):
    angle=leaf*math.pi/4;offset=.07
    green=f'{.40+.04*(leaf%3)} {.54+.025*(leaf%4)} {.19+.02*(leaf%2)} 1'
    xml+=f'<geom type="box" pos="{offset*math.cos(angle)} {offset*math.sin(angle)} {length*.5}" size=".035 .002 {length*.5}" euler="0 0 {angle}" mass="0" contype="0" conaffinity="0" rgba="{green}"/>'
   xml+='</body>'
   count+=1
 xml+='</worldbody></mujoco>';p=XMLS/f'scene_dense_grass_{cm}.xml';p.write_text(xml);return p,count

class Monitor:
 def __init__(self,c):
  self.c=c;self.rows=[];self.next=0.;self.fall=None;self.tip=None;self.max_tilt=0.;self.peak_bend=0.;self.contact_steps=0;self.finished=False
  self.joints=[c.model.jnt_qposadr[i] for i in range(c.model.njnt) if (c.model.joint(i).name or '').startswith('blade_')]
  self.grass={i for i in range(c.model.ngeom) if (c.model.geom(i).name or '').startswith('blade_geom_')}
 def command(self,cmd,t):cmd[:]=[0. if self.fall is not None else 6.5,0.,0.]
 def sample(self):
  c=self.c;d=c.data;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.max_tilt=max(self.max_tilt,tilt)
  self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and self.tip is not None and t-self.tip>.2:self.fall=t
  contact=False
  for i in range(d.ncon):
   q=d.contact[i];a,b=int(q.geom1),int(q.geom2)
   other=b if a in self.grass else a if b in self.grass else None
   if other is not None and c.model.geom_bodyid[other]!=0 and other not in self.grass and q.efc_address>=0:contact=True
  self.contact_steps+=int(contact)
  bend=math.degrees(float(np.max(np.abs(d.qpos[self.joints]))));self.peak_bend=max(self.peak_bend,bend)
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.finished=min(float(d.geom_xpos[c.model.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>13.
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,max_blade_joint_deg=bend,robot_grass_contact=int(contact)));self.next=t+.02
  return self.finished or (self.fall is not None and t-self.fall>.75) or t>=20

def case(path):
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 info=json.loads(path.read_text());cm=info['height_cm'];out=path.parent;track,count=scene(cm)
 cli=['--model',str(track),'--policy',info['policy'],'--deploy-cfg',info['deploy'],'--spawn-x','-3','--cmd-vel','6.5','0','0','--duration','20','--motor-curve','hardware','--cam-mode','static','--cam-distance','3.2','--cam-azimuth','145','--cam-elevation','-30','--video-out',str(out/'simulation.mp4'),'--video-width','640','--video-height','368']
 c=driver.build_context(driver._build_parser().parse_args(cli))
 import mujoco
 c.renderer.close();c.renderer=mujoco.Renderer(c.model,height=368,width=640,max_geom=c.model.ngeom+500)
 mon=Monitor(c)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_command=mon.command)
  r=dict(height_cm=cm,physical_blades=count,physical_grass_area_m2=48,status='CLEARED' if mon.finished and mon.fall is None else 'FALL' if mon.fall is not None else 'TIMEOUT',simulated_s=float(c.data.time),final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=mon.max_tilt,max_blade_joint_deg=mon.peak_bend,robot_grass_contact_steps=mon.contact_steps,command_mps=6.5,seed=43,stiffness_nm_per_rad=STIFFNESS,damping_nm_s_per_rad=DAMPING,blade_mass_per_m_kg=.004,policy_sha256=hashlib.sha256(Path(info['policy']).read_bytes()).hexdigest(),note='Coarse passive compliant rods with two bending DOFs; grass-grass collisions disabled. Not calibrated botanical mechanics.')
  (out/'result.json').write_text(json.dumps(r,indent=2));(out/'scene.xml').write_text(track.read_text());(out/'command.json').write_text(json.dumps(cli,indent=2))
  with (out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(out/'simulation.mp4')
  with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,58),fill=(17,28,19));draw.text((8,6),f'PHYSICAL GRASS | {cm} cm | 1281 stems | command 6.5 m/s',fill='white');draw.text((8,29),f"t={i/25:.2f}s | speed={row['speed_mps']:.2f} m/s | tilt={row['tilt_deg']:.1f} deg",fill='white');wr.append_data(np.asarray(im))
  rd.close();return r
 finally:
  if c.renderer:c.renderer.close()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/dense_grass');p.add_argument('--heights-cm',type=int,nargs='+',choices=[30,50,70],default=[30,50,70]);p.add_argument('--_case',type=Path);a=p.parse_args()
 if a._case:print(json.dumps(case(a._case)));return
 if not a.submission:p.error('--submission required')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);a.out.mkdir(parents=True,exist_ok=True);results=[]
 for cm in a.heights_cm:
  out=(a.out/f'grass_{cm}cm').resolve();out.mkdir(parents=True,exist_ok=True);meta=out/'spec.json';meta.write_text(json.dumps(dict(height_cm=cm,policy=str(sub.policy),deploy=str(sub.deploy)),indent=2));print('Running grass',cm,flush=True)
  with (out/'log.txt').open('w') as log:
   try:rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--_case',str(meta)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
   except subprocess.TimeoutExpired:rc=-1
  r=json.loads((out/'result.json').read_text()) if rc==0 else dict(height_cm=cm,status='ERROR',error=(out/'log.txt').read_text()[-1500:]);results.append(r);print(r['status'],flush=True);(a.out/'summary.json').write_text(json.dumps(results,indent=2))
 lines=['# Dense physical grass','','| Height cm | Result | Time s | Contact steps | Video |','|---:|---|---:|---:|---|']
 for r in results:lines.append(f"| {r['height_cm']} | {r['status']} | {r.get('simulated_s')} | {r.get('robot_grass_contact_steps')} | [video](grass_{r['height_cm']}cm/video.mp4) |")
 (a.out/'results.md').write_text('\n'.join(lines))
 if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
 import imageio.v2 as io
 with io.get_writer(a.out/'review.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
  for r in results:
   rd=io.get_reader(a.out/f"grass_{r['height_cm']}cm"/'video.mp4')
   for fr in rd:wr.append_data(fr)
   rd.close()
if __name__=='__main__':main()
