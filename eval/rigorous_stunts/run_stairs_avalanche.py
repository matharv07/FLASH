"""Run broken stairs and a released, gravity-driven debris avalanche."""
import argparse,csv,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from RegrousBenchmark.collapse_challenges import ChallengeSpec,ensure_scene

class Monitor:
 def __init__(self,c,s):
  self.c,self.s=c,s;self.rows=[];self.events=[];self.next=0.;self.tip=None;self.fall=None;self.finish=None;self.done=False;self.release=None;self.initial_grains={i:c.data.xpos[i].copy() for i in range(c.model.nbody) if (c.model.body(i).name or '').startswith('grain_')};self.grains=set(self.initial_grains);self.moved=0.;self.robot_grain_steps=0
 def command(self,cmd,t):cmd[:]=[0. if self.fall is not None or self.finish is not None else self.s.speed_mps,0.,0.]
 def before_step(self):
  if self.s.kind!='sand_avalanche':return
  c=self.c;t=float(c.data.time);x=float(c.data.xpos[c.base_id,0])
  if self.release is None and x>=2.8:self.release=t;self.events.append(dict(event='GATE_OPEN_COMMAND',t_s=t,robot_x_m=x))
  if self.release is not None:
   u=min(1.,max(0.,(t-self.release)/.25));mid=c.model.body_mocapid[c.model.body('release_gate').id];c.data.mocap_pos[mid]=[6,-1.35,.75+2.2*u]
 def decorate(self,scene):pass
 def sample(self):
  c=self.c;d=c.data;m=c.model;t=float(d.time);x,y,z=map(float,d.xpos[c.base_id]);tilt=math.degrees(math.acos(float(np.clip(d.xmat[c.base_id].reshape(3,3)[2,2],-1,1))));self.tip=(t if self.tip is None else self.tip) if tilt>65 else None
  if self.fall is None and ((self.tip is not None and t-self.tip>.2) or (self.s.kind=='broken_staircase' and abs(y)>1.5)):
   self.fall=t;self.events.append(dict(event='FALL_OR_LEFT_ROUTE',t_s=t))
  contact=False
  for i in range(d.ncon):
   con=d.contact[i];a,b=int(m.geom_bodyid[con.geom1]),int(m.geom_bodyid[con.geom2]);contact|=((a in self.grains and b not in self.grains and b!=0 and not m.body_mocapid[b]>=0) or (b in self.grains and a not in self.grains and a!=0 and not m.body_mocapid[a]>=0)) and con.efc_address>=0
  self.robot_grain_steps+=int(contact)
  if self.grains:self.moved=max(self.moved,max(float(np.linalg.norm(d.xpos[i]-p)) for i,p in self.initial_grains.items()))
  target=14. if self.s.kind=='broken_staircase' else 11.
  if self.finish is None and min(float(d.geom_xpos[m.geom(f'{leg}_wheel_collision').id,0]) for leg in ('FL','FR','RL','RR'))>target:self.finish=t;self.events.append(dict(event='EXIT_REACHED',t_s=t))
  speed=float(np.linalg.norm(d.qvel[c.base_dof_adr:c.base_dof_adr+2]));self.done=self.finish is not None and t-self.finish>=2 and speed<.2 and self.fall is None
  if t>=self.next:self.rows.append(dict(t_s=t,x_m=x,y_m=y,z_m=z,speed_mps=speed,tilt_deg=tilt,gate_open=int(self.release is not None),robot_grain_contact=int(contact)));self.next=t+.02
  return self.done or (self.fall is not None and t-self.fall>.75) or t>=self.s.duration_s

def case(path):
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
 os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
 info=json.loads(path.read_text());s=ChallengeSpec(**info['spec']);out=path.parent;track=ensure_scene(s)
 sys.path.insert(0,str(ROOT/'scripts'));import sim2sim_mujoco_dhav1w as driver
 cli=['--model',str(track),'--policy',info['policy'],'--deploy-cfg',info['deploy'],'--spawn-x','-3','--cmd-vel',str(s.speed_mps),'0','0','--duration',str(s.duration_s),'--sim-timestep','.0005','--motor-curve','hardware','--cam-mode','static','--cam-distance','4.5','--cam-azimuth','145','--cam-elevation','-35','--video-out',str(out/'simulation.mp4')];c=driver.build_context(driver._build_parser().parse_args(cli));mon=Monitor(c,s)
 try:
  driver._rollout(**vars(c),scenario_monitor=mon,scenario_controller=mon,scenario_command=mon.command)
  r=dict(status='PASS' if mon.done else 'FALL_OR_OFF_COURSE' if mon.fall is not None else 'INCOMPLETE',spec=s.__dict__,simulated_s=float(c.data.time),exit_time_s=mon.finish,release_time_s=mon.release,grain_max_displacement_m=mon.moved,robot_grain_contact_steps=mon.robot_grain_steps,final_x_m=float(c.data.xpos[c.base_id,0]),max_tilt_deg=max(row['tilt_deg'] for row in mon.rows),note=('70 coarse rigid particles, not grain-scale sand; gravity and contact drive avalanche, with no prescribed particle velocity.' if s.kind=='sand_avalanche' else 'Sixteen nominal 10 cm steps with uneven tops, missing corners and lower support beneath gaps.'))
  (out/'result.json').write_text(json.dumps(r,indent=2));(out/'events.json').write_text(json.dumps(mon.events,indent=2));(out/'scene.xml').write_text(track.read_text());(out/'command.json').write_text(json.dumps(cli,indent=2))
  with (out/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(mon.rows[0]));w.writeheader();w.writerows(mon.rows)
  import imageio.v2 as io
  from PIL import Image,ImageDraw
  rd=io.get_reader(out/'simulation.mp4')
  with io.get_writer(out/'video.mp4',fps=25,codec='libx264',macro_block_size=1,quality=8) as wr:
   for i,fr in enumerate(rd):
    row=mon.rows[min(len(mon.rows)-1,int(i/25/.02))];im=Image.fromarray(fr);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,55),fill=(28,25,20));draw.text((10,8),f'{s.kind.upper()} | command {s.speed_mps:g} m/s | t={i/25:.2f}s',fill='white');draw.text((10,32),f"x={row['x_m']:.2f} m | tilt={row['tilt_deg']:.1f} deg"+(f" | gate={'OPEN' if row['gate_open'] else 'CLOSED'}" if s.kind=='sand_avalanche' else ' | sixteen uneven steps'),fill='white');wr.append_data(np.asarray(im))
  rd.close();return r
 finally:
  if c.renderer:c.renderer.close()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kinds',nargs='+',choices=['broken_staircase','sand_avalanche'],default=['broken_staircase','sand_avalanche']);p.add_argument('--speed-mps',type=float,default=3.25);p.add_argument('--submission',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/stairs_avalanche');p.add_argument('--_case',type=Path);a=p.parse_args()
 if a._case:print(json.dumps(case(a._case)));return
 if not a.submission:p.error('--submission required')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission);a.out.mkdir(parents=True,exist_ok=True);results=[]
 for kind in a.kinds:
  out=(a.out/kind).resolve();out.mkdir(parents=True,exist_ok=True);s=ChallengeSpec(kind=kind,speed_mps=a.speed_mps);meta=out/'spec.json';meta.write_text(json.dumps(dict(spec=s.__dict__,policy=str(sub.policy),deploy=str(sub.deploy)),indent=2));print('Running',kind,flush=True)
  with (out/'log.txt').open('w') as log:rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--_case',str(meta)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,timeout=1200).returncode
  r=json.loads((out/'result.json').read_text()) if rc==0 else dict(status='ERROR',spec=s.__dict__,error=(out/'log.txt').read_text()[-2000:]);results.append(r);print(r['status'],flush=True);(a.out/'summary.json').write_text(json.dumps(results,indent=2))
 lines=['# Broken stairs and avalanche','','| Test | Result | Exit time s | Video |','|---|---|---:|---|']
 for r in results:lines.append(f"| {r['spec']['kind']} | {r['status']} | {r.get('exit_time_s')} | [video]({r['spec']['kind']}/video.mp4) |")
 (a.out/'results.md').write_text('\n'.join(lines))
 if any(r['status']=='ERROR' for r in results):raise SystemExit(1)
if __name__=='__main__':main()
