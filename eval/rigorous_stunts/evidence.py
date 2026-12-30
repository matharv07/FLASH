"""Read-only rollout evidence and isolated scene directories; no physics changes."""
import builtins,csv,json,math,os,sys,functools
from pathlib import Path

def install():
 # Set scene destinations before native modules import these constants.
 world=Path(os.environ['REGROUS_JOB_ROOT'])/'worlds'/'xmls'
 import RegrousBenchmark.steep_ramps as ramps
 import RegrousBenchmark.horizontal_pushes as pushes
 ramps.XMLS=world;pushes.XMLS=world
 # Bound native annotation/review encoders too, not just rollout capture.
 import imageio,imageio.v2 as io
 writer=io.get_writer;reader=io.get_reader
 def bounded_writer(uri,*args,**kwargs):
  if str(uri).lower().endswith(('.mp4','.avi','.mov')):
   params=list(kwargs.get('ffmpeg_params') or [])
   if '-threads' not in params:params+=['-threads','1']
   kwargs['ffmpeg_params']=params
  return writer(uri,*args,**kwargs)
 def bounded_reader(uri,*args,**kwargs):
  if str(uri).lower().endswith(('.mp4','.avi','.mov')):
   params=list(kwargs.get('input_params') or [])
   if '-threads' not in params:params+=['-threads','1']
   kwargs['input_params']=params
  return reader(uri,*args,**kwargs)
 io.get_writer=bounded_writer;imageio.get_writer=bounded_writer
 io.get_reader=bounded_reader;imageio.get_reader=bounded_reader
 original=builtins.__import__
 def imported(name,*args,**kwargs):
  module=original(name,*args,**kwargs)
  if name=='sim2sim_mujoco_dhav1w':
   driver=sys.modules.get(name)
   if driver is not None and hasattr(driver,'_rollout') and not getattr(driver,'_regrous_wrapped',False):
    driver._regrous_wrapped=True;driver._rollout=wrap_rollout(driver._rollout)
  return module
 builtins.__import__=imported

def wrap_rollout(original):
 @functools.wraps(original)
 def rollout(*args,**kw):
  import mujoco,numpy as np
  model,data=kw['model'],kw['data'];base=kw['base_id'];adr=int(model.jnt_dofadr[model.joint('floating_base').id]);native=kw.get('scenario_monitor');cli=kw['args']
  folder=Path(cli.video_out).resolve().parent if cli.video_out else Path(os.environ['REGROUS_JOB_ROOT'])/'evidence'
  folder.mkdir(parents=True,exist_ok=True)
  trace=(folder/'rollout_evidence.csv').open('w',newline='');writer=csv.DictWriter(trace,fieldnames=['t_s','x_m','y_m','z_m','speed_mps','tilt_deg','phase','command_vx','command_vy','command_wz']);writer.writeheader()
  record={'initial':None,'first_failure':None,'last':None,'contact_pairs_at_failure':[],'observation':'Read-only samples at 20 Hz; native status and criteria remain authoritative.'};next_t=[0.];last_failure=[None]
  try:mujoco.mj_saveModel(model,str(folder/'world.mjb'),None)
  except Exception as error:record['world_snapshot_error']=str(error)
  def state():
   rot=data.xmat[base].reshape(3,3);pos=data.xpos[base];v=data.qvel[adr:adr+3]
   phase=getattr(native,'phase',None)
   if callable(phase):
    try:phase=phase(float(data.time))
    except Exception:phase=None
   if phase is None:phase=getattr(native,'index',None)
   command=kw.get('cmd_vel',[None,None,None])
   return dict(t_s=float(data.time),x_m=float(pos[0]),y_m=float(pos[1]),z_m=float(pos[2]),speed_mps=float(np.linalg.norm(v[:2])),tilt_deg=math.degrees(math.acos(float(np.clip(rot[2,2],-1,1)))),phase=str(phase) if phase is not None else None,command_vx=float(command[0]),command_vy=float(command[1]),command_wz=float(command[2]))
  def failure():
   for key in ('failure','fall','fell','knocked_t','first_failure_t','fall_t','tip_over_t'):
    value=getattr(native,key,None)
    if value is not None and value is not False and value!='':
     if isinstance(value,str):return dict(reason=value,source='native monitor.'+key)
     # A boolean or timestamp signals detection; it does not identify a cause.
     return dict(reason='Failure detected by native monitor',source='native monitor.'+key,native_value=float(value) if isinstance(value,(int,float)) else str(value))
   return None
  class Proxy:
   def __getattr__(self,name):return getattr(native,name)
   def sample(self):
    stop=native.sample() if native is not None else False
    if float(data.time)>=next_t[0] or stop:
     row=state();writer.writerow(row);record['last']=row
     if record['initial'] is None:record['initial']=row
     found=failure()
     if found and record['first_failure'] is None:
      record['first_failure']={**row,**found,'native_detection_time_s':found.get('native_value') if isinstance(found.get('native_value'),(int,float)) else None,'sample_delay_bound_s':.051};pairs=[]
      for q in data.contact[:data.ncon]:
       if q.efc_address>=0:pairs.append([model.geom(int(q.geom1)).name,model.geom(int(q.geom2)).name])
      record['contact_pairs_at_failure']=pairs[:40]
     next_t[0]=float(data.time)+.05
    return stop
  kw['scenario_monitor']=Proxy()
  sink=None
  if cli.video_out and kw.get('renderer') is not None:
   import imageio.v2 as io
   class StreamFrames:
    def __init__(self):self.writer=io.get_writer(str(cli.video_out),fps=25,codec='libx264',ffmpeg_params=['-threads','1'])
    def __bool__(self):return False
    def append(self,frame):self.writer.append_data(frame)
    def close(self):self.writer.close()
   sink=StreamFrames();kw['frames']=sink
  # Preserve native frame list and encoding semantics; scenes/forces/actions untouched.
  try:return original(*args,**kw)
  except BaseException as error:record['exception']=repr(error);raise
  finally:
   if sink is not None:sink.close()
   record['last']=state();trace.close();(folder/'evidence.json').write_text(json.dumps(record,indent=2))
 return rollout
