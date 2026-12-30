"""Unified evaluation of retained RegrousBenchmark worlds; never trains a policy."""
import argparse,concurrent.futures,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from RegrousBenchmark.suite import jobs,REMOVED,expected_cases
from RegrousBenchmark.reporting import normalize,render,read,atomic_json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources():
 paths=[]
 for folder in ['RegrousBenchmark','scripts','benchmark']:
  paths.extend(p for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts)
 paths.extend((ROOT/'xterra_loco/mjlab/assets/dhav1w/xmls').glob('dhav*.xml'))
 paths.extend((ROOT/'xterra_loco/mjlab/assets/dhav1w').glob('*.py'))
 return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}
def prepare_world(folder):
 worlds=folder/'worlds';xmls=worlds/'xmls';xmls.mkdir(parents=True,exist_ok=True)
 source=ROOT/'xterra_loco/mjlab/assets/dhav1w'
 for p in (source/'xmls').glob('dhav*.xml'):shutil.copy2(p,xmls/p.name)
 shutil.copytree(source/'meshes',worlds/'meshes',dirs_exist_ok=True)
 return xmls

def execute(job,out,submission,timeout):
 folder=out/'runs'/job.id;folder.mkdir(parents=True,exist_ok=True);prepare_world(folder)
 cmd=[sys.executable,str(ROOT/'RegrousBenchmark'/job.runner),'--submission',str(submission),'--out',str(folder),*job.args]
 env=dict(os.environ,REGROUS_JOB_ROOT=str(folder),PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 env['PYTHONPATH']=os.pathsep.join([str(ROOT/'RegrousBenchmark/runtime'),str(ROOT),env.get('PYTHONPATH','')])
 for key in ['XT_EST_RESIDUAL_ALPHA_OVERRIDE','XT_LATENT_RESIDUAL_ALPHA_OVERRIDE','XT_EST_RESIDUAL_DIAGNOSTICS_OUT']:env.pop(key,None)
 atomic_json(folder/'launcher_command.json',cmd);start=time.time();logpath=folder/'launcher.log';error=''
 try:
  with logpath.open('w',encoding='utf-8') as log:rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
 except subprocess.TimeoutExpired:rc=-9;error='Family time limit exceeded; partial artifacts retained.'
 except Exception as exc:rc=-1;error=repr(exc)
 cases=normalize(job,folder)
 if rc!=0 or len(cases)!=expected_cases(job):error=error or f'Runner exit={rc}; collected {len(cases)}/{expected_cases(job)} expected cases. See launcher.log.'
 missing_evidence=[r['id'] for r in cases if r['outcome']!='ERROR' and not r['evidence']]
 if missing_evidence:error=error or 'Missing rollout evidence: '+', '.join(missing_evidence)
 if error:
  cases.append(dict(id=job.id+'/RUNNER_ERROR',job=job.id,group=job.group,status='ERROR',outcome='ERROR',reason=error,location={},location_source='Unavailable: runner/instrumentation error',video=None,folder=str(folder),result=str(folder/'job_state.json'),evidence=None,note=job.note,native={'error':error}))
 state=dict(id=job.id,state='error' if error else 'complete',returncode=rc,wall_s=round(time.time()-start,2),cases=cases,log=str(logpath),error=error)
 atomic_json(folder/'job_state.json',state);return state

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path);p.add_argument('--name',default='model');p.add_argument('--out',type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--only',nargs='+');p.add_argument('--list',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--report-only',action='store_true');p.add_argument('--job-timeout',type=float,default=21600);a=p.parse_args();selected=jobs()
 if a.only:
  unknown=set(a.only)-{j.id for j in selected}
  if unknown:p.error('Unknown jobs: '+', '.join(sorted(unknown)))
  selected=[j for j in selected if j.id in a.only]
 if a.list:
  print(json.dumps({'jobs':len(selected),'expected_cases':sum(expected_cases(j) for j in selected),'suite':[j.dictionary() for j in selected]},indent=2));return
 if not a.submission or not a.out:p.error('--submission and --out are required')
 if a.workers<1:p.error('--workers must be positive')
 sys.path.insert(0,str(ROOT/'benchmark'));from spec import load_submission
 sub=load_submission(a.submission.resolve());out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 src=sources();source_sha=hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest();policy_sha=sha(sub.policy);old=read(out/'manifest.json')
 if old:
  if not(a.resume or a.report_only):p.error('Output exists: use --resume or choose a new folder')
  if old['policy_sha256']!=policy_sha or old['source_sha256']!=source_sha:p.error('Policy or source changed; use a new output folder to avoid stale mixed results')
  if old['jobs']!=[j.dictionary() for j in selected]:
   # JSON serializes tuple arguments as lists.
   if json.dumps(old['jobs'],sort_keys=True)!=json.dumps([j.dictionary() for j in selected],sort_keys=True):p.error('Suite selection changed; use a new folder')
  manifest=old
 else:
  manifest=dict(schema_version=1,name=a.name,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),policy_sha256=policy_sha,deploy_sha256=sha(sub.deploy),source_sha256=source_sha,sources=src,jobs=[j.dictionary() for j in selected],excluded_removed_worlds=REMOVED,python=sys.version,python_executable=sys.executable,workers=a.workers)
  submission=out/'submission';submission.mkdir(exist_ok=True);shutil.copy2(sub.policy,submission/'final.pt');shutil.copy2(sub.deploy,submission/'deploy.yaml')
  for rel in src:
   dest=out/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
  shutil.copytree(ROOT/'RegrousBenchmark/assets',out/'assets',dirs_exist_ok=True)
  atomic_json(out/'manifest.json',manifest)
 states=[]
 for j in selected:
  prior=read(out/'runs'/j.id/'job_state.json')
  states.append(prior if prior and prior.get('state')=='complete' else dict(id=j.id,state='pending',cases=[]))
 if a.report_only:
  for i,j in enumerate(selected):
   states[i]=read(out/'runs'/j.id/'job_state.json',states[i]);states[i]['cases']=normalize(j,out/'runs'/j.id)
  render(out,manifest,states);return
 render(out,manifest,states)
 pending=[(i,j) for i,j in enumerate(selected) if states[i]['state']!='complete']
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
  futures={};queue=iter(pending)
  def submit_next():
   try:i,j=next(queue)
   except StopIteration:return
   states[i]['state']='running';futures[executor.submit(execute,j,out,out/'submission/final.pt',a.job_timeout)]=(i,j)
  for _ in range(a.workers):submit_next()
  render(out,manifest,states)
  while futures:
   completed,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
   for future in completed:
    i,j=futures.pop(future)
    try:states[i]=future.result()
    except Exception as error:states[i]=dict(id=j.id,state='error',error=repr(error),cases=[])
    summary=render(out,manifest,states);print(f"{j.id}: {states[i]['state']} ({len(states[i]['cases'])} cases); {summary['jobs_finished']}/{len(selected)} complete",flush=True)
    submit_next()
   render(out,manifest,states)
 summary=render(out,manifest,states);print(json.dumps({k:v for k,v in summary.items() if k not in ('cases','jobs')},indent=2));print('Report:',out/'report.html')
 if summary['jobs_error']:raise SystemExit(1)
if __name__=='__main__':main()
