"""Normalize native outputs, retain evidence, and build a local HTML review."""
import csv,html,json,math
from pathlib import Path
PASS={'PASS','SURVIVED','GOAL','COMPLETED','COMPLETE','CLEARED','ESCAPED','SUCCESS'}
ERROR={'ERROR','NUMERICAL_ERROR','INVALID','EXCEPTION'}
def read(path,default=None):
 try:return json.loads(Path(path).read_text())
 except (OSError,ValueError):return default

def normalize(job,root):
 root=Path(root);rows=[]
 for path in sorted(root.rglob('result.json')):
  if 'worlds' in path.relative_to(root).parts:continue
  native=read(path,{})
  if not isinstance(native,dict):continue
  if 'status' not in native:
   if job.id=='fun_coaster' and isinstance(native.get('complete'),bool):native={**native,'status':'COMPLETE' if native['complete'] else 'INCOMPLETE','status_source':'native complete boolean'}
   else:continue
  folder=path.parent;evidence=read(folder/'evidence.json',{});status=str(native['status']).upper();outcome='PASS' if status in PASS else 'ERROR' if status in ERROR or native.get('valid') is False else 'FAIL'
  failure=evidence.get('first_failure');position_source='first detected native failure' if failure else 'end of rollout (failure onset unavailable)';where=failure or evidence.get('last') or {}
  reason=native.get('failure_reason') or native.get('reason') or native.get('error')
  if isinstance(reason,(list,dict)):reason=json.dumps(reason)
  if not reason:reason=(failure or {}).get('reason') or ('Native completion criteria satisfied' if outcome=='PASS' else 'Native status: '+status)
  # Never infer root cause solely from a pose or a contact pair.
  observed={k:where.get(k) for k in ['t_s','x_m','y_m','z_m','phase','tilt_deg','speed_mps']}
  video=folder/'video.mp4'
  if not video.exists():video=folder/'simulation.mp4'
  row=dict(id=job.id+'/'+str(folder.relative_to(root)).replace('\\','/'),job=job.id,group=job.group,status=status,outcome=outcome,reason=str(reason),location=observed,location_source=position_source,video=str(video) if video.exists() else None,folder=str(folder),result=str(path),evidence=str(folder/'evidence.json') if evidence else None,note=job.note,native=native)
  enrich(row,folder,evidence)
  rows.append(row)
 return rows

def enrich(row,folder,evidence):
 failure=dict(outcome=row['outcome'],native_status=row['status'],reported_reason=row['reason'],location=row['location'],location_source=row['location_source'],native_detection=(evidence or {}).get('first_failure'),contact_pairs=(evidence or {}).get('contact_pairs_at_failure',[]),causal_limit='Contacts and pose are observations, not proof of the initiating cause.')
 atomic_json(folder/'failure_analysis.json',failure)
 if row.get('video') and not (folder/'review_frame.png').exists():
  try:
   import imageio.v2 as io
   reader=io.get_reader(row['video']);fps=reader.get_meta_data().get('fps',25);t=(evidence.get('first_failure') or {}).get('t_s')
   if t is None:t=min(1.,float((evidence.get('last') or {}).get('t_s') or 1))
   frame=reader.get_data(max(0,int(t*fps)));io.imwrite(folder/'review_frame.png',frame);reader.close()
  except Exception:pass
 row['preview']=str(folder/'review_frame.png') if (folder/'review_frame.png').exists() else None
 trace=folder/'rollout_evidence.csv'
 if trace.exists() and not (folder/'trajectory.png').exists():
  try:
   from PIL import Image,ImageDraw
   with trace.open() as f:points=[(float(r['x_m']),float(r['y_m'])) for r in csv.DictReader(f)]
   if len(points)>1:
    xs,ys=zip(*points);x0,x1=min(xs),max(xs);y0,y1=min(ys),max(ys);scale=min(700/max(x1-x0,.1),400/max(y1-y0,.1));project=lambda p:(40+(p[0]-x0)*scale,450-(p[1]-y0)*scale)
    image=Image.new('RGB',(800,500),(21,31,39));draw=ImageDraw.Draw(image);draw.line([project(p) for p in points],fill=(102,194,233),width=3)
    for point,color in [(points[0],(100,230,150)),(points[-1],(255,180,100))]:
     x,y=project(point);draw.ellipse((x-5,y-5,x+5,y+5),fill=color)
    loc=row['location']
    if loc.get('x_m') is not None and loc.get('y_m') is not None:
     x,y=project((loc['x_m'],loc['y_m']));draw.ellipse((x-7,y-7,x+7,y+7),outline=(255,90,100),width=3)
    draw.text((20,15),'XY trajectory (metres); green=start, orange=end, red=reported location',fill='white');draw.text((20,35),f'x range {x0:.2f}..{x1:.2f}; y range {y0:.2f}..{y1:.2f}',fill='white');image.save(folder/'trajectory.png')
  except Exception:pass

def render(out,manifest,states):
 out=Path(out);rows=[]
 # The explicit run manifest is authoritative, never historical folders or other runs.
 requested={j['id'] for j in manifest['jobs']} if 'jobs' in manifest else {s['id'] for s in states}
 states=[s for s in states if s['id'] in requested]
 for state in states:
  rows.extend(r for r in state.get('cases',[]) if r.get('job',state['id'])==state['id'])
 counts={k:sum(r['outcome']==k for r in rows) for k in ('PASS','FAIL','ERROR')};finished=sum(s['state']=='complete' for s in states);failed_jobs=sum(s['state']=='error' for s in states)
 summary=dict(schema_version=1,name=manifest['name'],policy_sha256=manifest['policy_sha256'],source_sha256=manifest['source_sha256'],jobs_total=len(states),jobs_finished=finished,jobs_error=failed_jobs,jobs_running=sum(s['state']=='running' for s in states),jobs_pending=sum(s['state']=='pending' for s in states),complete=all(s['state'] in ('complete','error') for s in states),counts=counts,groups={group:{k:sum(r['group']==group and r['outcome']==k for r in rows) for k in counts} for group in ('core','showcase','constrained')},cases=rows,jobs=states)
 atomic_json(out/'summary.json',summary)
 fields=['id','group','status','outcome','reason','failure_time_s','x_m','y_m','z_m','phase','location_source','video']
 with (out/'runs.csv').open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for r in rows:writer.writerow({**{k:r[k] for k in ['id','group','status','outcome','reason','location_source']},'failure_time_s':r['location'].get('t_s'),'x_m':r['location'].get('x_m'),'y_m':r['location'].get('y_m'),'z_m':r['location'].get('z_m'),'phase':r['location'].get('phase'),'video':relative(r['video'],out)})
 e=html.escape
 def link(path,label):return f'<a href="{e(relative(path,out))}">{e(label)}</a>' if path else ''
 cards=[]
 for r in rows:
  loc=r['location'];xyz=', '.join('?' if loc.get(k) is None else f'{loc[k]:.2f}' for k in ['x_m','y_m','z_m']);t=loc.get('t_s');time='unknown' if t is None else f'{t:.2f} s'
  media=''
  if r.get('preview'):media=f'<a href="{e(relative(r["preview"],out))}"><img loading="lazy" style="width:240px" alt="Review frame" src="{e(relative(r["preview"],out))}"></a>'
  if r.get('video'):
   media+=f'<video controls preload="none" src="{e(relative(r["video"],out))}" aria-label="{e(r["id"])}"></video>'
  cards.append(f'''<article data-outcome="{e(r['outcome'])}" data-group="{e(r['group'])}"><h3>{e(r['id'])} <span class="{e(r['outcome'])}">{e(r['status'])}</span></h3><p>{e(r['reason'])}</p><p>Time: {time} Â· Position xyz: {xyz} m Â· Phase: {e(str(loc.get('phase') or 'unavailable'))}</p><p class="muted">{e(r['location_source'])}. {e(r['note'])}</p>{media}<p>{link(r['result'],'Native metrics')} Â· {link(r['evidence'],'Failure evidence')} ? {link(str(Path(r['folder'])/'failure_analysis.json'),'Failure analysis')} ? {link(str(Path(r['folder'])/'trajectory.png'),'XY trajectory')} Â· {link(r['folder'],'All artifacts')}</p><details><summary>Native metrics</summary><pre>{e(json.dumps(r['native'],indent=2))}</pre></details></article>''')
 jobrows=''.join(f'<tr><td>{e(s["id"])}</td><td>{e(s["state"])}</td><td>{len(s.get("cases",[]))}</td><td>{link(s.get("log"),"log")}</td><td>{e(str(s.get("error", "")))}</td></tr>' for s in states)
 doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RegrousBenchmark report</title><style>body{font:16px system-ui;background:#101820;color:#e6edf3;max-width:1200px;margin:auto;padding:28px}a{color:#85c9ff}h1,h2{color:white}article{background:#1c2934;border:1px solid #344756;padding:20px;margin:20px 0;border-radius:10px}video{width:min(100%,960px);max-height:540px;background:#000}.PASS{color:#7ce7ac}.FAIL{color:#ffa77d}.ERROR{color:#ff6f91}.muted{color:#afc0cc}pre{overflow:auto;max-height:450px}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:9px;border-bottom:1px solid #40515e}select,input{padding:10px;margin:8px;background:#243746;color:white;border:1px solid #6a7d8b}nav{position:sticky;top:0;background:#101820;padding:10px;z-index:1}</style>'''
 doc+=f'<h1>{e(manifest["name"])} â€” RegrousBenchmark</h1><p>Jobs finished: {finished}/{len(states)}; job errors: {failed_jobs}. Cases: {counts["PASS"]} pass / {counts["FAIL"]} fail / {counts["ERROR"]} error.</p><p>Policy SHA256: <code>{manifest["policy_sha256"]}</code></p><p>Core, constrained and showcase results are separate. Native test criteria are preserved. A generic fall detection is not a proven mechanical root cause. Missing failure-onset evidence is labelled as an end-of-rollout location. ERROR cases never count as passes.</p>'
 doc+='<p><a href="summary.json">Summary JSON</a> Â· <a href="runs.csv">CSV</a> Â· <a href="manifest.json">Reproducibility manifest</a> Â· <a href="report.md">Markdown report</a></p><h2>Groups</h2><pre>'+e(json.dumps(summary['groups'],indent=2))+'</pre><h2>Execution status</h2><table><tr><th>Job</th><th>State</th><th>Cases</th><th>Log</th><th>Error</th></tr>'+jobrows+'</table><h2>Case review</h2><nav><input id="q" placeholder="Search tests / reasons"><select id="status"><option value="">All outcomes</option>PASS</option><option>FAIL</option><option>ERROR</option></select><select id="group"><option value="">All groups</option><option>core</option><option>showcase</option><option>constrained</option></select></nav>'+''.join(cards)
 doc+='''<script>function filter(){let q=document.querySelector('#q').value.toLowerCase(),s=document.querySelector('#status').value,g=document.querySelector('#group').value;document.querySelectorAll('article').forEach(a=>a.hidden=!(a.textContent.toLowerCase().includes(q)&&(!s||a.dataset.outcome===s)&&(!g||a.dataset.group===g)))}document.querySelectorAll('input,select').forEach(x=>x.addEventListener('input',filter));</script></html>'''
 from RegrousBenchmark.presentation import document
 doc=document(out,manifest,summary,states,relative)
 html_path=out/'report.html'
 if not html_path.exists() or html_path.read_text(encoding='utf-8')!=doc:html_path.write_text(doc,encoding='utf-8')
 md=[f'# {manifest["name"]}: RegrousBenchmark','',f'Jobs complete {finished}/{len(states)}; job errors {failed_jobs}.',f'Cases: {counts}.','','| Case | Group | Status | Reason | Time / xyz | Video |','|---|---|---|---|---|---|']
 for r in rows:md.append('| '+' | '.join([r['id'],r['group'],r['status'],r['reason'].replace('|','/').replace('\n',' ')[:250],str(r['location']),f"[video]({relative(r['video'],out)})" if r['video'] else 'missing'])+' |')
 (out/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8');return summary

def relative(path,out):
 if not path:return ''
 import os
 return Path(os.path.relpath(path,out)).as_posix()
def atomic_json(path,value):
 value=clean(value)
 path=Path(path);serialized=json.dumps(value,indent=2,allow_nan=False)
 if path.exists() and path.read_text(encoding='utf-8')==serialized:return
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(serialized,encoding='utf-8');tmp.replace(path)

def clean(value):
 if isinstance(value,float) and not math.isfinite(value):return None
 if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [clean(v) for v in value]
 return value
