"""Light, editorial presentation of benchmark evidence. No scoring changes."""
import html,json,collections
from pathlib import Path
DESCRIPTIONS={
'steep_ramps':('Steep Ramps','Climb and descend progressively steeper ramps, testing traction and body stability.'),
'horizontal_pushes':('Moving Push Recovery','Apply a horizontal force pulse during cruising and check whether speed and heading recover.'),
'standing_pushes':('Standing Push Recovery','Disturb the stationary robot and assess balance and return to a stable stance.'),
'heavy_payload':('Heavy Payload','Carry a fixed load through standing, cruising, hard turns and braking.'),
'sliding_payload':('Sliding Payload','Repeat driving and turning with a load that can slide sideways and shift the centre of mass.'),
'ramp_launches':('Ramp Launches','Drive off a ramp crest and assess airborne motion, landing and recovery.'),
'stationary_drops':('Stationary Drops','Release the robot from height at rest and check its landing and return to standing.'),
'moving_ledge_drops':('Moving Ledge Drops','Drive off a ledge and test the transition from forward motion to landing recovery.'),
'slope_braking':('Slope Braking Stability','Start stationary on the incline with zero velocity command and check position holding and stability.'),
'slope_stop_restart':('Slope Stop and Restart','Drive on an incline, stop and hold position, then restart uphill or downhill.'),
'sudden_traction_loss':('Sudden Traction Loss','Enter a low-friction patch while braking or turning. Check survival separately from completing the requested manoeuvre.'),
'cross_slope':('Cross-Slope Traverse','Traverse a side slope, turn and hold while maintaining lateral stability.'),
'diagonal_ditch':('Diagonal Ditch Crossing','Cross a ditch diagonally so the wheels lose and regain support at different times.'),
'rolling_log':('Rolling Log','Climb over a loose cylinder that can roll under the robot.'),
'grass_descent':('Grass Descent','Descend a winding grassy surface with rocks, bumps and pits, followed by a steeper terminal section.'),
'grass_uphill':('Grass Uphill','Climb rough grassy terrain with stones, blocks and shallow pits.'),
'muddy_water':('Muddy Water Crossing','Cross a resistant wet basin using an approximate immersion and wheel-drag model.'),
'mixed_terrain_journey':('Mixed-Terrain Journey','Travel continuously through grass, ruts, inclines, a loose log, uneven wheel supports and a slippery descent.'),
'earthquake_rubble':('Earthquake Rubble','Traverse concrete fragments and loose slabs while the rigid foundation undergoes prescribed shaking.'),
'concrete_debris_dunes_large':('Large Concrete Debris Dunes','Cross an extended rubble field with taller concrete mounds, loose slabs and fine surface debris.'),
'concrete_debris_dunes':('Concrete Debris Dunes','Navigate rounded concrete debris mounds with fixed fragments and loose slabs.'),
'single_collapse_pile':('Collapsed Building Debris','Climb across a single broad collapse pile with irregular blocks and loose surface debris.'),
'agricultural_field':('Agricultural Field','Cross furrows and raised ridges, turn at a muddy headland and return.'),
'dense_grass':('Dense Physical Grass','Drive through passive, flexible grass stems that collide with the robot at different vegetation heights.'),
'wind_challenge':('Wind and Vortex','Drive through prescribed crosswind or rotating airflow and assess stability under aerodynamic drag.'),
'wheel_failures':('Wheel Motor Failure','Disable selected wheel motors simultaneously, then test straight driving and hard turns.'),
'mud_ruts':('Mud Rut Escape','Start with wheels in uneven ruts and drive out against wheel damping and soil-resistance approximations.'),
'shingle':('Pebble Terrain','Cross a long rounded-stone bed, then brake and hold after clearing the terrain.'),
'eroded_hillside':('Eroded Hillside','Traverse a side slope interrupted by drainage cuts and washed-out wheel supports.'),
'stairs_avalanche':('Broken Stairs and Avalanche','Cross uneven broken stairs or a gravity-driven release of coarse debris.'),
'twisted_ramp':('Twisted Ramp','Climb a ramp whose sideways tilt increases along the route.'),
'split_ramp':('Split Ramp','Cross different left and right ramp grades with the original straight-only constraint enabled.'),
'mountain':('Rocky Mountain','Start at rest directly on a steep mountainside and attempt the route without added stabilisation.'),
'railway':('Railway Crossing','Cross five diagonal rails, dense ballast and the smooth inter-track dip, then stop.'),
'robot_football':('Robot Football','Drive over uneven grass and attempt to push a large ball into the goal.'),
'blast_hazard_field':('Blast Hazard Field','Traverse stylised radial force pulses. This is an illustrative disturbance model.'),
'fun_coaster':('Vertical Loop Stunt','Attempt a vertical loop with the original rigid-leg constraints and initial velocity. This is a constrained stunt.')}

def family(job):
 for key in sorted(DESCRIPTIONS,key=len,reverse=True):
  if job==key or job.startswith(key+'_'):return DESCRIPTIONS[key]
 return (job.replace('_',' ').title(),'Run the scenario and assess its native completion and recovery criteria.')
def esc(x):return html.escape(str(x))
def pretty(x):return str(x).replace('_',' ').strip().capitalize()
def params(r):
 n=r['native'];v=dict(n.get('spec') or {});v.update({k:x for k,x in n.items() if not isinstance(x,dict)})
 keys=[('friction','Friction',''),('patch','Patch',''),('maneuver','Manoeuvre',''),('speed_mps','Command','m/s'),('command_mps','Command','m/s'),('command_speed_mps','Command','m/s'),('force_n','Push','N'),('direction_deg','Direction','deg'),('pulse_s','Pulse','s'),('angle_deg','Slope','deg'),('slope_deg','Slope','deg'),('direction','Travel',''),('height_m','Drop','m'),('crest_height_m','Crest','m'),('payload_kg','Payload','kg'),('travel_limit_m','Load travel','m'),('failed_wheels','Disabled wheels',''),('height_cm','Grass height','cm'),('level_deg','Tilt difference','deg'),('terrain','Terrain',''),('air_speed_mps','Air speed','m/s'),('kind','Scenario',''),('trench_depth_below_bed_m','Dip depth','m')]
 out=[];seen=set()
 for k,label,unit in keys:
  x=v.get(k)
  if x is None or label in seen:continue
  seen.add(label)
  if isinstance(x,float):x=f'{x:.3g}'
  if isinstance(x,list):x=', '.join(map(str,x))
  out.append((label,f'{pretty(x) if isinstance(x,str) else x} {unit}'.strip()))
 return out[:8]

def finding(r):
 n=r['native'];status=r['status'];reason=r.get('reason','')
 if status=='SURVIVED' and n.get('stop_sustained') is False:return ('Survived; stop not achieved','The robot stayed upright, but did not demonstrate a sustained stop. The native survival pass does not establish braking success.')
 if status=='SURVIVED' and n.get('turn_complete') is False:return ('Survived; turn incomplete','The robot stayed upright, but the commanded turn was not completed.')
 if r['outcome']=='ERROR':return ('Evaluation error','Execution or artifact generation failed. Inspect the run log before interpreting this case.')
 if status=='STOP_NOT_ACHIEVED':return ('Could not hold position','The route finish was reached, but the robot did not stay below the stopping threshold for the required hold.')
 if 'REDUCED_TURN_SPEED' in status:return ('Turn speed not retained','The robot survived the motor outage and turned, but lost too much forward speed to meet the turning criteria.')
 if 'NOT_RECOVERED' in status or status=='LANDED_NO_RECOVERY':return ('Recovery not confirmed','The robot survived the disturbance or landing, but did not regain the required stable motion within the observation window.')
 if 'LEFT_COURSE' in status:return ('Left the allowed route','Lateral deviation exceeded the scenario boundary before successful completion.')
 if 'FALL' in status or status=='KNOCKED_OVER':
  detail='The monitor recorded loss of body stability before completion.'
  phase=(r.get('location') or {}).get('phase')
  if phase and not phase.isdigit():detail+=' This occurred during '+pretty(phase).lower()+'.'
  return ('Loss of stability',detail+' The initiating mechanical cause is not established by the rollout alone.')
 if status in ('TIMEOUT','INCOMPLETE','STUCK'):return ('Task not completed','The required finish or recovery was not confirmed within the observation window. This is not necessarily a fall.')
 if r['outcome']=='PASS':
  if status=='SURVIVED':return ('Survived the challenge','No fall was detected over the native observation window. This case scores survival, not full command tracking.')
  return ('Completed successfully','The robot met this scenario\'s native completion and recovery criteria.')
 return (pretty(status),reason if reason and 'native' not in reason.lower() else 'The scenario requirements were not fully satisfied. See detailed evidence for the recorded status.')

def document(out,manifest,summary,states,relative):
 rows=summary['cases'];count=summary['counts'];completed=summary['jobs_finished'];total=summary['jobs_total'];core=summary['groups']['core'];coretotal=sum(core.values());passrate=round(core['PASS']/coretotal*100) if coretotal else 0
 def link(path,label):return f'<a href="{esc(relative(path,out))}">{esc(label)}</a>' if path else ''
 families=collections.defaultdict(list)
 for r in rows:families[family(r['job'])[0]].append(r)
 weak=sorted(((sum(x['outcome']=='FAIL' for x in rr),name) for name,rr in families.items()),reverse=True)
 weakest=', '.join(name for number,name in weak[:3] if number) or 'No failures recorded yet'
 fallcount=sum('FALL' in r['status'] or r['status']=='KNOCKED_OVER' for r in rows)
 story=f"{count['PASS']} cases met their native criteria; {count['FAIL']} did not. {fallcount} cases ended with a fall or loss-of-stability status. The largest concentrations of unsuccessful cases are in {weakest}."
 if not summary['complete']:story=f'Evaluation in progress. {completed} of {total} jobs are collected. '+story
 cards=[]
 for r in rows:
  title,description=family(r['job']);headline,analysis=finding(r);labels=params(r);loc=r['location'];t=loc.get('t_s');onset=r['location_source']=='first detected native failure';moment=(f'Observed at {t:.2f} s' if onset else f'Final observation: {t:.2f} s') if isinstance(t,(int,float)) else 'Onset time unavailable'
  chips=''.join(f'<div class="param"><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k,v in labels)
  media=f'<video controls preload="none" poster="{esc(relative(r.get("preview"),out))}" src="{esc(relative(r["video"],out))}"></video>' if r.get('video') else '<div class="no-video">Video unavailable</div>'
  extras=''.join(link(path,label) for path,label in [(r['result'],'Native metrics'),(r.get('evidence'),'Rollout evidence'),(str(Path(r['folder'])/'failure_analysis.json'),'Failure analysis'),(str(Path(r['folder'])/'trajectory.png'),'XY trajectory'),(r['folder'],'All artifacts')])
  cards.append(f'''<article class="case" data-outcome="{esc(r['outcome'])}" data-group="{esc(r['group'])}"><header class="case-head"><div><p class="eyebrow">{esc(r['group'])} evaluation</p><h2>{esc(title)}</h2><p class="description">{esc(description)}</p></div><div class="result {esc(r['outcome'])}"><span>Native result</span><strong>{esc(pretty(r['status']))}</strong><small>{esc(moment)}</small></div></header><dl class="params">{chips}</dl><div class="case-body"><div class="media">{media}</div><aside class="analysis"><p class="eyebrow">What happened</p><h3>{esc(headline)}</h3><p>{esc(analysis)}</p><p class="context">{esc(r['note']) if r['group']!='core' else 'Interpret this result against the scenario criteria, not as a general capability score.'}</p></aside></div><details class="artifacts"><summary>Evidence and run details</summary><div class="artifact-links">{extras}</div><p class="muted">Run: {esc(r['id'])}<br>Location source: {esc(r['location_source'])}. Position: {esc(str({k:v for k,v in loc.items() if k in ('x_m','y_m','z_m','phase')}))}</p><details><summary>Recorded measurements</summary><pre>{esc(json.dumps(r['native'],indent=2))}</pre></details></details></article>''')
 groups=''.join(f'<div class="group"><strong>{esc(pretty(g))}</strong><span>{values["PASS"]} passed / {sum(values.values())} cases</span></div>' for g,values in summary['groups'].items())
 jobs=''.join(f'<tr><td>{esc(family(s["id"])[0])}</td><td>{esc(s["state"])}</td><td>{link(s.get("log"),"Run log")}</td></tr>' for s in states)
 return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(manifest['name'])} | Evaluation review</title><script>
// Evaluation artifacts change frequently. Ignore Live Server's reload messages
// on this report only, so its injected handler cannot reset video playback.
if(window.WebSocket){{const NativeSocket=window.WebSocket;window.WebSocket=new Proxy(NativeSocket,{{construct(Target,args){{const socket=Reflect.construct(Target,args);if(String(args[0]).split('?')[0].endsWith('/ws')){{socket.addEventListener('message',event=>{{if(event.data==='reload'||event.data==='refreshcss')event.stopImmediatePropagation();}});}}return socket;}}}});}}
</script><style>{CSS}</style></head><body><main><header class="hero"><p class="eyebrow">REGROUS BENCHMARK / MODEL EVALUATION</p><h1>{esc(manifest['name'].replace('_',' '))}<span>Capability review</span></h1><p class="intro">A review of where the robot succeeds, where control breaks down, and what the recorded evidence supports.</p><div class="stats"><div><span>Cases reviewed</span><strong>{len(rows)}</strong></div><div><span>Native passes</span><strong>{count['PASS']}</strong></div><div><span>Unsuccessful cases</span><strong>{count['FAIL']}</strong></div><div><span>Execution errors</span><strong>{count['ERROR']}</strong></div></div><section class="story"><div><p class="eyebrow">The results at a glance</p><h2>Completion and control are different questions.</h2><p>{esc(story)}</p><p class="muted">Some cases score survival only. A survival pass does not imply a successful stop or accurate turn. Constrained and showcase trials are kept separate from core results.</p></div><div class="core-score"><strong>{passrate}%</strong><span>core cases passed<br>{core['PASS']} of {coretotal}</span></div></section><div class="groups">{groups}</div><details class="report-files"><summary>Report files and evaluation provenance</summary><div class="artifact-links"><a href="summary.json">Summary JSON</a><a href="runs.csv">CSV export</a><a href="manifest.json">Manifest</a><a href="report.md">Markdown</a></div><p class="muted">Policy SHA256: {esc(manifest['policy_sha256'])}</p><table><tr><th>Test</th><th>Execution</th><th>Evidence</th></tr>{jobs}</table></details></header><section class="review"><div class="section-title"><div><p class="eyebrow">EXPLORE THE EVIDENCE</p><h2>Test-by-test review</h2></div><p id="visible-count">{len(rows)} cases</p></div><nav><label>Search<input id="q" type="search" placeholder="Test, parameter or finding"></label><label>Outcome<select id="status"><option value="">All outcomes</option><option>PASS</option><option>FAIL</option><option>ERROR</option></select></label><label>Test group<select id="group"><option value="">All groups</option><option value="core">Core</option><option value="showcase">Showcase</option><option value="constrained">Constrained</option></select></label></nav>{''.join(cards)}<p id="empty" hidden>No cases match these filters.</p></section><footer>Simulation evidence, not hardware certification. Recorded contact and pose alone do not establish a mechanical root cause.</footer></main><script>document.addEventListener('play',function(event){{if(event.target.tagName==='VIDEO')document.querySelectorAll('video').forEach(v=>{{if(v!==event.target&&!v.paused)v.pause();}});}},true);function filter(){{let q=document.querySelector('#q').value.toLowerCase(),s=document.querySelector('#status').value,g=document.querySelector('#group').value,n=0;document.querySelectorAll('.case').forEach(a=>{{let show=a.textContent.toLowerCase().includes(q)&&(!s||a.dataset.outcome===s)&&(!g||a.dataset.group===g);a.hidden=!show;if(show)n++}});document.querySelector('#visible-count').textContent=n+' cases';document.querySelector('#empty').hidden=n>0}}document.querySelectorAll('nav input,nav select').forEach(x=>x.addEventListener('input',filter));</script></body></html>'''

CSS='''*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#233044;font:15px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1280px;margin:auto;padding:48px 32px}h1,h2,h3,p{margin-top:0}h1{font-size:46px;line-height:1.12;letter-spacing:-1.6px;margin-bottom:20px}h1 span{display:block;color:#7b8798;font-size:27px;font-weight:400;letter-spacing:-.4px;margin-top:10px}h2{font-size:24px;line-height:1.3;letter-spacing:-.5px}h3{font-size:20px;line-height:1.35}a{color:#2459a5;text-decoration:none}a:hover{text-decoration:underline}.eyebrow{font-size:11px;font-weight:750;letter-spacing:1.8px;text-transform:uppercase;color:#60748b;margin-bottom:12px}.intro{max-width:740px;color:#607085;font-size:18px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:32px 0}.stats>div{background:white;border:1px solid #e0e5ed;border-radius:12px;padding:20px 24px}.stats span{display:block;color:#65758a;font-size:13px}.stats strong{font-size:34px;letter-spacing:-1px}.story{background:#eaf0f8;border:1px solid #d8e2ef;border-radius:14px;display:grid;grid-template-columns:1fr 180px;gap:38px;padding:30px;margin-bottom:20px}.story p{max-width:800px}.core-score{border-left:1px solid #cdd9e8;padding-left:30px;align-self:center}.core-score strong{display:block;font-size:48px;color:#285d94;line-height:1.2}.core-score span{font-size:13px;color:#5b6e84}.muted,.context{color:#718095;font-size:13px}.groups{display:flex;gap:24px;flex-wrap:wrap}.group{display:flex;flex-direction:column;font-size:13px}.group span{color:#718095}.report-files{margin:24px 0 50px;padding:16px 0;border-top:1px solid #dce3eb;border-bottom:1px solid #dce3eb}summary{cursor:pointer;font-size:13px;font-weight:650;color:#466078}.artifact-links{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}.artifact-links a{border:1px solid #d9e2ed;border-radius:6px;background:#fff;padding:7px 12px;font-size:12px}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;border-bottom:1px solid #e1e7ee;padding:8px}.section-title{display:flex;justify-content:space-between;align-items:end}.section-title>p{color:#78879a;font-size:13px}nav{position:sticky;top:0;z-index:2;background:#f4f6f9ed;backdrop-filter:blur(8px);display:grid;grid-template-columns:1fr 180px 180px;gap:14px;padding:16px 0 24px}label{font-size:11px;font-weight:650;color:#60748b}input,select{display:block;width:100%;padding:11px 13px;margin-top:5px;background:#fff;color:#233044;border:1px solid #d8e0eb;border-radius:7px;font:14px system-ui}input:focus,select:focus{outline:2px solid #91b3e1;outline-offset:1px}.case{background:#fff;border:1px solid #dfe5ee;border-radius:14px;margin:0 0 26px;overflow:hidden;box-shadow:0 3px 12px #223c5a04}.case-head{padding:26px 28px 14px;display:grid;grid-template-columns:1fr 220px;gap:30px}.case-head h2{margin-bottom:9px}.case-head .eyebrow{margin-bottom:7px}.description{color:#66768b;max-width:760px;font-size:14px;margin-bottom:0}.result{border-radius:9px;padding:13px 17px;align-self:start;border:1px solid}.result span{display:block;font-size:10px;text-transform:uppercase;letter-spacing:1.1px;opacity:.75}.result strong{display:block;line-height:1.3;font-size:15px;margin:5px 0}.result small{font-size:11px;opacity:.8}.PASS{background:#edf7f2;color:#26664e;border-color:#cfe8da}.FAIL{background:#fff4eb;color:#985c2e;border-color:#f0dcc9}.ERROR{background:#fceef0;color:#a44959;border-color:#edd1d8}.params{display:flex;flex-wrap:wrap;gap:14px 26px;padding:0 28px;margin:12px 0 24px}.param dt{font-size:10px;text-transform:uppercase;letter-spacing:.8px;color:#8491a1}.param dd{margin:3px 0 0;font-size:13px;font-weight:600;color:#40536b}.case-body{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(240px,1fr);gap:28px;padding:0 28px 24px}.media{background:#edf1f6;border-radius:9px;overflow:hidden;align-self:start}video{width:100%;display:block;max-height:470px;background:#18212a}.analysis{border-left:2px solid #e6ecf3;padding-left:22px}.analysis p{font-size:14px;color:#617087}.analysis .eyebrow{font-size:10px;margin-bottom:9px}.analysis .context{font-size:12px;color:#8a96a5}.analysis h3{margin-bottom:12px}.artifacts{border-top:1px solid #edf0f5;background:#fafbfd;padding:14px 28px}pre{max-height:320px;overflow:auto;font-size:12px;white-space:pre-wrap;word-break:break-word}footer{margin:40px 0;color:#8b97a7;font-size:12px}[hidden]{display:none!important}@media(max-width:760px){main{padding:26px 16px}.stats{grid-template-columns:repeat(2,1fr)}.story{grid-template-columns:1fr}.core-score{border-left:0;border-top:1px solid #cdd9e8;padding:20px 0 0}.case-head{grid-template-columns:1fr;padding:22px}.result{width:100%}.case-body{grid-template-columns:1fr;padding:0 22px 20px}.params{padding:0 22px}.analysis{border-left:0;border-top:1px solid #e6ecf3;padding:20px 0 0}nav{grid-template-columns:1fr 1fr}nav label:first-child{grid-column:1/-1}h1{font-size:36px}.artifacts{padding:14px 22px}}'''
