#!/usr/bin/env python3
"""Unified 1/2/3/4-wheel failure suite, including hard left/right turns by default."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from RegrousBenchmark.wheel_failure import WheelFailureSpec
GROUPS={1:('FL',),2:('FL','RR'),3:('FL','FR','RL'),4:('FL','FR','RL','RR')}


def review(out,results):
    import imageio.v2 as io
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    sheet=Image.new('RGB',(320*len(results),240),(15,23,32));draw=ImageDraw.Draw(sheet)
    chapters=[];frames=0
    name='wheel_failure_turning_review.mp4' if any(r.get('maneuver')=='hard_turns' for r in results) else 'wheel_groups_review.mp4'
    with io.get_writer(out/name,fps=25,macro_block_size=1,codec='libx264',quality=7) as writer:
        for i,result in enumerate(results):
            path=out/result['video_relative']
            chapters.append(dict(wheels='+'.join(result['failed_wheels']),start_s=frames/25,status=result['status']))
            reader=io.get_reader(path)
            try:
                for frame in reader:writer.append_data(frame);frames+=1
            finally:reader.close()
            with Image.open(path.parent/'preview.png') as picture:sheet.paste(picture.convert('RGB').resize((320,184)),(320*i,0))
            draw.text((320*i+5,188),' + '.join(result['failed_wheels']),font=font,fill='white')
            draw.text((320*i+5,211),result['status'],font=font,fill='white')
    sheet.save(out/'wheel_groups_contact_sheet.png')
    with (out/'video_chapters.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['wheels','start_s','status']);w.writeheader();w.writerows(chapters)
    print('Review:',out/name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path,required=True);parser.add_argument('--deploy',type=Path)
    parser.add_argument('--counts',type=int,choices=[1,2,3,4],nargs='+',default=[1,2,3,4])
    parser.add_argument('--maneuver',choices=['straight','hard_turns'],default='hard_turns')
    parser.add_argument('--turn-rate',type=float,default=1.5)
    parser.add_argument('--speed',type=float,default=6.5);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--out',type=Path,default=ROOT/'reports/RegrousBenchmark/multi_wheel_failure')
    parser.add_argument('--force',action='store_true');parser.add_argument('--no-video',action='store_true')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    results=[]
    for count in dict.fromkeys(args.counts):
        wheels=GROUPS[count];group=out/f'{count}_wheels';group.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(ROOT/'RegrousBenchmark/run_wheel_failure.py'),'--submission',str(args.submission.resolve()),
            '--wheels',*wheels,'--speed',str(args.speed),'--seed',str(args.seed),'--out',str(group),
            '--maneuver',args.maneuver,'--turn-rate',str(args.turn_rate)]
        if args.deploy:cmd+=['--deploy',str(args.deploy.resolve())]
        if args.force:cmd+=['--force']
        if args.no_video:cmd+=['--no-video']
        (group/'command.json').write_text(json.dumps(cmd,indent=2))
        print(f'Testing {count} simultaneous failures: {"+".join(wheels)}',flush=True)
        with (group/'launcher.log').open('w') as log:
            try:rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:rc=-9
        if rc or not (group/'summary.json').exists():
            result=dict(status='ERROR',valid=False,failed_wheels=list(wheels),failure_count=count,
                        error=(group/'launcher.log').read_text(errors='replace')[-2000:])
        else:
            result=json.loads((group/'summary.json').read_text())['results'][0]
            rid=WheelFailureSpec(**result['spec']).rid
            result['video_relative']=f'{count}_wheels/runs/{rid}/video.mp4' if result.get('video') else None
        results.append(result);print(result['status'],flush=True)
        (out/'summary.json').write_text(json.dumps(dict(test='wheel_failure_suite',maneuver=args.maneuver,results=results),indent=2))
    lines=['# Unified wheel failure and turning validation','',
        'One case per selected count; the full suite includes FL, diagonal-pair, three-wheel and all-wheel cases.',
        'All selected motors lose powered torque on the same simulation step and remain off.','',
        '| Failed wheels | Result | Final-second speed | Left yaw ratio | Right yaw ratio | Turn speed L / R | Video |',
        '|---|---|---|---|---|---|---|']
    for result in results:
        fmt=lambda x:'--' if x is None else f'{x:.2f}'
        link=f"[video]({result['video_relative']})" if result.get('video_relative') else '--'
        turns=result.get('turning_metrics',{})
        left=turns.get('hard_left',{}).get('yaw_ratio');right=turns.get('hard_right',{}).get('yaw_ratio')
        speed_left=turns.get('hard_left',{}).get('mean_forward_mps');speed_right=turns.get('hard_right',{}).get('mean_forward_mps')
        lines.append(f"| {' + '.join(result['failed_wheels'])} | {result['status']} | "
            f"{fmt(result.get('mean_forward_final_second_mps'))} m/s | {fmt(left)} | {fmt(right)} | "
            f"{fmt(speed_left)} / {fmt(speed_right)} m/s | {link} |")
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    if not args.no_video and all(r.get('video_relative') for r in results):review(out,results)
    print('Results:',out,flush=True)
    if any(not r['valid'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
