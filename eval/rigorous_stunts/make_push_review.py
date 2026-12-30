"""Real-time event clips plus explicitly labelled quarter-speed pulse replays."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path)
    args=parser.parse_args();out=args.out.resolve()
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    try:font=ImageFont.truetype('arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    summary=json.loads((out/'summary.json').read_text());results=summary['results']
    kind=summary['test']
    if not results or any(not r.get('video') for r in results):raise SystemExit('Missing case videos')
    sheet=Image.new('RGB',(960,240*((len(results)+2)//3)),(15,23,32));draw=ImageDraw.Draw(sheet)
    frames_out=0;chapters=[]
    with imageio.get_writer(out/f'{kind}_review.mp4',fps=25,macro_block_size=1,codec='libx264',quality=7) as writer:
        for index,r in enumerate(results):
            s=r['spec'];prefix='standing_push' if s.get('motion')=='standing' else 'push'
            rid=f"{prefix}_{s['force_n']:g}N_{s['direction_deg']:g}deg_s{s['seed']}"
            directory=out/'runs'/rid;start=r.get('push_start_s')
            chapters.append(dict(case=rid,start_s=frames_out/25,status=r['status']))
            begin=0 if start is None else max(0,start-.8)
            reader=imageio.get_reader(directory/'video.mp4');replay=[]
            try:
                for i,frame in enumerate(reader):
                    t=i/25
                    if t>=begin:
                        writer.append_data(frame);frames_out+=1
                    if start is not None and start-.12<=t<=start+s['pulse_s']+.16:
                        replay.append(frame)
            finally:reader.close()
            # The event clip is real time. Only this explicitly marked replay is slowed.
            for frame in replay:
                picture=Image.fromarray(frame);d=ImageDraw.Draw(picture)
                d.rectangle((0,342,640,368),fill=(100,25,15))
                d.text((10,346),'0.25x FORCE-PULSE REPLAY | original simulation time shown above',font=font,fill='white')
                for _ in range(4):writer.append_data(np.asarray(picture));frames_out+=1
            with Image.open(directory/'preview.png') as preview:tile=preview.convert('RGB').resize((320,184))
            x,y=(index%3)*320,(index//3)*240;sheet.paste(tile,(x,y))
            impulse=r.get('actual_impulse_magnitude_ns')
            title=f"{s['force_n']:g} N / {s['direction_deg']:g} deg"
            if impulse is not None:title+=f" | {impulse:.1f} N s"
            draw.text((x+5,y+188),title,font=font,fill='white')
            draw.text((x+5,y+211),r['status'],font=font,fill='white')
    sheet.save(out/f'{kind}_contact_sheet.png')
    with (out/'video_chapters.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case','start_s','status']);w.writeheader();w.writerows(chapters)
    print(f"Review: {out/f'{kind}_review.mp4'} ({frames_out/25:.2f} s)")


if __name__=='__main__':main()
