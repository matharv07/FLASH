"""Join validation videos and create a contact sheet; no benchmark HTML/report yet."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    out=args.out.resolve()
    summary=json.loads((out/'summary.json').read_text())
    results=summary['results']
    if not results or any(not r.get('video') for r in results):
        raise SystemExit('Every selected case must have a video before building the review')
    sheet=Image.new('RGB',(640,240*((len(results)+1)//2)),(15,23,32))
    draw=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    chapters=[];frame_count=0
    with imageio.get_writer(out/'steep_ramps_review.mp4',fps=25,macro_block_size=1,codec='libx264',quality=7) as writer:
        for index,result in enumerate(results):
            spec=result['spec'];rid=f"ramp_{spec['angle_deg']:g}deg_{spec['direction']}_s{spec['seed']}"
            directory=out/'runs'/rid
            chapters.append(dict(case=rid,start_s=frame_count/25,status=result['status']))
            reader=imageio.get_reader(directory/'video.mp4')
            try:
                for frame in reader:
                    writer.append_data(frame);frame_count+=1
            finally:reader.close()
            with Image.open(directory/'preview.png') as preview:
                tile=preview.convert('RGB').resize((320,184))
            x,y=(index%2)*320,(index//2)*240
            sheet.paste(tile,(x,y))
            draw.text((x+5,y+188),f"{spec['angle_deg']:g} deg {spec['direction']} | {result['status']}",font=font,fill='white')
            progress=result.get('max_slope_progress_fraction')
            if progress is not None:draw.text((x+5,y+211),f"X-span reached: {progress:.1%} (not success)",font=font,fill='white')
    sheet.save(out/'steep_ramps_contact_sheet.png')
    with (out/'video_chapters.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['case','start_s','status']);writer.writeheader();writer.writerows(chapters)
    print(f"Review: {out/'steep_ramps_review.mp4'} ({frame_count/25:.2f} s)")


if __name__=='__main__':main()
