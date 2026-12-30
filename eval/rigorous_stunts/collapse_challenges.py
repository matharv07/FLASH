"""Broken staircase and gravity-driven coarse sand/debris avalanche."""
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from .steep_ramps import XMLS

@dataclass(frozen=True)
class ChallengeSpec:
 kind:str='broken_staircase'
 seed:int=61
 speed_mps:float=3.25
 duration_s:float=15.

def ensure_scene(s):
 from scripts._scene_builder import _scene_header,_SCENE_LIGHT
 rng=np.random.default_rng(s.seed)
 xml=_scene_header(s.kind)+'<worldbody>'+_SCENE_LIGHT+'<geom name="floor" type="plane" size="40 30 .1" friction=".8 .02 .002" rgba=".48 .44 .34 1"/>'
 if s.kind=='broken_staircase':
  # 8 broad steps, 10 cm nominal rise; missing corners expose lower foundation.
  for i in range(16):
   x=1.+i*.75;h=(i+1)*.10
   # Foundation prevents a missing corner from becoming an infinite hole.
   xml+=f'<geom name="step_foundation_{i}" type="box" pos="{x+.375} 0 {max(.01,h-.08)/2}" size=".375 1.5 {max(.01,h-.08)/2}" rgba=".36 .35 .32 1"/>'
   for lane in range(3):
    y=(lane-1)*1.;top=h+float(rng.uniform(-.015,.015));length=.75
    # Alternating broken outer corners; narrow center notches every third step.
    if (i%2==0 and lane==0) or (i%2==1 and lane==2):length=.48
    if lane==1 and i in (2,5):length=.60
    xml+=f'<geom name="step_{i}_{lane}" type="box" pos="{x+length/2} {y} {top/2}" size="{length/2} .485 {top/2}" friction=".85 .02 .003" rgba=".58 .56 .51 1"/>'
  xml+='<geom name="summit" type="box" pos="16 0 .8" size="3 1.5 .8" friction=".85 .02 .003" rgba=".55 .53 .48 1"/>'
  # Low scattered chips, not tall barriers across each riser.
  for i in range(40):
   x=float(rng.uniform(1.1,6.8));y=float(rng.uniform(-1.3,1.3));step=min(7,int((x-1)/.75));z=(step+1)*.1
   xml+=f'<geom name="chip_{i}" type="ellipsoid" pos="{x} {y} {z}" size=".065 .045 .025" rgba=".42 .40 .36 1" friction=".8 .02 .002"/>'
 elif s.kind=='sand_avalanche':
  # Side chute descends toward y=0. Gravity, not an applied blast, moves grains.
  angle=math.radians(25);length=6.;mid_y=-4.;half=.10;center_z=.10+3*math.tan(angle)-half
  xml+=f'<geom name="sand_chute" type="box" pos="6 {mid_y} {center_z}" euler="{-angle} 0 0" size="2.8 {length/(2*math.cos(angle))} {half}" friction=".35 .005 .001" rgba=".56 .43 .23 1"/>'
  xml+='<body name="release_gate" mocap="true" pos="6 -1.35 .75"><geom name="gate_geom" type="box" size="3 .06 .75" friction=".2 .005 .001" rgba=".34 .31 .25 1"/></body>'
  for side in (-1,1):xml+=f'<geom name="chute_wall_{side}" type="box" pos="{6+side*2.85} -4 1.2" size=".06 3.2 1.2" rgba=".4 .36 .28 1"/>'
  for i,x in enumerate(np.linspace(3.8,8.2,10)):
   for j,y in enumerate(np.linspace(-5.4,-2.2,7)):
    radius=float(rng.uniform(.07,.11));z=.10+(-y-1)*math.tan(angle)+radius+.03
    mass=1400*(4*math.pi*radius**3/3) # coarse grains; density recorded, not true sand grain scale
    xml+=f'<body name="grain_{i}_{j}" pos="{x} {y} {z}"><freejoint/><geom name="grain_geom_{i}_{j}" type="sphere" size="{radius}" mass="{mass}" friction=".35 .004 .001" solref=".008 1" rgba="{rng.uniform(.55,.70)} {rng.uniform(.40,.53)} .25 1"/></body>'
 else:raise ValueError('Unknown challenge')
 xml+='</worldbody></mujoco>';p=XMLS/f'scene_{s.kind}.xml';p.write_text(xml);return p
