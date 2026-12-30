#!/usr/bin/env python3
"""Generate the extra DHAV-1W terrains of the "tough" stress preset into RoboGauge/resources/terrains/dhav1w/.

  python robogauge_eval/make_tough_terrains.py

Scene geometry only: no robot file, policy file or simulator setting is touched. Ten levels each:
  uneven_hard   the competition "uneven" builder (scripts/_scene_builder.py, same seed and layout as the standard
                ladder) with taller bumps, 6 to 24 cm (standard: 1 to 10 cm, which every tested policy passes)
  stairs_down   start on a platform, go down 12 steps (20 cm treads); same step heights as the climbing ladder
  slope_up      a 2 m long ramp, 4 to 31 degrees, onto a platform
  slope_down    start on the platform and drive down the same ramp
The level targets and start heights are in terrain_levels_config.py; the numbers below are the single source for both
(robogauge_eval/tests/test_tough_preset.py checks that they agree).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "RoboGauge/resources/terrains/dhav1w"
UNEVEN_HARD_M = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24]
STEP_M = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]       # the climbing ladder's rise per level
SLOPE_DEG = [4, 7, 10, 13, 16, 19, 22, 25, 28, 31]
N_STEPS, TREAD = 12, 0.20
EDGE_X = 1.0            # where the first step / the ramp starts
RAMP_RUN = 2.0          # horizontal length of the ramp
HALF_WIDTH = 1.0

HEAD = """<mujoco model="{name}">
  <statistic center="0 0 0.2" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="stair" rgba="0.45 0.45 0.5 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="1" conaffinity="1"/>
"""
TAIL = "  </worldbody>\n</mujoco>\n"


def box(name: str, x0: float, x1: float, top: float) -> str:
    """A solid block from the floor up to `top`, covering x0..x1."""
    return (f'    <geom name="{name}" type="box" material="stair" contype="1" conaffinity="1"\n'
            f'          size="{(x1 - x0) / 2:.4f} {HALF_WIDTH:.4f} {top / 2:.4f}" '
            f'pos="{(x0 + x1) / 2:.4f} 0 {top / 2:.4f}"/>\n')


def ramp(name: str, x0: float, z0: float, x1: float, z1: float, thickness: float = 0.10) -> str:
    """A tilted slab whose top surface runs from (x0, z0) to (x1, z1)."""
    angle = math.atan2(z1 - z0, x1 - x0)
    length = math.hypot(x1 - x0, z1 - z0)
    half = thickness / 2
    cx = (x0 + x1) / 2 + half * math.sin(angle)       # centre = middle of the surface moved down along its normal
    cz = (z0 + z1) / 2 - half * math.cos(angle)
    # rotation about +y by -angle raises the +x end for a positive angle; written as a quaternion (no angle units)
    qw, qy = math.cos(-angle / 2), math.sin(-angle / 2)
    return (f'    <geom name="{name}" type="box" material="stair" contype="1" conaffinity="1"\n'
            f'          size="{length / 2:.4f} {HALF_WIDTH:.4f} {half:.4f}" pos="{cx:.4f} 0 {cz:.4f}" '
            f'quat="{qw:.6f} 0 {qy:.6f} 0"/>\n')


def stairs_down(step: float) -> str:
    top = N_STEPS * step
    geoms = box("start_platform", -1.0, EDGE_X, top)
    for k in range(1, N_STEPS):                       # the 12th drop is the floor itself
        geoms += box(f"stair_{k}", EDGE_X + (k - 1) * TREAD, EDGE_X + k * TREAD, top - k * step)
    return HEAD.format(name=f"dhav1w_stairs_down_{step * 100:g}cm") + geoms + TAIL


def slope_top(degrees: float) -> float:
    return RAMP_RUN * math.tan(math.radians(degrees))


def slope_up(degrees: float) -> str:
    top = slope_top(degrees)
    geoms = ramp("ramp", EDGE_X, 0.0, EDGE_X + RAMP_RUN, top)
    geoms += box("top_platform", EDGE_X + RAMP_RUN, EDGE_X + RAMP_RUN + 3.0, top)
    return HEAD.format(name=f"dhav1w_slope_up_{degrees}deg") + geoms + TAIL


def slope_down(degrees: float) -> str:
    top = slope_top(degrees)
    geoms = box("start_platform", -1.0, EDGE_X, top)
    geoms += ramp("ramp", EDGE_X, top, EDGE_X + RAMP_RUN, 0.0)
    return HEAD.format(name=f"dhav1w_slope_down_{degrees}deg") + geoms + TAIL


def uneven_hard(height: float) -> str:
    sys.path.insert(0, str(REPO / "scripts"))
    import _scene_builder as scenes
    xml = scenes.build_uneven_scene(noise_height=height, half_extent=20.0, seed=0)
    xml, n = __import__("re").subn(r'\s*<include file="[^"]*"\s*/>', "", xml, count=1)
    if n != 1:
        raise RuntimeError("expected exactly one robot <include> in the competition scene")
    return xml


def main() -> None:
    sets = {"uneven_hard": [uneven_hard(h) for h in UNEVEN_HARD_M], "stairs_down": [stairs_down(h) for h in STEP_M],
            "slope_up": [slope_up(d) for d in SLOPE_DEG], "slope_down": [slope_down(d) for d in SLOPE_DEG]}
    for folder, xmls in sets.items():
        (OUT / folder).mkdir(parents=True, exist_ok=True)
        for level, xml in enumerate(xmls, 1):
            (OUT / folder / f"{folder}_{level}.xml").write_text(xml)
        print(f"wrote {len(xmls)} files in {OUT / folder}")


if __name__ == "__main__":
    main()
