"""Sudden low-traction patches with abrupt braking and hard-turn maneuvers."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

from .steep_ramps import ROOT, XMLS


@dataclass(frozen=True)
class TractionSpec:
    friction: float
    patch: str
    maneuver: str
    speed_mps: float = 4.875
    turn_rate: float = 1.5

    def __post_init__(self):
        if self.friction not in (.15, .05, .02, .01):
            raise ValueError("friction must be 0.15, 0.05, 0.02, or 0.01")
        if self.patch not in ("full", "one_sided"):
            raise ValueError("patch must be full or one_sided")
        if self.maneuver not in ("brake", "left_turn", "right_turn"):
            raise ValueError("maneuver must be brake, left_turn, or right_turn")
        if self.speed_mps <= 0 or abs(self.turn_rate) <= 0:
            raise ValueError("speed and turn rate must be positive")

    @property
    def rid(self):
        return f"mu{self.friction:g}_{self.patch}_{self.maneuver}"


def ensure_scene(spec):
    from scripts._scene_builder import _scene_header, _SCENE_LIGHT

    # Do not leave a high-friction infinite plane below the patch: coplanar
    # overlapping contacts would mask the requested low-friction surface.
    floor = ('<geom name="approach_floor" type="box" pos="-50 0 -.05" size="50 50 .05" friction=".8 .02 .01" priority="1" condim="6"/>'
             '<geom name="runout_floor" type="box" pos="70 0 -.05" size="30 50 .05" friction=".8 .02 .01" priority="1" condim="6"/>')
    # A 40 m x 10 m surface leaves ample low-traction area for turns and stops.
    common = 'type="box" pos="20 %s -.02" size="20 2.5 .02" friction="%g .02 .01" priority="2" condim="6" rgba=".25 .35 .75 1"'
    if spec.patch == "full":
        patches = '<geom name="low_friction_full" ' + (common % ("0", spec.friction)).replace('2.5 .02"', '5 .02"') + '/>'
    else:
        patches = ('<geom name="low_friction_one_side" ' + (common % ("2.5", spec.friction)) + '/>' +
                   '<geom name="normal_friction_other_side" ' + (common % ("-2.5", .8)) + '/>')
    xml = (_scene_header("regrous_traction_" + spec.rid) + "<worldbody>" + _SCENE_LIGHT +
           floor + patches + "</worldbody></mujoco>")
    path = XMLS / f"scene_regrous_traction_{spec.rid}_{hashlib.sha256(xml.encode()).hexdigest()[:10]}.xml"
    if not path.exists():
        path.write_text(xml)
    return path
