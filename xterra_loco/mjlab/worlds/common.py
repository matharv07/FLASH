"""Shared, physically relevant football-field terrain construction helpers."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainGeneratorCfg,
    TerrainOutput,
)


COURSE_DARK = (0.17, 0.22, 0.16, 1.0)
COURSE_STONE = (0.34, 0.33, 0.29, 1.0)
COURSE_GREEN = (0.20, 0.31, 0.16, 1.0)
COURSE_ORANGE = (0.38, 0.25, 0.15, 1.0)
COURSE_GOLD = (0.44, 0.36, 0.20, 1.0)
COURSE_CYAN = (0.22, 0.31, 0.33, 1.0)
COURSE_PURPLE = (0.29, 0.25, 0.21, 1.0)


@dataclass(frozen=True)
class WorldParams:
    variant: str = "Easy"
    strip_length_m: float = 100.0
    strip_width_m: float = 8.0
    episode_length_s: float = 35.0
    horizontal_scale_m: float = 0.2
    terrain_columns: int = 1


@dataclass(kw_only=True)
class FlatStripTerrainCfg(SubTerrainCfg):
    friction: tuple[float, float, float] | None = None
    priority: int = 0
    color: tuple[float, float, float, float] = (0.27, 0.34, 0.20, 1.0)

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del difficulty, rng
        return flat_output(spec, sx=float(self.size[0]), sy=float(self.size[1]), color=self.color,
                           friction=self.friction, priority=self.priority)


def strip_generator(name: str, terrain: SubTerrainCfg, p: WorldParams) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        seed=42, size=(p.strip_length_m + 2.0, p.strip_width_m), border_width=0.0,
        num_rows=1, num_cols=max(1, p.terrain_columns), curriculum=False,
        difficulty_range=(0.0, 0.0), color_scheme="height", sub_terrains={name: terrain},
    )


def flat_output(spec: mujoco.MjSpec, *, sx: float, sy: float,
                color: tuple[float, float, float, float] = (0.27, 0.34, 0.20, 1.0),
                friction: tuple[float, float, float] | None = None, priority: int = 0) -> TerrainOutput:
    body = spec.body("terrain")
    geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2, sy / 2, 0.5),
                         pos=(sx / 2, sy / 2, -0.5), friction=friction, priority=priority,
                         condim=3, rgba=color)
    return TerrainOutput(origin=np.array([1.0, sy / 2, 0.0]), geometries=[TerrainGeometry(geom=geom, color=color)])


def add_box(spec: mujoco.MjSpec, *, name: str, center: tuple[float, float, float],
            half_size: tuple[float, float, float], angle_z: float = 0.0,
            color: tuple[float, float, float, float] = (0.4, 0.36, 0.28, 1.0),
            friction: tuple[float, float, float] | None = None, priority: int = 0,
            collidable: bool = True) -> TerrainGeometry:
    geom = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size,
        pos=center, euler=(0, 0, angle_z), friction=friction, priority=priority, condim=3,
        contype=1 if collidable else 0, conaffinity=1 if collidable else 0, rgba=color)
    return TerrainGeometry(geom=geom, color=color)


def add_course_floor(spec: mujoco.MjSpec, *, sx: float, sy: float,
                     color: tuple[float, float, float, float] = COURSE_DARK,
                     friction: tuple[float, float, float] | None = None,
                     priority: int = 0) -> TerrainGeometry:
    return add_box(spec, name="field_surface", center=(sx / 2, sy / 2, -0.5),
                   half_size=(sx / 2, sy / 2, 0.5), color=color, friction=friction, priority=priority)


def add_sphere(spec: mujoco.MjSpec, *, center: tuple[float, float, float], radius: float,
               color: tuple[float, float, float, float] = COURSE_STONE,
               friction: tuple[float, float, float] | None = None,
               collidable: bool = True) -> TerrainGeometry:
    geom = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius,),
        pos=center, friction=friction, condim=3, contype=1 if collidable else 0,
        conaffinity=1 if collidable else 0, rgba=color)
    return TerrainGeometry(geom=geom, color=color)


def apply_command_profile(cfg, *, variant: str,
    easy: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    hard: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    standing_fraction: float = 0.08) -> None:
    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (
        hard if variant.lower() == "hard" and hard is not None else easy)
    cmd.ranges.heading = None
    cmd.heading_command = False
    cmd.rel_heading_envs = cmd.rel_world_envs = cmd.rel_forward_envs = 0.0
    cmd.rel_standing_envs = standing_fraction
    cmd.forward_no_heading = True
    cmd.resampling_time_range = (2.0, 4.0)


def terrain_output(origin: tuple[float, float, float], geoms: list[TerrainGeometry]) -> TerrainOutput:
    return TerrainOutput(origin=np.asarray(origin, dtype=np.float64), geometries=geoms)


@dataclass(kw_only=True)
class FieldSurfaceCfg(SubTerrainCfg):
    """Deterministic terrain recipe; all geometry stays within a 100 m field strip."""
    kind: str = "turf"
    hard: bool = False

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del difficulty
        sx, sy = map(float, self.size)
        body = spec.body("terrain")
        turf = (0.24, 0.34, 0.18, 1.0)
        soil = (0.28, 0.22, 0.14, 1.0)
        sand = (0.53, 0.43, 0.29, 1.0)
        gravel = (0.38, 0.37, 0.32, 1.0)
        wetmud = (0.20, 0.17, 0.13, 1.0)
        water = (0.24, 0.34, 0.37, 0.82)
        friction = {"turf": (0.85, 0.02, 0.01), "wet": (0.48, 0.02, 0.01),
                    "mud": (0.32, 0.02, 0.01), "sand": (0.62, 0.02, 0.01),
                    "gravel": (0.58, 0.02, 0.01), "seams": (0.72, 0.02, 0.01),
                    "goal": (0.54, 0.02, 0.01), "drainage": (0.78, 0.02, 0.01)}
        mu = friction.get(self.kind, friction["turf"])
        geoms: list[TerrainGeometry] = [add_course_floor(spec, sx=sx, sy=sy, color=turf, friction=mu, priority=2)]

        # All dirt/grass patches are ground-level material transitions; rocks and turf lips are low.
        if self.kind == "turf":
            # Shallow divots and raised sod clods distributed across the running lanes.
            n = 34 if self.hard else 16
            for i in range(n):
                x = float(rng.uniform(3, sx - 2)); y = float(rng.uniform(0.55, sy - 0.55))
                rx = float(rng.uniform(0.16, 0.34)); ry = float(rng.uniform(0.16, 0.42))
                depth = float(rng.uniform(0.025, 0.045 if self.hard else 0.035))
                # Visual bare-soil bowl at the same ground height, plus adjacent low clod.
                geoms.append(add_box(spec, name="turf_divot", center=(x,y,0.001),
                    half_size=(rx,ry,0.001), color=soil, friction=(0.72,0.02,0.01), priority=3,
                    collidable=False))
                if i % 2 == 0:
                    h = float(rng.uniform(0.025, 0.045 if self.hard else 0.035))
                    geoms.append(add_box(spec, name="sod_lip", center=(x+rx+0.04,y,h/2),
                        half_size=(0.08,ry,h/2), color=turf, friction=mu, priority=3))
        elif self.kind in {"wet", "mud"}:
            # A sparse physical undulating profile avoids overlapping box contacts.
            # Mud ruts are recessed strips with low friction and 4–8 cm depth.
            if self.kind == "mud":
                geoms.append(add_box(spec,name="rut_left",center=(sx/2,sy/2-0.78,-0.03),
                    half_size=(sx/2,0.13,0.03),color=wetmud,friction=(0.28,0.02,0.01),priority=3))
                geoms.append(add_box(spec,name="rut_right",center=(sx/2,sy/2+0.78,-0.03),
                    half_size=(sx/2,0.13,0.03),color=wetmud,friction=(0.28,0.02,0.01),priority=3))
            # Shallow puddle basins 4–8 cm with translucent water surface.
            puddles = 22 if self.hard else 12
            for i in range(puddles):
                x=float(rng.uniform(4,sx-3)); y=float(rng.uniform(0.5,sy-0.5))
                rx=float(rng.uniform(0.45,0.95)); ry=float(rng.uniform(0.35,0.78))
                d=float(rng.uniform(0.04,0.08))
                # Basin floor is a low patch; noncolliding water plane shows the 4–8 cm fill depth.
                # The pooled-water region has a shallow recessed bottom and low-friction cap.
                geoms.append(add_box(spec,name="puddle_basin",center=(x,y,-d/2),
                    half_size=(rx,ry,d/2),color=wetmud,friction=(0.25,0.02,0.01),priority=3))
                water_geom=body.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    size=(rx*0.9,ry*0.9,0.004),pos=(x,y,0.001),contype=0,conaffinity=0,rgba=water)
                geoms.append(TerrainGeometry(geom=water_geom,color=water))
        elif self.kind in {"sand", "mixed", "seams", "goal", "drainage"}:
            # Natural material patches: recessed bare soil/sand and subtle sod seams.
            count = {"sand":18,"mixed":24,"seams":30,"goal":26,"drainage":12}[self.kind]
            for i in range(count):
                x=float(rng.uniform(4,sx-3)); y=float(rng.uniform(0.4,sy-0.4))
                rx=float(rng.uniform(0.45,1.35)); ry=float(rng.uniform(0.35,1.0))
                if self.kind=="sand": color,mu_patch=sand,(0.56,0.02,0.01)
                elif self.kind=="mixed" and i%2: color,mu_patch=gravel,(0.54,0.02,0.01)
                elif self.kind=="goal" and i%3: color,mu_patch=soil,(0.48,0.02,0.01)
                elif self.kind=="drainage": color,mu_patch=soil,(0.68,0.02,0.01)
                else: color,mu_patch=soil,(0.65,0.02,0.01)
                geoms.append(add_box(spec,name="field_material_patch",center=(x,y,0.001),
                    half_size=(rx,ry,0.001),color=color,friction=mu_patch,priority=3,collidable=False))
                if self.kind in {"sand","mixed"}:
                    # Buried stone shoulders, only 2–5 cm protruding above the surface.
                    for _ in range(2 if not self.hard else 4):
                        sxr=float(rng.uniform(0.11,0.25)); h=float(rng.uniform(0.02,0.05))
                        xx=float(rng.uniform(x-rx*0.7,x+rx*0.7)); yy=float(rng.uniform(y-ry*0.7,y+ry*0.7))
                        geoms.append(add_sphere(spec,center=(xx,yy,h-sxr*0.55),radius=sxr,
                            color=gravel,friction=(0.62,0.02,0.01)))
            if self.kind=="goal":
                # Worn goalmouth: dense shallow depressions and low turf lips, not tall obstacles.
                for i in range(28 if self.hard else 14):
                    x=float(rng.uniform(5, min(30,sx-2))); y=float(rng.uniform(0.7,sy-0.7))
                    h=float(rng.uniform(0.025,0.06 if self.hard else 0.04))
                    geoms.append(add_box(spec,name="goalmouth_turf_clod",center=(x,y,h/2),
                        half_size=(float(rng.uniform(.10,.24)),float(rng.uniform(.12,.32)),h/2),
                        color=soil,friction=(0.48,0.02,0.01),priority=3))
            if self.kind=="drainage":
                # Gentle 2–4 degree field crossfall combined with shallow drainage grooves.
                angle=np.deg2rad(2.0 if not self.hard else 4.0)
                base=body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,size=(sx/2,sy/(2*np.cos(angle)),0.5),
                    pos=(sx/2,sy/2,0),euler=(angle,0,0),friction=mu,priority=2,condim=3,rgba=turf)
                geoms=[TerrainGeometry(geom=base,color=turf)]
                groove_n=6 if self.hard else 3
                for i in range(groove_n):
                    y=0.8+i*(sy-1.6)/max(1,groove_n-1)
                    geoms.append(add_box(spec,name="shallow_drain_groove",center=(sx/2,y,0),
                        half_size=(sx/2,0.045,0.012),angle_z=0,color=soil,friction=(0.58,0.02,0.01)))
        return TerrainOutput(origin=np.array([1.0,sy/2,0.0]),geometries=geoms)


def field_terrain_cfg(p: WorldParams, kind: str) -> FieldSurfaceCfg:
    return FieldSurfaceCfg(proportion=1.0, kind=kind, hard=p.variant.lower()=="hard")
