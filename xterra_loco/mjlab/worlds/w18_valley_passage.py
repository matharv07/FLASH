"""W18: Dirt valley passage with winding path, uneven surface, raised sides."""

from __future__ import annotations

from dataclasses import dataclass
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from .common import WorldParams, apply_command_profile


@dataclass(frozen=True)
class ValleyParams(WorldParams):
    strip_width_m: float = 200.0
    valley_depth_m: float = .35


EASY = ValleyParams(variant="Easy", valley_depth_m=.30)
HARD = ValleyParams(variant="Hard", valley_depth_m=.40)


def _height_file(values: np.ndarray, zmax: float, hard: bool) -> Path:
    folder = Path(tempfile.gettempdir()) / "xterra_valley_passage"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"w18_{'hard' if hard else 'easy'}.png"
    pixels = np.uint8(np.clip(values / zmax, 0, 1) * 255)
    Image.fromarray(pixels, mode="L").save(path)
    return path


def _noise(rng: np.random.Generator, shape: tuple[int, int], passes: int = 3) -> np.ndarray:
    field = rng.normal(size=shape)
    for _ in range(passes):
        field = (field + np.roll(field, 1, 0) + np.roll(field, -1, 0)
                 + np.roll(field, 1, 1) + np.roll(field, -1, 1)) / 5
    field -= field.min()
    return field / max(float(field.max()), 1e-8)


@dataclass(kw_only=True)
class ValleyPassageCfg(SubTerrainCfg):
    valley_depth: float = .35
    hard: bool = False

    def function(self, difficulty: float, spec: mujoco.MjSpec,
                 rng: np.random.Generator) -> TerrainOutput:
        del difficulty
        sx, sy = map(float, self.size)
        body = spec.body("terrain")
        dirt_color = (.35, .28, .20, 1)
        geoms = []
        
        # Create valley passage heightfield
        nx, ny = int(round(sx / 0.08)) + 1, int(round(sy / 0.08)) + 1
        x = np.linspace(0, sx, nx, dtype=np.float32)[None, :]
        y = np.linspace(0, sy, ny, dtype=np.float32)[:, None]
        
        local = np.random.default_rng(1800 + (100 if self.hard else 0))
        
        # Winding passage center line (sinuous path)
        passage_center = sy / 2 + 8.0 * np.sin(2 * np.pi * x / 25.0) + 4.0 * np.sin(2 * np.pi * x / 12.0)
        
        # Passage width (wider for easy, narrower for hard)
        passage_width = 12.0 if not self.hard else 9.0
        
        # Distance from passage center
        dist_from_center = np.abs(y - passage_center)
        
        # Valley profile: flat bottom passage, raised sides
        # Bottom of passage at reference level (0)
        # Sides rise to valley_depth over transition zone
        transition_width = passage_width / 2
        
        # Smooth transition from flat passage to raised sides
        elevation = np.where(
            dist_from_center < transition_width,
            0,  # Flat passage bottom
            self.valley_depth * np.minimum(
                (dist_from_center - transition_width) / (passage_width / 1.5), 
                1.0
            )
        )
        
        # Add uneven surface texture to passage floor
        noise = _noise(local, (ny, nx), passes=4)
        passage_roughness = .025 * noise * np.where(dist_from_center < passage_width, 1.0, 0.3)
        
        # Add ruts and tire tracks in the passage
        track_offset1 = 1.2
        track_offset2 = -1.2
        track1_dist = np.abs(y - (passage_center + track_offset1))
        track2_dist = np.abs(y - (passage_center + track_offset2))
        
        track_depth = .015 if not self.hard else .022
        tracks = -track_depth * (
            np.exp(-track1_dist**2 / 0.08) + 
            np.exp(-track2_dist**2 / 0.08)
        ) * np.where(dist_from_center < passage_width, 1.0, 0.0)
        
        # Add rocks and bumps on the sides
        side_noise = .08 * _noise(local, (ny, nx), passes=2) * np.where(dist_from_center > transition_width, 1.0, 0.0)
        
        # Combine all elevation components
        elevations = elevation + passage_roughness + tracks + side_noise
        elevations = np.clip(elevations, -.05, self.valley_depth + .15)
        
        zmax = self.valley_depth + .25
        path = _height_file(elevations + .05, zmax, self.hard)
        name = f"w18_valley_hf_{'hard' if self.hard else 'easy'}"
        spec.add_hfield(name=name, file=str(path), 
                       size=(sx/2, sy/2, zmax, .15), 
                       nrow=ny, ncol=nx)
        
        ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name,
            pos=(sx/2, sy/2, -.05), friction=(.72, .02, .01),
            priority=2, condim=6, rgba=dirt_color)
        geoms.append(TerrainGeometry(geom=ground, color=dirt_color))
        
        # Add scattered rocks in the passage
        num_rocks = 25 if self.hard else 15
        rock_colors = ((.32, .30, .27, 1), (.38, .35, .30, 1), (.28, .26, .23, 1))
        
        for _ in range(num_rocks):
            # Place rocks mainly in the passage
            rx = float(local.uniform(5, sx - 5))
            ry_center = float(sy / 2 + 8.0 * np.sin(2 * np.pi * rx / 25.0) + 4.0 * np.sin(2 * np.pi * rx / 12.0))
            ry = float(np.clip(local.normal(ry_center, passage_width / 3), 10, sy - 10))
            
            rock_size = float(local.uniform(.08, .18))
            rock_height = float(local.uniform(.04, .09))
            color = rock_colors[int(local.integers(len(rock_colors)))]
            
            rock = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                size=(rock_size, rock_size * .8, rock_height),
                pos=(rx, ry, rock_height * .3),
                euler=(float(local.uniform(-.3, .3)), float(local.uniform(-.3, .3)), float(local.uniform(-np.pi, np.pi))),
                friction=(.75, .02, .01),
                priority=3,
                condim=6,
                rgba=color
            )
            geoms.append(TerrainGeometry(geom=rock, color=color))
        
        return TerrainOutput(origin=np.array([1.0, sy/2, 0.0]), geometries=geoms)


def terrain_cfg(p: ValleyParams) -> ValleyPassageCfg:
    return ValleyPassageCfg(proportion=1.0, valley_depth=p.valley_depth_m,
        hard=p.variant.lower() == "hard")


def configure(cfg, p: ValleyParams) -> None:
    apply_command_profile(cfg, variant=p.variant,
        easy=((.3, .95), (-.22, .22), (-.28, .28)),
        hard=((.25, .80), (-.28, .28), (-.35, .35)))
