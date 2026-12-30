"""Terrain geometry from atharv3's Plan A and P2C stages.

These are *generation* recipes, not terrain/speed promotion logic. Sharp blocks
are meshes so the 8.6 cm wheels encounter true vertical edges.
"""

import math

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import (
    HfDiscreteObstaclesTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
)
from isaaclab.terrains.trimesh import (
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
)

from .custom import HfSmoothNoiseTerrainCfg, MeshScatteredBoxesTerrainCfg


def make_terrain_cfg(stage: str = "plan_a") -> TerrainGeneratorCfg:
    """Create an independent terrain cfg: 'plan_a', 'p2c', or 'v4'."""
    if stage == "plan_a":
        tiles = {
            "flat": MeshPlaneTerrainCfg(proportion=0.30),
            "random_rough": HfRandomUniformTerrainCfg(
                proportion=0.20, noise_range=(0.005, 0.06), noise_step=0.005,
                downsampled_scale=0.2, horizontal_scale=0.2,
            ),
            "perlin": HfSmoothNoiseTerrainCfg(proportion=0.15, height_range=(0.0, 0.10)),
            "bumps": HfDiscreteObstaclesTerrainCfg(
                proportion=0.25, obstacle_height_mode="choice", obstacle_width_range=(0.4, 1.2),
                obstacle_height_range=(0.02, 0.12), num_obstacles=160, platform_width=3.0,
                horizontal_scale=0.2, border_width=0.4,
            ),
            "slope_up": HfPyramidSlopedTerrainCfg(
                proportion=0.05, slope_range=(0.0, math.tan(math.radians(15))),
                platform_width=3.0, horizontal_scale=0.2, inverted=True,
            ),
            "slope_down": HfPyramidSlopedTerrainCfg(
                proportion=0.05, slope_range=(0.0, math.tan(math.radians(15))),
                platform_width=3.0, horizontal_scale=0.2,
            ),
        }
    elif stage == "p2c":
        # P2C's original mix: 40% smooth, 30% blocks, 30% curbs.
        tiles = {
            "flat": MeshPlaneTerrainCfg(proportion=0.15),
            "field": HfSmoothNoiseTerrainCfg(proportion=0.15, height_range=(0.0, 0.04)),
            "field_rough": HfSmoothNoiseTerrainCfg(proportion=0.10, height_range=(0.0, 0.08)),
            "blocks": MeshScatteredBoxesTerrainCfg(
                proportion=0.30, num_boxes=400, width_range=(0.2, 0.9),
                length_range=(0.2, 0.9), height_range=(0.05, 0.125), platform_width=2.0,
            ),
            "curbs_up": MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.15, step_height_range=(0.02, 0.12),
                step_width=1.5, platform_width=3.0,
            ),
            "curbs_down": MeshPyramidStairsTerrainCfg(
                proportion=0.15, step_height_range=(0.02, 0.12),
                step_width=1.5, platform_width=3.0,
            ),
        }
    elif stage == "v4":
        # v4_env_cfg.V4 terrain shares; extends P2C with pitch, waves and slopes.
        tiles = make_terrain_cfg("p2c").sub_terrains
        shares = {
            "flat": 0.08, "field": 0.12, "field_rough": 0.08, "pitch": 0.12,
            "waves": 0.06, "blocks": 0.20, "curbs_down": 0.10,
            "curbs_up": 0.10, "slope_up": 0.07, "slope_down": 0.07,
        }
        tiles.update({
            "pitch": HfSmoothNoiseTerrainCfg(proportion=shares["pitch"], height_range=(0.0, 0.13)),
            "waves": HfWaveTerrainCfg(
                proportion=shares["waves"], amplitude_range=(0.02, 0.08),
                num_waves=4, border_width=0.25,
            ),
            "slope_up": HfPyramidSlopedTerrainCfg(
                proportion=shares["slope_up"], slope_range=(0.0, math.tan(math.radians(12))),
                platform_width=2.0, inverted=True, border_width=0.25,
            ),
            "slope_down": HfPyramidSlopedTerrainCfg(
                proportion=shares["slope_down"], slope_range=(0.0, math.tan(math.radians(12))),
                platform_width=2.0, border_width=0.25,
            ),
        })
        for name, share in shares.items():
            tiles[name].proportion = share
    else:
        raise ValueError(f"Unknown terrain stage {stage!r}; expected 'plan_a', 'p2c', or 'v4'")

    return TerrainGeneratorCfg(
        seed=42, size=(24.0, 24.0), border_width=50.0,
        num_rows=20, num_cols=10, curriculum=True,
        difficulty_range=(0.0, 1.0), sub_terrains=tiles,
    )
