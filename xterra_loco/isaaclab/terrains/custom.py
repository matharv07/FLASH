"""Smooth field and true-edged scattered blocks absent from Isaac Lab presets."""

from collections.abc import Callable
from dataclasses import MISSING

import numpy as np
import trimesh
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass
from scipy.interpolate import RectBivariateSpline


@height_field_to_mesh
def smooth_noise_terrain(difficulty: float, cfg: "HfSmoothNoiseTerrainCfg"):
    """Multi-scale smooth noise (Perlin-like, not a bit-identical MuJoCo field)."""
    nx = int(cfg.size[0] / cfg.horizontal_scale)
    ny = int(cfg.size[1] / cfg.horizontal_scale)
    x, y = np.linspace(0, 1, nx), np.linspace(0, 1, ny)
    field = np.zeros((nx, ny))
    for spacing, amplitude in ((10.0, 1.0), (5.0, 0.5), (2.5, 0.25)):
        sx = max(4, round(cfg.size[0] / spacing) + 1)
        sy = max(4, round(cfg.size[1] / spacing) + 1)
        knots = np.random.uniform(-1, 1, size=(sx, sy))
        field += amplitude * RectBivariateSpline(
            np.linspace(0, 1, sx), np.linspace(0, 1, sy), knots,
        )(x, y)
    field /= max(np.max(np.abs(field)), 1e-9)
    height = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    field *= height
    # Keep a wheel-safe level patch at the initial spawn in each tile.
    xx, yy = np.meshgrid(np.arange(nx) * cfg.horizontal_scale - cfg.size[0] / 2,
                         np.arange(ny) * cfg.horizontal_scale - cfg.size[1] / 2, indexing="ij")
    field *= np.clip((np.maximum(abs(xx), abs(yy)) - 1.5) / 1.0, 0.0, 1.0)
    # Isaac Lab 0.47's height_field_to_mesh computes the origin itself.
    return np.rint(field / cfg.vertical_scale).astype(np.int16)


@configclass
class HfSmoothNoiseTerrainCfg(HfTerrainBaseCfg):
    function: Callable = smooth_noise_terrain
    height_range: tuple[float, float] = MISSING
    horizontal_scale: float = 0.2
    border_width: float = 0.4


def scattered_boxes_terrain(difficulty: float, cfg: "MeshScatteredBoxesTerrainCfg"):
    """Ground plus isolated boxes with real vertical risers and a clear spawn zone."""
    sx, sy = cfg.size
    ground = trimesh.creation.box(extents=(sx, sy, 0.2))
    ground.apply_translation((sx / 2, sy / 2, -0.1))
    meshes = [ground]
    h_max = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    for _ in range(cfg.num_boxes):
        width = np.random.uniform(*cfg.width_range)
        length = np.random.uniform(*cfg.length_range)
        x = np.random.uniform(width / 2, sx - width / 2)
        y = np.random.uniform(length / 2, sy - length / 2)
        if abs(x - sx / 2) < cfg.platform_width / 2 + width / 2 and abs(y - sy / 2) < cfg.platform_width / 2 + length / 2:
            continue
        height = np.random.uniform(cfg.height_range[0], max(cfg.height_range[0], h_max))
        box = trimesh.creation.box(extents=(width, length, height))
        box.apply_transform(trimesh.transformations.rotation_matrix(np.random.uniform(0, 2 * np.pi), (0, 0, 1)))
        box.apply_translation((x, y, height / 2))
        meshes.append(box)
    return meshes, np.array([sx / 2, sy / 2, 0.0])


@configclass
class MeshScatteredBoxesTerrainCfg(SubTerrainBaseCfg):
    function: Callable = scattered_boxes_terrain
    num_boxes: int = MISSING
    width_range: tuple[float, float] = MISSING
    length_range: tuple[float, float] = MISSING
    height_range: tuple[float, float] = MISSING
    platform_width: float = 2.0
