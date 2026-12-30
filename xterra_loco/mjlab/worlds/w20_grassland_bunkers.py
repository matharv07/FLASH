"""W20: Rolling grass, sand bunkers and irregular mounds (adapted from W19 reference).

Designed for mjlab's tile generator. Every tile has a level central reset pad, 
a level perimeter at z=0, and seed-dependent bunkers and mounds in between. 
Difficulty scales obstacle heights, depths and roughness.

Modified from reference W19 with smaller bump sizes for better navigation.
"""
from __future__ import annotations

from dataclasses import dataclass
import uuid

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg, TerrainGeometry, TerrainOutput,
)

from .common import WorldParams


@dataclass(frozen=True)
class GrasslandBunkersParams(WorldParams):
    """W20 parameters matching xTerra world parameter structure."""
    strip_width_m: float = 200.0


EASY = GrasslandBunkersParams(variant="Easy")
HARD = GrasslandBunkersParams(variant="Hard")


def _smooth(t):
    """Smoothstep function for smooth blending."""
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (t * (6 * t - 15) + 10)


def _noise(x, y, spacing, rng):
    """Bilinear smooth value noise on a non-periodic lattice."""
    xx, yy = x / spacing, y / spacing
    ix, iy = np.floor(xx).astype(int), np.floor(yy).astype(int)
    tx, ty = _smooth(xx - ix), _smooth(yy - iy)
    values = rng.uniform(-1, 1, (int(iy.max()) + 2, int(ix.max()) + 2))
    a = values[iy, ix] * (1 - tx) + values[iy, ix + 1] * tx
    b = values[iy + 1, ix] * (1 - tx) + values[iy + 1, ix + 1] * tx
    return a * (1 - ty) + b * ty


def _surface(size, difficulty, hard, rng, resolution, spawn_radius):
    """Generate y-by-x elevation and bunker mask arrays in local metres."""
    sx, sy = map(float, size)
    if not np.isfinite([sx, sy, difficulty, resolution, spawn_radius]).all():
        raise ValueError("size, difficulty, resolution and spawn_radius must be finite")
    # Allow smaller terrain for strip mode (8m width)
    if min(sx, sy) < 4 or max(sx, sy) > 200:
        raise ValueError("W20 tile dimensions must be between 4 and 200 metres")
    if resolution < 0.04 or resolution > 0.25:
        raise ValueError("horizontal_scale must be between 0.04 and 0.25 metres")
    # Adjust spawn radius for narrow strips
    max_spawn = min(sx, sy) / 4
    if spawn_radius > max_spawn:
        spawn_radius = max(0.75, max_spawn * 0.8)
    
    t = float(np.clip(difficulty, 0, 1))
    # Hard covers a higher, partially overlapping difficulty envelope.
    level = (0.35 + 0.65 * t) if hard else (0.10 + 0.50 * t)
    
    nx, ny = int(np.ceil(sx / resolution)) + 1, int(np.ceil(sy / resolution)) + 1
    x = np.linspace(0, sx, nx)[None, :]
    y = np.linspace(0, sy, ny)[:, None]
    
    # Base rolling terrain
    elevation = (0.025 + 0.025 * level) * _noise(x, y, 3.2, rng)
    elevation += (0.005 + 0.018 * level) * _noise(x, y, 0.32, rng)
    sand = np.zeros((ny, nx))

    # Stratification keeps obstacles distributed
    area = sx * sy
    n_pits = max(2, int(round(area * 0.055)))
    n_mounds = max(3, int(round(area * 0.10)))
    centres = []

    def place(radius):
        """Place obstacle avoiding overlaps."""
        candidates = rng.uniform([0.12 * sx, 0.12 * sy], [0.88 * sx, 0.88 * sy], (40, 2))
        dx = candidates[:, 0] - sx / 2
        dy = candidates[:, 1] - sy / 2
        scores = np.hypot(dx, dy) - spawn_radius - radius * 0.5
        for px, py, pr in centres:
            scores = np.minimum(scores, np.hypot(candidates[:, 0] - px, candidates[:, 1] - py) - (radius + pr) * 0.65)
        cx, cy = candidates[np.argmax(scores)]
        centres.append((cx, cy, radius))
        return cx, cy

    # Large shallow pits with irregular shapes
    max_radius = min(min(sx, sy) * 0.24, 2.5)
    for _ in range(n_pits):
        radius = rng.uniform(0.75, 1.05) * max_radius
        cx, cy = place(radius)
        angle = rng.uniform(0, np.pi * 2)
        dx, dy = x - cx, y - cy
        u = dx * np.cos(angle) + dy * np.sin(angle)
        v = -dx * np.sin(angle) + dy * np.cos(angle)
        r2 = (u / radius) ** 2 + (v / (radius * 0.70)) ** 2
        lobe = _smooth(1 - r2)
        r2b = ((u - radius * 0.45) / (radius * 0.7)) ** 2 + ((v + radius * 0.15) / (radius * 0.55)) ** 2
        pit = np.maximum(lobe, _smooth(1 - r2b))
        elevation -= (0.09 + 0.28 * level) * rng.uniform(0.85, 1.0) * pit
        sand = np.maximum(sand, pit)

    # Mounds (irregular bumps) - REDUCED SIZE
    mounds = np.zeros((ny, nx))
    for _ in range(n_mounds):
        # REDUCED: was 0.10-0.17, now 0.08-0.14 (20% smaller)
        radius = rng.uniform(0.08, 0.14) * min(min(sx, sy), 10.0)
        cx, cy = place(radius)
        shape = _smooth(1 - ((x - cx) / radius) ** 2 - ((y - cy) / (radius * rng.uniform(0.75, 1.25))) ** 2)
        # REDUCED HEIGHT: was 0.09-0.32, now 0.07-0.25 (about 25% lower)
        mounds = np.maximum(mounds, (0.07 + 0.25 * level) * rng.uniform(0.8, 1.0) * shape)
    elevation += mounds * (1 - sand)

    # Foot-scale unevenness (small bumps) - REDUCED SIZE AND HEIGHT
    num_small_bumps = max(8, int(round(area * 0.30)))
    for _ in range(num_small_bumps):
        cx, cy = rng.uniform(0, sx), rng.uniform(0, sy)
        # REDUCED: was 0.18-0.48, now 0.15-0.40 (about 20% smaller)
        radius = rng.uniform(0.15, 0.40)
        shape = np.exp(-2 * (((x - cx) / radius) ** 2 + ((y - cy) / radius) ** 2))
        # REDUCED HEIGHT: was 0.025-0.065, now 0.020-0.055 (about 20% lower)
        elevation += rng.uniform(-0.5, 1.0) * (0.020 + 0.055 * level) * shape * (1 - sand)

    # Circular flat reset area
    r = np.hypot(x - sx / 2, y - sy / 2)
    pad = _smooth((r - spawn_radius) / 0.8)
    edge_distance = np.minimum(np.minimum(x, sx - x), np.minimum(y, sy - y))
    edge = _smooth(edge_distance / 0.8)
    weight = pad * edge
    elevation *= weight

    # Limit steepest slopes to keep terrain navigable
    gx = np.abs(np.diff(elevation, axis=1)) / (sx / (nx - 1))
    gy = np.abs(np.diff(elevation, axis=0)) / (sy / (ny - 1))
    cell_gx = np.maximum(gx[:-1, :], gx[1:, :])
    cell_gy = np.maximum(gy[:, :-1], gy[:, 1:])
    max_slope = float(np.hypot(cell_gx, cell_gy).max())
    slope_limit = 0.40 + 0.75 * level  # 25–49 degrees depending on difficulty
    if max_slope > slope_limit:
        elevation *= slope_limit / max_slope
    
    return elevation, sand * weight


@dataclass(kw_only=True)
class GrasslandBunkersCfg(SubTerrainCfg):
    """mjlab sub-terrain for W20. Surface dimensions come from TerrainGeneratorCfg.size."""

    hard: bool = False
    horizontal_scale: float = 0.08
    spawn_radius: float = 0.8

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        if self.flat_patch_sampling:
            raise ValueError("W20 does not implement flat_patch_sampling; use its central reset pad")
        
        body = spec.body("terrain")
        if body is None:
            raise ValueError("MjSpec must contain a 'terrain' body")
        
        sx, sy = map(float, self.size)
        heights, sand = _surface(self.size, difficulty, self.hard, rng, self.horizontal_scale, self.spawn_radius)
        
        low, high = float(heights.min()), float(heights.max())
        zscale = max(high - low, 0.001)
        normalized = (heights - low) / zscale
        
        uid = uuid.uuid4().hex
        hf = spec.add_hfield(
            name=f"w20_hf_{uid}", 
            size=(sx / 2, sy / 2, zscale, 0.1),
            nrow=heights.shape[0], 
            ncol=heights.shape[1],
            userdata=normalized.astype(np.float32).ravel().tolist(),
        )
        
        # Texture with grass and sand colors
        grass = np.array([70, 115, 40], dtype=float)
        sand_color = np.array([215, 201, 159], dtype=float)
        tint = _smooth((sand - 0.20) / 0.35)[..., None]
        rgb = grass * (1 - tint) + sand_color * tint
        rgb *= (1 + np.clip(heights[..., None], -0.3, 0.3) * 0.25)
        
        texname, matname = f"w20_tex_{uid}", f"w20_mat_{uid}"
        texture = spec.add_texture(
            name=texname, 
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=heights.shape[1], 
            height=heights.shape[0], 
            nchannel=3
        )
        texture.data = np.flipud(np.clip(rgb, 0, 255).astype(np.uint8)).tobytes()
        
        material = spec.add_material(name=matname)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texname
        material.specular, material.shininess = 0.02, 0.05
        
        geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, 
            hfieldname=hf.name,
            pos=(sx / 2, sy / 2, low), 
            material=matname,
            friction=(0.8, 0.02, 0.01), 
            condim=6,
            solref=(0.002, 1.0),
            solimp=(0.95, 0.99, 0.001, 0.5, 2)
        )
        
        return TerrainOutput(
            origin=np.array([sx / 2, sy / 2, 0.0]),
            geometries=[TerrainGeometry(geom=geom, hfield=hf)]
        )


def terrain_cfg(p: GrasslandBunkersParams) -> GrasslandBunkersCfg:
    """Return SubTerrainCfg for W20, compatible with strip_generator."""
    return GrasslandBunkersCfg(
        proportion=1.0, 
        hard=p.variant.lower() == "hard",
        horizontal_scale=0.10,  # Slightly coarser for performance
        spawn_radius=0.9,  # Adjust for 8m wide strip
    )


def configure(cfg, p: GrasslandBunkersParams) -> None:
    """Apply W20's velocity ranges to an mjlab velocity task configuration."""
    from .common import apply_command_profile
    
    apply_command_profile(
        cfg,
        variant=p.variant,
        easy=(
            (0.35, 1.1),
            (-0.28, 0.28),
            (-0.32, 0.32),
        ),
        hard=(
            (0.30, 0.95),
            (-0.32, 0.32),
            (-0.38, 0.38),
        ),
    )
