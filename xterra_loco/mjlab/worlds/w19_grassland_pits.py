"""W19: Grassland with large shallow pits and unexpected bumps.

Features:
- Grass terrain with 4-5cm base height variation
- 2-3 large shallow pits (5-6m stretch, gradual slopes, shallow depth)
- Multiple unexpected small-medium bumps scattered throughout
- High density of obstacles to ensure bot encounters them
- Based on W17 golf field heightfield approach
"""

from __future__ import annotations

from dataclasses import dataclass
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

from .common import WorldParams, apply_command_profile


# ============================================================
# PARAMETERS
# ============================================================

@dataclass(frozen=True)
class GrasslandPitsParams(WorldParams):
    strip_width_m: float = 200.0


EASY = GrasslandPitsParams(variant="Easy")
HARD = GrasslandPitsParams(variant="Hard")


# ============================================================
# FILE GENERATION
# ============================================================

def _height_file(
    values: np.ndarray,
    zmax: float,
    hard: bool,
) -> Path:
    """Generate heightfield PNG file."""
    folder = Path(tempfile.gettempdir()) / "xterra_grassland"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"w19_{'hard' if hard else 'easy'}.png"

    pixels = np.uint8(
        np.clip(values / zmax, 0.0, 1.0) * 255
    )

    Image.fromarray(pixels, mode="L").save(path)

    return path


# ============================================================
# NATURAL NOISE
# ============================================================

def _noise(
    rng: np.random.Generator,
    shape: tuple[int, int],
    passes: int = 5,
) -> np.ndarray:
    """Generate smooth natural noise field."""
    field = rng.normal(size=shape)

    for _ in range(passes):
        field = (
            field
            + np.roll(field, 1, 0)
            + np.roll(field, -1, 0)
            + np.roll(field, 1, 1)
            + np.roll(field, -1, 1)
        ) / 5.0

    field -= field.min()

    return field / max(float(field.max()), 1e-8)


# ============================================================
# GAUSSIAN FEATURE
# ============================================================

def _gaussian(
    x,
    y,
    cx,
    cy,
    rx,
    ry,
):
    """Create gaussian-shaped feature centered at (cx, cy)."""
    return np.exp(
        -2.0 * (
            ((x - cx) / rx) ** 2
            + ((y - cy) / ry) ** 2
        )
    )


# ============================================================
# TERRAIN
# ============================================================

@dataclass(kw_only=True)
class GrasslandPitsCfg(SubTerrainCfg):
    """Grassland with large shallow pits and unexpected bumps."""

    hard: bool = False

    def function(
        self,
        difficulty: float,
        spec: mujoco.MjSpec,
        rng: np.random.Generator,
    ) -> TerrainOutput:

        del difficulty, rng

        sx, sy = map(float, self.size)

        body = spec.body("terrain")

        geoms = []

        local = np.random.default_rng(
            1900 + (100 if self.hard else 0)
        )

        # ----------------------------------------------------
        # GRID SETUP
        # ----------------------------------------------------

        resolution = 0.08  # Finer resolution for detail

        nx = int(round(sx / resolution)) + 1
        ny = int(round(sy / resolution)) + 1

        x = np.linspace(
            0, sx, nx, dtype=np.float32
        )[None, :]

        y = np.linspace(
            0, sy, ny, dtype=np.float32
        )[:, None]

        noise = _noise(
            local,
            (ny, nx),
            passes=6,
        )

        # ----------------------------------------------------
        # 1. BASE GRASS TERRAIN (4-5cm variation)
        # ----------------------------------------------------

        elevations = np.full(
            (ny, nx),
            0.08,  # Base height
            dtype=np.float32,
        )

        # Natural grass undulations (4-5cm range)
        elevations += (
            0.025
            * np.sin(2 * np.pi * x / 12.0)
            * np.sin(2 * np.pi * y / 15.0)
        )

        elevations += (
            0.015
            * np.sin(2 * np.pi * x / 8.5)
            * np.cos(2 * np.pi * y / 10.5)
        )

        # Natural roughness
        roughness = 0.012 if self.hard else 0.010

        elevations += (
            noise - 0.5
        ) * roughness

        # ----------------------------------------------------
        # 2. LARGE SHALLOW PITS (2-3 pits, 5-6m stretch)
        # ----------------------------------------------------

        num_large_pits = 3 if self.hard else 2

        # Ensure pits are spread along the path
        pit_positions_x = np.linspace(15, sx - 15, num_large_pits + 2)[1:-1]

        for i, pit_x in enumerate(pit_positions_x):
            # Randomize Y position
            pit_y = float(local.uniform(sy * 0.3, sy * 0.7))
            
            # Large pit dimensions: 5-6m stretch
            pit_radius_x = float(local.uniform(2.5, 3.0))  # Half of 5-6m
            pit_radius_y = float(local.uniform(2.5, 3.0))
            
            # Shallow depth (not steep)
            pit_depth = float(local.uniform(0.08, 0.15))  # 8-15cm depth
            
            # Create gradual pit (not steep climbs)
            distance = (
                ((x - pit_x) / pit_radius_x) ** 2
                + ((y - pit_y) / pit_radius_y) ** 2
            )

            # Very smooth depression - gradual slopes
            mask = np.clip(
                1.0 - distance,
                0.0,
                1.0,
            )

            # Extra smoothing for gradual transitions
            mask = (
                mask ** 3
                * (10.0 - 15.0 * mask + 6.0 * mask ** 2)
            )

            elevations -= pit_depth * mask

        # ----------------------------------------------------
        # 3. UNEXPECTED BUMPS (High density)
        # ----------------------------------------------------

        # Small bumps (many, scattered everywhere)
        num_small_bumps = 50 if self.hard else 35

        for _ in range(num_small_bumps):
            bx = float(local.uniform(5, sx - 5))
            by = float(local.uniform(5, sy - 5))
            
            # Small bump size
            bump_radius_x = float(local.uniform(0.3, 0.6))
            bump_radius_y = float(local.uniform(0.3, 0.6))
            
            # Small height variation
            bump_height = float(local.uniform(0.025, 0.045))  # 2.5-4.5cm
            
            bump = _gaussian(
                x, y,
                bx, by,
                bump_radius_x, bump_radius_y,
            )
            
            elevations += bump_height * bump

        # Medium bumps (fewer, more noticeable)
        num_medium_bumps = 25 if self.hard else 18

        for _ in range(num_medium_bumps):
            bx = float(local.uniform(8, sx - 8))
            by = float(local.uniform(8, sy - 8))
            
            # Medium bump size
            bump_radius_x = float(local.uniform(0.8, 1.3))
            bump_radius_y = float(local.uniform(0.8, 1.3))
            
            # Medium height
            bump_height = float(local.uniform(0.045, 0.075))  # 4.5-7.5cm
            
            bump = _gaussian(
                x, y,
                bx, by,
                bump_radius_x, bump_radius_y,
            )
            
            elevations += bump_height * bump

        # Larger bumps (few, significant obstacles)
        num_large_bumps = 12 if self.hard else 8

        for _ in range(num_large_bumps):
            bx = float(local.uniform(10, sx - 10))
            by = float(local.uniform(10, sy - 10))
            
            # Large bump size
            bump_radius_x = float(local.uniform(1.5, 2.2))
            bump_radius_y = float(local.uniform(1.5, 2.2))
            
            # Larger height
            bump_height = float(local.uniform(0.075, 0.12))  # 7.5-12cm
            
            bump = _gaussian(
                x, y,
                bx, by,
                bump_radius_x, bump_radius_y,
            )
            
            elevations += bump_height * bump

        # ----------------------------------------------------
        # 4. UNEXPECTED DIPS (Small depressions)
        # ----------------------------------------------------

        num_dips = 20 if self.hard else 15

        for _ in range(num_dips):
            dx = float(local.uniform(8, sx - 8))
            dy = float(local.uniform(8, sy - 8))
            
            # Small dip size
            dip_radius_x = float(local.uniform(0.5, 1.0))
            dip_radius_y = float(local.uniform(0.5, 1.0))
            
            # Shallow depth
            dip_depth = float(local.uniform(0.02, 0.04))  # 2-4cm
            
            dip = _gaussian(
                x, y,
                dx, dy,
                dip_radius_x, dip_radius_y,
            )
            
            elevations -= dip_depth * dip

        # ----------------------------------------------------
        # 5. FINAL HEIGHTFIELD
        # ----------------------------------------------------

        z_min = -0.20
        z_max = 0.35

        z_range = z_max - z_min

        elevations = np.clip(
            elevations,
            z_min,
            z_max,
        )

        height_path = _height_file(
            elevations - z_min,
            z_range,
            self.hard,
        )

        hfield_name = (
            f"w19_grassland_hf_"
            f"{'hard' if self.hard else 'easy'}"
        )

        spec.add_hfield(
            name=hfield_name,
            file=str(height_path),
            size=(
                sx / 2,
                sy / 2,
                z_range,
                0.02,
            ),
            nrow=ny,
            ncol=nx,
        )

        # ----------------------------------------------------
        # 6. GRASS SURFACE MATERIAL
        # ----------------------------------------------------

        # Create grass texture (greenish with variation)
        grass_base = np.array([70, 115, 45], dtype=np.float32)
        
        colors = np.zeros(
            (ny, nx, 3),
            dtype=np.float32,
        )

        colors[:, :, :] = grass_base

        # Natural color variation
        color_noise = (noise - 0.5) * 15.0
        colors += color_noise[:, :, None]

        # Clip to valid range
        colors = np.clip(colors, 0, 255)

        # Save texture
        texture_folder = Path(tempfile.gettempdir()) / "xterra_grassland"
        texture_folder.mkdir(parents=True, exist_ok=True)
        
        texture_path = texture_folder / f"w19_texture_{'hard' if self.hard else 'easy'}.png"
        
        texture_image = Image.fromarray(
            np.uint8(colors),
            mode="RGB",
        )
        texture_image.save(texture_path)

        texture_name = f"w19_grass_texture_{'hard' if self.hard else 'easy'}"
        material_name = f"w19_grass_material_{'hard' if self.hard else 'easy'}"

        spec.add_texture(
            name=texture_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(texture_path),
            content_type="image/png",
        )

        spec.add_material(
            name=material_name,
            textures=[texture_name],
            texuniform=1,
            texrepeat=(1, 1),
            specular=0.02,
            shininess=0.05,
        )

        # ----------------------------------------------------
        # 7. PHYSICAL GROUND GEOMETRY
        # ----------------------------------------------------

        ground = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hfield_name,
            pos=(
                sx / 2,
                sy / 2,
                z_min,
            ),
            friction=(
                0.75,  # Grass friction
                0.02,
                0.01,
            ),
            priority=2,
            condim=6,
            rgba=(1, 1, 1, 1),
            material=material_name,
            solref=(0.002, 1.0),  # Soft grass response
            solimp=(
                0.95,
                0.99,
                0.001,
                0.5,
                2,
            ),
        )

        geoms.append(
            TerrainGeometry(
                geom=ground,
                color=(0.27, 0.45, 0.18, 1.0),
            )
        )

        # ----------------------------------------------------
        # RETURN
        # ----------------------------------------------------

        return TerrainOutput(
            origin=np.array([
                1.0,
                sy / 2,
                0.0,
            ]),
            geometries=geoms,
        )


# ============================================================
# TERRAIN CONFIGURATION
# ============================================================

def terrain_cfg(
    p: GrasslandPitsParams,
) -> GrasslandPitsCfg:

    return GrasslandPitsCfg(
        proportion=1.0,
        hard=p.variant.lower() == "hard",
    )


# ============================================================
# COMMAND CONFIGURATION
# ============================================================

def configure(
    cfg,
    p: GrasslandPitsParams,
) -> None:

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
