"""Comprehensive Football Field & Multi-Terrain Implementation for DHAV-1W.

Features:
1. Continuous surface roughness using an analytical MuJoCo heightfield (MjsHField)
   with pitch crowning camber (3cm drainage profile) and smoothed undulations.
2. 10-meter uphill climb embankment on the East end (x in [48m, 80m]) rising to a
   flat summit plateau at 10m elevation.
3. Dedicated Stony Path (33m long, 45+ irregular cobblestones and natural boulders, 5-12cm height).
4. Spatially randomized friction patches:
   - Wet dewy grass (mu=0.32)
   - Muddy goalmouths (mu=0.24, 0.26)
   - Slick grass (mu=0.35)
   - Loose gravel (mu=0.65)
   - Rough high-traction grass (mu=1.05)
   - Hill slope (mu=0.75)
   - Hill summit plateau (mu=0.82)
5. Regulation FIFA pitch components: touchlines, goal lines, halfway line, center circle (R=9.15m),
   penalty areas, and 3D tubular goal posts with net backing.
6. 10cm obstacles (obstacle lane y = 20m): rounded curb speed bump, rectangular hurdle beam,
   scattered stone blocks, and platform step.
7. Stadium stairs (8cm rise x 35cm run), 10° and 15° sloped ramps, and stepping stones.
8. Regional wind model: 4 wind zones with coordinate-dependent velocity vectors, aerodynamic drag,
   and 22 reactive wind indicator flags stationed around the perimeter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter

try:
    from mjlab.terrains.terrain_generator import (
        SubTerrainCfg,
        TerrainGeometry,
        TerrainOutput,
    )
except ImportError:
    @dataclass(kw_only=True)
    class SubTerrainCfg:  # type: ignore
        proportion: float = 1.0
        size: tuple[float, float] = (160.0, 90.0)

    @dataclass
    class TerrainGeometry:  # type: ignore
        geom: object = None
        hfield: object = None
        color: tuple[float, float, float, float] = (0.19, 0.54, 0.22, 1.0)

    @dataclass
    class TerrainOutput:  # type: ignore
        origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
        geometries: list = field(default_factory=list)
        flat_patches: dict | None = None


# 24-Meter Corridor Dimensions
DEFAULT_ARENA_X_MIN: float = -65.0
DEFAULT_ARENA_X_MAX: float = 95.0
DEFAULT_ARENA_Y_MIN: float = -12.0
DEFAULT_ARENA_Y_MAX: float = 12.0
DEFAULT_GRID_NROW: int = 160
DEFAULT_GRID_NCOL: int = 24

# Corridor Pitch dimensions
PITCH_LENGTH: float = 105.0  # Touchline length [-52.5, +52.5]
PITCH_WIDTH: float = 24.0    # 24m corridor [-12.0, +12.0]


def get_football_field_scene_path() -> Path:
    """Return the absolute path to the standalone football field scene XML."""
    return (Path(__file__).resolve().parent / "football_field_scene.xml").resolve()


# ==============================================================================
# 1. REGIONAL WIND MODEL & AERODYNAMICS
# ==============================================================================

def get_regional_wind(x: float, y: float) -> tuple[np.ndarray, str]:
    """Compute local wind velocity vector [vx, vy, vz] in m/s based on coordinates.

    Parameters
    ----------
    x, y : float
        World coordinates in meters.

    Returns
    -------
    tuple[np.ndarray, str]
        3-element wind velocity vector and human-readable zone description.
    """
    if x < -20.0:
        # Zone 1 (West Goal End): Moderate tailwind pushing robot forward (+X)
        v_wind = np.array([3.5, 0.0, 0.0], dtype=np.float32)
        desc = "Zone 1: Tailwind (+3.5 m/s)"
    elif -20.0 <= x <= 15.0:
        # Zone 2 (Midfield): Gentle breeze
        v_wind = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        desc = "Zone 2: Mild Breeze (0.7 m/s, 45°)"
    elif 15.0 < x <= 48.0:
        # Zone 3 (East Pitch End): Strong crosswind pushing robot laterally (+Y)
        v_wind = np.array([0.0, 7.5, 0.0], dtype=np.float32)
        desc = "Zone 3: Strong Crosswind (+7.5 m/s, 27 km/h)"
    else:
        # Zone 4 (10m Hill Slope & Summit): Turbulent mountain updraft
        v_wind = np.array([-2.0, 4.0, 1.5], dtype=np.float32)
        desc = "Zone 4: Mountain Hill Wind (-2.0 m/s headwind, +4.0 m/s crosswind)"
    return v_wind, desc


def compute_aerodynamic_drag(
    v_wind: np.ndarray,
    v_robot: np.ndarray,
    rho_air: float = 1.225,
    cd: float = 1.1,
    area: float = 0.18,
) -> np.ndarray:
    """Compute aerodynamic drag force vector (Newtons) acting on the chassis.

    F_drag = 0.5 * rho * Cd * A * |v_rel| * v_rel
    """
    v_rel = v_wind - v_robot
    v_rel_speed = float(np.linalg.norm(v_rel))
    if v_rel_speed < 1e-3:
        return np.zeros(3, dtype=np.float32)
    force = 0.5 * rho_air * cd * area * v_rel_speed * v_rel
    return force.astype(np.float32)


# ==============================================================================
# 2. FOOTBALL FIELD & MULTI-TERRAIN SPEC BUILDER
# ==============================================================================

def build_football_field_spec(
    spec: mujoco.MjSpec,
    seed: int = 42,
    add_heightfield: bool = True,
    add_stony_path: bool = True,
    add_friction_patches: bool = True,
    add_markings: bool = True,
    add_goals: bool = True,
    add_obstacles: bool = True,
    add_stairs: bool = True,
    add_flags: bool = True,
    add_lights: bool = True,
    body_name: str | None = None,
) -> None:
    """Inject full rough terrain, 10m hill, stony path, goalposts, obstacles, stairs, and flags.

    Parameters
    ----------
    spec : mujoco.MjSpec
        The MuJoCo model spec to modify.
    seed : int
        RNG seed for procedural terrain undulations and stone distributions.
    add_heightfield : bool
        Whether to generate the rough continuous heightfield & 10m hill embankment.
    add_stony_path : bool
        Whether to generate the 33m stony path with 45+ irregular rocks.
    add_friction_patches : bool
        Whether to place the variable friction surface patches (dew, mud, gravel, etc.).
    add_markings : bool
        Whether to draw regulation FIFA pitch lines, center circle, and penalty boxes.
    add_goals : bool
        Whether to instantiate 3D tubular goal posts with nets.
    add_obstacles : bool
        Whether to place the 10cm curbs, hurdle beams, stone blocks, and platform step.
    add_stairs : bool
        Whether to place stadium stairs, 10°/15° entrance ramps, and stepping stones.
    add_flags : bool
        Whether to place the 22 reactive wind indicator flags and 4 corner flags.
    add_lights : bool
        Whether to add directional sun lighting.
    body_name : str | None
        Optional body to attach geoms to. If None, geoms attach directly to worldbody.
    """
    wb = spec.worldbody
    target_body = wb if body_name is None else wb.add_body(name=body_name)
    rng = np.random.default_rng(seed)

    # --- MATERIALS ---
    def get_or_add_mat(name: str, **kwargs):
        for m in spec.materials:
            if m.name == name:
                return m
        return spec.add_material(name=name, **kwargs)

    mat_white = get_or_add_mat("white_line_mat", rgba=[0.96, 0.96, 0.96, 1.0], reflectance=0.2)
    mat_post = get_or_add_mat("goalpost_mat", rgba=[0.98, 0.98, 0.98, 1.0], reflectance=0.4)
    mat_obstacle = get_or_add_mat("obstacle_mat", rgba=[0.88, 0.55, 0.15, 1.0], roughness=0.7)
    mat_stone = get_or_add_mat("stone_mat", rgba=[0.62, 0.59, 0.53, 1.0], roughness=0.85)
    mat_stair = get_or_add_mat("stair_mat", rgba=[0.45, 0.48, 0.52, 1.0], roughness=0.6)
    mat_ramp = get_or_add_mat("ramp_mat", rgba=[0.38, 0.45, 0.40, 1.0], roughness=0.7)
    mat_flag = get_or_add_mat("flag_mat", rgba=[0.92, 0.12, 0.12, 0.95])

    # --- 1. CONTINUOUS ROUGH TERRAIN & 10M UPHILL HEIGHTFIELD ---
    if add_heightfield:
        x_min, x_max = DEFAULT_ARENA_X_MIN, DEFAULT_ARENA_X_MAX
        y_min, y_max = DEFAULT_ARENA_Y_MIN, DEFAULT_ARENA_Y_MAX
        nrow, ncol = DEFAULT_GRID_NROW, DEFAULT_GRID_NCOL
        x_grid = np.linspace(x_min, x_max, nrow)
        y_grid = np.linspace(y_min, y_max, ncol)
        X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

        # 1a. Pitch crowning camber (highest in pitch center, 3cm drainage camber across 24m corridor)
        crowning = 0.030 * (1.0 - (np.clip(np.abs(Y), 0.0, 12.0) / 12.0) ** 2)

        # 1b. Continuous random rough undulations (+-3.5cm) like mjlab random_rough
        rough_noise = rng.uniform(-0.040, 0.040, size=(nrow, ncol))
        smooth_rough = gaussian_filter(rough_noise, sigma=1.2)

        # 1c. Dramatic 10-Meter Uphill Embankment on East End (x in [48m, 80m])
        hill_profile = np.zeros_like(X)
        hill_mask = (X >= 48.0) & (X <= 80.0)
        hill_profile[hill_mask] = 10.0 * np.sin(0.5 * np.pi * (X[hill_mask] - 48.0) / 32.0) ** 2
        hill_profile[X > 80.0] = 10.0  # 15m x 90m summit plateau at 10m elevation

        elevation = crowning + smooth_rough + hill_profile
        elev_min = float(np.min(elevation))
        elev_max = float(np.max(elevation))
        elev_range = max(1e-4, elev_max - elev_min)
        norm_elev = (elevation - elev_min) / elev_range

        hf = spec.add_hfield(
            name="terrain_hfield",
            size=[(x_max - x_min) / 2.0, (y_max - y_min) / 2.0, elev_range, 1.0],
            nrow=nrow,
            ncol=ncol,
            userdata=norm_elev.flatten().astype(np.float32).tolist(),
        )

        center_x = (x_min + x_max) / 2.0
        target_body.add_geom(
            name="terrain_hfield_geom",
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hf.name,
            pos=[center_x, 0.0, elev_min],
            rgba=[0.19, 0.54, 0.22, 1.0],
            friction=[0.80, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

    # --- 2. DEDICATED STONY PATH (y = 7.0m, x in [-38m, -5m]) ---
    if add_stony_path:
        path_y = 7.0
        # Base gravel path (33m long x 2.6m wide)
        target_body.add_geom(
            name="stony_path_base",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[16.5, 1.3, 0.005],
            pos=[-21.5, path_y, 0.015],
            rgba=[0.48, 0.46, 0.40, 1.0],
            friction=[0.65, 0.008, 0.0001],
            contype=1,
            conaffinity=1,
        )

        # 45 irregular protruding stones (5cm to 10cm height)
        for i in range(45):
            sx = float(rng.uniform(-37.5, -5.5))
            sy = float(rng.uniform(path_y - 1.0, path_y + 1.0))
            s_w = float(rng.uniform(0.14, 0.26))
            s_l = float(rng.uniform(0.14, 0.28))
            s_h = float(rng.uniform(0.045, 0.090))
            s_ang = float(rng.uniform(0, np.pi))
            quat = [math.cos(s_ang / 2.0), 0.0, 0.0, math.sin(s_ang / 2.0)]
            target_body.add_geom(
                name=f"stone_hazard_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[s_w, s_l, s_h / 2.0],
                pos=[sx, sy, s_h / 2.0 + 0.01],
                quat=quat,
                material=mat_stone.name,
                friction=[0.90, 0.005, 0.0001],
                contype=1,
                conaffinity=1,
            )

        # 5 scattered perimeter boulders
        boulder_coords = [(-45.0, 5.0), (-25.0, -8.0), (10.0, -12.0), (28.0, 6.0), (42.0, -5.0)]
        for b_idx, (bx, by) in enumerate(boulder_coords):
            b_rad = float(rng.uniform(0.20, 0.35))
            b_ht = float(rng.uniform(0.08, 0.12))
            target_body.add_geom(
                name=f"scattered_boulder_{b_idx}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[b_rad, b_ht / 2.0],
                pos=[bx, by, b_ht / 2.0 + 0.01],
                rgba=[0.58, 0.55, 0.48, 1.0],
                friction=[0.85, 0.005, 0.0001],
                contype=1,
                conaffinity=1,
            )

    # --- 3. SPATIALLY RANDOMIZED FRICTION PATCHES ---
    if add_friction_patches:
        friction_patches = [
            ("dew_patch_midfield", [8.0, 8.0], [0.0, 0.0], [0.32, 0.003, 0.0001], [0.10, 0.40, 0.20, 0.9]),
            ("mud_patch_west", [4.5, 9.0], [-48.0, 0.0], [0.24, 0.018, 0.001], [0.35, 0.28, 0.16, 0.95]),
            ("mud_patch_east", [4.5, 9.0], [46.0, 0.0], [0.26, 0.018, 0.001], [0.35, 0.28, 0.16, 0.95]),
            ("slick_patch_north", [7.0, 6.0], [20.0, 8.0], [0.35, 0.003, 0.0001], [0.12, 0.42, 0.22, 0.9]),
            ("gravel_patch_south", [8.0, 5.0], [-15.0, -10.0], [0.65, 0.008, 0.0001], [0.45, 0.42, 0.35, 0.95]),
            ("rough_patch_sideline", [10.0, 4.0], [15.0, -15.0], [1.05, 0.025, 0.001], [0.16, 0.36, 0.14, 0.95]),
            ("hill_slope_friction", [12.0, 15.0], [64.0, 0.0], [0.75, 0.005, 0.0001], [0.25, 0.50, 0.22, 0.9]),
            ("hill_summit_friction", [7.0, 15.0], [87.0, 0.0], [0.82, 0.005, 0.0001], [0.30, 0.52, 0.25, 0.9]),
        ]

        for p_name, p_size, p_pos, p_fric, p_rgba in friction_patches:
            target_body.add_geom(
                name=p_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[p_size[0], p_size[1], 0.004],
                pos=[p_pos[0], p_pos[1], 0.02],
                rgba=p_rgba,
                friction=p_fric,
                contype=1,
                conaffinity=1,
            )

    # --- 4. REGULATION FOOTBALL FIELD MARKINGS ---
    if add_markings:
        line_th = 0.004
        line_w = 0.06

        # Touchlines (y = +-34m, x in [-52.5, +52.5])
        for sign_y in (-1, 1):
            target_body.add_geom(
                name=f"touchline_{'north' if sign_y > 0 else 'south'}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[52.5, line_w, line_th],
                pos=[0.0, sign_y * 34.0, 0.025],
                material=mat_white.name,
                contype=0,
                conaffinity=0,
            )

        # Goal lines (x = +-52.5m, y in [-34, +34])
        for sign_x in (-1, 1):
            target_body.add_geom(
                name=f"goalline_{'east' if sign_x > 0 else 'west'}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[line_w, 34.0, line_th],
                pos=[sign_x * 52.5, 0.0, 0.025],
                material=mat_white.name,
                contype=0,
                conaffinity=0,
            )

        # Halfway line (x = 0m, y in [-34, +34])
        target_body.add_geom(
            name="halfway_line",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[line_w, 34.0, line_th],
            pos=[0.0, 0.0, 0.035],
            material=mat_white.name,
            contype=0,
            conaffinity=0,
        )

        # Center circle (R = 9.15m) using a 24-segment polygon
        num_pts = 24
        r_circle = 9.15
        for p in range(num_pts):
            th1 = 2 * math.pi * p / num_pts
            th2 = 2 * math.pi * (p + 1) / num_pts
            cx = r_circle * math.cos((th1 + th2) / 2.0)
            cy = r_circle * math.sin((th1 + th2) / 2.0)
            seg_len = r_circle * (th2 - th1)
            angle = (th1 + th2) / 2.0 + math.pi / 2.0
            quat = [math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)]
            target_body.add_geom(
                name=f"center_circle_{p}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[seg_len / 2.0, line_w, line_th],
                pos=[cx, cy, 0.032],
                quat=quat,
                material=mat_white.name,
                contype=0,
                conaffinity=0,
            )

        # Center kickoff spot
        target_body.add_geom(
            name="center_spot",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.15, line_th],
            pos=[0.0, 0.0, 0.035],
            material=mat_white.name,
            contype=0,
            conaffinity=0,
        )

        # Penalty areas (16.5m deep x 40.32m wide) at x = +-52.5m
        for sign_x in (-1, 1):
            side = "east" if sign_x > 0 else "west"
            x_front = sign_x * (52.5 - 16.5)
            target_body.add_geom(
                name=f"pen_front_{side}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[line_w, 20.16, line_th],
                pos=[x_front, 0.0, 0.025],
                material=mat_white.name,
                contype=0,
                conaffinity=0,
            )
            for sy in (-1, 1):
                side_y = "pos" if sy > 0 else "neg"
                target_body.add_geom(
                    name=f"pen_side_{side}_{side_y}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[8.25, line_w, line_th],
                    pos=[sign_x * (52.5 - 8.25), sy * 20.16, 0.025],
                    material=mat_white.name,
                    contype=0,
                    conaffinity=0,
                )
            target_body.add_geom(
                name=f"pen_spot_{side}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.12, line_th],
                pos=[sign_x * (52.5 - 11.0), 0.0, 0.025],
                material=mat_white.name,
                contype=0,
                conaffinity=0,
            )

    # --- 5. 3D TUBULAR GOAL POSTS ---
    if add_goals:
        post_r = 0.06
        post_h = 2.44
        goal_w = 7.32
        for sign_x in (-1, 1):
            side = "east" if sign_x > 0 else "west"
            gx = sign_x * 52.5
            for sy in (-1, 1):
                side_y = "pos" if sy > 0 else "neg"
                target_body.add_geom(
                    name=f"goal_post_{side}_{side_y}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=[post_r, post_h / 2.0],
                    pos=[gx, sy * (goal_w / 2.0), post_h / 2.0],
                    material=mat_post.name,
                    contype=1,
                    conaffinity=1,
                )
            target_body.add_geom(
                name=f"goal_crossbar_{side}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[post_r, goal_w / 2.0],
                pos=[gx, 0.0, post_h],
                quat=[0.7071068, 0.7071068, 0.0, 0.0],
                material=mat_post.name,
                contype=1,
                conaffinity=1,
            )
            net_depth = 2.0 * sign_x
            for sy in (-1, 1):
                side_y = "pos" if sy > 0 else "neg"
                target_body.add_geom(
                    name=f"goal_net_stay_{side}_{side_y}",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=[0.03, 1.2],
                    pos=[gx + net_depth / 2.0, sy * (goal_w / 2.0), post_h / 2.0],
                    material=mat_post.name,
                    contype=0,
                    conaffinity=0,
                )

    # --- 6. 10CM OBSTACLES (LANE y = -7.0m in 24m corridor) ---
    if add_obstacles:
        lane_y = -7.0

        # 6a. 10cm Rounded Curb Bump (x = -10m)
        target_body.add_geom(
            name="curb_bump_10cm",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.25, 2.5, 0.05],
            pos=[-10.0, lane_y, 0.05],
            material=mat_obstacle.name,
            friction=[0.8, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

        # 6b. 10cm Rectangular Hurdle / Beam (x = +10m)
        target_body.add_geom(
            name="hurdle_beam_10cm",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.15, 2.5, 0.05],
            pos=[10.0, lane_y, 0.05],
            material=mat_obstacle.name,
            friction=[0.8, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

        # 6c. 10cm Scattered Stone Blocks (x = +25m)
        stone_offsets = [(-1.5, -0.8), (-0.5, 0.6), (0.8, -0.5), (1.5, 0.7)]
        for idx, (dx, dy) in enumerate(stone_offsets):
            target_body.add_geom(
                name=f"stone_block_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.20, 0.20, 0.05],
                pos=[25.0 + dx, lane_y + dy, 0.05],
                material=mat_stone.name,
                friction=[0.85, 0.005, 0.0001],
                contype=1,
                conaffinity=1,
            )

        # 6d. 10cm Step-Down & Step-Up Platform (x = +38m)
        target_body.add_geom(
            name="platform_step_10cm",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[2.0, 2.5, 0.05],
            pos=[38.0, lane_y, 0.05],
            material=mat_stair.name,
            friction=[0.8, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

    # --- 7. STADIUM STAIRS & SLOPES (SIDELINE SECTOR y = -22m) ---
    if add_stairs:
        feature_y = -22.0

        # 7a. 4-Step Stadium Stairs (step rise 8cm, step run 35cm, total rise 32cm)
        stair_x_start = -20.0
        for s_idx in range(4):
            s_h = 0.08 * (s_idx + 1)
            target_body.add_geom(
                name=f"stadium_stair_{s_idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.175, 3.5, s_h / 2.0],
                pos=[stair_x_start + s_idx * 0.35, feature_y, s_h / 2.0],
                material=mat_stair.name,
                friction=[0.85, 0.005, 0.0001],
                contype=1,
                conaffinity=1,
            )

        # 7b. 10° and 15° Sloped Entrance Ramps (at x = +5m and +18m)
        ang10 = math.radians(10.0)
        target_body.add_geom(
            name="ramp_10deg",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[1.5, 3.0, 0.02],
            pos=[5.0, feature_y, 0.15],
            quat=[math.cos(ang10 / 2.0), 0.0, math.sin(ang10 / 2.0), 0.0],
            material=mat_ramp.name,
            friction=[0.85, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

        ang15 = math.radians(-15.0)
        target_body.add_geom(
            name="ramp_15deg",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[1.5, 3.0, 0.02],
            pos=[18.0, feature_y, 0.22],
            quat=[math.cos(ang15 / 2.0), 0.0, math.sin(ang15 / 2.0), 0.0],
            material=mat_ramp.name,
            friction=[0.85, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )

        # 7c. Stepping Stones (at x in [-38m, -34.5m])
        for stone_i in range(6):
            target_body.add_geom(
                name=f"stepping_stone_{stone_i}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.35, 0.05],
                pos=[-38.0 + stone_i * 0.70, feature_y + (0.3 if stone_i % 2 == 0 else -0.3), 0.05],
                material=mat_stone.name,
                friction=[0.8, 0.005, 0.0001],
                contype=1,
                conaffinity=1,
            )

    # --- 8. REACTIVE WIND INDICATOR FLAGS ---
    if add_flags:
        flag_x_coords = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
        for idx_fx, fx in enumerate(flag_x_coords):
            for idx_fy, fy in enumerate((-35.5, 35.5)):
                v_w, _ = get_regional_wind(fx, fy)
                wind_angle = math.atan2(float(v_w[1]), float(v_w[0]))
                quat_flag = [math.cos(wind_angle / 2.0), 0.0, 0.0, math.sin(wind_angle / 2.0)]
                flag_suffix = f"{idx_fx}_{'pos' if fy > 0 else 'neg'}"
                target_body.add_geom(
                    name=f"flagpole_{flag_suffix}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.018, 0.8],
                    pos=[fx, fy, 0.8],
                    material=mat_post.name,
                    contype=0,
                    conaffinity=0,
                )
                target_body.add_geom(
                    name=f"flag_cloth_{flag_suffix}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.25, 0.005, 0.12],
                    pos=[fx + 0.25 * math.cos(wind_angle), fy + 0.25 * math.sin(wind_angle), 1.5],
                    quat=quat_flag,
                    material=mat_flag.name,
                    contype=0,
                    conaffinity=0,
                )

        # 4 Corner Flags
        for cx in (-52.5, 52.5):
            for cy in (-34.0, 34.0):
                c_suffix = f"{'e' if cx > 0 else 'w'}_{'n' if cy > 0 else 's'}"
                v_w, _ = get_regional_wind(cx, cy)
                wind_angle = math.atan2(float(v_w[1]), float(v_w[0]))
                quat_flag = [math.cos(wind_angle / 2.0), 0.0, 0.0, math.sin(wind_angle / 2.0)]
                target_body.add_geom(
                    name=f"corner_flagpole_{c_suffix}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=[0.015, 0.75],
                    pos=[cx, cy, 0.75],
                    rgba=[0.9, 0.9, 0.2, 1.0],
                    contype=0,
                    conaffinity=0,
                )
                target_body.add_geom(
                    name=f"corner_flag_cloth_{c_suffix}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.20, 0.005, 0.10],
                    pos=[cx + 0.20 * math.cos(wind_angle), cy + 0.20 * math.sin(wind_angle), 1.4],
                    quat=quat_flag,
                    rgba=[0.9, 0.8, 0.1, 1.0],
                    contype=0,
                    conaffinity=0,
                )

    # --- 9. LIGHTING ---
    if add_lights:
        wb.add_light(
            name="sun_directional",
            pos=[20.0, -30.0, 50.0],
            dir=[-0.3, 0.4, -1.0],
            diffuse=[0.90, 0.90, 0.85],
            ambient=[0.35, 0.35, 0.35],
            specular=[0.15, 0.15, 0.15],
        )
        wb.add_light(
            name="ambient_fill",
            pos=[-30.0, 30.0, 40.0],
            dir=[0.3, -0.4, -1.0],
            diffuse=[0.40, 0.40, 0.45],
            ambient=[0.20, 0.20, 0.20],
        )


# ==============================================================================
# 3. MJLAB SUBTERRAIN CONFIGURATION
# ==============================================================================

@dataclass(kw_only=True)
class FootballFieldTerrainCfg(SubTerrainCfg):
    """SubTerrain configuration for mjlab multi-terrain curriculum training."""

    seed: int = 42
    add_heightfield: bool = True
    add_stony_path: bool = True
    add_friction_patches: bool = True
    add_markings: bool = True
    add_goals: bool = True
    add_obstacles: bool = True
    add_stairs: bool = True
    add_flags: bool = True

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty, rng
        body = spec.body("terrain")
        if body is None:
            body = spec.worldbody.add_body(name="terrain")

        sx = float(self.size[0])
        sy = float(self.size[1])

        geometries = []

        # Turf slab
        slab = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[sx / 2.0, sy / 2.0, 0.25],
            pos=[sx / 2.0, sy / 2.0, -0.25],
            friction=[0.8, 0.005, 0.0001],
            rgba=[0.19, 0.54, 0.22, 1.0],
            contype=1,
            conaffinity=1,
        )
        geometries.append(TerrainGeometry(geom=slab, color=(0.19, 0.54, 0.22, 1.0)))

        # Grass stripes
        stripe_w = 4.0
        n_stripes = int(math.ceil(sx / stripe_w))
        for i in range(n_stripes):
            cx = (i + 0.5) * stripe_w
            w = min(stripe_w, sx - (cx - stripe_w / 2.0))
            if w <= 0:
                continue
            c = (0.16, 0.48, 0.18, 1.0) if i % 2 == 0 else (0.22, 0.58, 0.24, 1.0)
            stripe = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[w / 2.0, sy / 2.0, 0.0005],
                pos=[cx, sy / 2.0, 0.0005],
                rgba=list(c),
                contype=0,
                conaffinity=0,
            )
            geometries.append(TerrainGeometry(geom=stripe, color=c))

        # Origin is the kickoff spot at tile center
        origin = np.array([sx / 2.0, sy / 2.0, 0.0])
        return TerrainOutput(origin=origin, geometries=geometries)
