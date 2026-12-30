"""Benchmark scenes for selected Hard Worlds: W11, W14, W15, W18, W19, W20.

Follows the benchmark corridor design from _terrain_scenes.py:
  Robot spawns on a 3 m flat spawn pad (x in [0, 3]), then navigates the
  112 m evaluation corridor (x in [3, 115]) across +x.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

import _terrain_scenes as ts
from _terrain_scenes import HALF_WIDTH, SPAWN_PAD as PAD, LENGTH, _wrap, _value_noise

X1 = PAD + LENGTH

ROCK_COLORS = (
    (0.34, 0.33, 0.29, 1.0),
    (0.40, 0.39, 0.34, 1.0),
    (0.45, 0.43, 0.37, 1.0),
    (0.30, 0.30, 0.27, 1.0),
    (0.38, 0.34, 0.29, 1.0),
)


# ------------------------------------------------------------------ W11 Rocks
def w11_rocks_geoms(rng: np.random.Generator, prefix: str = "w11") -> str:
    """W11 Mixed Rocks (Hard): clustered distribution of ~1800 stones (ellipsoids, spheres, boxes)."""
    out = []
    count = 1800
    n_clusters = 50
    centers = [
        (float(rng.uniform(PAD + 1.0, X1 - 1.0)), float(rng.uniform(-HALF_WIDTH + 0.6, HALF_WIDTH - 0.6)), float(rng.uniform(0.5, 1.5)))
        for _ in range(n_clusters)
    ]
    points = []
    attempts = 0
    while len(points) < count and attempts < count * 80:
        attempts += 1
        cx, cy, spread = centers[int(rng.integers(len(centers)))]
        x = float(np.clip(rng.normal(cx, spread * 1.5), PAD + 0.5, X1 - 0.5))
        y = float(np.clip(rng.normal(cy, spread * 1.5), -HALF_WIDTH + 0.2, HALF_WIDTH - 0.2))
        min_gap = float(rng.uniform(0.08, 0.18))
        if all((x - px) ** 2 + (y - py) ** 2 > min_gap ** 2 for px, py in points):
            points.append((x, y))

    for idx, (x, y) in enumerate(points):
        a = float(rng.uniform(0.075, 0.20))
        b = float(rng.uniform(0.07, 0.18))
        h = float(rng.uniform(0.025, 0.05))
        kind = int(rng.choice(3, p=(0.43, 0.34, 0.23)))
        color = ROCK_COLORS[int(rng.integers(len(ROCK_COLORS)))]
        rgba_str = f"{color[0]:.2f} {color[1]:.2f} {color[2]:.2f} {color[3]:.2f}"
        if kind == 0:  # ellipsoid
            out.append(
                f'    <geom name="{prefix}_rk_{idx}" type="ellipsoid" size="{a:.3f} {b:.3f} {h:.3f}" '
                f'pos="{x:.3f} {y:.3f} {h * 0.4:.4f}" friction="0.70 0.02 0.01" priority="3" condim="6" rgba="{rgba_str}"/>\n'
            )
        elif kind == 1:  # sphere
            r = float((a + b) / 2)
            out.append(
                f'    <geom name="{prefix}_rk_{idx}" type="sphere" size="{r:.3f}" '
                f'pos="{x:.3f} {y:.3f} {r * 0.35:.4f}" friction="0.70 0.02 0.01" priority="3" condim="6" rgba="{rgba_str}"/>\n'
            )
        else:  # box
            out.append(
                f'    <geom name="{prefix}_rk_{idx}" type="box" size="{a / 2:.3f} {b / 2:.3f} {h / 2:.3f}" '
                f'pos="{x:.3f} {y:.3f} {h / 2:.4f}" euler="0 0 {float(rng.uniform(-0.3, 0.3)):.3f}" '
                f'friction="0.70 0.02 0.01" priority="3" condim="6" rgba="{rgba_str}"/>\n'
            )
    return "".join(out)


# ---------------------------------------------------------------- W14 Ballast
def w14_ballast_scene(rng: np.random.Generator, name: str = "w14_ballast") -> tuple[str, str]:
    """W14 Railway Ballast (Hard): gravel relief heightfield + angular stones, high friction 0.88."""
    res = 0.08
    nx = int(LENGTH / res)
    ny = int(2 * HALF_WIDTH / res)
    z = (0.015 * _value_noise(nx, ny, max(2, int(0.5 / res)), rng)
         + 0.010 * _value_noise(nx, ny, max(2, int(0.25 / res)), rng))
    zmax = float(z.max())
    elev = z / max(zmax, 1e-6)
    vals = " ".join(f"{v:.4f}" for v in elev.ravel())

    asset = (
        f'    <material name="w14_ballast_mat" rgba="0.38 0.36 0.32 1.0" specular="0.05" shininess="0.1"/>\n'
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}_ground" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
        f'material="w14_ballast_mat" friction="0.88 0.02 0.01" contype="1" conaffinity="1"/>\n'
    )

    # Angular ballast pieces along corridor
    stones = []
    colors = ((0.30, 0.30, 0.28, 1), (0.38, 0.37, 0.34, 1), (0.43, 0.41, 0.37, 1))
    for i in range(250):
        x = float(rng.uniform(PAD + 1.0, X1 - 1.0))
        y = float(rng.uniform(-HALF_WIDTH + 0.4, HALF_WIDTH - 0.4))
        r = float(rng.uniform(0.015, 0.035))
        h = float(rng.uniform(0.012, 0.028))
        c = colors[int(rng.integers(len(colors)))]
        rgba = f"{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} {c[3]:.2f}"
        if i % 2 == 0:
            stones.append(
                f'    <geom name="{name}_st_{i}" type="box" size="{r:.3f} {r * 0.8:.3f} {h:.3f}" '
                f'pos="{x:.3f} {y:.3f} {h:.4f}" friction="0.88 0.02 0.01" priority="3" condim="6" rgba="{rgba}"/>\n'
            )
        else:
            stones.append(
                f'    <geom name="{name}_st_{i}" type="sphere" size="{r:.3f}" '
                f'pos="{x:.3f} {y:.3f} {r * 0.7:.4f}" friction="0.88 0.02 0.01" priority="3" condim="6" rgba="{rgba}"/>\n'
            )

    return asset, geom + "".join(stones)


# -------------------------------------------------------------------- W15 Mud
def w15_mud_scene(rng: np.random.Generator, name: str = "w15_mud") -> tuple[str, str]:
    """W15 Uneven Mud (Hard): variable depth depressions (<5 cm) with water plane and low friction 0.25."""
    res = 0.08
    nx = int(LENGTH / res)
    ny = int(2 * HALF_WIDTH / res)
    depth = 0.020 + 0.025 * _value_noise(nx, ny, max(2, int(1.5 / res)), rng)
    depth = np.clip(depth, 0.015, 0.045)

    z = float(depth.max()) - depth
    zmax = float(z.max())
    elev = z / max(zmax, 1e-6)
    vals = " ".join(f"{v:.4f}" for v in elev.ravel())

    asset = (
        f'    <material name="w15_mud_mat" rgba="0.22 0.17 0.12 1.0" specular="0.2" shininess="0.3"/>\n'
        f'    <material name="w15_water_mat" rgba="0.28 0.24 0.18 0.65" specular="0.8" shininess="0.9"/>\n'
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}_ground" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
        f'material="w15_mud_mat" friction="0.25 0.02 0.01" contype="1" conaffinity="1"/>\n'
        f'    <geom name="{name}_water" type="box" size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} 0.001" '
        f'pos="{PAD + LENGTH / 2:.3f} 0 {zmax - 0.005:.4f}" material="w15_water_mat" contype="0" conaffinity="0"/>\n'
    )
    return asset, geom


# ----------------------------------------------------------------- W18 Valley
def w18_valley_scene(rng: np.random.Generator, name: str = "w18_passage") -> tuple[str, str]:
    """W18 Valley Dirt Passage (Hard): winding corridor with 40 cm raised sides and scattered rocks."""
    res = 0.08
    nx = int(LENGTH / res)
    ny = int(2 * HALF_WIDTH / res)
    x = np.linspace(0, LENGTH, nx, dtype=np.float32)[None, :]
    y = np.linspace(-HALF_WIDTH, HALF_WIDTH, ny, dtype=np.float32)[:, None]

    valley_depth = 0.40
    passage_width = 4.5  # corridor lane width
    passage_center = 1.2 * np.sin(2 * np.pi * x / 28.0) + 0.6 * np.sin(2 * np.pi * x / 14.0)
    dist_from_center = np.abs(y - passage_center)

    transition_width = passage_width / 2
    elevation = np.where(
        dist_from_center < transition_width,
        0.0,
        valley_depth * np.minimum((dist_from_center - transition_width) / (passage_width / 1.5), 1.0)
    )
    # Add roughness and tire tracks
    roughness = 0.025 * _value_noise(nx, ny, max(2, int(0.5 / res)), rng)
    elevation += roughness
    zmax = float(elevation.max())
    elev = elevation / max(zmax, 1e-6)
    vals = " ".join(f"{v:.4f}" for v in elev.ravel())

    asset = (
        f'    <material name="w18_dirt_mat" rgba="0.35 0.28 0.20 1.0" specular="0.1" shininess="0.1"/>\n'
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}_ground" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
        f'material="w18_dirt_mat" friction="0.72 0.02 0.01" priority="2" condim="6"/>\n'
    )

    # Scattered rocks in passage
    rocks = []
    for i in range(35):
        rx = float(rng.uniform(PAD + 2.0, X1 - 2.0))
        ry_center = float(1.2 * np.sin(2 * np.pi * (rx - PAD) / 28.0) + 0.6 * np.sin(2 * np.pi * (rx - PAD) / 14.0))
        ry = float(np.clip(rng.normal(ry_center, 1.2), -HALF_WIDTH + 0.5, HALF_WIDTH - 0.5))
        r_size = float(rng.uniform(0.06, 0.14))
        r_height = float(rng.uniform(0.035, 0.075))
        rocks.append(
            f'    <geom name="{name}_rk_{i}" type="ellipsoid" size="{r_size:.3f} {r_size * 0.8:.3f} {r_height:.3f}" '
            f'pos="{rx:.3f} {ry:.3f} {r_height * 0.4:.4f}" friction="0.75 0.02 0.01" priority="3" condim="6" rgba="0.34 0.32 0.28 1"/>\n'
        )
    return asset, geom + "".join(rocks)


# ------------------------------------------------------------- W19 Grassland Pits
def w19_pits_scene(rng: np.random.Generator, name: str = "w19_pits") -> tuple[str, str]:
    """W19 Grassland with Pits (Hard): 4-5 cm undulation, 3 large shallow pits, dense unexpected bumps."""
    res = 0.08
    nx = int(LENGTH / res)
    ny = int(2 * HALF_WIDTH / res)
    x = np.linspace(0, LENGTH, nx, dtype=np.float32)[None, :]
    y = np.linspace(-HALF_WIDTH, HALF_WIDTH, ny, dtype=np.float32)[:, None]

    base = 0.04 * _value_noise(nx, ny, max(2, int(3.0 / res)), rng) + 0.02 * _value_noise(nx, ny, max(2, int(0.8 / res)), rng)

    # 3 Large shallow pits along corridor
    pit_centers_x = [25.0, 55.0, 85.0]
    pit_centers_y = [float(rng.uniform(-1.0, 1.0)) for _ in pit_centers_x]
    pit_radius = 2.8
    pit_depth = 0.12
    pits = np.zeros_like(base)
    for px, py in zip(pit_centers_x, pit_centers_y):
        d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
        in_pit = d < pit_radius
        norm_d = d / pit_radius
        smooth = 2 * norm_d**3 - 3 * norm_d**2 + 1
        pits = np.maximum(pits, np.where(in_pit, pit_depth * smooth, 0.0))

    # Dense bumps (small, medium, large)
    bumps = np.zeros_like(base)
    for _ in range(40):
        bx = float(rng.uniform(5.0, LENGTH - 5.0))
        by = float(rng.uniform(-HALF_WIDTH + 0.5, HALF_WIDTH - 0.5))
        br = float(rng.uniform(0.3, 0.9))
        bh = float(rng.uniform(0.03, 0.08))
        d = np.sqrt((x - bx) ** 2 + (y - by) ** 2)
        bumps += np.where(d < br, bh * np.cos(np.pi * d / (2 * br)), 0.0)

    elev = base - pits + bumps
    elev -= elev.min()
    zmax = float(elev.max())
    norm_elev = elev / max(zmax, 1e-6)
    vals = " ".join(f"{v:.4f}" for v in norm_elev.ravel())

    asset = (
        f'    <material name="w19_grass_mat" rgba="0.25 0.38 0.18 1.0" specular="0.15" shininess="0.2"/>\n'
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}_ground" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
        f'material="w19_grass_mat" friction="0.75 0.02 0.01" priority="2" condim="6"/>\n'
    )
    return asset, geom


# ----------------------------------------------------------- W20 Grassland Bunkers
def w20_bunkers_scene(rng: np.random.Generator, name: str = "w20_bunkers") -> tuple[str, str]:
    """W20 Grassland with Sand Bunkers (Hard): rolling grass with sand bunker hollows and irregular mounds."""
    res = 0.08
    nx = int(LENGTH / res)
    ny = int(2 * HALF_WIDTH / res)
    x = np.linspace(0, LENGTH, nx, dtype=np.float32)[None, :]
    y = np.linspace(-HALF_WIDTH, HALF_WIDTH, ny, dtype=np.float32)[:, None]

    base = 0.035 * _value_noise(nx, ny, max(2, int(4.0 / res)), rng) + 0.018 * _value_noise(nx, ny, max(2, int(1.0 / res)), rng)

    # Sand bunkers (shallow elongated hollows)
    bunkers = np.zeros_like(base)
    for bx, by, rx, ry, dep in ((22.0, -1.0, 3.2, 1.8, 0.12), (58.0, 0.8, 3.5, 2.0, 0.14), (88.0, -0.5, 3.0, 1.6, 0.11)):
        d = np.sqrt(((x - bx) / rx) ** 2 + ((y - by) / ry) ** 2)
        bunkers = np.maximum(bunkers, np.where(d < 1.0, dep * (1.0 - d**2), 0.0))

    # Irregular mounds
    mounds = np.zeros_like(base)
    for _ in range(12):
        mx = float(rng.uniform(6.0, LENGTH - 6.0))
        my = float(rng.uniform(-HALF_WIDTH + 0.6, HALF_WIDTH - 0.6))
        mr = float(rng.uniform(0.6, 1.4))
        mh = float(rng.uniform(0.04, 0.09))
        d = np.sqrt((x - mx) ** 2 + (y - my) ** 2)
        mounds += np.where(d < mr, mh * (1.0 - (d / mr) ** 2), 0.0)

    elev = base - bunkers + mounds
    elev -= elev.min()
    zmax = float(elev.max())
    norm_elev = elev / max(zmax, 1e-6)
    vals = " ".join(f"{v:.4f}" for v in norm_elev.ravel())

    asset = (
        f'    <material name="w20_grass_mat" rgba="0.27 0.36 0.20 1.0" specular="0.15" shininess="0.2"/>\n'
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{LENGTH / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}_ground" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
        f'material="w20_grass_mat" friction="0.75 0.02 0.01" priority="2" condim="6"/>\n'
    )
    return asset, geom


# ------------------------------------------------------------------- Dispatch
BUILDERS = {
    "w11_rocks": lambda rng, name: ("", w11_rocks_geoms(rng, prefix=name)),
    "w14_ballast": lambda rng, name: w14_ballast_scene(rng, name=name),
    "w15_mud": lambda rng, name: w15_mud_scene(rng, name=name),
    "w18_passage": lambda rng, name: w18_valley_scene(rng, name=name),
    "w19_pits": lambda rng, name: w19_pits_scene(rng, name=name),
    "w20_bunkers": lambda rng, name: w20_bunkers_scene(rng, name=name),
}


def build(key: str, seed: int = 0) -> str:
    """Build a standalone MuJoCo XML for the specified Hard World."""
    if key not in BUILDERS:
        raise ValueError(f"unknown world scene key {key!r}, expected one of {list(BUILDERS.keys())}")
    rng = np.random.default_rng(seed)
    name = f"scene_bench_{key}"
    assets, body = BUILDERS[key](rng, name)
    return _wrap(name, body, assets=assets)
