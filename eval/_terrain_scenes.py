"""Realistic eval terrains for DHAV-1W sim2sim videos / stress tests.

The stock ``_scene_builder.py uneven`` scene is a 16 m x 16 m patch of smooth,
half-buried spheres: wheel-friendly domes that a fast robot leaves after ~5 s,
and nothing with a sharp edge. The spec asks for "uneven terrain, up to ~10 cm
obstacles" and the final run is on a football field, so this module adds long
CORRIDORS (robot drives +x from a flat spawn pad) of every kind:

* ``domes``  -- smooth half-buried spheres (the stock style) over 70 m.
* ``blocks`` -- SHARP-edged boxes, random size / yaw, height in [h_min, h_max].
* ``curbs``  -- full-width raised slabs (step up, then step down) at escalating
                heights 4, 6, 8, 10, 12 cm: the cleanest sharp-edge test.
* ``field``  -- football-field-like heightfield: long-wavelength undulation
                (a few cm over metres) plus fine roughness, tapered to the floor.
* ``field_rough`` -- worn pitch: undulation + 3-5 cm ruts/clumps every 0.2-0.6 m.
* ``course`` -- one obstacle course: domes -> blocks -> curbs.

Scenes are written next to the robot XML (meshdir resolution, see
``_scene_builder``). CLI::

    python scripts/_terrain_scenes.py all            # writes every scene
    python scripts/_terrain_scenes.py blocks --h-max 0.12
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from _scene_builder import _FLOOR_GEOM, _SCENE_LIGHT, _scene_header, write_scene

SPAWN_PAD = 3.0      # flat run-up before the first obstacle [m]
LENGTH = 70.0        # corridor length [m] (15 s at 4.5 m/s)
HALF_WIDTH = 4.0     # corridor half-width [m]


def _wrap(name: str, body: str, assets: str = "", robot: str = "dhav1w") -> str:
    return (
        _scene_header(name, robot)
        + (f"  <asset>\n{assets}  </asset>\n" if assets else "")
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + body
        + "  </worldbody>\n</mujoco>\n"
    )


# --------------------------------------------------------------------- domes
def domes_geoms(x0, x1, noise_height, rng, spacing=0.55, prefix="dome"):
    out, k = [], 0
    for x in np.arange(x0, x1, spacing):
        for y in np.arange(-HALF_WIDTH, HALF_WIDTH, spacing):
            xx = x + rng.uniform(-0.35, 0.35) * spacing
            yy = y + rng.uniform(-0.35, 0.35) * spacing
            h = rng.uniform(0.35, 1.0) * noise_height
            r = 0.28 * rng.uniform(0.8, 1.4)
            out.append(
                f'    <geom name="{prefix}_{k}" type="sphere" size="{r:.3f}" '
                f'pos="{xx:.3f} {yy:.3f} {h - r:.4f}" material="stair" contype="1" conaffinity="1"/>\n'
            )
            k += 1
    return "".join(out)


# -------------------------------------------------------------------- blocks
def blocks_geoms(x0, x1, h_min, h_max, rng, spacing=0.9, fill=0.55, prefix="block"):
    """Sharp boxes from the floor up to h, random footprint 0.2-0.9 m and yaw."""
    out, k = [], 0
    for x in np.arange(x0, x1, spacing):
        for y in np.arange(-HALF_WIDTH, HALF_WIDTH, spacing):
            if rng.uniform() > fill:
                continue
            h = rng.uniform(h_min, h_max)
            sx, sy = rng.uniform(0.10, 0.45, size=2)
            yaw = rng.uniform(0, 180)
            xx = x + rng.uniform(-0.3, 0.3) * spacing
            yy = y + rng.uniform(-0.3, 0.3) * spacing
            out.append(
                f'    <geom name="{prefix}_{k}" type="box" size="{sx:.3f} {sy:.3f} {h / 2:.4f}" '
                f'pos="{xx:.3f} {yy:.3f} {h / 2:.4f}" euler="0 0 {yaw:.1f}" '
                f'material="stair" contype="1" conaffinity="1"/>\n'
            )
            k += 1
    return "".join(out)


# --------------------------------------------------------------------- curbs
def curbs_geoms(x0, heights, slab_len=2.5, gap=3.5, prefix="curb"):
    """Full-width slabs: step UP onto h, ride slab_len, step DOWN. Returns (xml, x_end)."""
    out, x = [], x0
    for k, h in enumerate(heights):
        cx = x + slab_len / 2
        out.append(
            f'    <geom name="{prefix}_{k}" type="box" size="{slab_len / 2:.3f} {HALF_WIDTH:.3f} {h / 2:.4f}" '
            f'pos="{cx:.3f} 0 {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>\n'
        )
        x += slab_len + gap
    return "".join(out), x


# --------------------------------------------------------------------- stairs
def stairs_geoms(x0, flights=((0.08, 0.40), (0.12, 0.35), (0.17, 0.28)), n_steps=5,
                 landing=3.0, gap=4.0, prefix="stair"):
    """Full-width staircases: n_steps up (rise, tread), a landing, n_steps down, flat gap."""
    out, x, k = [], x0, 0

    def box(x_a, x_b, h):
        nonlocal k
        out.append(
            f'    <geom name="{prefix}_{k}" type="box" size="{(x_b - x_a) / 2:.3f} {HALF_WIDTH:.3f} {h / 2:.4f}" '
            f'pos="{(x_a + x_b) / 2:.3f} 0 {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>\n'
        )
        k += 1

    for rise, tread in flights:
        top = x + n_steps * tread + landing + n_steps * tread
        for i in range(1, n_steps + 1):   # step i spans from its nosing up to its mirror going down
            box(x + (i - 1) * tread, top - (i - 1) * tread, i * rise)
        x = top + gap
    return "".join(out), x


# --------------------------------------------------------------------- extreme
def extreme_geoms(rng, x0=10.0, prefix="xt"):
    """Fun stress course: stairs up -> landing -> DROP (no stairs down), with obstacle fields
    between. Sections: 4x10 cm stairs + 0.40 m drop, blocks, 5x12 cm stairs + 0.60 m drop,
    domes + curbs, 4x17 cm stairs + 0.68 m drop, blocks. Returns (xml, sections)."""
    out, x, k, sec = [], x0, 0, []

    def box(x_a, x_b, z_top, name="box"):
        nonlocal k
        out.append(
            f'    <geom name="{prefix}_{name}_{k}" type="box" size="{(x_b - x_a) / 2:.3f} {HALF_WIDTH:.3f} {z_top / 2:.4f}" '
            f'pos="{(x_a + x_b) / 2:.3f} 0 {z_top / 2:.4f}" material="stair" contype="1" conaffinity="1"/>\n'
        )
        k += 1

    def stairs_then_drop(rise, tread, n, landing):
        nonlocal x
        a = x
        end = x + n * tread + landing
        for i in range(1, n + 1):
            box(x + (i - 1) * tread, end, i * rise, "step")
        sec.append((f"{n}x{rise * 100:.0f} cm stairs + {n * rise:.2f} m drop", a, end))
        x = end

    def field(kind, length, label):
        nonlocal x
        a = x
        if kind == "blocks":
            out.append(blocks_geoms(x + 1.0, x + length, 0.05, 0.10, rng, prefix=f"{prefix}_blk{k}"))
        else:
            out.append(domes_geoms(x + 1.0, x + length, 0.08, rng, prefix=f"{prefix}_dome{k}"))
        sec.append((label, a, x + length))
        x += length

    stairs_then_drop(0.10, 0.50, 4, 3.0)
    field("blocks", 8.0, "blocks 5-10 cm")
    stairs_then_drop(0.12, 0.45, 5, 3.0)
    field("domes", 6.0, "domes 8 cm")
    xml, x_end = curbs_geoms(x + 1.0, [0.08, 0.12], slab_len=2.0, gap=2.5, prefix=f"{prefix}_curb")
    out.append(xml); sec.append(("curbs 8 / 12 cm", x, x_end)); x = x_end
    stairs_then_drop(0.17, 0.40, 4, 3.0)
    field("blocks", 10.0, "blocks 5-10 cm")
    return "".join(out), sec


# --------------------------------------------------------------------- field
def _value_noise(nx, ny, cell, rng):
    """Bilinear value noise on an (ny, nx) grid with feature size ``cell`` samples."""
    gx, gy = nx // cell + 2, ny // cell + 2
    g = rng.uniform(-1, 1, size=(gy, gx))
    xs = np.arange(nx) / cell
    ys = np.arange(ny) / cell
    x0, y0 = xs.astype(int), ys.astype(int)
    tx, ty = xs - x0, ys - y0
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)  # smoothstep
    a = g[np.ix_(y0, x0)]
    b = g[np.ix_(y0, x0 + 1)]
    c = g[np.ix_(y0 + 1, x0)]
    d = g[np.ix_(y0 + 1, x0 + 1)]
    top = a + (b - a) * tx[None, :]
    bot = c + (d - c) * tx[None, :]
    return top + (bot - top) * ty[:, None]


GRASS_MAT = '    <material name="grass" rgba="0.30 0.55 0.25 1" specular="0.3" shininess="0.2"/>\n'


def field_hfield(rng, x0=SPAWN_PAD, length=LENGTH, res=0.1, amp_long=0.04, amp_fine=0.015,
                 amp_rut=0.0, name="field"):
    """Football-field-like heightfield: undulation (~3-6 m features, +-amp_long)
    plus fine roughness (~0.3-0.5 m, +-amp_fine), tapered to 0 over 1.5 m at the
    edges so it meets the floor without a step. Returns (asset_xml, geom_xml)."""
    nx, ny = int(length / res), int(2 * HALF_WIDTH / res)
    z = (amp_long * _value_noise(nx, ny, int(4.0 / res), rng)
         + 0.5 * amp_long * _value_noise(nx, ny, int(2.0 / res), rng)
         + amp_fine * _value_noise(nx, ny, int(0.4 / res), rng)
         + amp_rut * _value_noise(nx, ny, max(2, int(0.25 / res)), rng))
    z -= z.min()
    taper_x = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) * res / 1.5, 0, 1)
    taper_y = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) * res / 1.5, 0, 1)
    z *= taper_y[:, None] * taper_x[None, :]
    zmax = float(z.max())
    elev = z / zmax  # in [0, 1]; min 0 at the tapered edges
    vals = " ".join(f"{v:.4f}" for v in elev.ravel())
    asset = GRASS_MAT + (
        f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" '
        f'size="{length / 2:.3f} {HALF_WIDTH:.3f} {zmax:.4f} 0.05" elevation="{vals}"/>\n'
    )
    geom = (
        f'    <geom name="{name}" type="hfield" hfield="{name}_hf" pos="{x0 + length / 2:.3f} 0 0" '
        f'material="grass" contype="1" conaffinity="1"/>\n'
    )
    return asset, geom, zmax


# --------------------------------------------------------------------- build
def build(kind: str, seed: int = 0, noise_height: float = 0.06, h_min: float = 0.04,
          h_max: float = 0.10) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    x1 = SPAWN_PAD + LENGTH
    if kind == "domes":
        name = f"scene_domes_h{int(round(noise_height * 100)):02d}.xml"
        return name, _wrap(name[:-4], domes_geoms(SPAWN_PAD, x1, noise_height, rng))
    if kind == "blocks":
        name = f"scene_blocks_h{int(round(h_max * 100)):02d}.xml"
        return name, _wrap(name[:-4], blocks_geoms(SPAWN_PAD, x1, h_min, h_max, rng))
    if kind == "curbs":
        heights = [0.04, 0.06, 0.08, 0.10, 0.12]
        xml, _ = curbs_geoms(SPAWN_PAD + 2.0, heights + heights)  # two passes of the ladder
        return "scene_curbs.xml", _wrap("scene_curbs", xml)
    if kind == "field":
        asset, geom, zmax = field_hfield(rng)
        print(f"[terrain] field relief {zmax * 100:.1f} cm peak-to-trough")
        return "scene_field.xml", _wrap("scene_field", geom, assets=asset)
    if kind == "field_rough":
        asset, geom, zmax = field_hfield(rng, res=0.05, amp_long=0.05, amp_fine=0.035,
                                         amp_rut=0.025, name="field_rough")
        print(f"[terrain] field_rough relief {zmax * 100:.1f} cm peak-to-trough")
        return "scene_field_rough.xml", _wrap("scene_field_rough", geom, assets=asset)
    if kind == "stairs":
        xml, _ = stairs_geoms(SPAWN_PAD + 2.0)
        return "scene_stairs.xml", _wrap("scene_stairs", xml)
    if kind == "extreme":
        xml, sec = extreme_geoms(rng)
        for label, a, b in sec:
            print(f"[terrain] extreme {a:6.1f}-{b:6.1f} m  {label}")
        return "scene_extreme.xml", _wrap("scene_extreme", xml)
    if kind == "course":
        body = domes_geoms(SPAWN_PAD, 20.0, 0.06, rng, prefix="cdome")
        body += blocks_geoms(22.0, 40.0, 0.04, 0.10, rng, prefix="cblock")
        curbs, _ = curbs_geoms(42.0, [0.06, 0.08, 0.10], prefix="ccurb")
        return "scene_course.xml", _wrap("scene_course", body + curbs)
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["domes", "blocks", "curbs", "field", "field_rough", "course", "stairs", "extreme", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-height", type=float, default=0.06)
    ap.add_argument("--h-min", type=float, default=0.04)
    ap.add_argument("--h-max", type=float, default=0.10)
    a = ap.parse_args()
    jobs = (
        [("domes", dict(noise_height=0.06)), ("domes", dict(noise_height=0.10)),
         ("blocks", dict(h_max=0.10)), ("blocks", dict(h_max=0.12)),
         ("curbs", {}), ("field", {}), ("field_rough", {}), ("course", {})]
        if a.kind == "all"
        else [(a.kind, dict(noise_height=a.noise_height, h_min=a.h_min, h_max=a.h_max))]
    )
    for kind, kw in jobs:
        name, xml = build(kind, seed=a.seed, **kw)
        print(f"[terrain] wrote {write_scene(xml, name)}")


if __name__ == "__main__":
    main()
