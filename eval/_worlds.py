"""Full outdoor worlds for sim2sim evaluation: grassland, desert, mud.

Each world is a complete scene, not a corridor in a void:

* an INNER heightfield (the 112 m test corridor the robot drives, 5 cm cells) with the
  world's own ground shape -- hummocks and pits (grass), dunes + wind ripples (desert),
  tyre ruts + puddle hollows (mud);
* an OUTER heightfield (240 m x 160 m, 0.5 m cells) for the landscape around it: rolling
  hills, big dunes, a flat swamp;
* procedurally generated ground textures (PNG, written next to the scene), sky, sun,
  haze per world;
* scenery (visual only): trees, bushes, fences / cacti, boulders / dead trees, reeds, logs;
* physical detail where it matters: half-buried STONES in the desert gravel patches are
  real collision geoms; puddle WATER is drawn in the mud hollows;
* a SURFACE MAP (``<scene>.surface.npz``) giving, per 10 cm cell, wheel friction, rolling
  resistance, contact softness and drag (grass blades / puddle water) plus the height of the
  grass blades drawn in the video. ``sim2sim_mujoco_dhav1w.py`` loads it automatically, so
  the mud you see is the mud the wheels feel.

Physics numbers are engineering estimates (no robot data on these surfaces): rolling
resistance Crr 0.04-0.06 short grass, 0.10-0.12 tall grass, 0.12-0.20 loose sand, 0.15-0.30
mud; wheel friction 0.7-0.9 dry grass, 0.5 sand, 0.25-0.45 wet mud.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from _scene_builder import ROBOTS
from _terrain_scenes import _value_noise

PAD = 3.0
LENGTH = 112.0
IN_HW = 5.0            # inner corridor half-width [m]
IN_RES = 0.05
OUT_X = (-60.0, 180.0)
OUT_Y = (-80.0, 80.0)
OUT_RES = 0.5
MAP_RES = 0.10
MAP_X = (-5.0, 125.0)
MAP_Y = (-6.0, 6.0)


# ------------------------------------------------------------------ helpers
def _noise(shape, cell, rng):
    ny, nx = shape
    return _value_noise(nx, ny, max(2, int(cell)), rng)


def _taper(nx, ny, res, w):
    tx = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) * res / w, 0, 1)
    ty = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) * res / w, 0, 1)
    return ty[:, None] * tx[None, :]


def _hfield_xml(name, z, cx, cy, hx, hy, material, collide=True):
    z = np.asarray(z, float)
    zmax = max(float(z.max()), 1e-3)
    vals = " ".join(f"{v:.4f}" for v in (np.clip(z, 0, None) / zmax).ravel())
    ny, nx = z.shape
    asset = (f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{nx}" size="{hx:.3f} {hy:.3f} {zmax:.4f} 0.1" '
             f'elevation="{vals}"/>\n')
    c = 'contype="1" conaffinity="1"' if collide else 'contype="0" conaffinity="0"'
    geom = (f'    <geom name="{name}" type="hfield" hfield="{name}_hf" pos="{cx:.3f} {cy:.3f} 0" '
            f'material="{material}" {c}/>\n')
    return asset, geom


class Ground:
    """Height lookup over the inner + outer fields (inner wins inside the corridor)."""

    def __init__(self, z_in, z_out):
        self.z_in, self.z_out = z_in, z_out

    def h(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        j = np.clip(((x - PAD) / IN_RES).astype(int), 0, self.z_in.shape[1] - 1)
        i = np.clip(((y + IN_HW) / IN_RES).astype(int), 0, self.z_in.shape[0] - 1)
        inside = (x >= PAD) & (x <= PAD + LENGTH) & (np.abs(y) <= IN_HW)
        jo = np.clip(((x - OUT_X[0]) / OUT_RES).astype(int), 0, self.z_out.shape[1] - 1)
        io = np.clip(((y - OUT_Y[0]) / OUT_RES).astype(int), 0, self.z_out.shape[0] - 1)
        return np.where(inside, self.z_in[i, j], self.z_out[io, jo])


def _outer(rng, amp, cell_m, keep_flat=6.5):
    nx, ny = int((OUT_X[1] - OUT_X[0]) / OUT_RES), int((OUT_Y[1] - OUT_Y[0]) / OUT_RES)
    z = amp * (_noise((ny, nx), cell_m / OUT_RES, rng) + 0.5 * _noise((ny, nx), cell_m / 2 / OUT_RES, rng) + 1.5)
    ys = OUT_Y[0] + np.arange(ny) * OUT_RES
    xs = OUT_X[0] + np.arange(nx) * OUT_RES
    # flat (z = 0) band around the corridor, rising over 15 m
    dy = np.clip((np.abs(ys) - keep_flat) / 15.0, 0, 1)
    dx = np.clip(np.maximum(-5.0 - xs, xs - 122.0) / 15.0, 0, 1)
    w = np.maximum(dy[:, None], dx[None, :])
    return z * (w * w * (3 - 2 * w))


# ------------------------------------------------------------------ textures
def _save_png(path: Path, rgb) -> None:
    """Atomic write (parallel benchmark workers build the same scene)."""
    tmp = path.with_name(f".{path.stem}.{np.random.randint(1 << 30)}.png")
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(tmp)
    tmp.replace(path)


def _tex(path: Path, kind: str, seed: int = 0, n: int = 512):
    rng = np.random.default_rng(seed)
    f = lambda c: _noise((n, n), c, rng)  # noqa: E731
    if kind == "grass":
        base = 0.55 * f(64) + 0.3 * f(16) + 0.25 * f(4)
        streak = np.repeat(rng.uniform(-1, 1, (n, n // 2)), 2, axis=1) * 0.25
        g = base + streak
        rgb = np.stack([0.20 + 0.06 * g, 0.42 + 0.10 * g, 0.13 + 0.04 * g], -1)
    elif kind == "dirt":
        g = 0.5 * f(48) + 0.3 * f(8) + 0.3 * rng.uniform(-1, 1, (n, n))
        rgb = np.stack([0.42 + 0.06 * g, 0.33 + 0.05 * g, 0.22 + 0.04 * g], -1)
    elif kind == "sand":
        yy = np.arange(n)[:, None]
        ripple = 0.15 * np.sin(2 * np.pi * (yy / 22.0 + 0.6 * f(96)))
        g = 0.5 * f(80) + 0.2 * f(6) + ripple + 0.15 * rng.uniform(-1, 1, (n, n))
        rgb = np.stack([0.80 + 0.06 * g, 0.66 + 0.06 * g, 0.44 + 0.05 * g], -1)
    elif kind == "gravel":
        g = 0.4 * f(10) + 0.4 * f(4) + 0.4 * rng.uniform(-1, 1, (n, n))
        rgb = np.stack([0.52 + 0.10 * g, 0.47 + 0.09 * g, 0.40 + 0.08 * g], -1)
    elif kind == "mud":
        g = 0.5 * f(64) + 0.3 * f(12) + 0.2 * rng.uniform(-1, 1, (n, n))
        wet = np.clip(f(40) * 2.0, 0, 1)[..., None]
        rgb = np.stack([0.26 + 0.05 * g, 0.19 + 0.04 * g, 0.12 + 0.03 * g], -1) * (1 - 0.35 * wet)
    else:
        raise ValueError(kind)
    _save_png(path, rgb)


# ------------------------------------------------------------------ strip paint
def _paint_grass(sv, rel):
    tall = np.clip((sv["blade_h"] - 0.06) / 0.09, 0, 1)
    grass = np.stack([0.24 - 0.06 * tall, 0.46 - 0.06 * tall, 0.14 - 0.03 * tall], -1)
    dirt = np.array([0.45, 0.35, 0.23])
    return np.where((sv["blade_h"] > 0.01)[..., None], grass, dirt) * (1 + 1.5 * rel[..., None])


def _paint_desert(sv, rel):
    loose = np.clip((sv["crr"] - 0.08) / 0.10, 0, 1)[..., None]
    sand = np.array([0.76, 0.60, 0.38]) * (1 - loose) + np.array([0.88, 0.76, 0.54]) * loose
    gravel = np.array([0.55, 0.49, 0.40])
    return np.where((sv["mu"] > 0.6)[..., None], gravel, sand) * (1 + 1.2 * rel[..., None])


def _paint_mud(sv, rel):
    wet = np.clip((sv["crr"] - 0.08) / 0.17, 0, 1)[..., None]
    crust, soup = np.array([0.38, 0.29, 0.19]), np.array([0.15, 0.10, 0.06])
    col = crust * (1 - wet) + soup * wet
    water = np.array([0.17, 0.14, 0.10])
    col = np.where((sv["drag_h"] > 0.005)[..., None], water, col)
    return col * (1 + 2.5 * np.clip(rel, -0.2, 0.2)[..., None])


PAINT = {"grass": _paint_grass, "desert": _paint_desert, "mud": _paint_mud}


def _strip_texture(path: Path, world: str, z_in, smap: dict, seed: int, px: float = 0.03):
    """One texture over the whole test strip (no tiling): colour from the surface map under
    each pixel (dirt / grass, loose sand / gravel, crust / wet mud / water), darkened in
    hollows, times fine grain noise. Image column = +x, row 0 = +y (MuJoCo's v axis)."""
    W, H = int(LENGTH / px), int(2 * IN_HW / px)
    xs = PAD + (np.arange(W) + 0.5) * px
    ys = IN_HW - (np.arange(H) + 0.5) * px          # row 0 at +y
    X, Y = np.meshgrid(xs, ys)
    j = np.clip(((X - float(smap["x0"])) / float(smap["res"])).astype(int), 0, smap["mu"].shape[1] - 1)
    i = np.clip(((Y - float(smap["y0"])) / float(smap["res"])).astype(int), 0, smap["mu"].shape[0] - 1)
    sv = {k: smap[k][i, j] for k in ("mu", "crr", "drag_h", "blade_h")}
    zi = np.clip(((Y + IN_HW) / IN_RES).astype(int), 0, z_in.shape[0] - 1)
    zj = np.clip(((X - PAD) / IN_RES).astype(int), 0, z_in.shape[1] - 1)
    zz = z_in[zi, zj]
    from scipy.ndimage import uniform_filter
    rel = zz - uniform_filter(zz, size=41)            # height vs ~1.2 m neighbourhood
    col = PAINT[world](sv, rel)
    rng = np.random.default_rng(seed)
    grain = 1 + 0.10 * _noise((H, W), 4, rng) + 0.06 * rng.uniform(-1, 1, (H, W))
    _save_png(path, col * grain[..., None])


# ------------------------------------------------------------------ scenery
def _tree(k, x, y, z, rng):
    h = rng.uniform(3.0, 6.0)
    s = (f'    <geom name="tr{k}" type="cylinder" size="{rng.uniform(0.12, 0.25):.2f} {h / 2:.2f}" '
         f'pos="{x:.2f} {y:.2f} {z + h / 2:.2f}" rgba="0.33 0.22 0.12 1" contype="0" conaffinity="0"/>\n')
    for c in range(3):
        r = rng.uniform(1.0, 2.0)
        g = rng.uniform(0.25, 0.42)
        s += (f'    <geom name="tc{k}_{c}" type="ellipsoid" size="{r:.2f} {r * rng.uniform(0.8, 1.2):.2f} '
              f'{r * 0.8:.2f}" pos="{x + rng.uniform(-0.8, 0.8):.2f} {y + rng.uniform(-0.8, 0.8):.2f} '
              f'{z + h + rng.uniform(-0.6, 0.6):.2f}" rgba="0.12 {g:.2f} 0.10 1" contype="0" conaffinity="0"/>\n')
    return s


def _bush(k, x, y, z, rng, rgb=(0.15, 0.35, 0.12)):
    r = rng.uniform(0.3, 0.8)
    return (f'    <geom name="bu{k}" type="ellipsoid" size="{r:.2f} {r * 1.2:.2f} {r * 0.7:.2f}" '
            f'pos="{x:.2f} {y:.2f} {z + r * 0.4:.2f}" rgba="{rgb[0]} {rgb[1] + rng.uniform(-.05, .05):.2f} '
            f'{rgb[2]} 1" contype="0" conaffinity="0"/>\n')


def _rock(k, x, y, z, rng, size=(0.4, 2.0), rgb=(0.48, 0.45, 0.42)):
    r = rng.uniform(*size)
    q = rng.uniform(-1, 1, 4)
    q /= np.linalg.norm(q)
    v = rng.uniform(-0.05, 0.05)
    return (f'    <geom name="rk{k}" type="ellipsoid" size="{r:.2f} {r * rng.uniform(0.6, 1.0):.2f} '
            f'{r * rng.uniform(0.4, 0.7):.2f}" pos="{x:.2f} {y:.2f} {z + r * 0.2:.2f}" '
            f'quat="{q[0]:.3f} {q[1]:.3f} {q[2]:.3f} {q[3]:.3f}" '
            f'rgba="{rgb[0] + v:.2f} {rgb[1] + v:.2f} {rgb[2] + v:.2f} 1" contype="0" conaffinity="0"/>\n')


def _cactus(k, x, y, z, rng):
    h = rng.uniform(1.5, 3.5)
    r = rng.uniform(0.12, 0.2)
    col = 'rgba="0.22 0.42 0.20 1" contype="0" conaffinity="0"'
    s = f'    <geom name="ca{k}" type="capsule" size="{r:.2f} {h / 2:.2f}" pos="{x:.2f} {y:.2f} {z + h / 2:.2f}" {col}/>\n'
    for a in range(rng.integers(1, 3)):
        side = 1 if a == 0 else -1
        ah = rng.uniform(0.4, 0.9)
        hz = z + rng.uniform(0.4, 0.7) * h
        s += (f'    <geom name="ca{k}_h{a}" type="capsule" size="{r * 0.8:.2f} 0.25" pos="{x + side * 0.3:.2f} '
              f'{y:.2f} {hz:.2f}" euler="0 1.5708 0" {col}/>\n'
              f'    <geom name="ca{k}_v{a}" type="capsule" size="{r * 0.8:.2f} {ah / 2:.2f}" '
              f'pos="{x + side * 0.55:.2f} {y:.2f} {hz + ah / 2:.2f}" {col}/>\n')
    return s


def _dead_tree(k, x, y, z, rng):
    h = rng.uniform(2.5, 5.0)
    col = 'rgba="0.25 0.20 0.16 1" contype="0" conaffinity="0"'
    s = f'    <geom name="dt{k}" type="capsule" size="0.12 {h / 2:.2f}" pos="{x:.2f} {y:.2f} {z + h / 2:.2f}" {col}/>\n'
    for b in range(3):
        L = rng.uniform(0.6, 1.4)
        a = rng.uniform(0, 2 * np.pi)
        el = rng.uniform(0.4, 1.0)
        hz = z + rng.uniform(0.5, 0.95) * h
        dx, dy, dz = np.cos(a) * np.cos(el) * L / 2, np.sin(a) * np.cos(el) * L / 2, np.sin(el) * L / 2
        s += (f'    <geom name="dt{k}_{b}" type="capsule" fromto="{x:.2f} {y:.2f} {hz:.2f} {x + 2 * dx:.2f} '
              f'{y + 2 * dy:.2f} {hz + 2 * dz:.2f}" size="0.05" {col}/>\n')
    return s


def _reeds(k, x, y, z, rng):
    s = ""
    for b in range(7):
        h = rng.uniform(0.6, 1.4)
        ox, oy = rng.uniform(-0.3, 0.3, 2)
        tx, ty = rng.uniform(-0.15, 0.15, 2)
        s += (f'    <geom name="rd{k}_{b}" type="capsule" fromto="{x + ox:.2f} {y + oy:.2f} {z:.2f} '
              f'{x + ox + tx:.2f} {y + oy + ty:.2f} {z + h:.2f}" size="0.012" rgba="0.45 0.48 0.25 1" '
              f'contype="0" conaffinity="0"/>\n')
    return s


def _place(ground, rng, n, ymin, fn, x=(-40.0, 170.0), ymax=70.0):
    s = ""
    for k in range(n):
        xx = rng.uniform(*x)
        yy = rng.choice([-1, 1]) * rng.uniform(ymin, ymax)
        s += fn(k, xx, yy, float(ground.h(xx, yy)), rng)
    return s


# ------------------------------------------------------------------ worlds
def _world_grass(rng):
    ny, nx = int(2 * IN_HW / IN_RES), int(LENGTH / IN_RES)
    xs, ys = np.arange(nx) * IN_RES, np.arange(ny) * IN_RES - IN_HW
    z = (0.06 * _noise((ny, nx), 5.0 / IN_RES, rng) + 0.03 * _noise((ny, nx), 2.5 / IN_RES, rng)
         + 0.04 * _noise((ny, nx), 0.9 / IN_RES, rng) + 0.02 * _noise((ny, nx), 0.22 / IN_RES, rng))
    for _ in range(int(0.25 * LENGTH)):   # pits / hoof holes
        cx, cy = rng.uniform(1.5, LENGTH - 1.5), rng.uniform(-IN_HW + 0.5, IN_HW - 0.5)
        sx, sy = rng.uniform(0.3, 0.7, 2) / 2.355
        z -= rng.uniform(0.06, 0.10) * np.exp(-0.5 * ((xs - cx) / sx) ** 2)[None, :] \
            * np.exp(-0.5 * ((ys - cy) / sy) ** 2)[:, None]
    z = (z - z.min()) * _taper(nx, ny, IN_RES, 1.5)
    out = _outer(rng, amp=4.0, cell_m=40.0)
    ground = Ground(z, out)
    # surface: grass everywhere, height varies 6-15 cm in patches; bare dirt patches
    my, mx = int((MAP_Y[1] - MAP_Y[0]) / MAP_RES), int((MAP_X[1] - MAP_X[0]) / MAP_RES)
    hgt = 0.105 + 0.045 * _noise((my, mx), 6.0 / MAP_RES, rng)
    dirt = _noise((my, mx), 4.0 / MAP_RES, rng) > 0.55
    blade = np.where(dirt, 0.0, hgt)
    surf = dict(mu=np.where(dirt, 0.65, 0.80), crr=np.where(dirt, 0.05, 0.04 + 0.5 * hgt),
                solref=np.where(dirt, 0.025, 0.022), drag_h=blade, drag_c=0.12 * blade / 0.15, blade_h=blade,
                default=dict(mu=0.8, crr=0.08, solref=0.022, drag_h=0.08, drag_c=0.064, blade_h=0.0))
    scenery = (_place(ground, rng, 60, 12, _tree) + _place(ground, rng, 120, 7, _bush)
               + _place(ground, rng, 30, 9, lambda k, x, y, z, r: _rock(k, x, y, z, r, (0.3, 1.2))))
    for i, x in enumerate(np.arange(-4.0, 120.0, 3.0)):   # fence along the corridor
        for side in (-1, 1):
            y = side * 6.2
            zz = float(ground.h(x, y))
            scenery += (f'    <geom name="fp{i}_{side}" type="box" size="0.05 0.05 0.6" pos="{x:.2f} {y:.2f} '
                        f'{zz + 0.6:.2f}" rgba="0.45 0.33 0.2 1" contype="0" conaffinity="0"/>\n')
    for side in (-1, 1):
        for hgt_r in (0.5, 0.95):
            scenery += (f'    <geom name="fr{side}_{hgt_r}" type="box" size="62 0.02 0.04" pos="58 {side * 6.2:.2f} '
                        f'{hgt_r:.2f}" rgba="0.5 0.38 0.24 1" contype="0" conaffinity="0"/>\n')
    style = dict(sky=("0.45 0.65 0.95", "0.85 0.92 1.0"), haze="0.75 0.85 0.95 1", inner="grass_tex",
                 outer="grass_tex", floor="grass_tex", textures={"grass_tex": "grass"})
    return z, out, surf, scenery, style, ""


def _world_desert(rng):
    ny, nx = int(2 * IN_HW / IN_RES), int(LENGTH / IN_RES)
    xs, ys = np.arange(nx) * IN_RES, np.arange(ny) * IN_RES - IN_HW
    dunes = 0.25 * _noise((ny, nx), 14.0 / IN_RES, rng) + 0.10 * _noise((ny, nx), 6.0 / IN_RES, rng)
    ripple = 0.015 * np.sin(2 * np.pi * (xs[None, :] * 0.94 + ys[:, None] * 0.34) / 0.35
                            + 3.0 * _noise((ny, nx), 3.0 / IN_RES, rng))
    z = dunes + ripple + 0.02 * _noise((ny, nx), 0.6 / IN_RES, rng)
    z = (z - z.min()) * _taper(nx, ny, IN_RES, 2.0)
    out = _outer(rng, amp=6.0, cell_m=30.0)
    ground = Ground(z, out)
    my, mx = int((MAP_Y[1] - MAP_Y[0]) / MAP_RES), int((MAP_X[1] - MAP_X[0]) / MAP_RES)
    mxs = MAP_X[0] + np.arange(mx) * MAP_RES
    mys = MAP_Y[0] + np.arange(my) * MAP_RES
    loose = 0.5 + 0.5 * _noise((my, mx), 8.0 / MAP_RES, rng)          # 0 = packed, 1 = loose sand
    gravel = np.zeros((my, mx), bool)
    stones, k = "", 0
    for _ in range(14):   # gravel / stony patches with real half-buried stones
        cx, cy = rng.uniform(8, 112), rng.uniform(-3.5, 3.5)
        rx, ry = rng.uniform(2.5, 6.0), rng.uniform(1.5, 3.5)
        gravel |= (((mxs[None, :] - cx) / rx) ** 2 + ((mys[:, None] - cy) / ry) ** 2) < 1.0
        for _s in range(int(rx * ry * 6)):
            a, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1))
            x, y = cx + r * rx * np.cos(a), cy + r * ry * np.sin(a)
            if not (PAD + 0.5 < x < PAD + LENGTH - 0.5 and abs(y) < IN_HW - 0.3):
                continue
            h = rng.uniform(0.02, 0.06)
            sx, sy = h * rng.uniform(1.0, 2.0), h * rng.uniform(1.0, 2.0)
            zg = float(ground.h(x, y))
            v = rng.uniform(-0.08, 0.08)
            stones += (f'    <geom name="st{k}" type="ellipsoid" size="{sx:.3f} {sy:.3f} {h:.3f}" '
                       f'pos="{x:.3f} {y:.3f} {zg + 0.35 * h:.3f}" euler="0 0 {rng.uniform(0, 3.14):.2f}" '
                       f'rgba="{0.55 + v:.2f} {0.50 + v:.2f} {0.44 + v:.2f} 1" friction="0.9 0.005 0.0001" '
                       f'contype="1" conaffinity="1"/>\n')
            k += 1
    surf = dict(mu=np.where(gravel, 0.65, 0.55 - 0.1 * loose), crr=np.where(gravel, 0.05, 0.08 + 0.10 * loose),
                solref=np.where(gravel, 0.022, 0.025 + 0.012 * loose), drag_h=np.zeros((my, mx)),
                drag_c=np.zeros((my, mx)), blade_h=np.zeros((my, mx)), gravel=gravel,
                default=dict(mu=0.5, crr=0.15, solref=0.035, drag_h=0.0, drag_c=0.0, blade_h=0.0))
    scenery = (_place(ground, rng, 70, 8, _cactus)
               + _place(ground, rng, 50, 8, lambda k, x, y, z, r: _rock(k, x, y, z, r, (0.5, 2.5), (0.62, 0.48, 0.34)))
               + _place(ground, rng, 60, 7, lambda k, x, y, z, r: _bush(k, x, y, z, r, (0.45, 0.42, 0.22))))
    style = dict(sky=("0.55 0.72 0.95", "0.98 0.92 0.80"), haze="0.95 0.88 0.75 1", inner="sand_tex",
                 outer="sand_tex", floor="sand_tex", textures={"sand_tex": "sand"})
    return z, out, surf, scenery + stones, style, ""


def _world_mud(rng):
    ny, nx = int(2 * IN_HW / IN_RES), int(LENGTH / IN_RES)
    xs, ys = np.arange(nx) * IN_RES, np.arange(ny) * IN_RES - IN_HW
    z = (0.05 * _noise((ny, nx), 6.0 / IN_RES, rng) + 0.03 * _noise((ny, nx), 1.2 / IN_RES, rng)
         + 0.015 * _noise((ny, nx), 0.25 / IN_RES, rng))
    wob = 0.3 * np.sin(2 * np.pi * xs / 23.0) + 0.15 * np.sin(2 * np.pi * xs / 7.3)
    for yc in (-0.75, 0.75):   # tractor ruts: two grooves 25 cm wide, 4-8 cm deep, wandering
        d = 0.04 + 0.04 * (0.5 + 0.5 * np.sin(2 * np.pi * xs / 17.0))
        z -= d[None, :] * np.exp(-0.5 * ((ys[:, None] - yc - wob[None, :]) / 0.11) ** 2)
    puddles = []
    for _ in range(int(0.30 * LENGTH)):   # puddle hollows, 1-4 m, 6-12 cm deep
        cx, cy = rng.uniform(4, LENGTH - 2), rng.uniform(-3.5, 3.5)
        rx, ry = rng.uniform(0.6, 2.0), rng.uniform(0.5, 1.4)
        d = rng.uniform(0.06, 0.12)
        z -= d * np.exp(-0.5 * (((xs - cx) / (rx / 1.6)) ** 2)[None, :] - 0.5 * (((ys - cy) / (ry / 1.6)) ** 2)[:, None])
        puddles.append((cx + PAD, cy, rx, ry, d))
    z = (z - z.min()) * _taper(nx, ny, IN_RES, 1.5)
    out = _outer(rng, amp=1.5, cell_m=35.0)
    ground = Ground(z, out)
    my, mx = int((MAP_Y[1] - MAP_Y[0]) / MAP_RES), int((MAP_X[1] - MAP_X[0]) / MAP_RES)
    mxs = MAP_X[0] + np.arange(mx) * MAP_RES
    mys = MAP_Y[0] + np.arange(my) * MAP_RES
    wet = np.clip(0.5 + 0.7 * _noise((my, mx), 5.0 / MAP_RES, rng), 0, 1)   # 0 crust, 1 soup
    water_d = np.zeros((my, mx))
    water = ""
    for k, (cx, cy, rx, ry, d) in enumerate(puddles):
        ell = ((mxs[None, :] - cx) / (0.7 * rx)) ** 2 + ((mys[:, None] - cy) / (0.7 * ry)) ** 2
        depth = np.clip(d * 0.6 * (1 - ell), 0, None)
        water_d = np.maximum(water_d, depth)
        zc = float(ground.h(cx, cy))
        water += (f'    <geom name="pw{k}" type="ellipsoid" size="{0.80 * rx:.2f} {0.80 * ry:.2f} 0.004" '
                  f'pos="{cx:.2f} {cy:.2f} {zc + 0.6 * d:.3f}" material="water" contype="0" conaffinity="0"/>\n')
    inw = water_d > 0.005
    surf = dict(mu=np.where(inw, 0.25, 0.65 - 0.35 * wet), crr=np.where(inw, 0.30, 0.08 + 0.17 * wet),
                solref=np.where(inw, 0.04, 0.025 + 0.015 * wet), drag_h=water_d, drag_c=27.0 * water_d,
                blade_h=np.zeros((my, mx)),
                default=dict(mu=0.45, crr=0.15, solref=0.03, drag_h=0.0, drag_c=0.0, blade_h=0.0))
    scenery = (_place(ground, rng, 45, 9, _dead_tree) + _place(ground, rng, 90, 6.5, _reeds)
               + _place(ground, rng, 25, 8, lambda k, x, y, z, r: _rock(k, x, y, z, r, (0.3, 1.0), (0.32, 0.28, 0.24))))
    for i in range(20):   # fallen logs
        x, y = rng.uniform(-30, 150), rng.choice([-1, 1]) * rng.uniform(7, 40)
        zz = float(ground.h(x, y))
        a = rng.uniform(0, 3.14)
        L = rng.uniform(1.5, 4.0)
        scenery += (f'    <geom name="lg{i}" type="cylinder" size="0.18 {L / 2:.2f}" pos="{x:.2f} {y:.2f} {zz + 0.15:.2f}" '
                    f'euler="1.5708 0 {a:.2f}" rgba="0.30 0.22 0.15 1" contype="0" conaffinity="0"/>\n')
    style = dict(sky=("0.45 0.47 0.50", "0.70 0.70 0.68"), haze="0.55 0.56 0.55 1", inner="mud_tex",
                 outer="mud_tex", floor="mud_tex", textures={"mud_tex": "mud"},
                 spec=0.35, shine=0.6,
                 extra_mat='    <material name="water" rgba="0.20 0.16 0.11 0.92" reflectance="0.25" specular="0.9" shininess="1.0"/>\n')
    return z, out, surf, scenery + water, style, ""


WORLDS = {"grass": _world_grass, "desert": _world_desert, "mud": _world_mud}
DESCRIPTIONS = {
    "world_grass": "grassland world: rolling hills, trees, fence; uneven turf (hummocks, 6-10 cm pits), "
                   "grass 6-15 cm in patches with bare-dirt spots",
    "world_desert": "desert world: dunes (+-25 cm over 6-14 m), wind ripples, loose / packed sand, "
                    "14 gravel patches of real half-buried 2-6 cm stones, cacti and boulders",
    "world_mud": "mud world: tractor ruts 4-8 cm, ~34 puddles (water drawn, 6-12 cm hollows), "
                 "wet-to-crusted mud, dead trees, reeds, overcast",
}


def build(world: str, xml_dir: Path, seed: int = 0, robot: str = "dhav1w") -> tuple[str, dict]:
    """Return (scene MJCF, surface map dict). Textures are written into ``xml_dir``."""
    rng = np.random.default_rng(seed)
    z_in, z_out, surf, scenery, st, _ = WORLDS[world](rng)
    tex_xml = ""
    for name, kind in st["textures"].items():
        fn = f"world_{world}_{kind}.png"
        if not (xml_dir / fn).exists():
            _tex(xml_dir / fn, kind, seed=sum(map(ord, kind)))
        tex_xml += (f'    <texture name="{name}" type="2d" file="{fn}"/>\n'
                    f'    <material name="{name}" texture="{name}" texuniform="true" texrepeat="0.5 0.5" '
                    f'specular="0.05" shininess="0.05"/>\n')
    smap = {k: v.astype(np.float32) for k, v in surf.items() if isinstance(v, np.ndarray) and k != "gravel"}
    smap.update(x0=np.float32(MAP_X[0]), y0=np.float32(MAP_Y[0]), res=np.float32(MAP_RES))
    strip = f"world_{world}_s{seed}_strip.png"
    if not (xml_dir / strip).exists():
        _strip_texture(xml_dir / strip, world, z_in, smap, seed)
    tex_xml += (f'    <texture name="strip_tex" type="2d" file="{strip}"/>\n'
                f'    <material name="strip_mat" texture="strip_tex" texrepeat="1 1" specular="{st.get("spec", 0.05)}" '
                f'shininess="{st.get("shine", 0.05)}"/>\n')
    a_in, g_in = _hfield_xml(f"{world}_in", z_in, PAD + LENGTH / 2, 0.0, LENGTH / 2, IN_HW, "strip_mat")
    a_out, g_out = _hfield_xml(f"{world}_out", z_out, sum(OUT_X) / 2, sum(OUT_Y) / 2,
                               (OUT_X[1] - OUT_X[0]) / 2, (OUT_Y[1] - OUT_Y[0]) / 2, st["outer"])
    sky1, sky2 = st["sky"]
    xml = (
        f'<mujoco model="scene_world_{world}">\n'
        f'  <include file="{ROBOTS[robot][1]}"/>\n'
        f'  <statistic center="0 0 0.2" extent="1.2"/>\n'
        f'  <visual>\n    <headlight diffuse="0.35 0.35 0.35" ambient="0.35 0.35 0.35" specular="0 0 0"/>\n'
        f'    <rgba haze="{st["haze"]}"/>\n    <map znear="0.01" zfar="400" haze="0.6"/>\n'
        f'    <quality shadowsize="4096"/>\n    <global azimuth="120" elevation="-20"/>\n  </visual>\n'
        f'  <asset>\n'
        f'    <texture type="skybox" builtin="gradient" rgb1="{sky1}" rgb2="{sky2}" width="512" height="3072"/>\n'
        f'{tex_xml}{st.get("extra_mat", "")}{a_in}{a_out}'
        f'  </asset>\n'
        f'  <worldbody>\n'
        f'    <light name="sun" pos="30 -20 60" dir="-0.4 0.3 -1" directional="true" castshadow="true" '
        f'diffuse="0.8 0.78 0.72" specular="0.2 0.2 0.2"/>\n'
        f'    <geom name="floor" type="plane" size="0 0 0.05" material="{st["floor"]}" contype="1" conaffinity="1"/>\n'
        f'{g_in}{g_out}{scenery}'
        f'  </worldbody>\n</mujoco>\n'
    )
    for k, v in surf["default"].items():
        smap[f"default_{k}"] = np.float32(v)
    return xml, smap
