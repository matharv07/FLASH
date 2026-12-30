"""v14 Guwahati December football-pitch sub-terrain (docs/V14_STATE.md, user 2026-11-30: "a football ground in dec in guwahati
should be the maxima of the curve; bumps and small ditches from time to time").

December is Guwahati's driest month (~1.6 rain days): firm, worn, uneven municipal turf. Heights (m), on a 0.1 m grid:
  undulation  smooth relief, ~3-5 cm amplitude over 3-8 m (bench "field": 4 cm long-wave)
  fine        1-1.5 cm roughness, ~0.3 m correlation (clumped turf)
  ruts        1-3 cm, elongated along one random direction per tile (worn lines)
  clumps      sparse 1-3 cm knobs, sigma 0.08-0.15 m
  bumps       rare 2-5 cm mounds, sigma 0.2-0.4 m           (count scales with difficulty)
  ditches     rare 3-6 cm deep, 10-30 cm wide, 1-4 m long  (count scales with difficulty)
Difficulty scales the undulation (0.6 -> 1.0 of its amplitude) and the bump / ditch counts; the turf texture is always on.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def _smooth_noise(rng, shape, sigma_px, amp):
    z = ndimage.gaussian_filter(rng.standard_normal(shape), sigma_px, mode="wrap")
    s = z.std()
    return z * (amp / s if s > 0 else 0.0)


def pitch_heights(rng: np.random.Generator, n: int, h: float, difficulty: float) -> np.ndarray:
    """[n, n] heights in metres for a square tile of n cells at h m per cell."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    z = _smooth_noise(rng, (n, n), 4.0 / h, (0.6 + 0.4 * d) * rng.uniform(0.012, 0.018))       # +-3-5 cm (2.7 sigma)
    z += _smooth_noise(rng, (n, n), 0.3 / h, rng.uniform(0.0035, 0.005))                       # 1-1.5 cm
    ang = rng.uniform(0, np.pi)
    rut = ndimage.gaussian_filter(rng.standard_normal((n, n)), (1.5 / h, 0.12 / h), mode="wrap")
    rut = ndimage.rotate(rut, np.degrees(ang), reshape=False, mode="wrap")
    z += rut * (rng.uniform(0.004, 0.009) / max(rut.std(), 1e-9))                               # 1-3 cm worn lines
    yy, xx = np.mgrid[0:n, 0:n] * h
    area = (n * h) ** 2

    def blobs(count, sig_rng, amp_rng, sign):
        nonlocal z
        for _ in range(int(count)):
            cx, cy = rng.uniform(0, n * h, 2)
            sg = rng.uniform(*sig_rng)
            r = int(3 * sg / h) + 1
            i0, i1 = max(0, int(cy / h) - r), min(n, int(cy / h) + r + 1)
            j0, j1 = max(0, int(cx / h) - r), min(n, int(cx / h) + r + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            g = np.exp(-((xx[i0:i1, j0:j1] - cx) ** 2 + (yy[i0:i1, j0:j1] - cy) ** 2) / (2 * sg * sg))
            z[i0:i1, j0:j1] += sign * rng.uniform(*amp_rng) * g

    blobs(rng.poisson(0.15 * area), (0.08, 0.15), (0.01, 0.03), 1.0)                            # clumps
    blobs(rng.poisson((0.004 + 0.016 * d) * area), (0.2, 0.4), (0.02, 0.05), 1.0)               # bumps
    for _ in range(int(rng.poisson((0.002 + 0.010 * d) * area))):                              # ditches
        cx, cy = rng.uniform(0, n * h, 2)
        L, W, D = rng.uniform(1.0, 4.0), rng.uniform(0.10, 0.30), rng.uniform(0.03, 0.06)
        a = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)
        v = -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
        m = (np.abs(u) < L / 2) & (np.abs(v) < W / 2)
        prof = 0.5 * (1 + np.cos(np.pi * v / (W / 2))) * np.clip((L / 2 - np.abs(u)) / 0.15, 0, 1)
        z = np.where(m, z - D * prof, z)
    return z


@dataclass(kw_only=True)
class GuwahatiPitchTerrainCfg(SubTerrainCfg):
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.002
    border_width: float = 0.5

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = self.horizontal_scale
        n = int(round(self.size[0] / h))
        z = pitch_heights(rng, n, h, difficulty)
        b = int(self.border_width / h)
        if b > 0:   # blend to the tile mean at the edges so neighbouring tiles meet
            w = np.ones((n, n))
            ramp = np.clip(np.minimum.reduce([np.arange(n)[:, None] + 0 * np.arange(n)[None, :],
                                              (n - 1 - np.arange(n))[:, None] + 0 * np.arange(n)[None, :],
                                              0 * np.arange(n)[:, None] + np.arange(n)[None, :],
                                              0 * np.arange(n)[:, None] + (n - 1 - np.arange(n))[None, :]]) / b, 0, 1)
            w = ramp
            z = z * w
        z = z - z.min()
        q = np.rint(z / self.vertical_scale).astype(np.int32)
        zr = int(q.max() - q.min()) or 1
        hmax = max(zr * self.vertical_scale, 1e-3)
        norm = (q - q.min()) / zr
        uid = uuid.uuid4().hex
        field = spec.add_hfield(name=f"hfield_pitch_{uid}", size=[self.size[0] / 2, self.size[1] / 2, hmax, hmax],
                                nrow=n, ncol=n, userdata=norm.flatten().astype(np.float32).tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=[self.size[0] / 2, self.size[1] / 2, 0], rgba=[0.33, 0.52, 0.25, 1.0])
        c = n // 2
        origin = np.array([self.size[0] / 2, self.size[1] / 2, float(norm[c - 2:c + 3, c - 2:c + 3].max() * hmax)])
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])


# ---------------------------------------------------------------------------------------------------------- v18 ramps / trenches
# User 2026-12-02 09:20: "train dhav not to roll down a ramp at cmd = 0; performance hitting a pit or trench might not be best".
# The live P2DMid grid (flat / field / field_rough / blocks / curbs_down / curbs_up) has NO slope and NO negative obstacle, and the
# twist command is drawn once per 20 s episode, so a standing env stands where it spawns: the tile centre, always level.

@dataclass(kw_only=True)
class RampFaceTerrainCfg(SubTerrainCfg):
    """Four-faced pyramid with PLANAR faces (constant slope, unlike mjlab's bilinear HfPyramidSloped) and a plateau, edges at z 0
    so neighbouring tiles meet. The spawn origin is MID-FACE (a random face, a random point along its middle), so the 20 % standing
    envs hold on a true incline at a random yaw and moving envs climb / descend / traverse it. Slope deg_min -> deg_max by
    difficulty; ramp run `run` m (24 deg: 2.7 m rise). hfield rows are y, columns x (MuJoCo)."""
    deg_range: tuple[float, float] = (8.0, 24.0)
    run: float = 6.0
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.002

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = self.horizontal_scale
        n = int(round(self.size[0] / h))
        s = float(np.tan(np.radians(self.deg_range[0] + difficulty * (self.deg_range[1] - self.deg_range[0]))))
        c = (np.arange(n) + 0.5) * h
        e = np.minimum(np.minimum(c[:, None], self.size[0] - c[:, None]), np.minimum(c[None, :], self.size[1] - c[None, :]))
        z = s * np.minimum(e, self.run)
        q = np.rint(z / self.vertical_scale).astype(np.int32)
        zr = int(q.max() - q.min()) or 1
        hmax = max(zr * self.vertical_scale, 1e-3)
        norm = (q - q.min()) / zr
        uid = uuid.uuid4().hex
        field = spec.add_hfield(name=f"hfield_ramp_{uid}", size=[self.size[0] / 2, self.size[1] / 2, hmax, hmax],
                                nrow=n, ncol=n, userdata=norm.flatten().astype(np.float32).tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=[self.size[0] / 2, self.size[1] / 2, 0], rgba=[0.45, 0.5, 0.3, 1.0])
        # mid-face spawn: distance run / 2 from the tile edge, along-face offset within the middle third (away from the corners)
        d = 0.5 * self.run
        a = float(rng.uniform(-self.size[0] / 6, self.size[0] / 6))
        face = int(rng.integers(4))
        x, y = [(d, self.size[1] / 2 + a), (self.size[0] - d, self.size[1] / 2 + a),
                (self.size[0] / 2 + a, d), (self.size[0] / 2 + a, self.size[1] - d)][face]
        # the robot spawns level at a random yaw: lift it by the footprint half-diagonal (~0.35 m) plus the reset xy jitter
        # (XT_V18_RAMP shrinks it to +-0.1 m) times the slope, so no wheel starts inside the face (drop ~0.2 m at 24 deg)
        i0, j0 = int(y / h), int(x / h)          # row = y, column = x
        zs = float(norm[i0, j0] * hmax) + s * 0.45 + 0.02
        return TerrainOutput(origin=np.array([x, y, zs]), geometries=[TerrainGeometry(geom=geom, hfield=field)])


@dataclass(kw_only=True)
class RampRingTerrainCfg(SubTerrainCfg):
    """v18 Z (2026-12-03): 'crater ring' for ramp ENTRY at speed. Flat disc of radius r_flat at the tile centre (spawn there, any yaw),
    then a planar-slope ring rising over `run` m (slope deg_min -> deg_max by difficulty), a crest, and the same slope back down to
    z 0 before the tile edge (neighbours meet at z 0). Evidence: every P3 / Z 25 deg fall on the bench is the flat -> 25 deg foot hit at
    4+ m/s with 10 kg / a push (speed 4.2 -> 1.5 in 0.5 s, then a roll-over); RampFaceTerrainCfg spawns mid-face, so training never
    met that transition at speed. Radial profile: z = s * clip(rho - r_flat, 0, run) - s * clip(rho - r_flat - run, 0, run)."""
    deg_range: tuple[float, float] = (8.0, 27.0)
    r_flat: float = 6.0
    run: float = 2.8
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.002

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = self.horizontal_scale
        n = int(round(self.size[0] / h))
        s = float(np.tan(np.radians(self.deg_range[0] + difficulty * (self.deg_range[1] - self.deg_range[0]))))
        c = (np.arange(n) + 0.5) * h
        rho = np.hypot(c[None, :] - self.size[0] / 2, c[:, None] - self.size[1] / 2)
        z = s * np.clip(rho - self.r_flat, 0.0, self.run) - s * np.clip(rho - self.r_flat - self.run, 0.0, self.run)
        q = np.rint(z / self.vertical_scale).astype(np.int32)
        zr = int(q.max() - q.min()) or 1
        hmax = max(zr * self.vertical_scale, 1e-3)
        norm = (q - q.min()) / zr
        uid = uuid.uuid4().hex
        field = spec.add_hfield(name=f"hfield_rring_{uid}", size=[self.size[0] / 2, self.size[1] / 2, hmax, hmax],
                                nrow=n, ncol=n, userdata=norm.flatten().astype(np.float32).tolist())
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=[self.size[0] / 2, self.size[1] / 2, 0], rgba=[0.5, 0.45, 0.3, 1.0])
        return TerrainOutput(origin=np.array([self.size[0] / 2, self.size[1] / 2, 0.0]),
                             geometries=[TerrainGeometry(geom=geom, hfield=field)])


@dataclass(kw_only=True)
class TrenchTerrainCfg(SubTerrainCfg):
    """Level ground cut by trenches (long, both axes) and pits (square), a grass-field ditch / pothole proxy. Depth
    depth_range[0] -> [1] and width width_range[0] -> [1] by difficulty; a 2.5 m flat spawn pad at the centre."""
    depth_range: tuple[float, float] = (0.04, 0.18)
    width_range: tuple[float, float] = (0.15, 0.45)
    n_trench: int = 10
    n_pit: int = 30
    horizontal_scale: float = 0.05
    vertical_scale: float = 0.002

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        h = self.horizontal_scale
        n = int(round(self.size[0] / h))
        z = np.zeros((n, n))
        dep = self.depth_range[0] + difficulty * (self.depth_range[1] - self.depth_range[0])
        wid = self.width_range[0] + difficulty * (self.width_range[1] - self.width_range[0])
        for _ in range(self.n_trench):
            w = max(1, int(rng.uniform(0.6, 1.0) * wid / h))
            p = int(rng.uniform(0.05, 0.95) * n)
            lo, hi = sorted(rng.integers(0, n, 2))
            hi = max(hi, lo + int(3.0 / h))
            if rng.random() < 0.5:
                z[p:p + w, lo:hi] = -dep * rng.uniform(0.6, 1.0)
            else:
                z[lo:hi, p:p + w] = -dep * rng.uniform(0.6, 1.0)
        for _ in range(self.n_pit):
            w = max(2, int(rng.uniform(0.3, 0.8) / h))
            i, j = rng.integers(0, n - w, 2)
            z[i:i + w, j:j + w] = np.minimum(z[i:i + w, j:j + w], -dep * rng.uniform(0.5, 1.0))
        c, pad = n // 2, int(1.25 / h)
        z[c - pad:c + pad, c - pad:c + pad] = 0.0
        z[:2, :] = z[-2:, :] = z[:, :2] = z[:, -2:] = 0.0
        q = np.rint(z / self.vertical_scale).astype(np.int32)
        zr = int(q.max() - q.min()) or 1
        hmax = max(zr * self.vertical_scale, 1e-3)
        norm = (q - q.min()) / zr
        uid = uuid.uuid4().hex
        field = spec.add_hfield(name=f"hfield_trench_{uid}", size=[self.size[0] / 2, self.size[1] / 2, hmax, hmax],
                                nrow=n, ncol=n, userdata=norm.flatten().astype(np.float32).tolist())
        # surface at z 0 (trenches below): offset the geom down by the depth range
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                             pos=[self.size[0] / 2, self.size[1] / 2, -(0 - q.min()) * self.vertical_scale],
                             rgba=[0.4, 0.45, 0.3, 1.0])
        return TerrainOutput(origin=np.array([self.size[0] / 2, self.size[1] / 2, 0.0]),
                             geometries=[TerrainGeometry(geom=geom, hfield=field)])
