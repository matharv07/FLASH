"""Visual-only grass for sim2sim videos (no physics: blades are added to the render scene only).

Blades are thin capsules planted on a jittered grid over the whole corridor (positions fixed in the
world, so they do not swim when the camera moves); each frame only the ~4k blades around the robot are
drawn. Ground height comes from the scene's heightfield (0 elsewhere). Blade height follows
``--grass-height``; the physics of the grass is in ``sim2sim_mujoco_dhav1w.py`` (rolling resistance,
drag), this module only makes it visible.
"""

from __future__ import annotations

import mujoco
import numpy as np


class GrassVisual:
    def __init__(self, model, height, x_range=(-3.0, 125.0), half_width=6.0, spacing=0.07, seed=0,
                 window=(-3.0, 6.0, 3.5)):
        """``height``: blade height [m], or a function (x, y) -> heights (0 = no grass there)."""
        rng = np.random.default_rng(seed)
        self.win = window
        nx, ny = int((x_range[1] - x_range[0]) / spacing), int(2 * half_width / spacing)
        gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
        x = x_range[0] + (gx.ravel() + rng.uniform(0, 1, gx.size)) * spacing
        y = -half_width + (gy.ravel() + rng.uniform(0, 1, gy.size)) * spacing
        hmax = height(x, y) if callable(height) else np.full(x.shape, float(height))
        keep = hmax > 0.01
        x, y, hmax = x[keep], y[keep], hmax[keep]
        order = np.argsort(x)
        self.x, self.y = x[order], y[order]
        n = self.x.size
        self.z = self._ground(model, self.x, self.y)
        self.len = hmax[order] * rng.uniform(0.6, 1.0, n)
        tilt, az = np.radians(rng.uniform(0, 18, n)), rng.uniform(0, 2 * np.pi, n)
        # capsule axis (local z) tilted by `tilt` toward azimuth `az`
        ax = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)], 1)
        t = np.cross([0.0, 0.0, 1.0], ax)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        b = np.cross(ax, t)
        self.mat = np.stack([t, b, ax], 2).reshape(n, 9)   # columns = local x, y, z axes
        g = rng.uniform(0.0, 1.0, n)
        self.rgba = np.stack([0.22 + 0.18 * g, 0.50 + 0.30 * g, 0.12 + 0.10 * g, np.ones(n)], 1).astype(np.float32)
        self.radius = 0.006

    @staticmethod
    def _ground(model, x, y):
        z = np.zeros_like(x)
        for g in range(model.ngeom):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_HFIELD:
                continue
            h = model.geom_dataid[g]
            nr, nc = model.hfield_nrow[h], model.hfield_ncol[h]
            adr = model.hfield_adr[h]
            data = model.hfield_data[adr:adr + nr * nc].reshape(nr, nc) * model.hfield_size[h, 2]
            rx, ry = model.hfield_size[h, 0], model.hfield_size[h, 1]
            px, py = model.geom_pos[g, 0], model.geom_pos[g, 1]
            u = (x - (px - rx)) / (2 * rx) * (nc - 1)
            v = (y - (py - ry)) / (2 * ry) * (nr - 1)
            ins = (u >= 0) & (u <= nc - 1) & (v >= 0) & (v <= nr - 1)
            u, v = np.clip(u, 0, nc - 1.001), np.clip(v, 0, nr - 1.001)
            i, j = v.astype(int), u.astype(int)
            fu, fv = u - j, v - i
            zz = (data[i, j] * (1 - fu) * (1 - fv) + data[i, j + 1] * fu * (1 - fv)
                  + data[i + 1, j] * (1 - fu) * fv + data[i + 1, j + 1] * fu * fv)
            z = np.where(ins, np.maximum(z, zz + model.geom_pos[g, 2]), z)
        return z

    def add(self, scene, cx: float, cy: float) -> None:
        lo, hi, hw = self.win
        a, b = np.searchsorted(self.x, [cx + lo, cx + hi])
        idx = a + np.nonzero(np.abs(self.y[a:b] - cy) < hw)[0]
        room = scene.maxgeom - scene.ngeom
        idx = idx[:max(0, room)]
        size = np.zeros(3)
        for k in idx:
            size[0], size[1] = self.radius, 0.5 * self.len[k]
            m = self.mat[k]
            pos = np.array([self.x[k], self.y[k], self.z[k]]) + m[6:9] * size[1]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, size, pos, m,
                                self.rgba[k])
            scene.ngeom += 1
