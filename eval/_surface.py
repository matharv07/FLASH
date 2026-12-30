"""Ground-surface physics for sim2sim: grip, rolling resistance, softness and drag per location.

A surface is either
* a MAP (``<scene>.surface.npz`` written by ``_worlds.py``, loaded automatically next to the
  scene XML): per 10 cm cell wheel friction ``mu``, rolling-resistance coefficient ``crr``,
  contact time constant ``solref`` (0.02 = MuJoCo's firm default, larger = sinks), drag
  coefficient ``drag_c`` [N s^2/m^2 per wheel] over a layer ``drag_h`` deep (grass blades,
  puddle water) and the height of the grass blades drawn in videos ``blade_h``; or
* UNIFORM grass (``--grass-height H``): Crr 0.04 + 0.5 H, wheel drag 0.10 (H / 0.15)^2.

Every physics step, for each wheel, the cell under the wheel sets that wheel's friction,
its joint friction loss (Crr * m g / 4 * r, MuJoCo's Coulomb joint friction = a rolling-
resistance torque) and its contact softness (wheel geoms have contact priority over the
ground, so their solref is the one MuJoCo uses), and a quadratic drag opposes the wheel's
horizontal velocity while it is on the ground. Uncalibrated engineering model: there is no
robot data on these surfaces.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

_W = ("FL", "FR", "RL", "RR")
KEYS = ("mu", "crr", "solref", "drag_h", "drag_c", "blade_h")


class Surface:
    def __init__(self, model, wheel_gids, smap: dict | None = None, uniform: dict | None = None,
                 mu_scale: float = 1.0):
        self.gids = list(wheel_gids)
        self.bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{w}_wheel") for w in _W]
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{w}_wheel_joint") for w in _W]
        self.dofs = [int(model.jnt_dofadr[j]) for j in joints]
        self.base_fl = [float(model.dof_frictionloss[d]) for d in self.dofs]
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        mass = float(sum(model.body_mass[b] for b in range(1, model.nbody)
                         if model.body_rootid[b] == model.body_rootid[base]))
        self.rw = float(model.geom_size[self.gids[0], 0])
        self.unit = mass * 9.81 / 4.0 * self.rw           # Crr -> wheel torque [N m]
        self.mu_scale = float(mu_scale)
        self.map = smap
        self.uni = uniform
        if smap is not None:
            self.x0, self.y0, self.res = float(smap["x0"]), float(smap["y0"]), float(smap["res"])
            self.shape = smap["mu"].shape
            self.default = {k: float(smap[f"default_{k}"]) for k in KEYS}

    # ------------------------------------------------------------------
    @classmethod
    def from_args(cls, model, args, wheel_gids):
        path = getattr(args, "surface_map", None)
        if path is None and getattr(args, "model", None):
            cand = Path(args.model).with_suffix(".surface.npz")
            path = str(cand) if cand.exists() else None
        if path and str(path).lower() != "none":
            smap = dict(np.load(path))
            print(f"[INFO] Surface map {path}: mu {smap['mu'].min():.2f}-{smap['mu'].max():.2f}, "
                  f"Crr {smap['crr'].min():.2f}-{smap['crr'].max():.2f}, solref {smap['solref'].min():.3f}-"
                  f"{smap['solref'].max():.3f} s, drag layer up to {100 * smap['drag_h'].max():.0f} cm "
                  f"(mu x{args.surface_mu_scale:g})")
            return cls(model, wheel_gids, smap=smap, mu_scale=args.surface_mu_scale)
        if args.grass_height or args.ground_solref:
            H = float(args.grass_height or 0.0)
            uni = dict(mu=None, crr=(0.04 + 0.5 * H) if H else 0.0, solref=args.ground_solref,
                       drag_h=H, drag_c=0.10 * (H / 0.15) ** 2, blade_h=H)
            print(f"[INFO] Uniform surface: grass {100 * H:g} cm (Crr {uni['crr']:.3f}, wheel drag "
                  f"{uni['drag_c']:.3f} N s^2/m^2), contact solref {args.ground_solref or 'default'}")
            return cls(model, wheel_gids, uniform=uni)
        return None

    def sample(self, x, y) -> dict:
        """Surface values at world (x, y); arrays in, arrays out."""
        if self.uni is not None:
            return {k: (None if v is None else np.full(np.shape(x), v, float)) for k, v in self.uni.items()}
        x, y = np.asarray(x, float), np.asarray(y, float)
        j = ((x - self.x0) / self.res).astype(int)
        i = ((y - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        ic, jc = np.clip(i, 0, self.shape[0] - 1), np.clip(j, 0, self.shape[1] - 1)
        return {k: np.where(ok, self.map[k][ic, jc], self.default[k]) for k in KEYS}

    def blade_height(self, x, y):
        return self.sample(x, y)["blade_h"]

    # ------------------------------------------------------------------
    def apply(self, model, data) -> None:
        p = data.xpos[self.bodies]
        s = self.sample(p[:, 0], p[:, 1])
        g0 = float(p[:, 2].min()) - self.rw            # ground under the lowest wheel
        for k, (g, d, b) in enumerate(zip(self.gids, self.dofs, self.bodies)):
            if s["mu"] is not None:
                model.geom_friction[g, 0] = float(s["mu"][k]) * self.mu_scale
            model.dof_frictionloss[d] = self.base_fl[k] + float(s["crr"][k]) * self.unit
            if s["solref"] is not None and np.isfinite(s["solref"][k]):
                model.geom_solref[g, 0] = float(s["solref"][k])
            h, c = float(s["drag_h"][k]), float(s["drag_c"][k])
            if h > 0.0 and c > 0.0:
                lift = max(0.0, float(p[k, 2]) - self.rw - g0)
                phi = min(1.0, max(0.0, 1.0 - lift / h))
                v = data.cvel[b, 3:6].copy()
                v[2] = 0.0
                data.xfrc_applied[b, :3] = -c * phi * np.linalg.norm(v) * v
            else:
                data.xfrc_applied[b, :3] = 0.0
