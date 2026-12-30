"""Short external pushes from every direction (front, back, side, top) and on the legs; replaces the lateral-only push event.
Copied from dhav xterra_loco/mjlab/hw_distill/mdp.py."""
from __future__ import annotations

import math

import torch


class push_any_direction:
    """Short external force on one body per push. 70 % on the base: of those 20 % straight down from the top, the rest
    horizontal at a uniform heading (front, back, side). 30 % on a random thigh / calf link, any horizontal direction
    with a vertical part. Base magnitudes come from `force_range` (the stage controller sets it), legs from `leg_force`."""

    def __init__(self, cfg, env):
        self.env = env
        asset = env.scene[cfg.params["asset_cfg"].name]
        self.asset = asset
        names = list(asset.body_names)
        legs = [n for n in names if n.endswith(("_thigh_link", "_calf_link"))]
        assert "base" in names and len(legs) == 8, names
        self.body_ids = [names.index("base")] + [names.index(n) for n in legs]
        self.n = env.num_envs
        self.dev = env.device
        self.left = torch.zeros(self.n, device=self.dev)
        self.wait = torch.rand(self.n, device=self.dev) * 5.0 + 1.0
        self.force = torch.zeros(self.n, len(self.body_ids), 3, device=self.dev)

    def reset(self, env_ids=None):
        ids = torch.arange(self.n, device=self.dev) if env_ids is None else env_ids
        self.left[ids] = 0.0
        self.force[ids] = 0.0
        self._write(ids)

    def _write(self, ids):
        self.asset.write_external_wrench_to_sim(self.force[ids], torch.zeros_like(self.force[ids]), env_ids=ids,
                                                body_ids=self.body_ids)

    def __call__(self, env, env_ids, force_range, leg_force=(40.0, 100.0), duration_s=(0.05, 0.15),
                 cooldown_s=(2.5, 5.0), top_frac: float = 0.2, leg_frac: float = 0.3, asset_cfg=None):
        dt = env.step_dt
        active = self.left > 0
        self.left[active] -= dt
        done = active & (self.left <= 0)
        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self.force[ids] = 0.0
            self._write(ids)
        self.wait -= dt
        start = (self.left <= 0) & (self.wait <= 0)
        if not start.any():
            return
        ids = start.nonzero(as_tuple=False).squeeze(-1)
        n = ids.numel()
        r = lambda a, b: a + torch.rand(n, device=self.dev) * (b - a)  # noqa: E731
        on_leg = torch.rand(n, device=self.dev) < leg_frac
        body = torch.where(on_leg, torch.randint(1, len(self.body_ids), (n,), device=self.dev), 0)
        ang = r(0.0, 2 * math.pi)
        horiz = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros(n, device=self.dev)], -1)
        f = horiz * r(*force_range)[:, None]
        top = (~on_leg) & (torch.rand(n, device=self.dev) < top_frac)
        f[top] = 0.0
        f[top, 2] = -r(*force_range)[top]
        leg_dir = horiz + torch.stack([torch.zeros(n, device=self.dev), torch.zeros(n, device=self.dev), r(-0.5, 0.5)], -1)
        f[on_leg] = (leg_dir / leg_dir.norm(dim=-1, keepdim=True) * r(*leg_force)[:, None])[on_leg]
        self.force[ids] = 0.0
        self.force[ids, body] = f
        self._write(ids)
        self.left[ids] = r(*duration_s)
        self.wait[ids] = r(*cooldown_s)
