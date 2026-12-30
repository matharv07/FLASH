"""Self-proximity: how close the robot's own links come to each other (P2-I).

A contact sensor only fires once two links already touch, and the first P2-H run showed a
-2 / colliding-substep penalty is too sparse to move the policy: rough-terrain self-collision
fell only 46 -> 36 of 106 benchmark runs. This module gives a DENSE signal: for every pair of
robot geoms that can touch, an approximate surface clearance, so the policy is paid to keep
links apart BEFORE they meet.

Geometry (from the collision geoms of xmls/dhav1w.xml, same as the evaluation):
  * thigh boxes, calf / hip cylinders -> capsules: a segment along the geom's long axis plus a radius,
  * trunk bumper boxes (2 x 1.5 x 2.5 cm) -> spheres,
  * wheels (r 8.6 cm, half-width 2.7 cm) -> discs: wheel-wheel clearance is the larger of the axial
    gap and the radial gap (they touch only when both are closed); wheel-vs-link uses a capsule
    along the axle with the wheel radius.
Pairs: left vs right leg of each axle, front vs rear leg of each side (every link incl. wheels), and
each leg against its own hip (calves, wheel) and its own trunk bumper (thighs, calves). MuJoCo
excludes parent-child pairs (thigh-hip, calf-thigh, wheel-calf), so they are excluded here too.
Validated against MuJoCo's own collision detection (scripts/check_self_proximity.py).
"""

from __future__ import annotations

import torch

LEGS = ("FL", "FR", "RL", "RR")
LINKS = ("thigh_collision1", "thigh_collision2", "calf_collision1", "calf_collision2", "calf_collision3",
         "wheel_collision")


def pair_names() -> list[tuple[str, str]]:
    pairs = []
    for a, b in (("FL", "FR"), ("RL", "RR"), ("FL", "RL"), ("FR", "RR")):
        pairs += [(f"{a}_{x}", f"{b}_{y}") for x in LINKS for y in LINKS]
    for leg in LEGS:
        side = "left" if leg[1] == "L" else "right"
        end = "front" if leg[0] == "F" else "rear"
        pairs += [(f"{leg}_{x}", f"{leg}_hip_collision") for x in
                  ("calf_collision1", "calf_collision2", "calf_collision3", "wheel_collision")]
        pairs += [(f"{leg}_{x}", f"trunk_{end}_{side}_collision") for x in LINKS[:5]]
    return pairs


def capsule_params(gtype: int, size) -> tuple[int, float, float]:
    """(axis index 0/1/2 in the geom frame, half-length, radius) of the capsule that bounds a geom.
    MuJoCo types: 2 sphere, 3 capsule, 5 cylinder, 6 box."""
    s = [float(v) for v in size]
    if gtype == 2:
        return 2, 0.0, s[0]
    if gtype in (3, 5):
        return 2, s[1], s[0]
    if gtype == 6:     # boxes: CIRCUMSCRIBING capsule / sphere (edges and corners stay inside)
        k = max(range(3), key=lambda i: s[i])
        rest = [s[i] for i in range(3) if i != k]
        cross = (rest[0] ** 2 + rest[1] ** 2) ** 0.5
        if s[k] < 2.0 * cross:                        # stubby (trunk bumpers): a sphere
            return 2, 0.0, (s[0] ** 2 + s[1] ** 2 + s[2] ** 2) ** 0.5
        return k, s[k], cross
    raise ValueError(f"unsupported geom type {gtype}")


def _quat_axis(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Column k of the rotation matrix of quaternion q (w, x, y, z): the geom's local axis k in world."""
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    c2 = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    cols = torch.stack([c0, c1, c2], -2)                       # [..., 3(col), 3]
    idx = k.view(*([1] * (cols.dim() - 3)), -1, 1, 1).expand(*cols.shape[:-3], -1, 1, 3)
    return torch.gather(cols, -2, idx).squeeze(-2)


def _seg_seg(p1, q1, p2, q2):
    """Closest distance between segments p1-q1 and p2-q2 (batched, Ericson 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    b, c, f = (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
    eps = 1e-9
    a_, e_ = a.clamp(min=eps), e.clamp(min=eps)
    denom = a * e - b * b
    # general case: closest point on line 1, then clamp t and recompute s
    s = torch.where(denom > eps, ((b * f - c * e) / denom.clamp(min=eps)).clamp(0, 1), torch.zeros_like(a))
    t = (b * s + f) / e_
    s = torch.where(t < 0, (-c / a_).clamp(0, 1), s)
    s = torch.where(t > 1, ((b - c) / a_).clamp(0, 1), s)
    t = t.clamp(0, 1)
    # segment 2 is a point (sphere): project it onto segment 1
    s = torch.where(e <= eps, (-c / a_).clamp(0, 1), s)
    t = torch.where(e <= eps, torch.zeros_like(t), t)
    # segment 1 is a point: project it onto segment 2
    s = torch.where(a <= eps, torch.zeros_like(s), s)
    t = torch.where(a <= eps, (f / e_).clamp(0, 1), t)
    c1 = p1 + d1 * s.unsqueeze(-1)
    c2 = p2 + d2 * t.unsqueeze(-1)
    return (c1 - c2).norm(dim=-1)


class SelfProximity:
    """Pair clearances [B, P] from geom world poses. Built once from geom names / types / sizes."""

    def __init__(self, geom_names, geom_types, geom_sizes, device="cpu"):
        idx = {n: i for i, n in enumerate(geom_names)}
        pairs = [(a, b) for a, b in pair_names() if a in idx and b in idx]
        if not pairs:
            raise ValueError("self_proximity: none of the expected DHAV collision geoms found")
        self.pairs = pairs
        self.i = torch.tensor([idx[a] for a, _ in pairs], device=device)
        self.j = torch.tensor([idx[b] for _, b in pairs], device=device)
        used = {idx[a] for a, _ in pairs} | {idx[b] for _, b in pairs}
        prm = [capsule_params(int(geom_types[k]), geom_sizes[k]) if k in used else (2, 0.0, 0.0)
               for k in range(len(geom_names))]
        self.axis = torch.tensor([p[0] for p in prm], device=device)
        self.half = torch.tensor([p[1] for p in prm], device=device, dtype=torch.float)
        self.rad = torch.tensor([p[2] for p in prm], device=device, dtype=torch.float)
        # disc model only for the two wheels of one axle (side by side, parallel axles); wheels of one
        # side (in line, rim to rim) use the capsule model, which is exact for that geometry
        self.ww = torch.tensor([("wheel" in a and "wheel" in b and a[0] == b[0]) for a, b in pairs], device=device)

    def clearance(self, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        """pos [B, G, 3], quat [B, G, 4] (w, x, y, z) -> clearance [B, P] in metres (< 0 = overlap)."""
        i, j = self.i, self.j
        ai = _quat_axis(quat[:, i], self.axis[i])
        aj = _quat_axis(quat[:, j], self.axis[j])
        hi, hj = self.half[i].unsqueeze(-1), self.half[j].unsqueeze(-1)
        pi, pj = pos[:, i], pos[:, j]
        d = _seg_seg(pi - ai * hi, pi + ai * hi, pj - aj * hj, pj + aj * hj) - self.rad[i] - self.rad[j]
        # wheel-wheel: discs touch only when both the axial and the radial gap are closed
        delta = pj - pi
        ax = (delta * ai).sum(-1, keepdim=True)
        axial = ax.squeeze(-1).abs() - self.half[i] - self.half[j]
        radial = (delta - ax * ai).norm(dim=-1) - self.rad[i] - self.rad[j]
        return torch.where(self.ww, torch.maximum(axial, radial), d)

