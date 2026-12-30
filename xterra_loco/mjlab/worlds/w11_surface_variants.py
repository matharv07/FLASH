"""Football-field terrain worlds W11 (rocks), W14 (ballast), W15 (mud) — Hard variant."""

from __future__ import annotations

from dataclasses import dataclass
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from .common import WorldParams, apply_command_profile


@dataclass(frozen=True)
class SurfaceWorldParams(WorldParams):
    strip_width_m: float = 200.0
    variant: str = "Hard"


HARD = SurfaceWorldParams(variant="Hard")
EASY = SurfaceWorldParams(variant="Easy")


def _heightfield_file(name: str, values: np.ndarray, zmax: float) -> Path:
    folder = Path(tempfile.gettempdir()) / "xterra_separate_world_heightfields"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    Image.fromarray(np.uint8(np.clip(values / zmax, 0.0, 1.0) * 255), mode="L").save(path)
    return path


def _ballast_texture_file() -> Path:
    """A repeating gravel tile with angular 10-20 cm stone shapes."""
    folder = Path(tempfile.gettempdir()) / "xterra_separate_world_textures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "w14_rail_ballast.png"
    rng = np.random.default_rng(14014)
    image = Image.new("RGB", (512, 512), (93, 91, 86))
    draw = ImageDraw.Draw(image)
    palette = ((102, 101, 96), (123, 121, 114), (139, 137, 129), (82, 85, 86),
               (157, 154, 144), (111, 113, 110), (91, 96, 98))
    for _ in range(230):
        cx = float(rng.uniform(0, 512))
        cy = float(rng.uniform(0, 512))
        rx = float(rng.uniform(11, 27))
        ry = float(rng.uniform(9, 23))
        n = int(rng.integers(6, 10))
        angle = float(rng.uniform(0, 2 * np.pi))
        vertices = []
        for i in range(n):
            a = angle + 2 * np.pi * i / n
            scale = float(rng.uniform(.72, 1.08))
            vertices.append((cx + np.cos(a) * rx * scale, cy + np.sin(a) * ry * scale))
        color = palette[int(rng.integers(len(palette)))]
        draw.polygon(vertices, fill=color, outline=(61, 63, 63))
        if rng.random() < .62:
            px = cx + float(rng.uniform(-rx * .3, rx * .3))
            py = cy - float(ry * .2)
            draw.line((px, py, px + float(rng.uniform(-rx * .25, rx * .25)), py - ry * .35),
                      fill=tuple(min(255, c + 18) for c in color), width=2)
    image.save(path)
    return path


def _noise(rng: np.random.Generator, shape: tuple[int, int], passes: int = 4) -> np.ndarray:
    field = rng.normal(size=shape)
    for _ in range(passes):
        field = (field + np.roll(field, 1, 0) + np.roll(field, -1, 0)
                 + np.roll(field, 1, 1) + np.roll(field, -1, 1)) / 5
    field -= field.min()
    return field / max(float(field.max()), 1e-8)


@dataclass(kw_only=True)
class SeparateSurfaceTerrain(SubTerrainCfg):
    surface: str = "rocks"
    hard: bool = True

    def function(self, difficulty: float, spec: mujoco.MjSpec,
                 rng: np.random.Generator) -> TerrainOutput:
        del difficulty
        sx, sy = map(float, self.size)
        if sx < 99.9 or sy < 199.9:
            raise ValueError(f"{self.surface} world requires a 100 m x 200 m field")
        x0, x1 = 40.0, 60.0
        body = spec.body("terrain")
        geoms: list[TerrainGeometry] = []
        green = (0.24, 0.34, 0.18, 1.0)

        def add_turf_run(a: float, b: float) -> None:
            if b <= a:
                return
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                size=((b - a) / 2, sy / 2, .5), pos=((a + b) / 2, sy / 2, -.5),
                friction=(.78, .02, .01), priority=1, condim=3, rgba=green)
            geoms.append(TerrainGeometry(geom=g, color=green))

        if self.surface in {"mud", "ballast"}:
            add_turf_run(0, x0)
            add_turf_run(x1, sx)
        else:
            add_turf_run(0, sx)

        lane_lo, lane_hi = sy / 2 - 6.0, sy / 2 + 6.0
        local = np.random.default_rng(1100 + {"rocks": 1, "ballast": 4, "mud": 5}.get(self.surface, 1)
                                      + (100 if self.hard else 0))
        nx, ny = 201, int(round(sy / 0.1)) + 1
        xx = np.linspace(0, 20, nx, dtype=np.float32)[None, :]
        yy = np.linspace(0, sy, ny, dtype=np.float32)[:, None]
        noise = _noise(local, (ny, nx))

        if self.surface == "rocks":
            count = 1800 if self.hard else 1450
            centers = [(float(local.uniform(.2, 19.8)), float(local.uniform(lane_lo, lane_hi)),
                        float(local.uniform(.4, 1.3))) for _ in range(42 if self.hard else 36)]
            points = []
            attempts = 0
            while len(points) < count and attempts < count * 80:
                attempts += 1
                cx, cy, spread = centers[int(local.integers(len(centers)))]
                x = float(np.clip(local.normal(cx, spread * 2), .12, 19.88))
                y = float(np.clip(local.normal(cy, spread * 2), lane_lo, lane_hi))
                min_gap = float(local.uniform(.085, .18 if self.hard else .22))
                if all((x - px) ** 2 + (y - py) ** 2 > min_gap ** 2 for px, py in points):
                    points.append((x, y))
            colors = ((.34, .33, .29, 1), (.40, .39, .34, 1), (.45, .43, .37, 1), (.30, .30, .27, 1), (.38, .34, .29, 1))
            for idx, (x, y) in enumerate(points):
                a = float(local.uniform(.075, .22))
                b = float(local.uniform(.07, .19))
                h = float(local.uniform(.025, .05))
                kind = int(local.choice(3, p=(.43, .34, .23)))
                geom_type = (mujoco.mjtGeom.mjGEOM_ELLIPSOID if kind == 0 else
                             mujoco.mjtGeom.mjGEOM_SPHERE if kind == 1 else mujoco.mjtGeom.mjGEOM_BOX)
                size = (a, b, h) if kind != 1 else (float((a + b) / 2),)
                vertical = h if kind != 1 else float((a + b) / 2)
                z = float(local.uniform(.02, .04) - vertical)
                color = colors[int(local.integers(len(colors)))]
                geom = body.add_geom(type=geom_type, size=size, pos=(x0 + x, y, z),
                    euler=(float(local.uniform(-.25, .25)), float(local.uniform(-.25, .25)), float(local.uniform(-np.pi, np.pi))),
                    friction=(.70, .02, .01), priority=3, condim=6, rgba=color)
                geoms.append(TerrainGeometry(geom=geom, color=color))

        elif self.surface == "ballast":
            count = 50000 if self.hard else 40000
            colors = ((.30, .30, .28, 1), (.38, .37, .34, 1), (.43, .41, .37, 1), (.33, .35, .36, 1))

            gravel_noise = _noise(local, (ny, nx), passes=2)
            gravel_elev = .012 + .020 * gravel_noise
            hpath = _heightfield_file(f"w14_ballast_{'hard' if self.hard else 'easy'}", gravel_elev, .05)
            hf = f"w14_ballast_hf_{'hard' if self.hard else 'easy'}"
            spec.add_hfield(name=hf, file=str(hpath), size=(10, sy / 2, .05, .10), nrow=ny, ncol=nx)
            tex = _ballast_texture_file()
            spec.add_texture(name="w14_ballast_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=str(tex), content_type="image/png")
            spec.add_material(name="w14_ballast_mat", textures=["w14_ballast_tex"],
                texuniform=1, texrepeat=(10, 100), specular=.04, shininess=.08)
            ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf,
                pos=(50, sy / 2, -.012), friction=(.88, .02, .01), priority=2, condim=6,
                rgba=(.8, .8, .8, 1), material="w14_ballast_mat")
            geoms.append(TerrainGeometry(geom=ground, color=(.38, .36, .32, 1)))

            for _ in range(count):
                x = float(local.uniform(x0, x1))
                y = float(local.uniform(lane_lo, lane_hi))
                r = float(local.uniform(.008, .025))
                h = float(local.uniform(.006, .020))
                color = colors[int(local.integers(len(colors)))]
                geom_type = (mujoco.mjtGeom.mjGEOM_SPHERE if local.random() < .50
                             else mujoco.mjtGeom.mjGEOM_BOX)
                size = (r,) if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE else (r, r * .75, h)
                g = body.add_geom(type=geom_type, size=size,
                    pos=(x, y, h * .35 if geom_type == mujoco.mjtGeom.mjGEOM_BOX else r * .30),
                    euler=(float(local.uniform(-.25, .25)),
                           float(local.uniform(-.25, .25)),
                           float(local.uniform(-np.pi, np.pi))),
                    friction=(.88, .02, .01), priority=3, condim=6, rgba=color)
                geoms.append(TerrainGeometry(geom=g, color=color))

        elif self.surface == "mud":
            depth = .020 + (.030 if self.hard else .025) * noise
            depth += .008 * np.sin(2 * np.pi * xx / 4.2 + 2 * np.pi * yy / 13)
            depth = np.clip(depth, .015, .048)
            waterline = .065
            elevations = waterline - depth
            hmax = .10
            hpath = _heightfield_file(f"w15_mud_{'hard' if self.hard else 'easy'}", elevations + 0.01, hmax)
            hf = f"w15_mud_hf_{'hard' if self.hard else 'easy'}"
            spec.add_hfield(name=hf, file=str(hpath), size=(10, sy / 2, hmax, .15), nrow=ny, ncol=nx)
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf,
                pos=(50, sy / 2, -.075), friction=(.25, .02, .01), priority=2, condim=6, rgba=(.20, .16, .11, 1))
            geoms.append(TerrainGeometry(geom=g, color=(.20, .16, .11, 1)))
            water = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(10, 6, .0015),
                pos=(50, sy / 2, .001), contype=0, conaffinity=0, rgba=(.29, .25, .19, .58))
            geoms.append(TerrainGeometry(geom=water, color=(.29, .25, .19, .58)))
            for _ in range(360 if self.hard else 260):
                rx = float(local.uniform(.10, .48))
                ry = float(local.uniform(.025, .13))
                color = ((.35, .29, .20, .48) if local.random() < .5 else (.16, .14, .11, .40))
                mark = body.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    size=(rx, ry, .0012),
                    pos=(float(local.uniform(x0 + .15, x1 - .15)), float(local.uniform(lane_lo + .1, lane_hi - .1)), .004),
                    euler=(0, 0, float(local.uniform(-.35, .35))), contype=0, conaffinity=0, rgba=color)
                geoms.append(TerrainGeometry(geom=mark, color=color))

        return TerrainOutput(origin=np.array([1.0, sy / 2, 0.0]), geometries=geoms)


def terrain_cfg(p: SurfaceWorldParams, surface: str) -> SeparateSurfaceTerrain:
    return SeparateSurfaceTerrain(proportion=1.0, surface=surface, hard=p.variant.lower() == "hard")


def _ballast_spec(size: tuple[float, float, float], color: tuple[float, float, float, float],
                  mass: float, box: bool) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    root = spec.worldbody.add_body(name="ballast_piece")
    root.add_joint(name="ballast_free", type=mujoco.mjtJoint.mjJNT_FREE)
    root.add_geom(name="ballast_stone", type=(mujoco.mjtGeom.mjGEOM_BOX if box else
        mujoco.mjtGeom.mjGEOM_ELLIPSOID), size=size, mass=mass, friction=(.90, .02, .01),
        priority=4, condim=6, rgba=color)
    return spec


class UnevenMudResistance:
    """Mud rolling resistance and speed-squared drag on contacted wheels."""
    def __init__(self, cfg, env):
        self.device = env.device
        self.wheel_r = float(cfg.params.get("wheel_radius_m", .086))
        self.depth = float(cfg.params.get("water_depth_m", .06))
        self.sensor = str(cfg.params.get("normal_sensor", "wheels_ground_contact"))

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, **_kwargs):
        del env_ids
        asset = env.scene[asset_cfg.name]
        bodies, joints = asset_cfg.body_ids, asset_cfg.joint_ids
        pos = asset.data.body_link_pos_w[:, bodies]
        vel = asset.data.body_link_lin_vel_w[:, bodies]
        horizontal = vel.clone()
        horizontal[..., 2] = 0
        speed = torch.linalg.vector_norm(horizontal, dim=-1)
        omega = asset.data.joint_vel[:, joints]
        normal = env.scene[self.sensor].data.force[..., 2].abs()
        torque = .30 * normal * self.wheel_r * torch.sign(omega)
        axes = torch.zeros((*pos.shape[:2], 3), device=self.device)
        axes[..., 1] = 1
        from mjlab.utils.lab_api.math import quat_apply
        axes = quat_apply(asset.data.body_link_quat_w[:, bodies], axes)
        in_contact = normal > 1.0
        forces = -(27.0 * self.depth) * speed.unsqueeze(-1) * horizontal * in_contact.unsqueeze(-1)
        asset.write_external_wrench_to_sim(forces, -torque.unsqueeze(-1) * axes, body_ids=bodies)


def configure(cfg, p: SurfaceWorldParams, *, world_id: str | None = None) -> None:
    apply_command_profile(cfg, variant=p.variant,
        easy=((.4, 2.0), (-.5, .5), (-.6, .6)),
        hard=((-0.3, 2.6), (-.9, .9), (-1.0, 1.0)))
    if world_id == "W14":
        rng = np.random.default_rng(1400 + (100 if p.variant.lower() == "hard" else 0))
        count = 8 if p.variant.lower() == "hard" else 6
        colors = ((.30, .30, .28, 1), (.38, .37, .34, 1), (.43, .41, .37, 1), (.33, .35, .36, 1))
        for idx in range(count):
            a = float(rng.uniform(.020, .035))
            b = float(rng.uniform(.018, .032))
            h = float(rng.uniform(.015, .030))
            color = colors[int(rng.integers(len(colors)))]
            entity = EntityCfg(
                init_state=EntityCfg.InitialStateCfg(
                    pos=(40.8 + (idx + 0.5) * (18.4 / count), float(rng.uniform(98.5, 101.5)), h * 1.2),
                    joint_pos={}, joint_vel={}),
                spec_fn=lambda a=a, b=b, h=h, color=color, idx=idx: _ballast_spec(
                    (a, b, h), color, float(.12 + ((idx * 23) % 45) / 100), idx % 3 == 0))
            cfg.scene.entities[f"w14_ballast_{idx:03d}"] = entity
    if world_id == "W15":
        cfg.events["uneven_mud_resistance"] = EventTermCfg(
            func=UnevenMudResistance, mode="step",
            params={"asset_cfg": SceneEntityCfg("robot",
                joint_names=("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint"),
                body_names=("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")),
                "water_depth_m": .045, "wheel_radius_m": .086,
                "normal_sensor": "wheels_ground_contact"})
