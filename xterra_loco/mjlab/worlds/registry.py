"""World parameter registry for selected hard worlds: W11, W14, W15, W18, W19, W20."""

from __future__ import annotations

from dataclasses import dataclass

from . import (
    w11_surface_variants,
    w18_valley_passage,
    w19_grassland_pits,
    w20_grassland_bunkers,
)
from .common import WorldParams, strip_generator


@dataclass(frozen=True)
class WorldModule:
    world_id: str
    module: object
    easy: WorldParams
    hard: WorldParams

    def variants(self) -> tuple[tuple[str, WorldParams], ...]:
        return (("Hard", self.hard), ("Easy", self.easy))


WORLD_MODULES: tuple[WorldModule, ...] = (
    WorldModule("W11", w11_surface_variants, w11_surface_variants.EASY, w11_surface_variants.HARD),
    WorldModule("W14", w11_surface_variants, w11_surface_variants.EASY, w11_surface_variants.HARD),
    WorldModule("W15", w11_surface_variants, w11_surface_variants.EASY, w11_surface_variants.HARD),
    WorldModule("W18", w18_valley_passage, w18_valley_passage.EASY, w18_valley_passage.HARD),
    WorldModule("W19", w19_grassland_pits, w19_grassland_pits.EASY, w19_grassland_pits.HARD),
    WorldModule("W20", w20_grassland_bunkers, w20_grassland_bunkers.EASY, w20_grassland_bunkers.HARD),
)

WORLD_BY_ID = {item.world_id: item for item in WORLD_MODULES}


def task_id(world_id: str, variant: str = "Hard") -> str:
    return f"xTerra-Mjlab-World-{world_id.upper()}-{variant.capitalize()}-Dhav1w"


def build_world_cfg(
    world_id: str,
    variant: str = "Hard",
    *,
    play: bool = False,
    strip_length_m: float | None = None,
    episode_length_s: float | None = None,
):
    """Build one registered environment configuration from its parameter dataclass."""
    try:
        from mjlab.envs import ManagerBasedRlEnvCfg
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_env_cfg import dhav1w_phase1_env_cfg
    except ImportError:
        # mjlab not installed in this environment
        return None

    descriptor = WORLD_BY_ID[world_id.upper()]
    module = descriptor.module
    params: WorldParams = descriptor.hard if variant.lower() == "hard" else descriptor.easy
    if strip_length_m is not None or episode_length_s is not None:
        from dataclasses import replace
        params = replace(
            params,
            **({"strip_length_m": strip_length_m} if strip_length_m is not None else {}),
            **({"episode_length_s": episode_length_s} if episode_length_s is not None else {}),
        )

    cfg = dhav1w_phase1_env_cfg(play=play)
    cfg.sim.mujoco.timestep = 0.01
    cfg.sim.njmax = max(cfg.sim.njmax or 0, 512)
    if world_id.upper() == "W14":
        cfg.sim.njmax = max(cfg.sim.njmax or 0, 50000)
        cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 10000)
    cfg.decimation = 2
    cfg.episode_length_s = params.episode_length_s
    cfg.curriculum = {}

    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    surface = {"W11": "rocks", "W14": "ballast", "W15": "mud"}.get(world_id.upper())
    terrain_cfg = (module.terrain_cfg(params, surface) if surface is not None
                   else module.terrain_cfg(params))
    cfg.scene.terrain.terrain_generator = strip_generator(world_id.lower(), terrain_cfg, params)
    cfg.scene.terrain.max_init_terrain_level = 0

    if world_id.upper() in {"W11", "W14", "W15"}:
        module.configure(cfg, params, world_id=world_id.upper())
    else:
        module.configure(cfg, params)
    return cfg
