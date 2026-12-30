"""Isaac Lab interactive scene; no rewards, curriculum manager or RL task."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .assets.dhav1w import DHAV1W_CFG
from .terrains.config import make_terrain_cfg


@configclass
class Dhav1wSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=make_terrain_cfg(),
        max_init_terrain_level=0,
    )
    robot = DHAV1W_CFG
    wheel_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_wheel",
        update_period=0.0,
        history_length=4,
        track_air_time=True,
    )
    terrain_scan = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.3)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        mesh_prim_paths=["/World/ground"],
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


def make_scene_cfg(stage: str = "plan_a", num_envs: int = 1) -> Dhav1wSceneCfg:
    cfg = Dhav1wSceneCfg(num_envs=num_envs, env_spacing=25.0)
    cfg.terrain.terrain_generator = make_terrain_cfg(stage)
    return cfg
