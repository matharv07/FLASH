"""Spawn DHAV-1W on Isaac Lab terrain and exercise its 16 joints without RL.

Run: ``<IsaacLab>/isaaclab.sh -p scripts/isaaclab/smoke_scene.py --headless``.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", choices=("plan_a", "p2c", "v4"), default="plan_a")
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from xterra_loco.isaaclab.assets.dhav1w import JOINT_ORDER, USD_PATH  # noqa: E402
from xterra_loco.isaaclab.scene import make_scene_cfg  # noqa: E402

try:
    if not USD_PATH.is_file():
        raise FileNotFoundError(f"Missing {USD_PATH}; run scripts/isaaclab/import_dhav1w.py first")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args.device))
    cfg = make_scene_cfg(args.stage)
    # The smoke run needs only a few tiles, not the full 20-row training atlas.
    cfg.terrain.terrain_generator.num_rows = 2
    cfg.terrain.terrain_generator.num_cols = len(cfg.terrain.terrain_generator.sub_terrains)
    cfg.terrain.terrain_generator.border_width = 2.0
    scene = InteractiveScene(cfg)
    sim.reset()
    robot = scene["robot"]
    found = set(robot.joint_names)
    if found != set(JOINT_ORDER):
        raise RuntimeError(f"Expected 16 DHAV-1W joints; missing={set(JOINT_ORDER) - found}, extra={found - set(JOINT_ORDER)}")
    print(f"Loaded {len(found)} joints and {len(cfg.terrain.terrain_generator.sub_terrains)} terrain types")
    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    scene.reset()
    # Keep the robot on its initial pose with zero wheel velocity; no policy.
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.set_joint_velocity_target(torch.zeros_like(robot.data.default_joint_vel))
    for _ in range(args.steps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    z = robot.data.root_pos_w[:, 2]
    if not torch.isfinite(z).all() or not (0.15 < float(z[0]) < 0.8):
        raise RuntimeError(f"Robot did not remain upright: root z={z.tolist()}")
    print(f"Scene smoke OK; root z={float(z[0]):.3f} m")
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
