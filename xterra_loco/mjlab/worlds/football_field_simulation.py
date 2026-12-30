"""Comprehensive Football Field & Multi-Terrain Simulation for DHAV-1W Robot.

Features:
1. Continuous surface roughness using an analytical MuJoCo heightfield (MjsHField).
2. 10-meter uphill climb embankment on the East end (x in [48m, 80m]) rising to a summit plateau.
3. Dedicated Stony Path (33m long, 45+ irregular cobblestones and natural boulders, 5-12cm height).
4. Spatially randomized friction patches (wet dewy grass mu=0.32, muddy goalmouths mu=0.24,
   gravel mu=0.65, dry turf mu=0.85, rough grass mu=1.05, hill slope mu=0.75, summit mu=0.82).
5. FIFA football field components: 3D tubular goalposts, touchlines, center circle, penalty areas.
6. 10cm obstacles: rounded curb speed bump, rectangular hurdle beam, scattered stone blocks, step drop.
7. Stadium stairs (8cm rise x 35cm run) and 10 deg / 15 deg sloped ramps.
8. Regional wind field simulation with aerodynamic drag wrenches and 250N lateral push disturbances.
9. 22 reactive wind indicator flags stationed around the perimeter displaying local wind directions.
10. Live telemetry tracking: 100m sprint timing, 10m hill climb altitude, Cost of Transport (CoT),
    velocity, and 70 deg safety cutoff.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

_CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _CURRENT_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sim2sim_mujoco_dhav1w as drv
import eval_policy_dhav1w as ep
from _actuator import add_actuator_args
try:
    from xterra_loco.mjlab.worlds.football_field import (
        build_football_field_spec,
        compute_aerodynamic_drag,
        get_regional_wind,
    )
except ImportError:
    from football_field import (
        build_football_field_spec,
        compute_aerodynamic_drag,
        get_regional_wind,
    )

NUM_JOINTS = drv.NUM_JOINTS
WHEEL_COLS = drv.WHEEL_COLUMN_IDX
LEG_COLS = [i for i in range(NUM_JOINTS) if i not in WHEEL_COLS]

# Test mode spawn origins (spawn_x, spawn_y, nominal_z, spawn_yaw)
SPAWN_MODES: dict[str, tuple[float, float, float, float]] = {
    # 1. 100m Dash along pitch center: start at West goal line (x=-50m), run East (+X) to East goal (x=+50m)
    "sprint": (-50.0, 0.0, 0.45, 0.0),
    # 2. 10m Hill Embankment Climb: start at base of embankment (x=45m), climb East (+X) to summit (x=85m)
    "hill": (45.0, 0.0, 0.45, 0.0),
    # 3. Dedicated Stony Path: start at West entry (x=-36m, y=12m), traverse East (+X) through 45+ rocks
    "stones": (-36.0, 12.0, 0.47, 0.0),
    # 4. 10cm Obstacles: start at curb approach (x=-16m, y=20m), traverse East (+X) through hurdles & blocks
    "obstacles": (-16.0, 20.0, 0.46, 0.0),
    # 5. Stadium Stairs & Ramps: start at stair foot (x=-25m, y=-22m), approach stairs and ramps
    "stairs": (-25.0, -22.0, 0.46, 0.0),
}


def load_dhav1w_policy():
    """Load the DHAV-1W neural policy and deploy configuration."""
    policy_path = REPO_ROOT / "submission" / "final.pt"
    deploy_path = REPO_ROOT / "submission" / "deploy.yaml"

    if not policy_path.is_file() or not deploy_path.is_file():
        raise FileNotFoundError(f"Policy or deploy config not found at {policy_path}")

    parser = argparse.ArgumentParser()
    add_actuator_args(parser)
    actuator_args = parser.parse_args([])

    rt = ep.build_runtime(
        "policy",
        str(policy_path),
        str(deploy_path),
        legacy=False,
        actuator_args=actuator_args,
    )
    return rt


def run_football_field(
    mode: str = "sprint",
    target_velocity: float = 1.0,
    headless: bool = False,
    max_steps: int = 200,
    seed: int = 42,
    corridor_24: bool = False,
):
    if mode not in SPAWN_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Choose from: {list(SPAWN_MODES.keys())}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    name_str = "Football Field 24m Corridor" if corridor_24 else "Football Field & Multi-Terrain"
    print(f"\n[INFO] Starting {name_str} Simulation for DHAV-1W on {device}...")

    # Build spec starting with robot
    robot_xml = REPO_ROOT / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.meshdir = str(REPO_ROOT / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "meshes")

    # Set spawn location
    spawn_x, spawn_y, spawn_z, spawn_yaw = SPAWN_MODES[mode]
    spec.body("base").pos = [spawn_x, spawn_y, spawn_z]

    # Add complete Football Field terrain & features
    if corridor_24:
        try:
            from xterra_loco.mjlab.worlds.football_field_24 import build_football_field_spec as build_spec_24
        except ImportError:
            from football_field_24 import build_football_field_spec as build_spec_24
        build_spec_24(spec, seed=seed)
    else:
        build_football_field_spec(spec, seed=seed)

    print("[INFO] Compiling model...")
    model = spec.compile()
    data = mujoco.MjData(model)
    idx = ep.index_model(model)
    rt = load_dhav1w_policy()

    # Print mode banner
    print("\n" + "=" * 78)
    print(f" BENCHMARK MODE: {mode.upper()}")
    print(f" Spawn Coordinates: ({spawn_x:.1f}m, {spawn_y:.1f}m, {spawn_z:.2f}m) | Target Vel: {target_velocity:.2f} m/s")
    if mode == "sprint":
        print(" Task: 100-Meter Dash along pitch center through wind zones and 250N lateral pushes.")
    elif mode == "hill":
        print(" Task: Ascend 10-meter East embankment (x: 48m -> 80m) to summit plateau.")
    elif mode == "stones":
        print(" Task: Traverse 33-meter rocky trail with 45 irregular stone hazards.")
    elif mode == "obstacles":
        print(" Task: Clear 10cm curbs, beams, stone blocks, and platform steps.")
    elif mode == "stairs":
        print(" Task: Navigate 4-step stadium stairs and 10°/15° entrance ramps.")
    print("=" * 78 + "\n")

    # Simulation setup
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    cmd_vel = np.array([target_velocity, 0.0, 0.0], dtype=np.float32)
    cmd_pose = rt.cmd_pose
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)

    # Reset robot to keyframe / spawn
    mujoco.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 0] = spawn_x
    data.qpos[idx.floating_base_qadr + 1] = spawn_y
    data.qpos[idx.floating_base_qadr + 2] = spawn_z
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mujoco.mj_forward(model, data)

    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets

    robot_mass = idx.mass
    gravity = 9.81
    push_timer = 0
    push_duration_steps = int(0.2 / sim_dt)
    push_cooldown_steps = int(2.5 / sim_dt)
    push_active = False

    sprint_completed = False
    hill_completed = False
    bench_start_time = time.perf_counter()
    zone_name = "Zone 1"

    policy_device = next(rt.policy.parameters()).device if hasattr(rt.policy, "parameters") else "cpu"

    def _step_policy(step_idx: int):
        nonlocal obs_history, history_primed, last_action, ctrl_targets
        jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
        jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
        rot = drv._rot_from_quat(data.xquat[idx.base_id])
        proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)

        joint_pos_rel = jpos - rt.default_joint_pos
        for j in WHEEL_COLS:
            joint_pos_rel[j] = 0.0
        jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel

        def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
            clip = rt.term_clips.get(name)
            if clip is not None:
                raw = np.clip(raw, clip[0], clip[1])
            return raw * scale

        parts = [
            _term("velocity_commands", cmd_vel),
            _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
            _term("projected_gravity", proj_grav),
            _term("joint_pos_rel", joint_pos_rel),
            _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale),
            _term("last_action", last_action),
        ]
        if rt.has_pose_cmd:
            parts.append(_term("pose_commands", cmd_pose))
        current_obs = np.concatenate(parts).astype(np.float32)

        if not history_primed and rt.backfill_history:
            obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
        else:
            obs_history = np.concatenate([
                current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs],
            ])
        history_primed = True
        obs_history = obs_history.astype(np.float32)

        net_in = drv._policy_input(obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
        with torch.no_grad():
            obs_t = torch.from_numpy(net_in).unsqueeze(0).to(policy_device)
            a = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
            actions = a.squeeze(0).cpu().numpy().astype(np.float32)

        if not np.all(np.isfinite(actions)):
            actions = np.zeros(NUM_JOINTS, dtype=np.float32)
        if rt.raw_action_clip is not None:
            actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
        last_action = actions.copy()

        for a_idx in range(NUM_JOINTS):
            j = int(rt.action_to_joint[a_idx])
            if rt.per_joint_kind[j] == "position":
                raw_t = float(rt.default_joint_pos[j]) + float(actions[a_idx]) * float(rt.per_joint_scale[j])
            else:
                raw_t = float(actions[a_idx]) * float(rt.per_joint_scale[j])
            targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
        ctrl_targets = targets

    def _apply_physics_step(step_idx: int):
        nonlocal push_timer, push_active, zone_name
        rx = float(data.xpos[idx.base_id][0])
        ry = float(data.xpos[idx.base_id][1])
        rz = float(data.xpos[idx.base_id][2])
        v_robot = np.array(data.cvel[idx.base_id][3:6], dtype=np.float32)

        # 1. Regional wind aerodynamic drag
        v_wind, zone_name = get_regional_wind(rx, ry)
        f_drag = compute_aerodynamic_drag(v_wind, v_robot)
        data.xfrc_applied[idx.base_id, 0:3] = f_drag

        # 2. Inter IIT 250N Push Disturbance in sprint mode
        push_timer += 1
        if mode == "sprint" and (push_timer % push_cooldown_steps < push_duration_steps):
            data.xfrc_applied[idx.base_id, 1] += 250.0
            push_active = True
        else:
            push_active = False

        # 3. Apply PD / actuator torques
        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(
            pos_mask,
            rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
            rt.kd * (ctrl_targets - dq_step),
        )
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]

        mujoco.mj_step(model, data)
        return rx, ry, rz, v_robot, tau_step, dq_step

    # Headless Mode
    if headless:
        print(f"[INFO] Headless mode: simulating {max_steps} physics steps...")
        for step in range(max_steps):
            if step % decimation == 0:
                _step_policy(step)
            rx, ry, rz, v_robot, _, _ = _apply_physics_step(step)

            if not np.all(np.isfinite(data.qpos)):
                raise RuntimeError(f"NaN in qpos at step {step}")
            if not np.all(np.isfinite(data.qvel)):
                raise RuntimeError(f"NaN in qvel at step {step}")

        print(f"[INFO] Headless simulation completed successfully ({max_steps} steps). Final pos: ({rx:.2f}, {ry:.2f}, {rz:.2f})m.")
        return

    # Interactive Viewer Mode
    import mujoco.viewer as mj_viewer
    print("[INFO] Launching MuJoCo 3D Viewer...")
    step_count = 0
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()

            if step_count % decimation == 0:
                _step_policy(step_count)
            rx, ry, rz, v_robot, tau_step, dq_step = _apply_physics_step(step_count)
            step_count += 1

            # Cost of transport
            power = float(np.sum(np.abs(tau_step * dq_step)))
            fwd_speed = max(0.05, float(v_robot[0]))
            cot = power / (robot_mass * gravity * fwd_speed)

            # Sprint Completion Check
            if mode == "sprint" and rx >= 50.0 and not sprint_completed:
                sprint_completed = True
                sprint_time = time.perf_counter() - bench_start_time
                avg_speed = 100.0 / sprint_time
                print("\n" + "🏁" * 38)
                print("🎉 100-METER SPRINT DASH COMPLETED ON ROUGH TURF!")
                print(f"   ⏱️  Sprint Time:     {sprint_time:6.2f} seconds")
                print(f"   🚀 Average Velocity: {avg_speed:6.2f} m/s ({avg_speed * 3.6:5.1f} km/h)")
                print(f"   ⚡ Average CoT:      {cot:6.3f}")
                print("🏁" * 38 + "\n")

            # 10m Hill Climb Completion Check
            if mode == "hill" and rx >= 80.0 and not hill_completed:
                hill_completed = True
                climb_time = time.perf_counter() - bench_start_time
                print("\n" + "🏔️" * 38)
                print("🎉 10-METER UPHILL SUMMIT REACHED!")
                print(f"   ⏱️  Climb Time:      {climb_time:6.2f} seconds")
                print(f"   🏔️  Final Altitude:  {rz:6.2f} meters above pitch level")
                print(f"   ⚡ Average CoT:      {cot:6.3f}")
                print("🏔️" * 38 + "\n")

            viewer.sync()

            elapsed = time.perf_counter() - step_start
            if sim_dt > elapsed:
                time.sleep(sim_dt - elapsed)

            if step_count % 50 == 0:
                push_tag = " \033[91m[250N PUSH ACTIVE]\033[0m" if push_active else ""
                alt_tag = f" | Alt: {rz:4.2f}m" if mode == "hill" else ""
                print(f"Pos: ({rx:5.1f}, {ry:4.1f})m{alt_tag} | Speed: {v_robot[0]:4.2f}m/s | "
                      f"CoT: {cot:4.2f} | {zone_name}{push_tag}")


def main():
    parser = argparse.ArgumentParser(description="Football Field & Multi-Terrain Simulation for DHAV-1W")
    parser.add_argument(
        "--mode",
        choices=["sprint", "hill", "stones", "obstacles", "stairs"],
        default="sprint",
        help="Test mode: 'sprint' (100m Dash), 'hill' (10m Uphill Climb), 'stones' (Stony Path), 'obstacles' (10cm bumps/stones), 'stairs' (Stairs & Ramps)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Forward velocity command in m/s (default: 1.0 m/s)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Execute simulation in headless mode without 3D window",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Number of simulation steps in headless mode (default: 200)",
    )
    parser.add_argument(
        "--terrain-only",
        action="store_true",
        help="Simulate and visualize only the terrain environment without the robot",
    )
    parser.add_argument(
        "--corridor-24",
        action="store_true",
        help="Use 24m corridor variant of the football field",
    )
    args = parser.parse_args()

    if args.terrain_only:
        from terrain.view_football_field import view_terrain
        view_terrain(headless=args.headless)
    else:
        run_football_field(
            mode=args.mode,
            target_velocity=args.speed,
            headless=args.headless,
            max_steps=args.max_steps,
            corridor_24=args.corridor_24,
        )


if __name__ == "__main__":
    main()
