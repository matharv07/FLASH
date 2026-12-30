"""Run a frozen DHAV-1W TorchScript policy on Unitree's Go2-W in MuJoCo."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg
import torch
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

from _go2w import ASSETS, GO2W_STAND, Go2wMotors, wheel_geom_groups
from sim2sim_mujoco_dhav1w import (
    EXPECTED_OBS_ORDER_POSE,
    LAYOUT_TERM_MAJOR,
    NUM_JOINTS,
    NUM_ONE_STEP_OBS_POSE,
    POLICY_JOINT_NAMES,
    WHEEL_COLUMN_IDX,
    _parse_obs_terms,
    _resolve_action_layout,
    root_link_lin_vel_b,
    term_major_from_step_major,
)


REPO = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ASSETS / "mujoco/flat.xml"
DEFAULT_POLICY = REPO / "saved_checkpoints/v12_s2_P2C_m1800/final.pt"
SUITE_TERRAINS = ("random_rough", "perlin", "slope", "field", "blocks", "field_rough")
BAD_SIM_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADCTRL,
)


class FrozenPolicy:
    def __init__(self, path: Path, descriptor: Path):
        self.config = yaml.safe_load(descriptor.read_text())
        cfg = self.config
        self.obs_scales, terms, self.obs_clips = _parse_obs_terms(cfg)
        if (cfg.get("schema_version") != 2 or terms != EXPECTED_OBS_ORDER_POSE
                or cfg.get("num_one_step_obs") != NUM_ONE_STEP_OBS_POSE
                or cfg.get("history_layout") != LAYOUT_TERM_MAJOR
                or cfg.get("joint_names") != POLICY_JOINT_NAMES or not cfg.get("actions")):
            raise ValueError("Expected a schema-v2 DHAV-1W policy with 60-D term-major observations")
        self.history_size = int(cfg["history_size"])
        self.dt = float(cfg["policy_dt"])
        if self.history_size < 1 or not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Invalid policy history size or timestep")
        self.history = np.zeros((self.history_size, NUM_ONE_STEP_OBS_POSE), dtype=np.float32)
        self.backfill = cfg.get("history_backfill_first_frame", False)
        self.first_frame = True
        self.raw_clip = cfg.get("raw_action_clip")
        layout = _resolve_action_layout(cfg)
        self.scales = layout["per_joint_scale"]
        self.action_to_joint = layout["action_to_joint"]
        action_names = [POLICY_JOINT_NAMES[i] for i in self.action_to_joint]
        expected_kinds = ["velocity" if i in WHEEL_COLUMN_IDX else "position" for i in range(NUM_JOINTS)]
        if (len(set(action_names)) != NUM_JOINTS or action_names != cfg.get("action_joint_order")
                or layout["per_joint_kind"] != expected_kinds):
            raise ValueError("Action descriptor must map each joint once with position legs and velocity wheels")
        if any(block["kind"] == "position" and not block.get("use_default_offset")
               for block in cfg["actions"].values()):
            raise ValueError("The Go2-W adapter expects relative leg position actions")
        self.policy = torch.jit.load(str(path), map_location="cpu").eval()

    @torch.inference_mode()
    def step(self, terms: dict[str, np.ndarray]) -> np.ndarray:
        frame = np.concatenate([
            np.clip(terms[name], *self.obs_clips.get(name, (-np.inf, np.inf))) * self.obs_scales[name]
            for name in EXPECTED_OBS_ORDER_POSE
        ])
        if self.first_frame and self.backfill:
            self.history[:] = frame
        else:
            self.history[1:] = self.history[:-1].copy()
            self.history[0] = frame
        self.first_frame = False
        obs = term_major_from_step_major(self.history.ravel(), NUM_ONE_STEP_OBS_POSE, True)
        action = self.policy(torch.from_numpy(obs).unsqueeze(0)).cpu().numpy()
        if action.shape != (1, NUM_JOINTS) or not np.isfinite(action).all():
            raise RuntimeError(f"Invalid policy output at this step, shape {action.shape}")
        action = action[0]
        if self.raw_clip is not None:
            action = np.clip(action, -self.raw_clip, self.raw_clip)
        return action


def _overlay_text(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()
    lines = text.splitlines()
    pad = 10
    line_h = 16
    box_w = max(draw.textlength(line, font=font) for line in lines) + 2 * pad
    box_h = line_h * len(lines) + 2 * pad
    draw.rectangle([10, 10, 10 + box_w, 10 + box_h], fill=(15, 20, 28, 185))
    for idx, line in enumerate(lines):
        draw.text((10 + pad, 10 + pad + idx * line_h), line, fill=(245, 248, 252, 255), font=font)
    return np.asarray(img)


def simulate(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    policy = FrozenPolicy(args.policy, args.deploy_cfg or args.policy.with_name("deploy.yaml"))
    if args.terrain is None:
        model = mujoco.MjModel.from_xml_path(str(args.scene))
    else:
        from _suite_terrain import load_terrain_model

        model = load_terrain_model(str(args.scene), args.terrain, args.terrain_difficulty, args.terrain_seed)
    if args.wheel_mu is not None:
        for geoms in wheel_geom_groups(model):
            model.geom_friction[geoms, 0] = args.wheel_mu
    motors = Go2wMotors(model)
    data = mujoco.MjData(model)
    base_id = model.body("base_link").id
    base_qpos = model.jnt_qposadr[model.body_jntadr[base_id]]
    gyro = model.sensor("imu_gyro")
    gyro_slice = slice(int(gyro.adr[0]), int(gyro.adr[0] + gyro.dim[0]))
    data.qpos[base_qpos + 2] = 0.45
    data.qpos[motors.qpos_ids] = GO2W_STAND
    mujoco.mj_forward(model, data)
    substeps = round(policy.dt / model.opt.timestep)
    if substeps < 1 or not np.isclose(substeps * model.opt.timestep, policy.dt):
        raise ValueError("MuJoCo timestep must divide the policy timestep exactly")

    renderer = None
    ffmpeg_proc = None
    cam = None
    render_every = 1
    if args.video_out is not None:
        args.video_out.parent.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.video_width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, args.video_height)
        renderer = mujoco.Renderer(model, height=args.video_height, width=args.video_width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = args.cam_azimuth
        cam.elevation = args.cam_elevation
        cam.distance = args.cam_distance
        policy_hz = round(1.0 / policy.dt)
        render_every = max(1, round(policy_hz / args.video_fps))
        actual_fps = policy_hz / render_every
        ffmpeg_proc = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y", "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{args.video_width}x{args.video_height}",
                "-r", f"{actual_fps:.3f}",
                "-i", "-",
                "-an",
                "-vcodec", "libx264",
                "-threads", "2",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-crf", "20",
                str(args.video_out),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    joint_action = np.zeros_like(last_action)
    command = np.asarray(args.cmd_vel)
    step_command = np.asarray(args.cmd_step_vel) if args.cmd_step_vel is not None else command
    pose = np.asarray(args.cmd_pose)
    neutral_command = np.zeros(3)
    peak_torque = np.zeros(NUM_JOINTS)
    velocities = []
    yaw_rates = []
    min_height = float(data.xpos[base_id, 2])
    min_up = 1.0
    steps = 0
    view = nullcontext()
    if args.viewer:
        from mujoco import viewer
        view = viewer.launch_passive(model, data)

    try:
        with view as window:
            for tick in range(round(args.duration / policy.dt)):
                if window is not None and not window.is_running():
                    break
                started = time.monotonic()
                rot = data.xmat[base_id].reshape(3, 3)
                joint_pos = data.qpos[motors.qpos_ids] - GO2W_STAND
                joint_pos[WHEEL_COLUMN_IDX] = 0.0
                moving = tick * policy.dt >= args.warmup
                cmd_now = command if moving else neutral_command
                if moving and args.cmd_step_t is not None and tick * policy.dt >= args.cmd_step_t:
                    cmd_now = step_command
                last_action = policy.step({
                    "velocity_commands": cmd_now,
                    "base_ang_vel": data.sensordata[gyro_slice],
                    "projected_gravity": -rot[2],
                    "joint_pos_rel": joint_pos,
                    "joint_vel_rel": data.qvel[motors.dof_ids],
                    "last_action": last_action,
                    "pose_commands": pose,
                })
                joint_action[policy.action_to_joint] = last_action
                target = np.clip(GO2W_STAND + policy.scales * joint_action, motors.target_lo, motors.target_hi)
                for _ in range(substeps):
                    torque = motors.apply(data, target)
                    np.maximum(peak_torque, np.abs(torque), out=peak_torque)
                    mujoco.mj_step(model, data)
                if any(data.warning[warning].number for warning in BAD_SIM_WARNINGS):
                    raise RuntimeError(f"MuJoCo reported an unstable Go2-W state near policy step {tick + 1}")
                mujoco.mj_forward(model, data)
                steps += 1
                rot = data.xmat[base_id].reshape(3, 3)
                body_vel = root_link_lin_vel_b(data, base_id, rot)
                wz_now = float(data.sensordata[gyro_slice][2])
                min_height = min(min_height, float(data.xpos[base_id, 2]))
                min_up = min(min_up, float(rot[2, 2]))
                if moving:
                    velocities.append(body_vel)
                    yaw_rates.append(wz_now)
                if renderer is not None and tick % render_every == 0:
                    cam.lookat[:] = data.xpos[base_id]
                    renderer.update_scene(data, camera=cam)
                    frame = renderer.render()
                    if args.video_overlay:
                        tilt = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
                        clip_label = f" [{args.video_clip}]" if args.video_clip else ""
                        label = (
                            f"Unitree Go2-W{clip_label} | {args.terrain or 'flat'} | t={data.time:4.2f}s | tilt={tilt:4.1f}deg\n"
                            f"cmd: vx={cmd_now[0]:+5.2f}  vy={cmd_now[1]:+5.2f}  wz={cmd_now[2]:+5.2f}\n"
                            f"act: vx={body_vel[0]:+5.2f}  vy={body_vel[1]:+5.2f}  wz={wz_now:+5.2f}"
                        )
                        frame = _overlay_text(frame, label)
                    ffmpeg_proc.stdin.write(frame.tobytes())
                if window is not None:
                    window.cam.lookat[:] = data.xpos[base_id]
                    window.sync()
                    time.sleep(max(0.0, policy.dt - (time.monotonic() - started)))
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        if ffmpeg_proc is not None:
            ffmpeg_proc.stdin.close()
            stderr = ffmpeg_proc.stderr.read().decode(errors="replace")
            rc = ffmpeg_proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")

    return {
        "policy": str(args.policy),
        "command_vx_vy_yaw_rate": list(args.cmd_vel),
        "step_command_vx_vy_yaw_rate": args.cmd_step_vel,
        "step_time_s": args.cmd_step_t,
        "terrain": args.terrain or "flat",
        "time_s": round(steps * policy.dt, 3),
        "policy_steps": steps,
        "policy_input_dim": policy.history.size,
        "physics_dt_s": model.opt.timestep,
        "robot_mass_kg": round(float(model.body_subtreemass[base_id]), 3),
        "mean_body_vx_vy_mps": [round(float(value), 3) for value in np.mean(velocities, axis=0)[:2]]
        if velocities else None,
        "mean_body_yaw_rate_rad_s": round(float(np.mean(yaw_rates)), 3) if yaw_rates else None,
        "final_xy_m": np.round(data.xpos[base_id, :2], 3).tolist(),
        "min_base_height_m": round(min_height, 3),
        "max_tilt_deg": round(float(np.degrees(np.arccos(np.clip(min_up, -1.0, 1.0)))), 1),
        "fell": bool(min_height < 0.18 or min_up < 0.5),
        "peak_applied_torque_nm": dict(zip(POLICY_JOINT_NAMES, np.round(peak_torque, 3).tolist())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="TorchScript final.pt")
    parser.add_argument("--deploy-cfg", type=Path, help="Policy descriptor (default: beside the policy)")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE, help="Go2-W MuJoCo scene")
    parser.add_argument("--cmd-vel", type=float, nargs=3, default=(0.5, 0.0, 0.0), metavar=("VX", "VY", "WZ"))
    parser.add_argument("--cmd-step-t", type=float, help="Simulation time when the twist command changes")
    parser.add_argument("--cmd-step-vel", type=float, nargs=3, metavar=("VX", "VY", "WZ"))
    parser.add_argument("--cmd-pose", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("DZ", "PITCH", "ROLL"))
    parser.add_argument("--wheel-mu", type=float, help="Wheel sliding friction coefficient")
    parser.add_argument("--terrain", choices=SUITE_TERRAINS)
    parser.add_argument("--terrain-difficulty", type=float, default=1.0)
    parser.add_argument("--terrain-seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=8.0, help="Total simulation time in seconds")
    parser.add_argument("--warmup", type=float, default=1.0, help="Seconds with zero twist command")
    parser.add_argument("--viewer", action="store_true", help="Show the live MuJoCo viewer")
    parser.add_argument("--video-out", type=Path, help="Record an MP4 video to this path")
    parser.add_argument("--video-fps", type=int, default=50, help="Target video FPS")
    parser.add_argument("--video-width", type=int, default=960, help="Video width in pixels")
    parser.add_argument("--video-height", type=int, default=540, help="Video height in pixels")
    parser.add_argument("--video-overlay", action="store_true", help="Draw command/telemetry overlay on video")
    parser.add_argument("--video-clip", default="", help="Optional clip number to show in the overlay")
    parser.add_argument("--summary-out", type=Path, help="Write the simulation summary as JSON")
    parser.add_argument("--cam-azimuth", type=float, default=135.0, help="Offscreen camera azimuth (deg)")
    parser.add_argument("--cam-elevation", type=float, default=-20.0, help="Offscreen camera elevation (deg)")
    parser.add_argument("--cam-distance", type=float, default=2.2, help="Offscreen camera distance (m)")
    args = parser.parse_args()
    if (not np.isfinite([args.duration, args.warmup, *args.cmd_vel, *args.cmd_pose]).all()
            or not 0 <= args.warmup < args.duration or args.duration < 0.02):
        parser.error("Required finite values and 0 <= warmup < duration, with duration at least 0.02 s")
    if (args.cmd_step_t is None) != (args.cmd_step_vel is None):
        parser.error("--cmd-step-t and --cmd-step-vel must be provided together")
    if args.cmd_step_t is not None and (not args.warmup <= args.cmd_step_t < args.duration
                                       or not np.isfinite(args.cmd_step_vel).all()):
        parser.error("The step command must be finite and occur after warm-up and before the end")
    if not 0 <= args.terrain_difficulty <= 1 or args.wheel_mu is not None and not 0 <= args.wheel_mu < np.inf:
        parser.error("Terrain difficulty must be in [0, 1] and wheel friction must be finite and nonnegative")
    if args.video_out and (args.video_fps < 1 or args.video_width < 2 or args.video_height < 2
                           or args.video_width % 2 or args.video_height % 2):
        parser.error("Video FPS must be positive and video dimensions must be positive multiples of two")
    report = json.dumps(simulate(args), indent=2)
    if args.summary_out is not None:
        args.summary_out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
