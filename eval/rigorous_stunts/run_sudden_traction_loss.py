"""Run low-traction patch braking and hard-turn cases."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from RegrousBenchmark.sudden_traction_loss import TractionSpec, ensure_scene


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_case(meta):
    spec = TractionSpec(**meta["spec"])
    out = Path(meta["out"])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    os.environ["XT_EVAL_DERATE"] = "off"
    for key in ("XT_EST_RESIDUAL_ALPHA_OVERRIDE", "XT_LATENT_RESIDUAL_ALPHA_OVERRIDE",
                "XT_EST_RESIDUAL_DIAGNOSTICS_OUT"):
        os.environ.pop(key, None)
    import numpy as np
    import torch
    import mujoco
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "benchmark"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from spec import load_submission
    import sim2sim_mujoco_dhav1w as driver

    sub = load_submission(meta["submission"])
    deploy = Path(meta["deploy"])
    scene = ensure_scene(spec)
    (out / "scene.xml").write_text(scene.read_text())
    (out / "spec.json").write_text(json.dumps(meta, indent=2))
    cli = ["--model", str(scene), "--policy", str(sub.policy), "--deploy-cfg", str(deploy),
           "--cmd-vel", str(spec.speed_mps), "0", "0", "--spawn-x", "-4",
           "--spawn-surface-z", "0", "--duration", "11.5", "--motor-curve", "hardware",
           "--derate", "off", "--cam-mode", "static", "--cam-distance", "4.5",
           "--cam-azimuth", "110", "--cam-elevation", "-24",
           "--video-out", str(out / "simulation.mp4"), "--video-width", "640", "--video-height", "368"]
    c = driver.build_context(driver._build_parser().parse_args(cli))
    low_ids = {int(gid) for name in ("low_friction_full", "low_friction_one_side")
               if (gid := mujoco.mj_name2id(c.model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0}
    friction_verified = bool(low_ids) and all(abs(float(c.model.geom_friction[g, 0]) - spec.friction) < 1e-6 for g in low_ids)
    if spec.patch == "one_sided":
        normal_id = mujoco.mj_name2id(c.model, mujoco.mjtObj.mjOBJ_GEOM, "normal_friction_other_side")
        friction_verified &= normal_id >= 0 and abs(float(c.model.geom_friction[normal_id, 0]) - .8) < 1e-6
    if not friction_verified:
        raise RuntimeError("Compiled MuJoCo patch friction does not match the requested case")
    base = c.base_id
    rows, events = [], []
    trigger_t = None
    phase = "approach"
    fall_t = None
    tip_since = None
    next_trace = 0.0
    low_contact_steps = 0
    patch_contact_mu = []
    self_contact_steps = 0
    max_tilt = 0.0

    def command(cmd, t):
        nonlocal trigger_t, phase
        # Trigger as the front of the chassis reaches the leading edge.
        if trigger_t is None and float(c.data.xpos[base, 0]) >= -0.35:
            trigger_t = float(t)
            phase = "brake" if spec.maneuver == "brake" else "hard_turn"
            events.append(dict(t_s=trigger_t, event="LOW_TRACTION_PATCH_ENTRY",
                               maneuver=spec.maneuver, friction=spec.friction, patch=spec.patch))
        if trigger_t is None:
            cmd[:] = [spec.speed_mps, 0.0, 0.0]
        elif spec.maneuver == "brake":
            phase = "brake"
            cmd[:] = [0.0, 0.0, 0.0]
        elif t - trigger_t < 1.5:
            phase = "hard_turn"
            direction = 1.0 if spec.maneuver == "left_turn" else -1.0
            cmd[:] = [spec.speed_mps, 0.0, direction * spec.turn_rate]
        else:
            phase = "brake_after_turn"
            cmd[:] = [0.0, 0.0, 0.0]

    def monitor():
        nonlocal fall_t, tip_since, next_trace, low_contact_steps, self_contact_steps, max_tilt
        d, m = c.data, c.model
        t = float(d.time)
        rot = d.xmat[base].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        world_v = d.qvel[c.base_dof_adr:c.base_dof_adr + 3]
        forward = float(world_v[0] * math.cos(yaw) + world_v[1] * math.sin(yaw))
        lateral = float(-world_v[0] * math.sin(yaw) + world_v[1] * math.cos(yaw))
        yaw_rate = float(d.cvel[base, 2])
        tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
        max_tilt = max(max_tilt, tilt)
        touching_low = False
        self_contact = False
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            touching_low |= g1 in low_ids or g2 in low_ids
            if g1 in low_ids or g2 in low_ids:
                patch_contact_mu.append(float(con.friction[0]))
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            self_contact |= b1 != 0 and b2 != 0 and b1 != b2
        low_contact_steps += int(touching_low)
        self_contact_steps += int(self_contact)
        tip_since = (t if tip_since is None else tip_since) if tilt > 60 else None
        if tip_since is not None and t - tip_since >= .2 and fall_t is None:
            fall_t = tip_since
            events.append(dict(t_s=fall_t, event="FALL", tilt_deg=tilt))
        if t + 1e-8 >= next_trace:
            trigger = trigger_t is not None
            target_wz = (1.0 if spec.maneuver == "left_turn" else -1.0) * spec.turn_rate if trigger and spec.maneuver != "brake" and t-trigger_t < 1.5 else 0.0
            rows.append(dict(t_s=t, phase=phase, x_m=float(d.xpos[base, 0]), y_m=float(d.xpos[base, 1]),
                             forward_mps=forward, lateral_mps=lateral, yaw_rad_s=yaw_rate,
                             target_yaw_rad_s=target_wz, tilt_deg=tilt, low_patch_contact=int(touching_low),
                             self_contact=int(self_contact)))
            next_trace = t + .02
        if fall_t is not None:
            return t - fall_t >= .75
        if trigger_t is None:
            return t >= 8.0
        return t >= trigger_t + 6.5

    try:
        driver._rollout(**vars(c), scenario_monitor=type("M", (), {"sample": lambda self: monitor()})(),
                        scenario_command=command)
        with (out / "trace.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["t_s", "phase"])
            writer.writeheader()
            writer.writerows(rows)
        speeds = [math.hypot(r["forward_mps"], r["lateral_mps"]) for r in rows]
        result = dict(spec=spec.__dict__, trigger_s=trigger_t, status="FALL" if fall_t is not None else
                      "NO_PATCH_ENTRY" if trigger_t is None else "SURVIVED", fall_s=fall_t,
                      max_tilt_deg=max_tilt, low_patch_contact_samples=low_contact_steps,
                      self_contact_steps=self_contact_steps, friction_verified=friction_verified,
                      effective_contact_mu_min=min(patch_contact_mu) if patch_contact_mu else None,
                      effective_contact_mu_mean=float(np.mean(patch_contact_mu)) if patch_contact_mu else None,
                      max_speed_mps=max(speeds, default=None), policy_sha256=meta["policy_sha256"],
                      video="video.mp4")
        if trigger_t is not None:
            pre = [r for r in rows if trigger_t - .25 <= r["t_s"] < trigger_t]
            result["entry_speed_mps"] = float(np.mean([math.hypot(r["forward_mps"], r["lateral_mps"]) for r in pre])) if pre else None
            brake_start = trigger_t + (0.0 if spec.maneuver == "brake" else 1.5)
            brake_pre = [r for r in rows if brake_start - .25 <= r["t_s"] < brake_start]
            result["brake_entry_speed_mps"] = float(np.mean([math.hypot(r["forward_mps"], r["lateral_mps"]) for r in brake_pre])) if brake_pre else None
            post = [r for r in rows if r["t_s"] >= brake_start]
            stop_i = next((i for i in range(max(0, len(post)-15))
                           if all(math.hypot(q["forward_mps"], q["lateral_mps"]) <= .25 for q in post[i:i+16])), None)
            stopped = None if stop_i is None else post[stop_i]
            result["stop_time_s"] = None if stopped is None else stopped["t_s"] - brake_start
            result["stop_distance_m"] = None if stopped is None else math.hypot(stopped["x_m"] - post[0]["x_m"], stopped["y_m"] - post[0]["y_m"])
            result["stop_sustained"] = stopped is not None
            if spec.maneuver == "brake":
                result["turn_complete"] = None
            else:
                turn_rows = [r for r in rows if trigger_t + .3 <= r["t_s"] < trigger_t + 1.5]
                yaw_mean = float(np.mean([r["yaw_rad_s"] for r in turn_rows])) if turn_rows else None
                result["mean_turn_yaw_rad_s"] = yaw_mean
                result["yaw_tracking_ratio"] = None if yaw_mean is None else yaw_mean / (spec.turn_rate if spec.maneuver == "left_turn" else -spec.turn_rate)
                result["mean_turn_forward_mps"] = float(np.mean([r["forward_mps"] for r in turn_rows])) if turn_rows else None
                result["turn_complete"] = bool(turn_rows and turn_rows[-1]["t_s"] >= trigger_t + 1.45)
        (out / "events.json").write_text(json.dumps(events, indent=2))
        (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        annotate(out, result)
        return result
    finally:
        if c.renderer:
            c.renderer.close()


def annotate(out, result):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw
    trace = np.genfromtxt(out / "trace.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    reader = imageio.get_reader(out / "simulation.mp4")
    with imageio.get_writer(out / "video.mp4", fps=25, codec="libx264", macro_block_size=1) as writer:
        for i, frame in enumerate(reader):
            t = i / 25
            row = trace[max(0, min(len(trace)-1, int(np.searchsorted(trace["t_s"], t, side="right")-1)))]
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 640, 67), fill=(15, 23, 32))
            draw.text((8, 5), f"SUDDEN TRACTION LOSS | mu={result['spec']['friction']:.2f} | {result['spec']['patch']}", fill="white")
            draw.text((8, 27), f"{result['spec']['maneuver']} | t={t:.2f}s | {row['phase']}", fill="white")
            draw.text((8, 48), f"vx={row['forward_mps']:.2f} m/s | yaw={row['yaw_rad_s']:+.2f} rad/s | tilt={row['tilt_deg']:.1f} deg", fill="white")
            writer.append_data(np.asarray(image))
    reader.close()


def one_case(args, out):
    import yaml
    from benchmark.spec import load_submission
    sub = load_submission(args.submission)
    deploy = args.deploy or sub.deploy
    spec = TractionSpec(args.friction, args.patch, args.maneuver)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(spec=spec.__dict__, submission=str(sub.policy.resolve()), deploy=str(Path(deploy).resolve()),
                policy_sha256=sha(sub.policy), deploy_sha256=sha(deploy), out=str(out.resolve()))
    cfg = yaml.safe_load(Path(deploy).read_text())
    if float(cfg["twist_command"]["lin_vel_x"][1]) < spec.speed_mps:
        raise ValueError("deployment command envelope is below the test speed")
    if float(cfg["twist_command"]["ang_vel_z"][0]) > -spec.turn_rate or float(cfg["twist_command"]["ang_vel_z"][1]) < spec.turn_rate:
        raise ValueError("deployment yaw envelope does not support the hard turn rate")
    scene = ensure_scene(spec)
    (out / "spec.json").write_text(json.dumps({**meta, "scene_xml": str(scene), "motor_curve": "hardware"}, indent=2))
    (out / "scene.xml").write_text(scene.read_text())
    return run_case(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--submission", type=Path, required=True)
    p.add_argument("--deploy", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "reports/RegrousBenchmark/sudden_traction_loss")
    p.add_argument("--frictions", type=float, nargs="+", default=[.15, .05, .02, .01])
    p.add_argument("--patches", choices=["full", "one_sided"], nargs="+", default=["full", "one_sided"])
    p.add_argument("--maneuvers", choices=["brake", "left_turn", "right_turn"], nargs="+", default=["brake", "left_turn", "right_turn"])
    p.add_argument("--_case", type=Path)
    a = p.parse_args()
    if a._case:
        meta = json.loads(a._case.read_text())
        result = run_case(meta)
        (Path(meta["out"]) / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for mu in dict.fromkeys(a.frictions):
        for patch in dict.fromkeys(a.patches):
            for maneuver in dict.fromkeys(a.maneuvers):
                spec = TractionSpec(mu, patch, maneuver)
                folder = out / spec.rid
                folder.mkdir(exist_ok=True)
                sub = __import__("benchmark.spec", fromlist=["load_submission"]).load_submission(a.submission)
                deploy = a.deploy or sub.deploy
                meta = dict(spec=spec.__dict__, submission=str(sub.policy.resolve()), deploy=str(Path(deploy).resolve()),
                            policy_sha256=sha(sub.policy), deploy_sha256=sha(deploy), out=str(folder.resolve()))
                f = folder / "case.json"
                f.write_text(json.dumps(meta, indent=2))
                cmd = [sys.executable, str(Path(__file__).resolve()), "--submission", str(a.submission.resolve()),
                       "--out", str(folder), "--frictions", str(mu), "--patches", patch, "--maneuvers", maneuver,
                       "--_case", str(f)]
                if a.deploy:
                    cmd += ["--deploy", str(a.deploy.resolve())]
                (folder / "command.json").write_text(json.dumps(cmd, indent=2))
                print("Running", spec.rid, flush=True)
                with (folder / "launcher.log").open("w") as log:
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
                result = json.loads((folder / "result.json").read_text()) if rc == 0 else dict(
                    spec=spec.__dict__, status="ERROR", error=(folder / "launcher.log").read_text(errors="replace")[-2500:])
                result["folder"] = spec.rid
                results.append(result)
                print(result["status"], flush=True)
                (out / "summary.json").write_text(json.dumps(dict(test="sudden_traction_loss", results=results), indent=2))
    lines = ["# Sudden traction loss", "", "Approach at 4.875 m/s, then abruptly brake or command a plus/minus 1.5 rad/s turn as the chassis enters the patch. Turn cases brake after 1.5 s. Full-width patches are 40 m long x 10 m wide; one-sided patches split that area across the robot centerline, with the +y half at low friction and the other half at mu=0.8. Tested mu values are 0.15, 0.05, 0.02, and 0.01. A stop requires speed <=0.25 m/s for 0.3 s; '--' means no sustained stop in the 6.5 s observation window.", "",
             "| Mu | Patch | Maneuver | Result | Entry speed | Brake entry | Stop time | Stop distance | Yaw ratio | Turn speed | Peak tilt | Self-contact steps | Patch contacts | Effective contact mu min | Video |", "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    fmt = lambda x: "--" if x is None else f"{x:.2f}"
    for r in results:
        s = r["spec"]
        lines.append(f"| {s['friction']:.2f} | {s['patch']} | {s['maneuver']} | {r['status']} | {fmt(r.get('entry_speed_mps'))} | {fmt(r.get('brake_entry_speed_mps'))} | {fmt(r.get('stop_time_s'))} | {fmt(r.get('stop_distance_m'))} | {fmt(r.get('yaw_tracking_ratio'))} | {fmt(r.get('mean_turn_forward_mps'))} | {fmt(r.get('max_tilt_deg'))} | {r.get('self_contact_steps', '--')} | {r.get('low_patch_contact_samples', '--')} | {fmt(r.get('effective_contact_mu_min'))} | [video]({r['folder']}/video.mp4) |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    if results:
        import imageio.v2 as imageio
        with imageio.get_writer(out / "sudden_traction_loss_review.mp4", fps=25, codec="libx264", macro_block_size=1) as writer:
            for r in results:
                video = out / r["folder"] / "video.mp4"
                if not video.exists():
                    continue
                reader = imageio.get_reader(video)
                try:
                    for frame in reader:
                        writer.append_data(frame)
                finally:
                    reader.close()
    print("Results:", out)


if __name__ == "__main__":
    main()
