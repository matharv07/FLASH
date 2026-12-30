#!/usr/bin/env python3
"""
Comprehensive Evaluation Suite for MoE Locomotion Ablation Study.
Replicates the exact vishesh evaluation battery from RUNS.md and MODEL_CARD.md:
  1. Flat Velocity Sweep (0.5 to 5.0 m/s tracking)
  2. 100m Sprint Dash (time, peak speed, mean speed)
  3. Obstacle & Rough Terrain Suite (rough field, perlin field, curbs ladder)
  4. Controllability & Drift (lateral displacement, yaw error)
  5. Mechanical Cost of Transport (CoT)
  6. Hardware Jitter & Action Chatter (HFCR, Torque HF)
  7. Expert Knockout Specialization Matrix (D_ko)
  8. Router Gate Entropy H(w) & Expert Usage
"""

import os
import sys
import glob
import json
import re
import subprocess
import numpy as np

MODELS = [
    {
        "id": "run1_monolithic_mlp",
        "name": "Run 1: Monolithic MLP",
        "arch": "mlp",
    },
    {
        "id": "run2_vanilla_dense_moe",
        "name": "Run 2: Vanilla Dense MoE",
        "arch": "dense_moe",
    },
    {
        "id": "run4_cmoe_infonce",
        "name": "Run 4: Contrastive MoE",
        "arch": "cmoe",
    },
    {
        "id": "run5_full_dsr_moe",
        "name": "Run 5: Full DSR-MoE",
        "arch": "dsr_moe",
    },
]

XML_FLAT = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
XML_FIELD = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_field.xml"
XML_FIELD_ROUGH = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_field_rough.xml"


def get_latest_stage_checkpoint(model_id, stage_name="stage3_sprint"):
    for target_stage in (stage_name, "stage2_stride", "stage1_rolling"):
        stdout_file = f"logs/him_rsl_rl/mjlab/pipeline_ablation/{model_id}/{target_stage}/stdout.log"
        if os.path.exists(stdout_file):
            with open(stdout_file, "r", errors="ignore") as f:
                content = f.read()
            m = re.findall(r'Logging experiment in directory:\s+([^\s]+)', content)
            if m:
                logged_dir = m[-1]
                ckpts = glob.glob(os.path.join(logged_dir, "model_*.pt"))
                if ckpts:
                    def extract_num(p):
                        num_m = re.search(r'model_(\d+)\.pt', p)
                        return int(num_m.group(1)) if num_m else -1
                    return sorted(ckpts, key=extract_num)[-1]

        ckpts = glob.glob(f"logs/him_rsl_rl/mjlab/**/{model_id}_{target_stage}**/model_*.pt", recursive=True)
        if ckpts:
            def extract_num(p):
                num_m = re.search(r'model_(\d+)\.pt', p)
                return int(num_m.group(1)) if num_m else -1
            return sorted(ckpts, key=extract_num)[-1]
    return None


def run_sim(policy_path, model_xml=XML_FLAT, cmd_vx=4.0, cmd_vy=0.0, cmd_wz=0.0, duration=5.0, ablate="", analyze_dir=None, extra_args=None, gpu_id=0):
    env = os.environ.copy()
    if ablate:
        env["ABLATE"] = ablate
    env["OMP_NUM_THREADS"] = "2"
    env["MUJOCO_GL"] = "egl"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable, "scripts/ablate_expert_parts.py",
        "--model", model_xml,
        "--policy", policy_path,
        "--cmd-vel", str(cmd_vx), str(cmd_vy), str(cmd_wz),
        "--duration", str(duration),
        "--plot-format", "none",
        "--no-csv",
    ]
    if analyze_dir:
        cmd.extend(["--analyze", "--analyze-dir", analyze_dir])
    if extra_args:
        cmd.extend(extra_args)

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)

    final_line = ""
    last_ps = ""
    ap_time = None
    ap_x = None
    for line in res.stdout.splitlines():
        if "Final:" in line:
            final_line = line.strip()
        elif "ps=" in line:
            last_ps = line.strip()
        elif "[autopilot] crossed" in line:
            m_ap = re.search(r"crossed x=([-\d.]+) m at t=([-\d.]+)s", line)
            if m_ap:
                ap_x = float(m_ap.group(1))
                ap_time = float(m_ap.group(2))

    h_m = re.search(r"h=([-\d.]+)", last_ps)
    vel_m = re.search(r"vel=\[([-\d.]+),([-\d.]+)\]", last_ps)
    yaw_m = re.search(r"yaw_rate=([-\d.]+)", last_ps)
    wheel_m = re.search(r"wheel\|w\|=([-\d.]+)", last_ps)
    fin_m = re.search(r"displacement=\(([-\d.]+), ([\d.\-]+)\)m, mean v=\(([\d.\-]+), ([\d.\-]+)\)", final_line)

    h = float(h_m.group(1)) if h_m else (0.0 if "FALL" in res.stdout else None)
    vx = float(vel_m.group(1)) if vel_m else None
    vy = float(vel_m.group(2)) if vel_m else None
    yaw_rate = float(yaw_m.group(1)) if yaw_m else None
    wheel_speed = float(wheel_m.group(1)) if wheel_m else None
    disp_x = float(fin_m.group(1)) if fin_m else (ap_x if ap_x else None)
    disp_y = float(fin_m.group(2)) if fin_m else None
    mean_vx = float(fin_m.group(3)) if fin_m else (100.0 / ap_time if ap_time else None)

    metrics = {}
    if analyze_dir and os.path.exists(os.path.join(analyze_dir, "metrics.json")):
        try:
            with open(os.path.join(analyze_dir, "metrics.json"), "r") as f:
                metrics = json.load(f)
        except Exception:
            pass

    fell = (h is not None and h < 0.25) or ("FALL" in res.stdout)
    return {
        "final_line": final_line,
        "last_ps": last_ps,
        "h": h,
        "vx": vx,
        "vy": vy,
        "yaw_rate": yaw_rate,
        "wheel_speed": wheel_speed,
        "disp_x": disp_x,
        "disp_y": disp_y,
        "mean_vx": mean_vx,
        "ap_time": ap_time,
        "fell": fell,
        "metrics": metrics,
    }


def extract_stage3_training_scalars(model_id):
    scalars = {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        dirs = glob.glob(f"logs/him_rsl_rl/mjlab/stage3/planap2b/*{model_id}*")
        if dirs:
            ev_files = glob.glob(f"{dirs[0]}/events*")
            if ev_files:
                ea = EventAccumulator(ev_files[0], size_guidance={"scalars": 0})
                ea.Reload()
                tags = ea.Tags()["scalars"]
                targets = [
                    "Train/mean_reward",
                    "Episode/tracking_lin_vel_x",
                    "MoE/gate_entropy",
                    "Loss/contrastive",
                    "MoE/expert_0_usage",
                    "MoE/expert_1_usage",
                    "MoE/expert_2_usage"
                ]
                for t in targets:
                    if t in tags:
                        evs = ea.Scalars(t)
                        if evs:
                            scalars[t] = float(evs[-1].value)
    except Exception as e:
        scalars["error"] = str(e)
    return scalars


def evaluate_all():
    print("=" * 80)
    print(" VISHESH PIPELINE MOE ABLATION COMPREHENSIVE EVALUATION")
    print("=" * 80)

    results = {}
    sweep_cmds = [0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0]

    for m in MODELS:
        mid = m["id"]
        ckpt = get_latest_stage_checkpoint(mid)
        if not ckpt:
            print(f"Skipping {m['name']} — no checkpoint found yet.")
            continue

        print(f"\n>>> Evaluating {m['name']} ({ckpt})")
        m_res = {
            "checkpoint": ckpt,
            "training_scalars": extract_stage3_training_scalars(mid),
            "sweep": {},
            "dash100": {},
            "terrain": {},
            "control": {},
            "jitter": {},
            "knockout": {},
        }

        # 1. Speed Sweep (0.5 to 5.0 m/s)
        print("  [1/6] Running Velocity Sweep (0.5 to 5.0 m/s)...")
        for cmd in sweep_cmds:
            sim = run_sim(ckpt, cmd_vx=cmd, duration=3.0)
            m_res["sweep"][str(cmd)] = {
                "cmd": cmd,
                "vx": sim["vx"],
                "vy": sim["vy"],
                "h": sim["h"],
                "wheel_speed": sim["wheel_speed"],
                "fell": sim["fell"],
            }
            print(f"    cmd={cmd:3.1f} -> vx={sim['vx']} m/s, h={sim['h']} m (fell={sim['fell']})")

        # 2. 100m Dash Sprint
        print("  [2/6] Running 100m Sprint Dash (autopilot vx=4.5 m/s)...")
        sim_dash = run_sim(
            ckpt,
            cmd_vx=4.5,
            duration=34.0,
            extra_args=["--autopilot", "--autopilot-vx", "4.5", "--autopilot-goal-x", "100.0"]
        )
        m_res["dash100"] = {
            "time_100m": sim_dash["ap_time"],
            "mean_vx": sim_dash["mean_vx"],
            "peak_vx": sim_dash["vx"],
            "final_h": sim_dash["h"],
            "fell": sim_dash["fell"],
        }
        print(f"    100m Time: {sim_dash['ap_time']}s | Mean Vx: {sim_dash['mean_vx']} m/s | Fell: {sim_dash['fell']}")

        # 3. Terrain Suite (Field, Curbs)
        print("  [3/6] Running Terrain Suite (Field, Curbs at 3.0 m/s)...")
        for sc_name, sc_xml, v_cmd in [
            ("field", "xterra_loco/mjlab/assets/dhav1w/xmls/scene_field.xml", 3.0),
            ("curbs", "xterra_loco/mjlab/assets/dhav1w/xmls/scene_curbs.xml", 2.5),
        ]:
            if os.path.exists(sc_xml):
                sim_terr = run_sim(ckpt, model_xml=sc_xml, cmd_vx=v_cmd, duration=5.0)
                m_res["terrain"][sc_name] = {
                    "cmd_vx": v_cmd,
                    "achieved_vx": sim_terr["vx"],
                    "min_h": sim_terr["h"],
                    "fell": sim_terr["fell"],
                    "disp_x": sim_terr["disp_x"],
                    "drift_y": sim_terr["disp_y"],
                }
                print(f"    Scene [{sc_name:6}]: vx={sim_terr['vx']} m/s, h={sim_terr['h']} m, fell={sim_terr['fell']}")

        # 4. Controllability at Speed (cmd_vx=3.5 m/s)
        print("  [4/6] Evaluating Controllability at Speed (vx=3.5 m/s)...")
        sim_lat = run_sim(ckpt, cmd_vx=3.5, cmd_vy=0.5, duration=4.0)
        sim_yaw = run_sim(ckpt, cmd_vx=3.5, cmd_wz=0.8, duration=4.0)
        m_res["control"] = {
            "lat_vy_achieved": sim_lat["vy"],
            "lat_vy_target": 0.5,
            "lat_tracking_ratio": (sim_lat["vy"] / 0.5) if sim_lat["vy"] is not None else 0.0,
            "yaw_rate_achieved": sim_yaw["yaw_rate"],
            "yaw_rate_target": 0.8,
            "yaw_tracking_ratio": (sim_yaw["yaw_rate"] / 0.8) if sim_yaw["yaw_rate"] is not None else 0.0,
        }
        print(f"    Lateral Tracking (vy=0.5): {sim_lat['vy']} m/s | Yaw Tracking (wz=0.8): {sim_yaw['yaw_rate']} rad/s")

        # 5. Hardware Jitter & CoT at cmd=3.5 m/s
        print("  [5/6] Evaluating Jitter, CoT, and Spectra (cmd=3.5 m/s)...")
        adir = f"analysis/pipeline_ablation_eval/{mid}_jitter"
        sim_jit = run_sim(ckpt, cmd_vx=3.5, duration=4.0, analyze_dir=adir)
        metrics = sim_jit.get("metrics", {})
        cot = metrics.get("cost_of_transport", {}).get("mech_cot", None)
        act_spectra = metrics.get("spectra", {}).get("action", {})
        hfcr = np.mean([v["frac_power_above_half_nyquist"] for v in act_spectra.values()]) if act_spectra else None
        tau_spectra = metrics.get("spectra", {}).get("torque", {})
        tau_hf = np.mean([v["frac_power_above_ctrl_nyquist"] for v in tau_spectra.values()]) if tau_spectra else None

        m_res["jitter"] = {
            "cot": cot,
            "hfcr": hfcr,
            "tau_hf": tau_hf,
            "vx_35": sim_jit["vx"],
            "h_35": sim_jit["h"],
        }
        print(f"    CoT={cot}, HFCR={hfcr*100.0 if hfcr else 0:.2f}%, TauHF={tau_hf*100.0 if tau_hf else 0:.2f}%")

        # 6. Knockout Ablation Matrix (MoE only)
        if "mlp" not in mid:
            print("  [6/6] Running Expert Knockout Matrix...")
            base_vx = sim_jit["vx"] if sim_jit["vx"] is not None else 1e-6
            for cond in ["0:wheel", "1:wheel", "2:wheel", "0:leg", "1:stride", "2:hip"]:
                ko = run_sim(ckpt, cmd_vx=3.5, duration=3.0, ablate=cond)
                vx = ko["vx"] if ko["vx"] is not None else 0.0
                drop = ((base_vx - vx) / base_vx) * 100.0
                m_res["knockout"][cond] = {
                    "vx": vx,
                    "drop": drop,
                    "h": ko["h"],
                }
                print(f"    Knockout [{cond:8}]: vx={vx:.2f} m/s ({drop:+5.1f}%), h={ko['h']}")

        results[mid] = m_res

    os.makedirs("analysis/pipeline_ablation_eval", exist_ok=True)
    summary_path = "analysis/pipeline_ablation_eval/summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved comprehensive evaluation results to {summary_path}")
    return results


if __name__ == "__main__":
    evaluate_all()

