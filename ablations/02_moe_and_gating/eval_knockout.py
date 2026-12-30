import os
import subprocess
import json
import sys

POL = "logs/him_rsl_rl/mjlab/moe/moeablation/2026-11-04_23-06-28_run2_vanilla_dense_moe/model_2999.pt"
XML = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"

conditions = ["", "0:wheel", "1:wheel", "2:wheel", "0:leg", "1:stride", "2:hip"]

print("Starting Run 2 Knockout Suite...", flush=True)
results = {}

for ablate in conditions:
    label = ablate if ablate else "baseline"
    env = os.environ.copy()
    if ablate:
        env["ABLATE"] = ablate
    env["OMP_NUM_THREADS"] = "2"
    env["MUJOCO_GL"] = "egl"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    out_dir = f"analysis/knockout_run2/{label}"
    cmd = [
        sys.executable, "scripts/ablate_expert_parts.py",
        "--model", XML, "--policy", POL,
        "--cmd-vel", "3.5", "0", "0",
        "--duration", "4.0",
        "--analyze-dir", out_dir,
        "--plot-format", "none",
        "--no-csv"
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    v_val = "N/A"
    for line in res.stdout.splitlines():
        if "Final:" in line:
            v_val = line[line.find("Final:"):].strip()
        elif "ps=200" in line:
            v_val = line[line.find("vel="):].strip()
    results[label] = v_val
    print(f"Condition [{label}]: {v_val}", flush=True)

print("\n=== SUMMARY OF RUN 2 (VANILLA DENSE MOE) KNOCKOUT SUITE ===", flush=True)
for k, v in results.items():
    print(f"[{k}]: {v}", flush=True)
