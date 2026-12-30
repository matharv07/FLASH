#!/usr/bin/env python3
"""Train Vishesh's Plan A curriculum (docs/RUNS.md) from scratch with LipsNet++ switched on (LIPSNET=1).

    python scripts/lipsnet/train_lipsnet_curriculum.py --gpu 0                  # all 8 stages, resumable
    python scripts/lipsnet/train_lipsnet_curriculum.py --monitor                # progress
    python scripts/lipsnet/train_lipsnet_curriculum.py --gpu 0 --smoke 3 --num-envs 64 --run smoke   # pipeline check

Everything except LipsNet++ is Vishesh's: same tasks, iterations, hand-off checkpoints, 4096 envs, his default seed
(he never passed --seed), the same scripts/mjlab/train.py arguments as scripts/train_hs_dhav1w.sh. Each stage
warm-starts from the previous stage's hand-off checkpoint, as in RUNS.md section 1. ``--no-lipsnet`` runs the same
chain without LipsNet++ (a control, if ever wanted).

Logs: logs/lipsnet/<run>/<stage>/stdout.log, state.json (one entry per finished stage).
Checkpoints: logs/him_rsl_rl/mjlab/s<k>/<task>/<timestamp>_<run>_<stage>/model_*.pt (+ params/); state.json
lists the exact hand-off file of every stage.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime

# stage, task, iterations to train, hand-off checkpoint -- RUNS.md section 1 (Vishesh's picks)
STAGES = [
    ("s1_v3",     "xTerra-Mjlab-Velocity-PlanAv3-Dhav1w",       1201, 1200),  # v3 model_1200
    ("s2_s3",     "xTerra-Mjlab-Velocity-PlanAv3S3-Dhav1w",     2000, 1999),  # v3-S3 model_1999
    ("s3_stride", "xTerra-Mjlab-Velocity-PlanAv3Stride-Dhav1w", 1201, 1200),  # v3-Stride run 2 model_1200
    ("s4_p2s",    "xTerra-Mjlab-Velocity-PlanAP2S-Dhav1w",      1500, 1499),  # P2-S model_1499
    ("s5_p2b",    "xTerra-Mjlab-Velocity-PlanAP2B-Dhav1w",      1401, 1400),  # P2-B model_1400
    ("s6_p2c",    "xTerra-Mjlab-Velocity-PlanAP2C-Dhav1w",      1801, 1800),  # P2-C model_1800
    ("s7_p2d",    "xTerra-Mjlab-Velocity-PlanAP2D-Dhav1w",      1401, 1400),  # P2-D model_1400
    ("s8_p2e",    "xTerra-Mjlab-Velocity-PlanAP2E-Dhav1w",      5001, 5000),  # P2-E model_5000 = submission
]
LOG_BASE = "logs/lipsnet"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def experiment_dir(stdout_file: str) -> str | None:
    if not os.path.exists(stdout_file):
        return None
    found = re.findall(r"Logging experiment in directory:\s+(\S+)", open(stdout_file, errors="ignore").read())
    return found[-1] if found else None


def handoff_checkpoint(exp_dir: str, handoff: int) -> str | None:
    """model_<handoff>.pt, else the newest checkpoint (smoke runs stop early)."""
    want = os.path.join(exp_dir, f"model_{handoff}.pt")
    if os.path.exists(want):
        return want
    ckpts = sorted(glob.glob(os.path.join(exp_dir, "model_*.pt")),
                   key=lambda p: int(re.search(r"model_(\d+)", p).group(1)))
    return ckpts[-1] if ckpts else None


def state_path(run: str) -> str:
    return os.path.join(LOG_BASE, run, "state.json")


def load_state(run: str) -> dict:
    p = state_path(run)
    return json.load(open(p)) if os.path.exists(p) else {"stages": {}}


def save_state(run: str, state: dict) -> None:
    os.makedirs(os.path.dirname(state_path(run)), exist_ok=True)
    json.dump(state, open(state_path(run), "w"), indent=1)


def run_stage(a, stage: str, task: str, iters: int, handoff: int, warm: str | None) -> str:
    stage_dir = os.path.join(LOG_BASE, a.run, stage)
    os.makedirs(stage_dir, exist_ok=True)
    stdout_file = os.path.join(stage_dir, "stdout.log")
    n_iter = a.smoke or iters
    cmd = [sys.executable, "-u", "scripts/mjlab/train.py", "--task", task, "--num_envs", str(a.num_envs),
           "--device", "cuda:0", "--max_iterations", str(n_iter),
           "--experiment_name", f"mjlab/lipsnet/{a.run}/{stage}", "--run_name", f"{a.run}_{stage}",
           "--logger", "tensorboard", "--headless"]
    if warm:
        cmd += ["--warm_start", os.path.abspath(warm)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), LIPSNET="0" if a.no_lipsnet else "1",
               PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log(f"[{a.run}] {stage}: {task}, {n_iter} iterations, LIPSNET={env['LIPSNET']}, GPU {a.gpu}"
        + (f"\n           warm start: {warm}" if warm else " (from scratch)"))
    with open(stdout_file, "w") as f:
        rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if rc:
        sys.exit(f"[{a.run}] {stage} failed (exit {rc}); see {stdout_file}. Re-run the same command to retry it.")
    exp = experiment_dir(stdout_file)
    ckpt = handoff_checkpoint(exp, handoff) if exp else None
    if not ckpt:
        sys.exit(f"[{a.run}] {stage}: no checkpoint found (experiment dir {exp}); see {stdout_file}")
    return ckpt


def monitor() -> None:
    runs = sorted(os.listdir(LOG_BASE)) if os.path.isdir(LOG_BASE) else []
    for run in runs:
        state = load_state(run)
        print(f"\n--- {run} (LIPSNET={state.get('lipsnet', '?')}) ---")
        for stage, _task, iters, _h in STAGES:
            out = os.path.join(LOG_BASE, run, stage, "stdout.log")
            if stage in state["stages"]:
                print(f"  {stage:10s} done    -> {os.path.basename(state['stages'][stage])}")
            elif os.path.exists(out):
                text = open(out, errors="ignore").read()
                it = re.findall(r"Learning iteration\s+(\d+)/(\d+)", text)
                rew = re.findall(r"[Mm]ean reward:\s+([-\d.]+)", text)
                print(f"  {stage:10s} running {it[-1][0] if it else 0}/{it[-1][1] if it else iters}"
                      f"  mean reward {rew[-1] if rew else '--'}")
            else:
                print(f"  {stage:10s} pending")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="lipsnetpp", help="run id (folder name under logs/lipsnet/)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--smoke", type=int, default=0, help="train only this many iterations per stage")
    ap.add_argument("--no-lipsnet", action="store_true", help="same chain without LipsNet++")
    ap.add_argument("--monitor", action="store_true")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root
    if a.monitor:
        return monitor()
    state = load_state(a.run)
    lipsnet = not a.no_lipsnet
    if state.get("lipsnet", lipsnet) != lipsnet:
        sys.exit(f"run {a.run} was started with LIPSNET={state['lipsnet']}; use another --run")
    state.update(lipsnet=lipsnet, num_envs=a.num_envs, smoke=a.smoke)
    warm = None
    for stage, task, iters, handoff in STAGES:
        if stage in state["stages"] and os.path.exists(state["stages"][stage]):
            warm = state["stages"][stage]
            log(f"[{a.run}] {stage}: already done -> {warm}")
            continue
        warm = run_stage(a, stage, task, iters, handoff, warm)
        state["stages"][stage] = warm
        save_state(a.run, state)
        log(f"[{a.run}] {stage}: hand-off checkpoint {warm}")
    log(f"[{a.run}] all {len(STAGES)} stages done. Final policy: {warm}")


if __name__ == "__main__":
    main()
