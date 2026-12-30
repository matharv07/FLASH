"""Launch the two v5 thermal-reward arms or evaluate the fixed hot dash study.

Run from the repository root with python -m scripts.v5.thermal_study.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.v5 import eval_candidate


REPO = eval_candidate.REPO
PARENT = REPO / "baselines/v5_runA/checkpoints/best/P2DMid_m1800"
CHAIN = REPO / "scripts/v5/chain_scratch_v5.sh"
SCENE = eval_candidate.XML / "scene_flat.xml"
# A removes the thermal reward. B retains the donor's thermal reward weight.
WEIGHTS = {"a": "0", "b": "-2.0"}


def train(arm: str, device: str, num_envs: int, seed: int, tag: str | None) -> None:
    checkpoint = PARENT / "model_1800.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    env = {
        **os.environ,
        "PY": sys.executable,
        "DEVICE": device,
        "NUM_ENVS": str(num_envs),
        "SEED": str(seed),
        "TAG": tag or f"thermal_ab_{arm}_seed{seed}",
        "VARIANT": "base",
        "START_AT": "P2DMid",
        "STOP_AFTER": "P2DMid",
        "P2DMID_ITERS": "300",
        "P2DMID_PICK": "",
        "V5": "1",
        "WARM": str(checkpoint),
        "XT_V5_DERATE": "1",
        "XT_CRITIC_HIST": "5",
        # The donor has 48 derate inputs in critic and 25 more in critic_v5.
        "XT_V5_PRIV2": "1",
        "XT_V5_THERMAL_WEIGHT": WEIGHTS[arm],
        "XT_MULTI_CRITIC": "0",
        "XT_WARM_ACTOR_ONLY": "0",
        "XTERRA_WARM_START_STRICT": "1",
    }
    for override in ("DRY_ENV", "SMOKE_ITERS", "STATE"):
        env.pop(override, None)
    subprocess.run(["bash", str(CHAIN)], cwd=REPO, env=env, check=True)


def time_to_100m(trace_path: Path) -> float | None:
    with np.load(trace_path) as trace:
        t, x = trace["t"], trace["base_x"]
    distance = x - x[0]
    crossings = np.flatnonzero(distance >= 100.0)
    if not crossings.size:
        return None
    end = int(crossings[0])
    crossing = np.interp(100.0, distance[end - 1:end + 1], t[end - 1:end + 1])
    return float(crossing - t[0])


def evaluate(policy_a: Path, policy_b: Path, out: Path) -> None:
    from scripts.v5 import thermal_replay

    policies = {"original": PARENT / "final.pt", "a": policy_a, "b": policy_b}
    for path in (*policies.values(), SCENE):
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)
    results, rows, comparison = {}, [], []
    study_cases = thermal_replay.hot_dash_cases()
    for name, checkpoint in policies.items():
        trace_path = out / name / "joints.npz"
        job = (name, SCENE, (6.5, 0, 0), 20, True,
               ["--derate", "hot", "--sag", "@FAST_ON=0.725", "--joint-trace-out", str(trace_path)])
        print(f"Running the {name} hot dash using {checkpoint}", flush=True)
        _, result = eval_candidate.run(job, str(checkpoint), out)
        if "error" in result:
            raise RuntimeError(f"{name} rollout failed: {result['error']}")
        dash_time = time_to_100m(trace_path)
        results[name] = {**result, "checkpoint": str(checkpoint), "time_to_100m_s": dash_time}
        replay_rows = [{"policy": name, **row}
                       for row in thermal_replay.replay_trace(trace_path, study_cases)]
        rows.extend(replay_rows)
        for case in study_cases:
            joints = [row for row in replay_rows if row["case"] == case.name]
            hottest = max(joints, key=lambda row: row["peak_c"])
            comparison.append({
                "policy": name, "case": case.name, "recorded_cruise_mps": result["vx"],
                "recorded_time_to_100m_s": dash_time, "recorded_fall": result["fell"],
                "hottest_joint": hottest["joint"], "start_c": hottest["start_c"],
                "peak_c": hottest["peak_c"], "peak_rise_c": hottest["peak_c"] - hottest["start_c"],
                "hottest_joint_rms_torque_nm": hottest["rms_torque_nm"],
                "copper_energy_j": sum(row["copper_j"] for row in joints),
                "min_thermal_factor": min(row["min_thermal_factor"] for row in joints),
                "min_current_factor": min(row["min_current_factor"] for row in joints),
            })

    thermal_replay.write_csv(out / "comparison.csv", comparison)
    thermal_replay.write_csv(out / "per_joint.csv", rows)
    (out / "dash_metrics.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"Results saved under {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    train_parser = subcommands.add_parser("train")
    train_parser.add_argument("arm", choices=WEIGHTS)
    train_parser.add_argument("--device", default="cuda:0")
    train_parser.add_argument("--num-envs", type=int, default=4096)
    train_parser.add_argument("--seed", type=int, default=1)
    train_parser.add_argument("--tag")
    eval_parser = subcommands.add_parser("evaluate")
    eval_parser.add_argument("--a", type=Path, required=True)
    eval_parser.add_argument("--b", type=Path, required=True)
    eval_parser.add_argument("--out", type=Path, default=REPO / "analysis/v5_thermal_study")
    args = parser.parse_args()
    if args.mode == "train":
        train(args.arm, args.device, args.num_envs, args.seed, args.tag)
    else:
        evaluate(args.a.resolve(), args.b.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
