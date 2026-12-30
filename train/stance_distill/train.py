#!/usr/bin/env python3
"""Train the v9 distillation on one GPU.

    CUDA_VISIBLE_DEVICES=3 nohup setsid <python> -u scripts/v9distill/train.py --iters 3000 --run_name v9d > logs/v9distill/train.log 2>&1 &
Knobs (env): V9D_BC_ITERS 300, V9D_C0 2.0 -> V9D_C1 0.5 over V9D_T 1500, V9D_ROUTE 0.2, V9D_ACS_DELTA 2.0.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--run_name", default="v9d")
    ap.add_argument("--init", default=str(common.RUNS / "init/model_init.pt"))
    a = ap.parse_args()
    common.setup()
    common.register()
    spec = importlib.util.spec_from_file_location("mj_train", common.REPO / "scripts/mjlab/train.py")
    mj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mj)
    os.chdir(common.REPO)
    from xterra_loco.mjlab.v9distill import TASK

    mj._parity_main(["--task", TASK, "--num_envs", str(a.num_envs), "--device", "cuda:0", "--max_iterations", str(a.iters),
                     "--experiment_name", "mjlab/v9distill", "--run_name", a.run_name, "--logger", "tensorboard",
                     "--headless", "--warm_start", a.init])
    print("[v9d] TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
