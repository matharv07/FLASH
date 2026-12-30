#!/usr/bin/env python3
"""F.L.A.S.H. — Clean One-Shot End-to-End Training Orchestrator.

Reconstructs the complete FLASH training pipeline from random
initialization to the deployed 50 Hz TorchScript policy (final.pt) using
the declarative manifest train/configs/flash_pipeline.yaml.

Examples:
    # Preview the entire resolved DAG, commands, and env vars:
    python3 train/train_flash.py --dry-run

    # One-shot full training on 2 GPUs (teacher branch runs in parallel on GPU 1):
    python3 train/train_flash.py --gpus 0,1 --out runs/flash

    # Single-GPU sequential training, skipping teacher branch with an existing export:
    python3 train/train_flash.py --gpus 0 --teacher-ckpt path/to/stance_teacher.pt

    # Quick 2-iteration smoke check on a small env count:
    python3 train/train_flash.py --gpus 0 --smoke --num-envs 64
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "train" / "configs" / "flash_pipeline.yaml"
TRAIN_SCRIPT = REPO_ROOT / "train" / "train_mjlab.py"
EXPORT_SCRIPT = REPO_ROOT / "train" / "export_policy.py"
V9D_DIR = REPO_ROOT / "train" / "stance_distill"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PipelineState:
    """Thread-safe persistent state for resumable multi-stage training."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, Any] = {"stages": {}, "teachers": {}}
        if path.is_file():
            self.data = json.loads(path.read_text())

    def get_stage(self, stage_id: str) -> dict[str, Any] | None:
        with self.lock:
            return self.data["stages"].get(stage_id)

    def set_stage(self, stage_id: str, info: dict[str, Any]) -> None:
        with self.lock:
            self.data["stages"][stage_id] = info
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2) + "\n")

    def get_teacher(self, name: str) -> str | None:
        with self.lock:
            return self.data["teachers"].get(name)

    def set_teacher(self, name: str, ckpt_path: str) -> None:
        with self.lock:
            self.data["teachers"][name] = ckpt_path
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2) + "\n")


def _find_checkpoint(stage_dir: Path, pick_iter: int | None) -> Path | None:
    if not stage_dir.is_dir():
        return None
    if pick_iter is not None:
        hits = sorted(stage_dir.rglob(f"model_{pick_iter}.pt"))
        if hits:
            return hits[-1]
    all_ckpts = sorted(
        stage_dir.rglob("model_*.pt"),
        key=lambda p: (
            int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
            p.stat().st_mtime,
        ),
    )
    return all_ckpts[-1] if all_ckpts else None


def _patch_deploy_vx_max(deploy_yaml: Path, vx_max: float) -> None:
    if not deploy_yaml.is_file():
        return
    cfg = yaml.safe_load(deploy_yaml.read_text()) or {}
    cmd = cfg.setdefault("commands", {})
    twist = cmd.setdefault("twist", cmd.setdefault("twist_command", {}))
    if "lin_vel_x" in twist and isinstance(twist["lin_vel_x"], list) and len(twist["lin_vel_x"]) == 2:
        twist["lin_vel_x"][1] = float(vx_max)
    # Also support flat deploy schema used by mjlab_writer
    if "twist_command" in cfg and "lin_vel_x" in cfg["twist_command"]:
        cfg["twist_command"]["lin_vel_x"][1] = float(vx_max)
    if "ranges" in cfg and "lin_vel_x" in cfg["ranges"]:
        cfg["ranges"]["lin_vel_x"][1] = float(vx_max)
    deploy_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))


def _resolve_env(
    stage: dict[str, Any],
    defaults: dict[str, Any],
    state: PipelineState,
    dry_run: bool,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for k, v in defaults.get("common_env", {}).items():
        merged[str(k)] = str(v)
    for k, v in stage.get("env", {}).items():
        val = str(v)
        if "@TEACHER:" in val:
            start = val.index("@TEACHER:") + len("@TEACHER:")
            end = val.index("@", start)
            tname = val[start:end]
            tpath = state.get_teacher(tname)
            if not tpath:
                if dry_run:
                    tpath = f"<OUT>/teachers/{tname}.pt"
                else:
                    raise RuntimeError(f"Teacher '{tname}' required by stage '{stage['id']}' is not yet available.")
            val = val[: start - len("@TEACHER:")] + tpath + val[end + 1 :]
        merged[str(k)] = val
    return merged


def _run_subprocess(cmd: list[str], env: dict[str, str], log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        lf.write(f"# [{_ts()}] CMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
        rc = proc.wait()
    if rc != 0:
        tail = "\n".join(log_file.read_text(errors="ignore").splitlines()[-30:])
        raise RuntimeError(f"Command failed (exit {rc}). Log: {log_file}\n--- last 30 lines ---\n{tail}")


def _export_teacher(
    ckpt_path: Path,
    out_teacher: Path,
    env: dict[str, str],
    log_file: Path,
    dry_run: bool,
) -> None:
    cmd = [sys.executable, str(EXPORT_SCRIPT), str(ckpt_path), "--out", str(out_teacher)]
    if dry_run:
        print(f"    [export_teacher] {' '.join(cmd)}")
        return
    out_teacher.parent.mkdir(parents=True, exist_ok=True)
    _run_subprocess(cmd, env, log_file)


def run_stage(
    stage: dict[str, Any],
    defaults: dict[str, Any],
    out_dir: Path,
    gpu_id: int,
    state: PipelineState,
    args: argparse.Namespace,
    teacher_ready_event: threading.Event | None = None,
) -> None:
    sid = stage["id"]
    kind = stage["kind"]
    existing = state.get_stage(sid)
    if existing and not args.force and not args.dry_run:
        print(f"[{_ts()}] [SKIP] {sid} (already completed -> {existing.get('checkpoint', 'ok')})")
        return

    # Wait for optional parallel teacher branch when needed
    req_teacher = stage.get("requires_teacher")
    if req_teacher and not state.get_teacher(req_teacher) and not args.dry_run:
        if teacher_ready_event is not None:
            print(f"[{_ts()}] [WAIT] {sid} waiting for teacher '{req_teacher}'...")
            teacher_ready_event.wait()
        if not state.get_teacher(req_teacher):
            raise RuntimeError(f"Stage '{sid}' requires teacher '{req_teacher}', which was never produced.")

    env_overrides = _resolve_env(stage, defaults, state, args.dry_run)
    full_env = dict(os.environ)
    full_env.update(env_overrides)
    full_env["PYTHONPATH"] = f"{REPO_ROOT}:{full_env.get('PYTHONPATH', '')}".rstrip(":")
    full_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    stage_dir = out_dir / "stages" / sid
    log_file = out_dir / "logs" / f"{sid}.log"

    warm_id = stage.get("warm_start")
    warm_ckpt: Path | None = None
    if warm_id:
        info = state.get_stage(warm_id)
        if info and info.get("checkpoint"):
            warm_ckpt = Path(info["checkpoint"])
        elif args.dry_run:
            warm_ckpt = out_dir / "stages" / warm_id / "model_pick.pt"
        else:
            raise RuntimeError(f"Warm-start parent '{warm_id}' for '{sid}' has no recorded checkpoint.")

    if kind == "train":
        iters = 2 if args.smoke else int(stage["max_iterations"])
        pick_iter = 1 if args.smoke else stage.get("pick_iter")
        num_envs = int(args.num_envs or stage.get("num_envs") or defaults["num_envs"])
        save_interval = 1 if args.smoke else int(stage.get("save_interval") or defaults["save_interval"])

        cmd = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--task", stage["task"],
            "--num_envs", str(num_envs),
            "--seed", str(stage.get("seed", 42)),
            "--max_iterations", str(iters),
            "--save_interval", str(save_interval),
            "--sim_dt", str(defaults["sim_dt"]),
            "--decimation", str(defaults["decimation"]),
            "--experiment_name", f"flash/{sid}",
            "--run_name", sid,
            "--device", "cuda:0",
            "--headless",
        ]
        if warm_ckpt is not None:
            cmd += ["--warm_start", str(warm_ckpt)]
        entropy_coef = stage.get("entropy_coef") or env_overrides.pop("XT_ENTROPY_COEF", None)
        if entropy_coef is not None:
            cmd += ["--entropy_coef", str(entropy_coef)]

        if args.dry_run:
            print(f"\n[STAGE] {sid}  (GPU {gpu_id}, kind=train, iters={iters}, envs={num_envs})")
            if warm_ckpt:
                print(f"  warm_start : {warm_ckpt}")
            print(f"  cmd        : {' '.join(cmd)}")
            print(f"  env keys   : {len(env_overrides)} overrides")
            return

        print(f"[{_ts()}] [START] {sid} (GPU {gpu_id}, iters={iters}, envs={num_envs})")
        t0 = time.time()
        stage_dir.mkdir(parents=True, exist_ok=True)
        # Direct mjlab logs into our stage_dir
        full_env["XTERRA_LOG_DIR"] = str(stage_dir)
        _run_subprocess(cmd, full_env, log_file)

        # Search both stage_dir and repo logs/ for the output checkpoint
        ckpt = _find_checkpoint(stage_dir, pick_iter) or _find_checkpoint(
            REPO_ROOT / "logs" / "him_rsl_rl" / f"flash/{sid}", pick_iter
        )
        if ckpt is None:
            raise RuntimeError(f"No checkpoint found after training '{sid}'. Check {log_file}")
        print(f"[{_ts()}] [DONE]  {sid} in {(time.time() - t0)/60:.1f} min -> {ckpt}")

        state.set_stage(sid, {"kind": kind, "checkpoint": str(ckpt), "gpu": gpu_id})
        t_export = stage.get("export_teacher")
        if t_export:
            t_out = out_dir / "teachers" / f"{t_export}.pt"
            _export_teacher(ckpt, t_out, full_env, out_dir / "logs" / f"export_{t_export}.log", False)
            state.set_teacher(t_export, str(t_out))
            print(f"[{_ts()}] [TEACHER] exported {t_export} -> {t_out}")

    elif kind == "export_teacher":
        t_out = out_dir / "teachers" / stage["output_name"]
        if args.dry_run:
            print(f"\n[STAGE] {sid}  (GPU {gpu_id}, kind=export_teacher -> {t_out})")
            return
        assert warm_ckpt is not None
        print(f"[{_ts()}] [EXPORT] {sid} -> {t_out}")
        flip_guard = V9D_DIR / "export_flip_guard.py"
        if flip_guard.is_file():
            cmd = [sys.executable, str(flip_guard), str(warm_ckpt), "--out", str(t_out)]
            _run_subprocess(cmd, full_env, log_file)
        else:
            _export_teacher(warm_ckpt, t_out, full_env, log_file, False)
        state.set_stage(sid, {"kind": kind, "checkpoint": str(t_out), "gpu": gpu_id})

    elif kind == "v9distill":
        iters = 2 if args.smoke else int(stage["max_iterations"])
        num_envs = int(args.num_envs or stage.get("num_envs") or defaults["num_envs"])
        train_py = V9D_DIR / "train.py"
        cmd = [
            sys.executable,
            str(train_py),
            "--teacher", str(warm_ckpt),
            "--num_envs", str(num_envs),
            "--max_iterations", str(iters),
            "--seed", str(stage.get("seed", 1)),
            "--out", str(stage_dir),
        ]
        if args.dry_run:
            print(f"\n[STAGE] {sid}  (GPU {gpu_id}, kind=v9distill, iters={iters}, envs={num_envs})")
            print(f"  cmd        : {' '.join(cmd)}")
            return
        print(f"[{_ts()}] [START] {sid} (GPU {gpu_id}, v9distill, iters={iters})")
        _run_subprocess(cmd, full_env, log_file)
        ckpt = _find_checkpoint(stage_dir, 1 if args.smoke else stage.get("pick_iter"))
        if ckpt is None:
            raise RuntimeError(f"No checkpoint found for v9distill stage '{sid}'. Check {log_file}")
        state.set_stage(sid, {"kind": kind, "checkpoint": str(ckpt), "gpu": gpu_id})
        t_export = stage.get("export_teacher")
        if t_export:
            t_out = out_dir / "teachers" / f"{t_export}.pt"
            export_py = V9D_DIR / "export.py"
            _run_subprocess([sys.executable, str(export_py), str(ckpt), "--out", str(t_out)], full_env, log_file)
            state.set_teacher(t_export, str(t_out))
            print(f"[{_ts()}] [TEACHER] exported {t_export} -> {t_out}")

    elif kind == "export_final":
        sub_dir = out_dir / "submission"
        final_pt = sub_dir / "final.pt"
        if args.dry_run:
            print(f"\n[STAGE] {sid}  (kind=export_final -> {final_pt})")
            print(f"  deploy_vx_max : {stage.get('deploy_vx_max', 5.8)}")
            print(f"  shaper        : {env_overrides.get('XT_SHAPER', 'none')}")
            return
        assert warm_ckpt is not None
        sub_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{_ts()}] [EXPORT] Building final FLASH TorchScript -> {final_pt}")
        _run_subprocess(
            [sys.executable, str(EXPORT_SCRIPT), str(warm_ckpt), "--out", str(final_pt)],
            full_env,
            log_file,
        )
        _patch_deploy_vx_max(sub_dir / "deploy.yaml", float(stage.get("deploy_vx_max", 5.8)))
        _run_subprocess(
            [sys.executable, str(EXPORT_SCRIPT), "--check", str(final_pt)],
            full_env,
            out_dir / "logs" / "contract_check.log",
        )
        shutil.copy2(final_pt, out_dir / "final.pt")
        state.set_stage(sid, {"kind": kind, "checkpoint": str(final_pt), "gpu": gpu_id})
        print(f"[{_ts()}] [SUCCESS] Final FLASH policy ready at {final_pt}")

    else:
        raise ValueError(f"Unknown stage kind '{kind}' in stage '{sid}'")


def _slice_stages(stages: list[dict[str, Any]], start: str | None, stop: str | None) -> list[dict[str, Any]]:
    ids = [s["id"] for s in stages]
    lo = ids.index(start) if start and start in ids else 0
    hi = ids.index(stop) + 1 if stop and stop in ids else len(stages)
    return stages[lo:hi]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML pipeline manifest")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "flash", help="Output run directory")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g. '0' or '0,1')")
    ap.add_argument("--from-stage", type=str, default=None, help="Resume/start at a specific main-pipeline stage ID")
    ap.add_argument("--to-stage", type=str, default=None, help="Stop after a specific main-pipeline stage ID")
    ap.add_argument("--teacher-ckpt", type=Path, default=None, help="Skip Dec-1 teacher branch using an existing stance_teacher.pt")
    ap.add_argument("--num-envs", type=int, default=None, help="Override parallel env count for all stages")
    ap.add_argument("--smoke", action="store_true", help="2-iteration smoke mode for pipeline verification")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved stages and exit without running")
    ap.add_argument("--force", action="store_true", help="Re-run stages even if marked completed in state file")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    defaults = cfg["defaults"]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        raise SystemExit("[ERROR] --gpus must specify at least one GPU index")

    out_dir = args.out.resolve()
    state = PipelineState(out_dir / "pipeline_state.json")

    if args.teacher_ckpt:
        state.set_teacher("stance_teacher", str(args.teacher_ckpt.resolve()))

    teacher_stages = [] if args.teacher_ckpt else list(cfg.get("teacher_branch", []))
    main_stages = _slice_stages(list(cfg["main_pipeline"]), args.from_stage, args.to_stage)

    print(f"=== F.L.A.S.H. One-Shot Pipeline ===")
    print(f"Config   : {args.config}")
    print(f"Output   : {out_dir}")
    print(f"GPUs     : {gpus} ({'parallel teacher + main' if len(gpus) >= 2 and teacher_stages else 'sequential'})")
    print(f"Stages   : {len(teacher_stages)} teacher-branch + {len(main_stages)} main-pipeline")

    if args.dry_run:
        if teacher_stages:
            print("\n--- TEACHER BRANCH (Dec-1 Stance Teacher -> stance_teacher.pt) ---")
            t_gpu = gpus[1] if len(gpus) >= 2 else gpus[0]
            for st in teacher_stages:
                run_stage(st, defaults, out_dir, t_gpu, state, args)
        print("\n--- MAIN PIPELINE (FLASH -> submission/final.pt) ---")
        for st in main_stages:
            run_stage(st, defaults, out_dir, gpus[0], state, args)
        print("\n[DRY-RUN OK] All stages resolved cleanly.")
        return 0

    teacher_done = threading.Event()
    if not teacher_stages:
        teacher_done.set()

    def _run_teacher_branch(gpu: int) -> None:
        try:
            for st in teacher_stages:
                run_stage(st, defaults, out_dir, gpu, state, args)
        finally:
            teacher_done.set()

    if teacher_stages and len(gpus) >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            tfut = pool.submit(_run_teacher_branch, gpus[1])
            for st in main_stages:
                run_stage(st, defaults, out_dir, gpus[0], state, args, teacher_ready_event=teacher_done)
            tfut.result()
    else:
        for st in teacher_stages:
            run_stage(st, defaults, out_dir, gpus[0], state, args)
        teacher_done.set()
        for st in main_stages:
            run_stage(st, defaults, out_dir, gpus[0], state, args, teacher_ready_event=teacher_done)

    print(f"\n[{_ts()}] [COMPLETE] Pipeline finished. Outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
