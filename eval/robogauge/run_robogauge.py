#!/usr/bin/env python3
"""Score a submission folder with RoboGauge (adapted to DHAV-1W) on flat, stairs, uneven and wave suites.

    python robogauge_eval/run_robogauge.py                              # ./submission, default suites, 5 seeds
    python robogauge_eval/run_robogauge.py --submission path/to/teamA --submission path/to/teamB
    python robogauge_eval/run_robogauge.py --quick                      # flat only, 1 seed (~1 min)

A submission folder is the organisers' layout: final.pt (TorchScript) + deploy.yaml. RoboGauge runs the policy through
this repo's own sim2sim driver (scripts/sim2sim_mujoco_dhav1w.py) on the robot model in xterra_loco/, so observation
layout, actuators and gains come from the submission's deploy.yaml exactly as in the organisers' evaluation.

Each (submission, suite) runs RoboGauge's multi-seed pipeline (observation noise and action delay differ per seed);
the mean +- std over seeds goes to reports/robogauge_<name>/scores.json and scores.md. Suites:
  flat           max_velocity goal on an infinite plane
  stairs_L<k>    straight staircase, rise 2..16 cm over levels 1..10 (L6 = the README's 8 cm)
  uneven_L<k>    sphere bump field, bumps 1..10 cm over levels 1..10 (L6 = the README's 6 cm)
  wave_L<k>      rolling hills (upstream height map): trough to the highest peak, field height 8..80 cm over levels 1..10
The quality score is RoboGauge's weighted geometric mean of 8 metrics (velocity tracking x2, joint limits, power,
orientation stability, torque smoothness, wheel friction margin, wheel ZMP margin). torque_rate, ang_accel and
hip_symmetry are reported next to it as diagnostics. All metrics are "higher is better", 0..1.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import html_report  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROBOGAUGE = REPO / "RoboGauge"
ROBOT_XML = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"

SUITES = {
    "flat": ("dhav1w.flat", None, ["max_velocity"]),
    **{f"stairs_L{k}": ("dhav1w.stairs_fd", k, ["target_pos_velocity"]) for k in range(1, 11)},
    **{f"uneven_L{k}": ("dhav1w.uneven", k, ["target_pos_velocity"]) for k in range(1, 11)},
    **{f"wave_L{k}": ("dhav1w.wave", k, ["target_pos_velocity"]) for k in range(1, 11)},
}
DEFAULT_SUITES = ["flat", "stairs_L3", "stairs_L6", "stairs_L8", "uneven_L3", "uneven_L6", "uneven_L9", "wave_L2", "wave_L4"]
KEYS = ["quality_score", "success", "lin_vel_err", "ang_vel_err", "dof_limits", "orientation_stability", "torque_smoothness",
        "dof_power", "friction_margin", "zmp_margin", "torque_rate", "ang_accel", "hip_symmetry"]


def run_suite(sub: Path, suite: str, seeds, procs: int, out: Path, family: str, video: bool) -> dict:
    task, level, goals = SUITES[suite]
    task = task.replace("dhav1w.", f"{family}.", 1)
    exp = f"score_{family}_{sub.name}_{suite}"
    cmd = [sys.executable, "robogauge/scripts/run.py", "--task-name", task, "--experiment-name", exp, "--headless",
           "--model-path", str(sub / "final.pt"), "--multi", "--num-processes", str(procs),
           "--seeds", *map(str, seeds), "--frictions", "0.0", "--base-masses", "0.0", "--goals", *goals]
    if level is not None:
        cmd += ["--level", str(level)]
    if video:
        cmd += ["--save-video"]
    env = dict(os.environ, PYTHONPATH=str(ROBOGAUGE), ROBOGAUGE_ALLOW_ANY_MUJOCO="1", MUJOCO_GL="egl",
               XTERRA_SCRIPTS=str(REPO / "scripts"), DHAV1W_XML=str(ROBOT_XML))
    env.pop("ROBOGAUGE_TOUGH", None)       # tough rules only through run_stress.py --preset tough
    log = out / f"{exp}.log"
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROBOGAUGE, env=env, stdout=f, stderr=subprocess.STDOUT)
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())
    m = re.findall(r"Aggregated results saved to: (\S+)", text)
    if proc.returncode or not m:
        return dict(error=f"exit {proc.returncode}; see {log}")
    failed = re.findall(r"failed with error: (.*)", text)   # RoboGauge exits 0 even when seeds crash
    if failed:
        return dict(error=f"{len(failed)} seed(s) failed, first: {failed[0][:200]}; see {log}")
    summ = yaml.safe_load(Path(m[-1]).read_text()).get("summary", {})
    return {k: summ[k]["mean"] for k in KEYS if k in summ}


def write_markdown(scores: dict, suites: list[str], seeds, path: Path) -> str:
    names = list(scores)
    lines = [f"# RoboGauge scores", "", f"Seeds {seeds}. Cells are mean ± std over seeds; all metrics 0..1, higher is "
             "better. quality_score is RoboGauge's 8-metric score; torque_rate, ang_accel, hip_symmetry are "
             "diagnostics.", ""]
    for key in KEYS:
        lines += [f"### {key}", "", "| suite | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for s in suites:
            cells = [str(scores[n][s].get(key, scores[n][s].get("error", "n/a"))) for n in names]
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines))
    return "\n".join(lines[:4 + 4 + len(suites)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", action="append", type=Path,
                    help="folder with final.pt + deploy.yaml (repeatable; default ./submission)")
    ap.add_argument("--suites", nargs="+", default=DEFAULT_SUITES, choices=sorted(SUITES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true", help="flat suite, seed 0 only")
    ap.add_argument("--family", default="dhav1w", choices=["dhav1w", "dhav1w_parity"],
                    help="'dhav1w' = with observation noise + action delay; 'dhav1w_parity' = without")
    ap.add_argument("--num-processes", type=int, default=5)
    ap.add_argument("--save-video", action="store_true", help="one mp4 per episode (in RoboGauge/logs/)")
    ap.add_argument("--out", type=Path, help="default reports/robogauge_<names>")
    a = ap.parse_args()
    subs = [p.resolve() for p in (a.submission or [REPO / "submission"])]
    for s in subs:
        if not (s / "final.pt").exists() or not (s / "deploy.yaml").exists():
            sys.exit(f"[robogauge] {s} needs final.pt (TorchScript) and deploy.yaml")
    suites, seeds = (["flat"], [0]) if a.quick else (a.suites, a.seeds)
    out = (a.out or REPO / "reports" / ("robogauge_" + "_vs_".join(s.name for s in subs))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scores: dict = {}
    for s in subs:
        scores[s.name] = {}
        for suite in suites:
            print(f"[robogauge] {s.name} / {suite} ...", flush=True)
            scores[s.name][suite] = run_suite(s, suite, seeds, a.num_processes, out, a.family, a.save_video)
            (out / "scores.json").write_text(json.dumps(dict(family=a.family, seeds=seeds, scores=scores), indent=1))
            (out / "report.html").write_text(html_report.scores_page(dict(family=a.family, seeds=seeds, scores=scores), KEYS))
    print(write_markdown(scores, suites, seeds, out / "scores.md"))
    print(f"\n[robogauge] {out/'scores.md'}\n[robogauge] {out/'report.html'}")


if __name__ == "__main__":
    main()
