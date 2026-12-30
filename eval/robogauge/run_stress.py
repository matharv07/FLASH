#!/usr/bin/env python3
"""RoboGauge's stress benchmark (level search + friction / payload sweep) for a DHAV-1W submission folder.

  python robogauge_eval/run_stress.py --submission <final.pt + deploy.yaml> --name 2800
  python robogauge_eval/run_stress.py --submission a --name a --submission b --name b --workers 16   several models
  ... --preset paper      the paper's 9 frictions (0.2..1.0) and 5 seeds        (much longer)
  ... --preset quick      one friction, no payload, 1 seed: a few minutes, only to check that it runs
  ... --preset tough      7 terrains, friction down to 0.15, 5 seeds, commands -2.0 .. 6.5 m/s, a run ends at 70 degrees
  ... --frictions 0.4 --payloads 0 --seeds 0 1    overrides, e.g. for a shorter check (recorded in the report)

TOUGH adds stairs going down, ramps up and down and a taller bump field (make_tough_terrains.py), ends a run at the 70
degree hardware safety cutoff instead of 143 degrees, and commands the whole declared speed range on open ground (flat,
bumps). On stairs, ramps and the walled wave field, quality is measured while driving the course, because speed commands
there drive the robot off the structure. Tough scores are NOT comparable with standard ones.

STRICT SCORE (tough only): a condition's score x the share of its quality-test seed runs that were NOT cut short.
RoboGauge's own score barely changes when the robot tips over; the strict score does. It is reported next to the normal
score, never instead of it. Not given for the other presets: there, stair and wave runs can tip because the speed
commands take the robot off the staircase or into a wall.

Per terrain, friction and payload: binary search for the highest level passed (>= 80 % of seeds reach the goal), then
quality at that level. Terrain score S = 0.09 (L - 1) + 0.19 Q (paper Eq. 6); a terrain with no passed level scores 0.
Terrains (quick / standard / paper): flat, stairs_fd, uneven, wave. Tough also has stairs_bd (down), slope_fd (up),
slope_bd (down), all sized for this robot, and uneven_hard in place of uneven.
Flat has no levels, so its score is the quality score itself.

PARALLEL: every (model, terrain, friction, payload) is its own process, all taken from ONE queue by --workers
processes, so cores are not left idle between models. Finished cells are saved in <out>/cells and skipped on the next
run (resume). A saved cell is reused only for the SAME policy: its file name carries a hash of final.pt + deploy.yaml. The score combination is RoboGauge's own (mean over a terrain's cells of the worst-50 % terrain score,
0 for a cell with no level passed; benchmark = mean over terrains). Each worker needs about 1 GB of memory; the default
number of workers is limited by cores and free memory.

Writes reports/stress_<name>/stress.json, stress.md and a detailed report.html with its charts in plots/; with
several policies also one comparison report. Evaluation only; nothing is trained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress_details  # noqa: E402
import stress_report  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROBOGAUGE = REPO / "RoboGauge"
TERRAINS = ["flat", "stairs_fd", "uneven", "wave"]
# tough only: graded while driving the course (same list as TOUGH_COURSE_GRADED in RoboGauge's stress_pipeline.py)
COURSE_GRADED = ["stairs_fd", "stairs_bd", "slope_fd", "slope_bd", "wave"]
TOUGH_TERRAINS = ["flat", "stairs_fd", "stairs_bd", "slope_fd", "slope_bd", "uneven_hard", "wave"]
PRESETS = {  # frictions, payloads [kg], seeds
    "quick": ([0.8], [0.0], [0]),
    "standard": ([0.2, 0.4, 0.6, 0.8, 1.0], [0.0, 10.0], [0, 1, 2]),
    "paper": ([round(0.1 * k, 1) for k in range(2, 11)], [0.0], [0, 1, 2, 3, 4]),
    "tough": ([0.15, 0.3, 0.5, 0.8], [0.0, 10.0], [0, 1, 2, 3, 4]),
}


def preset_terrains(preset: str) -> list[str]:
    return TOUGH_TERRAINS if preset == "tough" else TERRAINS


def rules(preset: str) -> dict:
    """What differs between presets inside RoboGauge; saved in stress.json so a report says what was run."""
    tough = preset == "tough"
    return {"tough": tough, "tip_deg": 70 if tough else 143, "command_vx": [-2.0, 6.5] if tough else [-1.5, 5.5],
            "course_graded": list(COURSE_GRADED) if tough else []}


def number(text) -> float:
    return float(str(text).split("±")[0])


def default_workers() -> int:
    cores = max(1, (os.cpu_count() or 4) // 2)          # physical cores on a 2-threads-per-core machine
    try:
        mem = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 1e6
    except (OSError, AttributeError):
        mem = float(cores)
    return max(1, min(cores, int(mem / 1.0)))


def env_for_robogauge(tough: bool = False) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (str(ROBOGAUGE), os.environ.get("PYTHONPATH", "")) if x),
               ROBOGAUGE_ALLOW_ANY_MUJOCO="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               XTERRA_SCRIPTS=str(REPO / "scripts"),
               DHAV1W_XML=str(REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
    env.setdefault("MUJOCO_GL", "egl")
    env.pop("ROBOGAUGE_TOUGH", None)                    # never inherited: only the tough preset turns it on
    if tough:
        env["ROBOGAUGE_TOUGH"] = "1"
    return env


def policy_id(sub: Path) -> str:
    """Short hash of the two files that define the policy."""
    h = hashlib.sha256()
    for name in ("final.pt", "deploy.yaml"):
        h.update((sub / name).read_bytes())
    return h.hexdigest()[:10]


def cell_file(out: Path, policy: str, terrain: str, friction: float, mass: float, seeds, tough: bool = False) -> Path:
    suffix = "__tough" if tough else ""                 # tough rules give other numbers for the same condition
    return out / "cells" / f"{policy}__{terrain}__f{friction:g}__m{mass:g}__s{'-'.join(map(str, seeds))}{suffix}.json"


def run_cell(cell, sub: Path, out: Path, seeds, tag: str, tough: bool = False):
    """One model on one terrain / friction / payload, through RoboGauge's own stress pipeline."""
    name, terrain, friction, mass = cell
    done = cell_file(out, policy_id(sub), terrain, friction, mass, seeds, tough)
    if done.exists():
        return cell, json.loads(done.read_text()), None
    exp = f"{tag}_{name}_{terrain}_f{friction:g}_m{mass:g}_end"
    cmd = [sys.executable, "robogauge/scripts/run.py", "--task-name", "dhav1w", "--experiment-name", exp, "--headless",
           "--model-path", str(sub / "final.pt"), "--stress-benchmark", "--stress-terrain-names", terrain,
           "--frictions", str(friction), "--base-masses", str(mass), "--seeds", *map(str, seeds),
           "--search-seeds", *map(str, seeds), "--num-processes", "1", "--compress-logs"]
    start = time.time()
    log = out / "cells" / f"{done.stem}.log"
    with log.open("w") as f:
        proc = subprocess.run(cmd, cwd=ROBOGAUGE, env=env_for_robogauge(tough), stdout=f, stderr=subprocess.STDOUT)
    summary, summary_path = None, None                   # the summary RoboGauge wrote for THIS cell (unique name)
    for y in sorted((y for y in ROBOGAUGE.glob(f"logs*/**/*{exp}*/**/*.yaml") if "stress" in y.name),
                    key=lambda q: q.stat().st_mtime):
        data = yaml.safe_load(y.read_text())
        if isinstance(data, dict) and "benchmark_score" in data:
            summary, summary_path = data, y
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="ignore"))
    cells = {k: v for k, v in (summary or {}).items() if "_baseMass" in k}
    if proc.returncode or len(cells) != 1 or re.search(r"CRASH CONTEXT|Stress benchmark encountered an error", text):
        return cell, None, f"exit {proc.returncode}; see {log}"
    key, value = next(iter(cells.items()))
    level = re.match(r".+_(\d+|None)_baseMass", key).group(1)
    row = {"terrain": terrain, "payload_kg": float(mass), "friction": float(friction),
           "level": None if level == "None" else int(level), "score": 0.0, "quality": None,
           "minutes": round((time.time() - start) / 60, 2)}
    if value is not None:
        row["score"] = number(value["summary"]["terrain_quality_score"]["mean@50"])
        row["quality"] = number(value["summary"]["quality_score"]["mean@50"])
    add_details(row, value, summary_path.parent)
    done.write_text(json.dumps(row))
    return cell, row, None


def add_details(row: dict, value, run_dir: Path) -> None:
    """Measures, tip-overs and the level-search path, for the detailed report. Extra: never fails a finished cell."""
    try:
        if value is not None:
            row.update(stress_details.parse_value(value))
        stress_details.merge_log(row, stress_details.run_logs(run_dir).get(stress_details.cell_key(row)))
    except Exception as error:                           # noqa: BLE001
        print(f"[stress] details not saved for {run_dir}: {error}", flush=True)


def combine(rows, terrains) -> tuple[dict, float]:
    """RoboGauge's combination: per terrain the mean of its cells' scores (a failed cell is 0); then the mean of those."""
    scores = {t: sum(r["score"] for r in rows if r["terrain"] == t) / sum(r["terrain"] == t for r in rows)
              for t in terrains}
    return scores, sum(scores.values()) / len(scores)


def strict_scores(rows, terrains):
    """(per terrain, overall) of score x share of speed-command runs not cut short; (None, None) if any cell lacks that
    information. A cell with no level passed is 0."""
    strict = []
    for r in rows:
        if r["quality"] is None:
            strict.append({**r, "score": 0.0})
        elif r.get("quality_runs"):
            strict.append({**r, "score": r["score"] * (1.0 - r["runs_cut_short"] / r["quality_runs"])})
        else:
            return None, None
    return combine(strict, terrains)


def write_report(name, a, rows, terrains, frictions, masses, seeds, out: Path, policy: str):
    rows = sorted(rows, key=lambda r: (r["terrain"], r["payload_kg"], r["friction"]))
    scores, benchmark = combine(rows, terrains)
    report = {"name": name, "policy_id": policy, "preset": a.preset, "frictions": frictions, "payloads_kg": masses,
              "seeds": seeds,
              "benchmark_score": benchmark, "terrain_scores": {**scores, "benchmark": benchmark}, "cells": rows,
              "rules": rules(a.preset)}
    # tough only: under the standard rules stairs and wave tips can come from the set-up (edges, walls), which would
    # drive their strict score to 0 for reasons that say nothing about the policy
    strict_terrain, strict = strict_scores(rows, terrains) if rules(a.preset)["tough"] else (None, None)
    if strict is not None:
        report.update(strict_score=strict, strict_terrain_scores=strict_terrain)
    (out / "stress.json").write_text(json.dumps(report, indent=1))
    lines = [f"# RoboGauge stress benchmark: {name} ({a.preset})", "",
             f"Frictions {frictions}, payloads {masses} kg, seeds {seeds}. Scores 0..1, higher is better. "
             f"Compute: {sum(r['minutes'] for r in rows):.0f} core-minutes.", "",
             f"**Benchmark score: {benchmark:.4f}**"
             + ("" if strict is None else f"  ·  **strict score (tip-overs count against it): {strict:.4f}**"), "",
             "| terrain | score (mean of the worst 50 %) | strict score |", "|---|---|---|"]
    lines += [f"| {k} | {v:.4f} | {'-' if strict is None else f'{strict_terrain[k]:.4f}'} |" for k, v in scores.items()]
    for mass in masses:
        lines += ["", f"## Payload {mass:g} kg: highest level passed (score)", "",
                  "| terrain \\ friction | " + " | ".join(f"{f:g}" for f in frictions) + " |",
                  "|---|" + "---|" * len(frictions)]
        for terrain in sorted(terrains):
            cell = {r["friction"]: r for r in rows if r["terrain"] == terrain and r["payload_kg"] == mass}
            out_ = []
            for f in frictions:
                r = cell.get(f)
                out_.append("-" if r is None else "failed (0)" if r["quality"] is None
                            else f"{r['score']:.2f}" if r["level"] is None else f"L{r['level']} ({r['score']:.2f})")
            lines.append(f"| {terrain} | " + " | ".join(out_) + " |")
    (out / "stress.md").write_text("\n".join(lines) + "\n")
    stress_report.write([report], out / "report.html")
    print("\n".join(lines), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--submission", type=Path, action="append", required=True, help="repeat for several models")
    p.add_argument("--name", action="append", help="one label per --submission (default: folder names)")
    p.add_argument("--preset", choices=PRESETS, default="standard")
    p.add_argument("--terrains", nargs="+", choices=sorted(set(TERRAINS + TOUGH_TERRAINS)),
                   help="default: the preset's terrains")
    p.add_argument("--frictions", type=float, nargs="+", help="override the preset's frictions")
    p.add_argument("--payloads", type=float, nargs="+", help="override the preset's payloads [kg]")
    p.add_argument("--seeds", type=int, nargs="+", help="override the preset's seeds")
    p.add_argument("--workers", "--num-processes", type=int, dest="workers", help="parallel processes (default: auto)")
    p.add_argument("--out", type=Path, help="reports folder; one stress_<name> folder per model inside it "
                   "(with a single model: that model's folder)")
    a = p.parse_args()
    subs = [s.resolve() for s in a.submission]
    names = a.name or [s.name for s in subs]
    if len(names) != len(subs) or len(set(names)) != len(names):
        sys.exit("give one different --name per --submission")
    for s in subs:
        if not (s / "final.pt").exists() or not (s / "deploy.yaml").exists():
            sys.exit(f"{s} needs final.pt and deploy.yaml")
    outs = {n: (a.out.resolve() if a.out and len(names) == 1
                else (a.out.resolve() if a.out else REPO / "reports") / f"stress_{n}{suffix}") for n in names}
    for o in outs.values():
        (o / "cells").mkdir(parents=True, exist_ok=True)
    frictions, masses, seeds = PRESETS[a.preset]
    frictions, masses, seeds = a.frictions or frictions, a.payloads or masses, a.seeds or seeds
    tough = a.preset == "tough"
    a.terrains = a.terrains or preset_terrains(a.preset)
    suffix = "_tough" if tough else ""
    workers = a.workers or default_workers()
    sub_of = dict(zip(names, subs))
    # flat first (longest per cell), then interleave the models so every model progresses
    queue = [(n, t, f, m) for t, f, m in product(a.terrains, frictions, masses) for n in names]
    tag = f"{a.preset}_{time.strftime('%m%d_%H%M%S')}"
    print(f"[stress] {len(queue)} cells ({len(names)} models x {len(queue) // len(names)}), {workers} in parallel", flush=True)
    start, results, failed = time.time(), {n: [] for n in names}, []
    with ThreadPoolExecutor(workers) as pool:                  # each thread only waits for its own subprocess
        futures = [pool.submit(run_cell, c, sub_of[c[0]], outs[c[0]], seeds, tag, tough) for c in queue]
        for i, future in enumerate(as_completed(futures), 1):
            cell, row, error = future.result()
            if error:
                failed.append((cell, error))
            else:
                results[cell[0]].append(row)
            used = (time.time() - start) / 60
            print(f"[stress] {i}/{len(queue)} {' '.join(map(str, cell))}: {'FAILED ' + error if error else 'ok'}"
                  f"  ({used:.0f} min, about {used / i * (len(queue) - i):.0f} min left)", flush=True)
    reports = []
    for n in names:
        if len(results[n]) == len(queue) // len(names):
            reports.append(write_report(n, a, results[n], a.terrains, frictions, masses, seeds, outs[n],
                                        policy_id(sub_of[n])))
            print(f"[stress] {outs[n] / 'stress.md'}\n[stress] {outs[n] / 'report.html'}", flush=True)
        else:
            print(f"[stress] {n}: only {len(results[n])} of {len(queue) // len(names)} cells, no report", flush=True)
    if len(reports) > 1:                                       # one page that puts the policies side by side
        both = (a.out.resolve() if a.out else
                REPO / "reports" / ("stress_" + "_vs_".join(r["name"] for r in reports) + suffix))
        both.mkdir(parents=True, exist_ok=True)
        stress_report.write(reports, both / "report.html")
        print(f"[stress] comparison: {both / 'report.html'}", flush=True)
    print(f"[stress] ENDED after {(time.time() - start) / 60:.1f} min, {len(failed)} failed cells", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
