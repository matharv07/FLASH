#!/usr/bin/env python3
"""Braking test: drive at top speed, then command zero at once (the 'brake' job of scripts/v5/eval_candidate.py).

By default with its motor derate and battery sag (--plain turns both off). The stop is repeated at several moments
(--step-times, all >= 10 s) because one run depends on where the gait happens to be when the command drops.
Two fall counts are printed: "fell" is the simulator's rule (pitch or roll over 57 deg, held 0.2 s); "over 70" is any
moment after the stop with pitch or roll over 70 deg, the hardware safety cutoff. Compare only runs made on the same
machine.

  python tools/brake_test.py --repo <xterra repo> --out <dir> name=path/to/final.pt [...]
"""
import argparse
import csv
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--speeds", type=float, nargs="+", default=[6.5, 5.0])
p.add_argument("--step-times", type=float, nargs="+", default=[round(10.0 + 0.06 * i, 2) for i in range(10)])
p.add_argument("--plain", action="store_true", help="without the motor derate and battery sag")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--keep-logs", action="store_true", help="keep each run's per-step logs (about 260 MB per run)")
p.add_argument("models", nargs="+", help="name=path/to/final.pt (deploy.yaml beside it)")
a = p.parse_args()
sys.path.insert(0, str(a.repo.resolve() / "scripts/v5"))
import eval_candidate as ec  # noqa: E402

if min(a.step_times) < 10.0:
    sys.exit("--step-times must be >= 10 (eval_candidate measures the stop from t = 10 s)")
a.out.mkdir(parents=True, exist_ok=True)
tag = "_plain" if a.plain else ""
table = a.out / f"brake{tag}.json"
results = json.loads(table.read_text()) if table.exists() else {}


def one(job):
    name, path, top, when = job
    spec = ("brake", ec.FLAT, (top, 0, 0), 16, False,
            ["--cmd-step-t", str(when), "--cmd-step-vel", "0", "0", "0"]
            + ([] if a.plain else ["--sag", "--derate", "warm"]))
    logs = (a.out / "runs" / f"{name}_{top:g}_{when:g}{tag}").resolve()
    _, res = ec.run(spec, str(Path(path).resolve()), logs)
    if "error" not in res:
        rows = csv.DictReader(open(logs / "brake" / "timeseries_policy.csv"))
        res["brake"]["tilt"] = max(max(abs(float(r["pitch"])), abs(float(r["roll"]))) for r in rows if float(r["t"]) > 10.0)
        res["brake"]["over_70deg"] = res["brake"]["tilt"] > math.radians(70.0)
    if not a.keep_logs and "error" not in res:
        shutil.rmtree(logs)
    return job, res


jobs = [(*spec.split("=", 1), top, when) for spec in a.models for top in a.speeds for when in a.step_times]
runs = {}
with ThreadPoolExecutor(a.workers) as pool:
    for (name, _, top, when), res in pool.map(one, jobs):
        if "error" in res:
            sys.exit(f"{name} @ {top:g}, step at {when:g}: ERROR\n{res['error']}")
        b = res["brake"]
        ok = not b["fell"] and b["pitch"] <= ec.GATES["brake_pitch"] and b["v_end"] <= 0.1
        runs.setdefault(f"{name}@{top:g}", {})[f"{when:g}"] = {**b, "passes_v5_gate": ok}

for key, by_time in runs.items():
    results[key] = by_time
    pitches = sorted(r["pitch"] for r in by_time.values())
    print(f"{key:14s} runs {len(by_time)}: fell (57 deg rule) {sum(r['fell'] for r in by_time.values())}, "
          f"over 70 deg {sum(r['over_70deg'] for r in by_time.values())}, max pitch "
          f"median {pitches[len(pitches) // 2]:.2f} rad (range {pitches[0]:.2f} to {pitches[-1]:.2f}), "
          f"gate passed {sum(r['passes_v5_gate'] for r in by_time.values())}")
table.write_text(json.dumps(results, indent=2))
