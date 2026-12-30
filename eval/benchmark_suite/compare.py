#!/usr/bin/env python3
"""Compare finished benchmark reports side by side.

    python benchmark/compare.py reports/A reports/B [reports/C ...] [--out reports/compare_X]

Writes compare.md / compare.html / compare.json: headline metrics per submission with the delta
against the first one, per-scenario 100 m times and falls, Monte-Carlo fall rates, and every
verdict. Only rollouts present in all reports are compared per scenario.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report as R  # noqa: E402

HEAD = [  # (label, path into stats, digits, lower_is_better)
    ("top-speed command [m/s]", ("top_speed", "cmd_vx"), 2, None),
    ("peak speed [m/s]", ("top_speed", "peak_v"), 2, False),
    ("best 1 s [m/s]", ("top_speed", "best1_v"), 2, False),
    ("cruise [m/s]", ("top_speed", "cruise_v"), 2, False),
    ("100 m flat [s]", ("top_speed", "t100"), 2, True),
    ("time to 90% cmd [s]", ("top_speed", "t_to_90"), 2, True),
    ("CoT flat dash", ("top_speed", "cot"), 3, True),
    ("leg action rate", ("top_speed", "leg_ar"), 2, True),
    ("wheel action rate", ("top_speed", "wheel_ar"), 2, True),
    ("leg torque slew p99 [N·m/s]", ("top_speed", "dtau_p99"), 0, True),
    ("obstacle scenarios failed", ("obstacles", "falls"), 0, True),
    ("obstacle scenarios stalled", ("obstacles", "stalls"), 0, True),
    ("tracking cmds off by >20%", ("tracking", "outside_20pct"), 0, True),
    ("pilot yaw @ top speed: vx kept (min)", ("control", "pilot_vx_kept_min"), 2, False),
    ("Runs past a joint limit", ("joint_limits", "past"), 0, True),
    ("Joint-limit hits per run", ("joint_limits", "hits_per_run"), 2, True),
    ("Hard joint hits per run", ("joint_limits", "hard_per_run"), 2, True),
    ("Course runs upright but short of 100 m", ("joint_limits", "course_not_100m"), 0, True),
    ("Monte-Carlo falls", ("monte_carlo", "falls"), 0, True),
    ("Monte-Carlo rollouts", ("monte_carlo", "n"), 0, None),
    ("runs with self-collision", ("collisions", "hits"), 0, True),
    ("self-collision on flat ground", ("collisions", "flat", "hits"), 0, True),
    ("mud stress: random-world falls (not scored)", ("mud_stress", "mc_falls"), 0, True),
    ("mud stress: fixed-run falls (not scored)", ("mud_stress", "obstacle_falls"), 0, True),
]


def _get(s, path):
    v = s.get("stats", {})
    for k in path:
        v = (v or {}).get(k) if isinstance(v, dict) else None
    return v


def compare(dirs, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    S = [json.loads((Path(d) / "summary.json").read_text()) for d in dirs]
    names = [s["meta"]["submission"]["name"] for s in S]
    if len(set(names)) < len(names):
        names = [f"{n} ({Path(d).name})" for n, d in zip(names, dirs)]
    L = [f"# Benchmark comparison: {' vs '.join(names)}", "",
         "Δ is against the first column. Profiles: " + ", ".join(s["meta"]["profile"] for s in S), "",
         "## Headline", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for lab, path, nd, lower in HEAD:
        vals = [_get(s, path) for s in S]
        cells = []
        for i, v in enumerate(vals):
            c = R.fmt(v, nd) if not isinstance(v, int) else str(v)
            if i and v is not None and vals[0] is not None and lower is not None and vals[0] != 0:
                d = (v - vals[0]) / abs(vals[0]) * 100
                better = (d < 0) == lower
                c += f" ({d:+.0f}%{' ✔' if better and abs(d) >= 1 else ''})"
            cells.append(c)
        L.append(f"| {lab} | " + " | ".join(cells) + " |")

    # per-scenario 100 m / outcome
    recs = []
    for d in dirs:
        rr = {}
        for p in sorted((Path(d) / "runs").glob("*/record.json")):
            r = json.loads(p.read_text())
            rr[r["rid"]] = r
        recs.append(rr)
    for stage, title in (("top_speed", "100 m dash"), ("obstacles", "Obstacles / disturbances @ max command"),
                         ("sim2real", "Sim-to-real perturbations")):
        rids = [k for k, r in recs[0].items() if r["stage"] == stage and all(k in o for o in recs[1:])]
        if stage == "top_speed":   # dash ids embed the speed -> match by fraction of max command instead
            byf = [{r["tags"].get("frac"): r for r in o.values() if r["stage"] == stage} for o in recs]
            fr = sorted(set.intersection(*[set(b) for b in byf]), reverse=True)
            rows = [(f"{f:g} × max cmd", [b[f] for b in byf]) for f in fr]
        else:
            rows = [(k.replace("obst_", "").replace("s2r_", ""), [o[k] for o in recs]) for k in rids]
        if not rows:
            continue
        L += ["", f"## {title} — 100 m time [s] / result", "", "| scenario | " + " | ".join(names) + " |",
              "|---" * (len(names) + 1) + "|"]
        for lab, rs in rows:
            cells = []
            for r in rs:
                o = R.outcome(r)
                cells.append(f"{R.fmt(r.get('t100'))}" + ("" if o in ("finished", "ok") else f" **{o}**"))
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    fams = sorted({f for s in S for f in (_get(s, ("monte_carlo", "families")) or {})})
    if fams:
        L += ["", "## Monte-Carlo fall rate (falls / seeds, 95% CI upper bound)", "",
              "| family | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for f in fams:
            cells = []
            for s in S:
                x = (_get(s, ("monte_carlo", "families")) or {}).get(f)
                cells.append(f"{x['falls']}/{x['n']} (≤{100 * x['ci95'][1]:.0f}%)" if x else "–")
            L.append(f"| {f} | " + " | ".join(cells) + " |")
    L += ["", "## Verdicts", ""]
    for n, s in zip(names, S):
        L += [f"**{n}**", ""] + [f"- {R.STATUS_ICON[v['status']]} **{v['status']}** {v['area']}: {v['text']}"
                                 for v in s["verdicts"]] + [""]
    md = "\n".join(L)
    (dest / "compare.md").write_text(md)
    meta = {"submission": {"name": " vs ".join(names)}}
    (dest / "compare.html").write_text(R.render_html(md, dest, meta, {}))
    (dest / "compare.json").write_text(json.dumps({"reports": [str(d) for d in dirs], "names": names}, indent=2))
    return {"md": md}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dest = (Path(a.out) if a.out else
            Path(a.reports[0]).parent / ("compare_" + "_vs_".join(Path(r).name for r in a.reports))[:120])
    compare(a.reports, Path(dest))
    print(f"wrote {Path(dest) / 'compare.html'}")


if __name__ == "__main__":
    main()
