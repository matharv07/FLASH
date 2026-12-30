#!/usr/bin/env python3
"""report.html for RoboGauge results: one self-contained page (no internet needed).

run_robogauge.py and run_stress.py write it by themselves. To build it again from saved results:

  python robogauge_eval/html_report.py reports/stress_a/stress.json reports/stress_b/stress.json --out report.html
  python robogauge_eval/html_report.py reports/robogauge_a/scores.json --out report.html

Several stress.json files give one comparison page. For stress results the page is the detailed report of
stress_report.py (needs matplotlib; its charts are also saved as PNG files in plots/). This file alone needs only the
standard library: stress_page() is the tables-only fallback. Results made before the measures were saved can get them
from RoboGauge's own logs:

  python robogauge_eval/html_report.py a/stress.json b/stress.json --logs RoboGauge/logs --out report.html

All numbers are 0..1, higher is better. Every coloured cell also shows its value as text.
"""
from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

# one hue, light -> dark (a darker cell is a higher score)
SHADES = ["#eef5fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#1757ac"]
CSS = """body{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#191919;
background:#fff}h1{font-size:22px;margin-bottom:4px}h2{font-size:17px;margin-top:30px}h3{font-size:15px;margin:18px 0 6px}
p.note{color:#555;margin:4px 0 10px}table{border-collapse:collapse;margin:6px 0 14px}td,th{border:1px solid #d6d6d6;
padding:6px 11px;text-align:center;white-space:nowrap}th{background:#f2f4f7;font-weight:600}
td.l,th.l{text-align:left;font-weight:600}td.fail{background:#fbe9e7;color:#8a1c0c;font-weight:600}
td.none{color:#777}.wrap{overflow-x:auto}.warn{border-left:4px solid #b26a00;background:#fff6e5;padding:8px 12px}"""
LIMITS = ("Simulation only. A high score means the policy copes well in this simulator; it does <b>not</b> show how close "
          "it is to the real robot.")


def number(text) -> float | None:
    try:
        return float(str(text).split("±")[0])
    except ValueError:
        return None


def cell(value: float | None, text: str | None = None, title: str = "") -> str:
    """A table cell shaded by a 0..1 score, always with its text."""
    tip = f' title="{escape(title)}"' if title else ""
    if value is None:
        return f"<td class='none'{tip}>{escape(text or '-')}</td>"
    k = min(len(SHADES) - 1, max(0, int(value * len(SHADES))))
    ink = "#ffffff" if k >= 4 else "#191919"
    return f"<td style='background:{SHADES[k]};color:{ink}'{tip}>{escape(text or f'{value:.3f}')}</td>"


def table(head: list[str], rows: list[str]) -> str:
    ths = "".join(f"<th{' class=l' if i == 0 else ''}>{escape(h)}</th>" for i, h in enumerate(head))
    return f"<div class='wrap'><table><tr>{ths}</tr>{''.join(rows)}</table></div>"


def row(label: str, cells: list[str]) -> str:
    return f"<tr><td class='l'>{escape(label)}</td>{''.join(cells)}</tr>"


def page(title: str, body: str) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>{escape(title)}</title><style>{CSS}</style></head><body><h1>{escape(title)}</h1>"
            f"<p class='note'>{LIMITS} Scores are 0 to 1, <b>higher is better</b>; darker cells are higher.</p>"
            f"{body}</body></html>")


# ------------------------------------------------------------------ stress benchmark (stress.json)
def stress_page(reports: list[dict]) -> str:
    names = [r["name"] for r in reports]
    terrains = [t for t in reports[0]["terrain_scores"] if t != "benchmark"]
    setup = lambda r: (r["frictions"], r["payloads_kg"], r["seeds"], sorted(r["terrain_scores"]))  # noqa: E731
    body = []
    if any(setup(r) != setup(reports[0]) for r in reports):
        body.append("<p class='warn'>These runs used <b>different settings</b>. Their scores must not be compared.</p>")
    r0 = reports[0]
    body.append(f"<p class='note'>Preset <b>{escape(str(r0.get('preset', '?')))}</b>: friction {r0['frictions']}, payload "
                f"{r0['payloads_kg']} kg, seeds {r0['seeds']}. Compare policies only from runs on the same machine.</p>")
    body.append("<h2>Summary</h2>")
    rows = [row("Benchmark score", [cell(r["benchmark_score"]) for r in reports])]
    rows += [row(t.replace("dhav1w_", ""), [cell(r["terrain_scores"].get(t)) for r in reports]) for t in terrains]
    failed = [sum(c["quality"] is None for c in r["cells"]) for r in reports]
    rows.append(row("conditions with no level passed", [f"<td>{n} of {len(r['cells'])}</td>" for n, r in zip(failed, reports)]))
    body.append(table(["score (mean of the worst 50 %)", *names], rows))
    body.append("<p class='note'>Terrain score = mean over its friction and payload conditions; a condition with no level "
                "passed counts as 0. Benchmark score = mean of the terrain scores. On rough terrain a score is "
                "0.09 &times; (highest level passed &minus; 1) + 0.19 &times; quality at that level.</p>")
    for terrain in terrains:
        short = terrain.replace("dhav1w_", "")
        body.append(f"<h2>{escape(short)}</h2><p class='note'>Cell: highest level passed (L1 to L10) and the score. "
                    "Flat ground has no levels.</p>")
        for mass in r0["payloads_kg"]:
            frictions = r0["frictions"]
            rows = []
            for r in reports:
                found = {c["friction"]: c for c in r["cells"]
                         if c["terrain"].replace("dhav1w_", "") == short and c["payload_kg"] == mass}
                cells = []
                for f in frictions:
                    c = found.get(f)
                    if c is None:
                        cells.append(cell(None))
                    elif c["quality"] is None:
                        cells.append("<td class='fail'>&#10007; failed (0)</td>")
                    else:
                        level = "" if c["level"] is None else f"L{c['level']} · "
                        cells.append(cell(c["score"], f"{level}{c['score']:.2f}", f"quality {c['quality']:.3f}"))
                rows.append(row(r["name"], cells))
            body.append(f"<h3>payload {mass:g} kg</h3>" + table(["policy \\ friction", *[f"{f:g}" for f in frictions]], rows))
    return page("RoboGauge stress benchmark: " + ", ".join(names), "".join(body))


# ------------------------------------------------------------------ normal scorer (scores.json from run_robogauge.py)
def scores_page(data: dict, keys: list[str] | None = None) -> str:
    scores = data["scores"]
    names = list(scores)
    suites = list(dict.fromkeys(s for n in names for s in scores[n]))
    metrics = keys or list(dict.fromkeys(k for n in names for s in scores[n].values() for k in s if k != "error"))
    body = [f"<p class='note'>Task family <b>{escape(str(data.get('family', '?')))}</b>, seeds {data.get('seeds')}. Cells: "
            "mean over seeds (hover a cell for &plusmn; spread). torque_rate, ang_accel and hip_symmetry are diagnostics, "
            "not part of quality_score.</p>"]
    for metric in metrics:
        rows = []
        for suite in suites:
            cells = []
            for n in names:
                result = scores[n].get(suite, {})
                if "error" in result:
                    cells.append(f"<td class='fail' title='{escape(result['error'])}'>&#10007; run failed</td>")
                elif metric in result:
                    cells.append(cell(number(result[metric]), f"{number(result[metric]):.3f}", str(result[metric])))
                else:
                    cells.append(cell(None))
            rows.append(row(suite, cells))
        if any("class='none'" not in r for r in rows):
            body.append(f"<h2>{escape(metric)}</h2>" + table(["suite \\ policy", *names], rows))
    return page("RoboGauge scores: " + ", ".join(names), "".join(body))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", type=Path, nargs="+", help="stress.json files (one or several) or one scores.json")
    p.add_argument("--out", type=Path, help="default: report.html next to the first input")
    p.add_argument("--logs", type=Path, nargs="+", help="stress only: RoboGauge log folders with the runs' details")
    a = p.parse_args()
    data = [json.loads(f.read_text()) for f in a.json]
    out = a.out or a.json[0].with_name("report.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    if all("benchmark_score" in d for d in data):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import stress_report
        if a.logs:
            import stress_details
            for d in data:
                n = stress_details.fill(d, a.logs)
                print(f"[report] {d['name']}: details for {n['filled']} of {len(d['cells'])} conditions "
                      f"({n['missing']} without a matching log, {n['mismatched']} with a different score)")
                if n["tied_policies"]:
                    print(f"[report] {d['name']}: {n['tied_policies']} policies match equally well, so no details were "
                          "added; give --logs a folder with only this policy's runs")
        stress_report.write(data, out)
    elif len(data) == 1 and "scores" in data[0]:
        out.write_text(scores_page(data[0]))
    else:
        p.error("give stress.json files (any number) or exactly one scores.json")
    print(out)


if __name__ == "__main__":
    main()
