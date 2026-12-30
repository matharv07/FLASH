"""Sim-to-real risk summary from a benchmark run (benchmark/run_benchmark.py in this repo).

    python robogauge_eval/sim2real_risk.py reports/<name>_<profile>_<date>/summary.json

No simulator can say how a policy WILL do on the real robot; that needs real runs. What simulation can say is how
fragile the policy is to the things that are known to differ on the real robot, measured by the benchmark:

* randomised runs (shoves, 10 kg payload, wheel friction, sensor noise, start heading): fall rate with its
  Wilson 95 % range, i.e. where the true fall rate probably lies;
* one-change "imperfect robot" runs (mass, inertia, motor strength, PD gains, sensor delay and noise, computer
  overruns, friction, and all of them a bit worse at once): falls, and how much slower the 100 m gets.

The rating below is a rule of thumb on those numbers (thresholds in RISK_RULES), not a calibrated prediction:
a policy that falls or slows a lot under small, realistic changes is unlikely to transfer, one that does not is a
better bet, nothing more.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RISK_RULES = {
    # HIGH needs evidence (a LOWER bound above a threshold); a wide range from few runs only gives MEDIUM.
    "fall_lower_high": 0.10,     # pooled fall-rate LOWER bound at/above which risk is HIGH
    "fall_upper_medium": 0.10,   # pooled fall-rate UPPER bound at/above which risk is at least MEDIUM
    "family_lower_high": 0.15,   # any terrain family whose fall-rate LOWER bound is at/above this: risk is HIGH
    "s2r_falls_high": 2,         # falls among the imperfect-robot runs at/above which risk is HIGH
    "slowdown_medium": 10.0,     # worst 100 m slowdown [%] under one change at/above which risk is at least MEDIUM
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _num(x) -> float | None:
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def summarize(summary: dict) -> dict:
    stats, tables = summary.get("stats", {}), summary.get("tables", {})
    fam = (stats.get("monte_carlo") or {}).get("families", {})
    # Mud is listed but not rated: the benchmark itself does not score it (beyond the spec, uncalibrated physics).
    scored = {k: f for k, f in fam.items() if "mud" not in k}
    n = sum(f.get("n", 0) for f in scored.values())
    falls = sum(f.get("falls", 0) for f in scored.values())
    lo, hi = wilson(falls, n)
    per_family = {k: dict(falls=f.get("falls", 0), n=f.get("n", 0), ci95=f.get("ci95")) for k, f in fam.items()}

    detail = tables.get("sim2real_detail") or {}
    keys = detail.get("keys", [])
    rows = [dict(zip(keys, r)) for r in detail.get("rows", [])]
    nominal = {r["scene"]: _num(r["t100"]) for r in rows if r.get("perturb") == "Unchanged robot"}
    changes, s2r_falls = [], []
    for r in rows:
        if r.get("perturb") == "Unchanged robot":
            continue
        if r.get("result") != "finished":
            s2r_falls.append(f'{r["perturb"]} on {r["scene"]} ({r["result"]})')
            continue
        t, t0 = _num(r.get("t100")), nominal.get(r["scene"])
        if t and t0:
            changes.append(dict(change=r["perturb"], scene=r["scene"], slowdown_pct=100.0 * (t - t0) / t0))
    changes.sort(key=lambda c: -c["slowdown_pct"])
    worst = changes[0]["slowdown_pct"] if changes else 0.0

    reasons = []
    bad_families = [k for k, f in per_family.items()
                    if k in scored and wilson(f["falls"], f["n"])[0] >= RISK_RULES["family_lower_high"]]
    if (lo >= RISK_RULES["fall_lower_high"] or len(s2r_falls) >= RISK_RULES["s2r_falls_high"]
            or bad_families):
        risk = "HIGH"
    elif hi >= RISK_RULES["fall_upper_medium"] or s2r_falls or worst >= RISK_RULES["slowdown_medium"]:
        risk = "MEDIUM"
    else:
        risk = "LOW"
    if n:
        reasons.append(f"randomised runs: {falls}/{n} fell, true fall rate probably {100*lo:.0f}-{100*hi:.0f} %")
        mud = [f for k, f in per_family.items() if k not in scored]
        if mud:
            reasons.append(f"mud (not rated): {sum(f['falls'] for f in mud)}/{sum(f['n'] for f in mud)} fell")
        if hi - lo > 0.25:
            reasons.append("few randomised runs, so that range is wide: use --profile standard (80 runs) or full")
    for k in bad_families:
        f = per_family[k]
        lo_k, hi_k = wilson(f["falls"], f["n"])
        reasons.append(f"{k}: {f['falls']}/{f['n']} fell, at least {100*lo_k:.0f} % even at the low end of the range")
    if s2r_falls:
        reasons.append("fell with one realistic change: " + "; ".join(s2r_falls))
    if changes:
        reasons.append(f"worst slowdown {worst:+.1f} % ({changes[0]['change']} on {changes[0]['scene']})")
    top = stats.get("top_speed") or {}
    return dict(risk=risk, reasons=reasons, fall_rate=dict(falls=falls, n=n, ci95=[lo, hi], per_family=per_family),
                s2r_falls=s2r_falls, most_sensitive=changes[:5], nominal_t100=nominal,
                top_speed=dict(t100=top.get("t100"), peak=top.get("peak_v"), cot=top.get("cot")),
                verdicts=summary.get("verdicts", []), rules=RISK_RULES)


def to_markdown(name: str, r: dict) -> str:
    fr = r["fall_rate"]
    lines = [f"# Sim-to-real risk: {name}", "",
             f"**Risk: {r['risk']}** (rule of thumb from simulation; see testing_tool/tools/sim2real_risk.py)", ""]
    lines += [f"- {x}" for x in r["reasons"]] + [""]
    ts = r["top_speed"]
    if ts.get("t100"):
        lines += [f"Unchanged robot: 100 m in {ts['t100']:.2f} s, peak {ts['peak']:.2f} m/s, CoT {ts['cot']:.3f}", ""]
    lines += ["## Randomised runs (fall rate)", "", "| family | falls | 95 % range |", "|---|---|---|"]
    for k, f in fr["per_family"].items():
        ci = f.get("ci95") or wilson(f["falls"], f["n"])
        lines.append(f"| {k} | {f['falls']}/{f['n']} | {100*ci[0]:.0f}-{100*ci[1]:.0f} % |")
    lines += ["", "## Most sensitive to (100 m slowdown vs unchanged robot)", "", "| change | terrain | slowdown |",
              "|---|---|---|"]
    lines += [f"| {c['change']} | {c['scene']} | {c['slowdown_pct']:+.1f} % |" for c in r["most_sensitive"]]
    lines += ["", "## Benchmark verdicts", ""] + [f"- {v['status']} {v['area']}: {v['text']}" for v in r["verdicts"]]
    return "\n".join(lines) + "\n"


def write(summary_json: Path, name: str, out_dir: Path) -> dict:
    r = summarize(json.loads(Path(summary_json).read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sim2real_risk.json").write_text(json.dumps(r, indent=1))
    (out_dir / "sim2real_risk.md").write_text(to_markdown(name, r))
    return r


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: python robogauge_eval/sim2real_risk.py <benchmark report dir or its summary.json>")
    p = Path(sys.argv[1])
    p = p / "summary.json" if p.is_dir() else p
    res = write(p, p.parent.name, p.parent)
    print(f"risk {res['risk']}")
    for line in res["reasons"]:
        print(f"  - {line}")
    print(f"written: {p.parent / 'sim2real_risk.md'}")
