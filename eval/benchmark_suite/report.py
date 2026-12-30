"""Aggregate a benchmark output directory into summary.json, runs.csv, report.md and report.html.

    python benchmark/report.py reports/<name>        # rebuild the report from existing runs

Charts follow one rule set: one series per panel (small multiples instead of busy legends),
one y-axis, recessive grid, status colours only with a text label, and every chart has the
table it was drawn from next to it.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glossary as G  # noqa: E402
import metrics as M  # noqa: E402

# ---- palette (dataviz reference instance, light surface) -------------------------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
GOOD, WARN, SERIOUS, CRIT = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"
DIV_LO, DIV_MID, DIV_HI = "#1c5cab", "#f0efec", "#e34948"
STATUS_ICON = {"PASS": "✔", "WARN": "▲", "FAIL": "✖", "INFO": "●"}
STATUS_COLOR = {"PASS": GOOD, "WARN": WARN, "FAIL": CRIT, "INFO": INK2}


# ---------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt(v, nd=2, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v}{unit}"
    return f"{v:.{nd}f}{unit}"


def pct(v, nd=0):
    return "–" if v is None else f"{100 * v:.{nd}f}%"


def outcome(r) -> str:
    if r.get("status") != "ok":
        return r.get("status", "?").upper()
    if r.get("fell"):
        return f"FELL @ {r['fell_at_s']:.1f} s" if r.get("fell_at_s") is not None else "FELL"
    if r.get("stalled"):
        return "STALLED"
    if r.get("tags", {}).get("dash"):
        return "finished" if r.get("t100") is not None else "did not reach 100 m"
    return "ok"


def load(out: Path) -> tuple[dict, dict, list[dict]]:
    meta = json.loads((out / "meta.json").read_text())
    contract = json.loads((out / "contract.json").read_text()) if (out / "contract.json").exists() else {}
    recs = []
    for p in sorted((out / "runs").glob("*/record.json")):
        r = json.loads(p.read_text())
        r["_dir"] = str(p.parent.relative_to(out))
        if is_stress(r) and r.get("tags", {}).get("family") == "outdoor_spec":
            r["tags"]["family"] = "outdoor_mud"     # mud seeds get their own (unscored) MC family
        recs.append(r)
    return meta, contract, recs


def is_stress(r: dict) -> bool:
    """Mud world = stress test: shown in full, never counted in a pass / fail verdict. Its surface
    (deep soft ground, ruts, puddles) is an uncalibrated guess and deliberately beyond the spec."""
    return str(r.get("scene", "")).startswith("world_mud")


def _trace(out: Path, r: dict):
    return M._trace(out / r["_dir"] / "trace.csv")


JOINT_GROUPS = (("_calf", "Knee"), ("_thigh", "Thigh"), ("_hip", "Hip"), ("", "All leg joints"))
DASH_STAGES = ("obstacles", "monte_carlo", "sim2real")        # courses that have to reach 100 m


def joint_stats(recs: list[dict]) -> dict | None:
    """Joint-limit numbers over the scored runs that did not fall (a falling robot bends its joints anywhere), and the
    number of course runs that stayed upright but never reached 100 m."""
    scored = [r for r in recs if r.get("status") == "ok" and not is_stress(r) and r.get("joint_hits") is not None]
    if not scored:
        return None
    up = [r for r in scored if not r.get("fell")]
    n = max(len(up), 1)

    def block(rs, suffix=""):
        m = max(len(rs), 1)
        return {"runs": len(rs), "reach": sum(r[f"joint_hits{suffix}"] > 0 for r in rs),
                "past": sum(bool(r[f"joint_past{suffix}"]) for r in rs),
                "hits_per_run": sum(r[f"joint_hits{suffix}"] for r in rs) / m,
                "hard_per_run": sum(r[f"joint_hard_hits{suffix}"] for r in rs) / m,
                "deepest_rad": max((r[f"joint_past_rad{suffix}"] for r in rs), default=0.0),
                "speed_max": max((r[f"joint_hit_speed_max{suffix}"] for r in rs), default=0.0)}

    course = [r for r in scored if r["stage"] in DASH_STAGES and r.get("tags", {}).get("dash")]
    return {**block(up), "upright": n, "fallen_runs": len(scored) - len(up),
            "groups": {label: block(up, suffix) for suffix, label in JOINT_GROUPS},
            "stages": {s: block([r for r in up if r["stage"] == s]) for s in dict.fromkeys(r["stage"] for r in up)},
            "course_n": len(course), "course_fell": sum(bool(r.get("fell")) for r in course),
            "course_not_100m": sum(not r.get("fell") and r.get("t100") is None for r in course),
            "worst": [r["rid"] for r in sorted(up, key=lambda r: (-r["joint_hard_hits"], -r["joint_hits"]))[:8]
                      if r["joint_hits"] > 0]}


# ---------------------------------------------------------------- charts
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 2.0, "legend.frameon": False,
    })
    return plt


def _save(fig, out: Path, name: str) -> str:
    p = out / "plots" / f"{name}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f"plots/{name}.png"


def chart_speed_multiples(out, runs, name, title):
    """Small multiples: forward speed vs time per run, command as a dashed reference."""
    runs = [r for r in runs if r.get("status") == "ok"]
    if not runs:
        return None
    plt = _mpl()
    n = len(runs)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.5 * rows), squeeze=False, sharey=True)
    vmax = max(max(r["cmd_vx"], r.get("peak_v") or 0) for r in runs) * 1.1
    for ax, r in zip(axes.flat, runs):
        tr = _trace(out, r)
        if tr is None:
            continue
        ax.axhline(r["cmd_vx"], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.plot(tr["t"], tr["vfwd_body"], color=S1, lw=1.6)
        lab = G.scenario_label(r["rid"], r["tags"].get("label") or r["scene"])
        res = outcome(r)
        ax.set_title(lab if len(lab) < 46 else lab[:44] + "…", fontsize=9)
        txt = f"peak {fmt(r.get('peak_v'))} m/s · 100 m {fmt(r.get('t100'))} s"
        ax.text(0.98, 0.06, txt, transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
        if res.startswith(("FELL", "STALL", "CRASH", "TIME")):
            ax.text(0.02, 0.86, f"{STATUS_ICON['FAIL']} {res}", transform=ax.transAxes, fontsize=8.5,
                    color=CRIT, weight="bold")
            if r.get("fell_at_s"):
                ax.axvline(r["fell_at_s"], color=CRIT, lw=1)
        ax.set_ylim(0, vmax)
        ax.set_xlabel("time [s]")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("forward speed [m/s]")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    return _save(fig, out, name)


def chart_tracking(out, recs):
    axes_order = list(AXIS_LABEL.items())
    data = {}
    for r in recs:
        ax_ = r["tags"].get("axis")
        if r.get("status") != "ok" or ax_ is None:
            continue
        ach = r.get(f"{ax_}_ss") if ax_ in ("vx", "vy", "wz") else r.get(f"{ax_}_ach")
        if ach is not None:
            data.setdefault(ax_, []).append((r["tags"]["cmd"], ach, bool(r.get("fell"))))
    present = [a for a in axes_order if a[0] in data]
    if not present:
        return None
    plt = _mpl()
    cols = 3
    rows = math.ceil(len(present) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12.6, 3.2 * rows), squeeze=False)
    for ax, (k, lab) in zip(axes.flat, present):
        pts = sorted(data[k])
        c = np.array([p[0] for p in pts])
        a = np.array([p[1] for p in pts])
        lim = max(abs(c).max(), abs(a).max()) * 1.15
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.plot(c, a, color=S1, lw=1.2, alpha=0.5)
        ax.scatter(c, a, s=34, color=S1, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for ci, ai, fell in pts:
            if fell:
                ax.annotate(f"{STATUS_ICON['FAIL']} fell", (ci, ai), color=CRIT, fontsize=8, xytext=(4, 4),
                            textcoords="offset points")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(lab)
        ax.set_xlabel("commanded")
        ax.set_ylabel("achieved (after settling)")
    for ax in axes.flat[len(present):]:
        ax.set_visible(False)
    fig.suptitle("Achieved vs commanded on flat — points on the dashed diagonal = perfect", x=0.01, ha="left",
                 fontsize=11,
                 weight="bold")
    fig.tight_layout()
    return _save(fig, out, "tracking")


def chart_control_heatmaps(out, recs):
    yaw = [r for r in recs if r["tags"].get("kind") == "yaw" and r.get("status") == "ok"]
    if not yaw:
        return None
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    plt = _mpl()
    vxs = sorted({r["cmd_vx"] for r in yaw})
    wzs = sorted({r["cmd_wz"] for r in yaw})
    R = np.full((len(wzs), len(vxs)), np.nan)
    K = np.full_like(R, np.nan)
    F = np.zeros_like(R, dtype=bool)
    for r in yaw:
        i, j = wzs.index(r["cmd_wz"]), vxs.index(r["cmd_vx"])
        R[i, j] = r.get("wz_ratio", np.nan)
        K[i, j] = r.get("vx_ratio", np.nan)
        F[i, j] = bool(r.get("fell"))
    div = LinearSegmentedColormap.from_list("div", [DIV_LO, DIV_MID, DIV_HI])
    seq = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95"])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 0.42 * len(wzs) + 1.8))
    panels = [
        (axes[0], np.log2(np.clip(R, 0.25, 4.0)), div, TwoSlopeNorm(0.0, -1.0, 1.0), R,
         "Turn achieved ÷ turn commanded (1.00 = exact)"),
        (axes[1], K, seq, None, K, "Forward speed kept while turning (1.00 = all of it)"),
    ]
    for ax, Z, cmap, norm, lab, title in panels:
        kw = {"norm": norm} if norm is not None else {"vmin": 0.0, "vmax": 1.05}
        ax.imshow(Z, cmap=cmap, aspect="auto", **kw)
        ax.grid(False)
        ax.set_xticks(range(len(vxs)), [("0\n(in place)" if v == 0 else f"{v:g}") for v in vxs])
        ax.set_yticks(range(len(wzs)), [f"{w:+g}" for w in wzs])
        ax.set_xlabel("forward speed commanded [m/s]")
        ax.set_ylabel("turn rate commanded [rad/s] (+ = left)")
        ax.set_title(title, fontsize=9)
        for i in range(len(wzs)):
            for j in range(len(vxs)):
                if F[i, j]:
                    ax.text(j, i, "✖ fell", ha="center", va="center", color=CRIT, fontsize=8, weight="bold")
                elif np.isfinite(lab[i, j]):
                    ax.text(j, i, f"{lab[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if (Z is K and lab[i, j] > 0.7) else INK)
                elif Z is K and vxs[j] == 0:
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return _save(fig, out, "control_at_speed")


def chart_mc(out, fam_stats, recs):
    if not fam_stats:
        return None
    plt = _mpl()
    fams = list(fam_stats)
    flab = [G.MC_FAMILIES.get(f, (f,))[0] for f in fams]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 0.5 * len(fams) + 1.8))
    y = np.arange(len(fams))
    rate = [fam_stats[f]["fall_rate"] for f in fams]
    lo = [fam_stats[f]["ci95"][0] for f in fams]
    hi = [fam_stats[f]["ci95"][1] for f in fams]
    ax = axes[0]
    ax.barh(y, rate, color=S1, height=0.5)
    xerr = np.clip([np.array(rate) - lo, np.array(hi) - rate], 0.0, None)   # float round-off at 0 % / 100 %
    ax.errorbar(rate, y, xerr=xerr, fmt="none", ecolor=INK2,
                elinewidth=1.2, capsize=3)
    for i, f in enumerate(fams):
        s = fam_stats[f]
        ax.text(hi[i] + 0.01, i, f"{s['falls']}/{s['n']} fell  (95% CI ≤ {100 * s['ci95'][1]:.0f}%)",
                va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, flab)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of randomised runs that fell (whisker = 95 % range of the true rate)")
    ax.set_title("How often it falls")
    ax = axes[1]
    for i, f in enumerate(fams):
        ts = [r["t100"] for r in recs if r["tags"].get("family") == f and r.get("t100") is not None]
        if ts:
            jit = (np.random.default_rng(i).uniform(-0.15, 0.15, len(ts)))
            ax.scatter(ts, i + jit, s=14, color=S1, alpha=0.7, edgecolor="none")
            ax.plot([np.median(ts)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.set_yticks(y, flab)
    ax.invert_yaxis()
    ax.set_xlabel("100 m time [s]  (each dot = one randomised run that finished; bar = median)")
    ax.set_title("How fast, when it finishes")
    fig.tight_layout()
    return _save(fig, out, "monte_carlo")


def chart_sim2real(out, recs):
    rs = [r for r in recs if r["stage"] == "sim2real"]
    if not rs:
        return None
    plt = _mpl()
    scn = sorted({r["tags"]["scene"] for r in rs}, key=lambda s: (s != "flat", s))
    fig, axes = plt.subplots(1, len(scn), figsize=(6.3 * len(scn), 0.32 * len(rs) / len(scn) + 1.6),
                             squeeze=False, sharey=True)
    order = sorted({r["tags"]["perturb"] for r in rs}, key=_perturb_key)
    for ax, s in zip(axes[0], scn):
        by = {r["tags"]["perturb"]: r for r in rs if r["tags"]["scene"] == s}
        nom = by.get("nominal", {}).get("t100")
        y = np.arange(len(order))
        for i, p in enumerate(order):
            r = by.get(p)
            if r is None:
                continue
            if r.get("fell") or r.get("status") != "ok" or r.get("t100") is None or nom is None:
                lab = outcome(r) if r.get("status") == "ok" else r.get("status")
                if r.get("fell") or r.get("status") != "ok" or r.get("t100") is None:
                    ax.text(0.0, i, f"  {STATUS_ICON['FAIL']} {lab}", va="center", fontsize=8, color=CRIT,
                            weight="bold")
                else:
                    # Run finished, but nominal reference fell, so relative delta % cannot be computed
                    ax.text(0.0, i, f"  {STATUS_ICON['PASS']} {fmt(r.get('t100'))} s (nom fell)", va="center", fontsize=8,
                            color=GOOD, weight="bold")
                continue
            d = (r["t100"] / nom - 1.0) * 100
            ax.barh(i, d, color=S1, height=0.55)
            ax.text(d + (0.3 if d >= 0 else -0.3), i, f"{d:+.1f}%", va="center",
                    ha="left" if d >= 0 else "right", fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=1)
        lo_, hi_ = ax.get_xlim()
        span = max(hi_ - lo_, 1.0)
        ax.set_xlim(lo_ - 0.18 * span, hi_ + 0.18 * span)   # room for the value labels
        ax.set_yticks(y, [G.PERTURBATIONS.get(p, (p,))[0] for p in order])
        ax.set_xlabel("100 m time vs the unchanged robot [%]   (right = slower, left = faster)")
        ax.set_title(f"One change at a time — on {SCENE_NAME.get(s, s)}")
    axes[0][0].invert_yaxis()          # shared y: invert once
    fig.tight_layout()
    return _save(fig, out, "sim2real")


def chart_effort(out, recs):
    rs = [r for r in recs if r["stage"] in ("top_speed", "obstacles") and r.get("status") == "ok"
          and r.get("cot") is not None]
    if not rs:
        return None
    plt = _mpl()
    labels = [(f"Flat dash {r['cmd_vx']:g} m/s" if r["stage"] == "top_speed"
               else G.scenario_label(r["rid"], r["tags"].get("label", r["rid"]))) for r in rs]
    labels = [l if len(l) <= 38 else l[:36] + "…" for l in labels]
    cols = [("cot", "Cost of transport (lower = efficient)"), ("leg_ar", "Leg jitter: action rate (lower = smoother)"),
            ("dtau_p99", "Leg torque slew p99 [N·m/s] (lower = smoother)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 0.3 * len(rs) + 1.6), sharey=True)
    y = np.arange(len(rs))
    for ax, (k, t) in zip(axes, cols):
        v = [r.get(k) or 0.0 for r in rs]
        ax.barh(y, v, color=S1, height=0.55)
        for i, val in enumerate(v):
            ax.text(val, i, f" {val:,.0f}" if val >= 100 else f" {val:.3g}", va="center", fontsize=7.5, color=INK2)
        ax.set_title(t)
        ax.set_yticks(y, labels)
    axes[0].invert_yaxis()             # shared y: invert once
    fig.suptitle("Efficiency and smoothness of every top-speed run", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    return _save(fig, out, "effort_jitter")


# ---------------------------------------------------------------- analysis
# ---------------------------------------------------------------- collisions
def collision_group(r: dict) -> str:
    """Scenario family a run belongs to, for the collision analysis."""
    st = r["stage"]
    if st == "monte_carlo":
        return "Random: " + G.MC_FAMILIES.get(r["tags"].get("family", "?"), (r["tags"].get("family", "?"),))[0]
    if st == "obstacles":
        return "Fixed: " + G.scenario_label(r["rid"], r["tags"].get("label", r["rid"]))
    return {"control": "Steering at speed / turning", "tracking": "Command tracking", "sim2real": "Imperfect robot",
            "top_speed": "Flat 100 m dash", "stand": "Standing still", "beyond_spec": "Beyond spec"}.get(st, st)


def _short_pair(k: str) -> str:
    return k.replace("_collision", "").replace("_link", "").replace(" | ", " ↔ ")


def _med(v):
    return float(np.median(v)) if len(v) else None


def collision_stats(recs: list[dict]) -> dict:
    """Everything the collision section shows: where, when, how hard, which parts, what the robot was
    doing, and how it relates to falls. Always computed -- an empty result says 'none observed'."""
    runs = [r for r in recs if r.get("status") == "ok" and r.get("selfcol") is not None and not is_stress(r)]
    hit = [r for r in runs if r.get("selfcol")]
    S: dict = {"n": len(runs), "hits": len(hit), "ci95": wilson(len(hit), len(runs)) if runs else (0.0, 0.0),
               "stress_hits": sum(1 for r in recs if is_stress(r) and r.get("selfcol")),
               "stress_n": sum(1 for r in recs if is_stress(r) and r.get("selfcol") is not None)}
    grp: dict[str, list] = {}
    for r in runs:
        grp.setdefault(collision_group(r), []).append(r)
    S["groups"] = sorted(({"group": g, "n": len(rs), "hits": sum(1 for r in rs if r["selfcol"]),
                           "falls": sum(1 for r in rs if r["selfcol"] and r.get("fell"))} for g, rs in grp.items()),
                         key=lambda d: (-d["hits"] / d["n"], -d["n"]))
    flat = [r for r in runs if r.get("scene") == "flat"]
    S["flat"] = {"n": len(flat), "hits": sum(1 for r in flat if r["selfcol"])}
    S["rough"] = {"n": len(runs) - len(flat), "hits": len(hit) - S["flat"]["hits"]}
    turn = [r for r in runs if r["stage"] in ("control", "tracking")]
    S["turning"] = {"n": len(turn), "hits": sum(1 for r in turn if r["selfcol"])}
    if not hit:
        return S
    ft = np.array([r["selfcol_first_t"] for r in hit if r.get("selfcol_first_t") is not None])
    bins = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 20), (20, 1e9)]
    S["first_t_bins"] = [{"lo": lo, "hi": hi if hi < 1e8 else None, "n": int(((ft >= lo) & (ft < hi)).sum())}
                         for lo, hi in bins]
    S["first_t_median"] = _med(ft)
    F = np.array([r.get("selfcol_force_N") or 0.0 for r in hit])
    N = np.array([r.get("selfcol_steps") or 0 for r in hit])
    S["force"] = {"median": _med(F), "p90": float(np.percentile(F, 90)), "gt100": float(np.mean(F > 100)),
                  "gt500": float(np.mean(F > 500))}
    S["steps"] = {"median": _med(N), "short": float(np.mean(N < 20)), "long": float(np.mean(N > 500))}
    allfell = [r for r in recs if r.get("fell") and not is_stress(r)]
    fell_hit = [r for r in hit if r.get("fell")]
    lead = [r["fell_at_s"] - r["selfcol_first_t"] for r in fell_hit
            if r.get("fell_at_s") is not None and r.get("selfcol_first_t") is not None]
    S["falls"] = {"all_falls": len(allfell), "after_contact": len(fell_hit), "lead_median": _med(lead),
                  "lead_max": max(lead) if lead else None}
    cx = [r["selfcol_ctx"] for r in hit if r.get("selfcol_ctx")]
    col = lambda k: np.array([c[k] for c in cx if c.get(k) is not None], dtype=float)  # noqa: E731
    if cx:
        sp, ac, wz, cw = col("speed"), col("accel"), col("yaw_rate"), col("cmd_wz")
        pi, ro, rm = col("pitch_deg"), col("roll_deg"), col("roll_max_0p5s")
        S["state"] = {"n": len(cx), "speed": _med(sp), "accel": _med(ac), "yaw_rate": _med(np.abs(wz)),
                      "cmd_wz": _med(np.abs(cw)), "pitch": _med(np.abs(pi)), "roll": _med(np.abs(ro)),
                      "roll_max_0p5s": _med(rm),
                      "share_cmd_turn": float(np.mean(np.abs(cw) > 0.05)),
                      "share_decel": float(np.mean(ac < -1.0)), "share_accel": float(np.mean(ac > 1.0)),
                      "share_slow": float(np.mean(np.abs(sp) < 0.5)),
                      "share_pitch15": float(np.mean(np.abs(pi) > 15)), "share_roll15": float(np.mean(np.abs(ro) > 15))}
    xs = [c["x"] for c in cx if c.get("x") is not None and c.get("speed", 0) > 0.5]
    S["x_median"] = _med(xs)
    parts: dict[str, int] = {}
    for r in hit:
        for k in r.get("selfcol_pairs") or []:
            parts[_short_pair(k)] = parts.get(_short_pair(k), 0) + 1
    S["parts"] = sorted(parts.items(), key=lambda kv: -kv[1])[:12]
    d = []
    for r in hit:
        tp = (r.get("tags", {}).get("params") or {}).get("push_t")
        if tp is not None and r.get("selfcol_first_t") is not None:
            d.append(r["selfcol_first_t"] - tp)
    if d:
        d = np.array(d)
        S["push"] = {"n": len(d), "before": float(np.mean(d < 0)), "within3": float(np.mean((d >= 0) & (d < 3))),
                     "later": float(np.mean(d >= 3))}
    S["worst"] = [r["rid"] for r in sorted(hit, key=lambda r: -(r.get("selfcol_force_N") or 0.0))[:25]]
    return S


def chart_collisions(out, cs):
    if not cs or not cs.get("n"):
        return None
    plt = _mpl()
    gr = [g for g in cs["groups"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 0.36 * len(gr) + 2.0), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    y = np.arange(len(gr))
    rate = [g["hits"] / g["n"] for g in gr]
    ax.barh(y, rate, color=[CRIT if g["hits"] else GOOD for g in gr], height=0.55)
    for i, g in enumerate(gr):
        ax.text(rate[i] + 0.01, i, f"{g['hits']}/{g['n']}" + (f"  ({g['falls']} also fell)" if g["falls"] else ""),
                va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [g["group"] for g in gr])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("share of runs in which two parts of the robot touched")
    ax.set_title("Where it self-collides")
    ax = axes[1]
    bins = cs.get("first_t_bins")
    if bins:
        lab = [f"{b['lo']:g}–{b['hi']:g} s" if b["hi"] else f"> {b['lo']:g} s" for b in bins]
        ax.bar(range(len(bins)), [b["n"] for b in bins], color=S1, width=0.7)
        for i, b in enumerate(bins):
            ax.text(i, b["n"] + 0.2, str(b["n"]), ha="center", fontsize=8, color=INK2)
        ax.set_xticks(range(len(bins)), lab, rotation=30, ha="right")
        ax.set_ylabel("runs")
        ax.set_title("When the first contact happens")
    else:
        ax.axis("off")
    return _save(fig, out, "collisions")


def analyse(meta, contract, recs, out: Path) -> dict:
    by_stage: dict[str, list] = {}
    for r in recs:
        by_stage.setdefault(r["stage"], []).append(r)
    verdicts: list[dict] = []
    S: dict = {}

    def V(area, status, text):
        verdicts.append({"area": area, "status": status, "text": text})

    # contract
    ch = contract.get("checks", [])
    bad = [c for c in ch if c["status"] == "FAIL"]
    warn = [c for c in ch if c["status"] == "WARN"]
    V("Contract", "FAIL" if bad else ("WARN" if warn else "PASS"),
      "; ".join(f"{c['check']}: {c['detail']}" for c in bad + warn) or
      f"final.pt is valid TorchScript: takes the {meta['envelope'].get('obs_dim')}-number observation deploy.yaml "
      f"describes, returns 16 actions, same input → same output, no hidden memory; one control step takes "
      f"{fmt(contract.get('latency_ms'))} ms on one CPU core (budget 20 ms)")

    crashed = [r for r in recs if r.get("status") != "ok"]
    if crashed:
        V("Harness", "FAIL", f"{len(crashed)} rollouts crashed/timed out: "
          + ", ".join(r["rid"] for r in crashed[:8]) + " (see runs/<rid>/log.txt)")

    # stand
    st = (by_stage.get("stand") or [None])[0]
    if st and st.get("status") == "ok":
        nom = (meta["envelope"].get("pose") or {}).get("nominal_height")
        dz = (st.get("base_z_end") - nom) if (nom and st.get("base_z_end") is not None) else None
        ok = not st.get("fell") and (st.get("q_dev_max") or 0) < 0.10 and (dz is None or abs(dz) < 0.03)
        wj = st.get("q_dev_worst_joint")
        S["stand"] = {"q_dev_mean": st.get("q_dev_mean"), "q_dev_max": st.get("q_dev_max"),
                      "base_z_end": st.get("base_z_end"), "nominal_height": nom, "dz": dz,
                      "drift_m": st.get("max_abs_y"), "fell": st.get("fell"),
                      "worst_joint": st.get("q_dev_worst_joint")}
        V("Standing pose", "FAIL" if st.get("fell") else ("PASS" if ok else "WARN"),
          f"standing still, the legs sit on average {fmt((st.get('q_dev_mean') or 0) * 57.3, 1)}° away from the "
          f"default pose; worst joint {wj or '?'} is {fmt((st.get('q_dev_max') or 0) * 57.3, 1)}° off (limit 6°). "
          f"Body height {fmt(st.get('base_z_end'), 3)} m vs nominal {fmt(nom, 3)} m")

    # top speed
    ts = sorted(by_stage.get("top_speed", []), key=lambda r: -r["cmd_vx"])
    if ts:
        top = ts[0]
        S["top_speed"] = {k: top.get(k) for k in ("cmd_vx", "peak_v", "best1_v", "cruise_v", "t100", "t_to_90",
                                                  "cot", "leg_ar", "wheel_ar", "leg_as", "dtau_p99", "tau_hi",
                                                  "max_abs_y", "wheel_sat_frac_max", "leg_speed_frac_max",
                                                  "selfcol_frac", "fell")}
        S["top_speed"]["margin"] = [{k: r.get(k) for k in ("cmd_vx", "peak_v", "best1_v", "t100", "cot",
                                                             "leg_ar", "dtau_p99", "fell")} for r in ts]
        V("Top speed", "FAIL" if top.get("fell") else ("PASS" if top.get("t100") else "WARN"),
          f"commanded {top['cmd_vx']:g} m/s on flat: 100 m in {fmt(top.get('t100'))} s from standing, peak "
          f"{fmt(top.get('peak_v'))} m/s, cruising {fmt(top.get('cruise_v'))} m/s, cost of transport "
          f"{fmt(top.get('cot'), 3)}")

    # obstacles
    ob = [r for r in by_stage.get("obstacles", []) if not is_stress(r)]
    if ob:
        fails = [r for r in ob if r.get("fell") or r.get("status") != "ok"]
        stalls = [r for r in ob if r.get("stalled")]
        S["obstacles"] = {"n": len(ob), "falls": len(fails), "stalls": len(stalls)}
        nm = lambda r: G.scenario_label(r["rid"], r["tags"].get("label", r["rid"]))  # noqa: E731
        V("Obstacles at top speed", "FAIL" if fails else ("WARN" if stalls else "PASS"),
          f"{len(ob) - len(fails) - len(stalls)} of {len(ob)} obstacle / push / payload scenarios finished without "
          f"falling or getting stuck (one run each)"
          + (f"; fell: {', '.join(nm(r) for r in fails)}" if fails else "")
          + (f"; stuck: {', '.join(nm(r) for r in stalls)}" if stalls else ""))

    # tracking
    tk = [r for r in by_stage.get("tracking", []) if r.get("status") == "ok"]
    if tk:
        rows = []
        for r in tk:
            a = r["tags"]["axis"]
            ratio = r.get(f"{a}_ratio")
            rows.append((a, r["tags"]["cmd"], ratio, r.get("fell")))
        off = [x for x in rows if x[2] is not None and not (0.8 <= x[2] <= 1.2)]
        fl = [x for x in rows if x[3]]
        S["tracking"] = {"n": len(rows), "outside_20pct": len(off), "falls": len(fl)}
        V("Command tracking", "FAIL" if fl else ("WARN" if off else "PASS"),
          f"{len(rows) - len(off)} of {len(rows)} commands achieved within ±20 % of what was asked"
          + (("; furthest off: " + ", ".join(f"{AXIS_LABEL[a].split(' [')[0].lower()} {c:+g} → {100 * q:.0f} % of "
                                              f"command" for a, c, q, _ in
                                              sorted(off, key=lambda x: -abs(math.log(max(x[2], 1e-3))))[:4]))
             if off else ""))

    # control at speed
    ct = [r for r in by_stage.get("control", []) if r.get("status") == "ok"]
    if ct:
        V_ = meta["envelope"]["lin_vel_x"][1]
        fl = [r for r in ct if r.get("fell")]
        pilot = [r for r in ct if r["tags"].get("pilot") and r["tags"].get("frac") == 1.0]
        pr = [r.get("wz_ratio") for r in pilot if r.get("wz_ratio") is not None]
        pk = [r.get("vx_ratio") for r in pilot if r.get("vx_ratio") is not None]
        yaw_all = [r for r in ct if r["tags"].get("kind") == "yaw"]
        S["control"] = {"n": len(ct), "falls": len(fl),
                        "pilot_wz_ratio_range": [min(pr), max(pr)] if pr else None,
                        "pilot_vx_kept_min": min(pk) if pk else None,
                        "all_vx_kept_min": min((r.get("vx_ratio") or 1) for r in yaw_all) if yaw_all else None}
        bad = (pr and (min(pr) < 0.7 or max(pr) > 1.3)) or (pk and min(pk) < 0.8)
        V("Steering at top speed", "FAIL" if fl else ("WARN" if bad else "PASS"),
          f"small steering corrections (up to 0.3 rad/s) while running at {V_:g} m/s: the robot turns "
          f"{pct(min(pr) if pr else None)} to {pct(max(pr) if pr else None)} of what is asked and keeps at least "
          f"{pct(min(pk) if pk else None)} of its forward speed" + (f"; {len(fl)} runs fell" if fl else ""))

    # monte carlo
    mc = by_stage.get("monte_carlo", [])
    fam_stats = {}
    for r in mc:
        fam_stats.setdefault(r["tags"]["family"], []).append(r)
    for f, rs in list(fam_stats.items()):
        n = len(rs)
        k = sum(1 for r in rs if r.get("fell") or r.get("status") != "ok")
        stl = sum(1 for r in rs if r.get("stalled"))
        t1 = [r["t100"] for r in rs if r.get("t100") is not None and not r.get("fell")]
        pk = [r["peak_v"] for r in rs if r.get("peak_v") is not None and not r.get("fell")]
        cot = [r["cot"] for r in rs if r.get("cot") is not None and not r.get("fell")]
        q = lambda v, p: float(np.percentile(v, p)) if v else None  # noqa: E731
        fam_stats[f] = {"n": n, "falls": k, "stalls": stl, "fall_rate": k / n, "ci95": wilson(k, n),
                        "t100_median": q(t1, 50), "t100_p10": q(t1, 10), "t100_p90": q(t1, 90),
                        "peak_median": q(pk, 50), "cot_median": q(cot, 50),
                        "failed": [{"rid": r["rid"], "fell_at_s": r.get("fell_at_s"), "status": r.get("status"),
                                    "params": r["tags"].get("params"), "video": r.get("video"),
                                    "dir": r["_dir"]} for r in rs if r.get("fell") or r.get("status") != "ok"]}
    scored = {f: s for f, s in fam_stats.items() if f != "outdoor_mud"}
    if scored:
        N = sum(s["n"] for s in scored.values())
        K = sum(s["falls"] for s in scored.values())
        S["monte_carlo"] = {"families": fam_stats, "n": N, "falls": K, "ci95": wilson(K, N)}
        V("Randomised runs (fall rate)", "FAIL" if K else "PASS",
          f"{K} of {N} runs with random shoves, payload, friction and terrain fell — the true fall rate is "
          f"probably between {pct(wilson(K, N)[0], 0)} and {pct(wilson(K, N)[1], 0)}. By terrain: "
          + ", ".join(f"{G.MC_FAMILIES.get(f, (f,))[0].lower()} {s['falls']}/{s['n']}" for f, s in scored.items())
          + ". One fall on the day scores that run zero.")

    S["collisions"] = collision_stats(recs)
    # self-collision: on hardware two links touching ends the run like a fall does
    scored_runs = [r for r in recs if r.get("status") == "ok" and not is_stress(r) and r.get("selfcol") is not None]
    sc_hits = [r for r in scored_runs if r.get("selfcol")]
    if scored_runs:
        S["self_collision"] = {"n": len(scored_runs), "hits": len(sc_hits),
                               "runs": [r["rid"] for r in sc_hits]}
        pairs = sorted({p for r in sc_hits for p in (r.get("selfcol_pairs") or [])})
        V("Self-collision", "FAIL" if sc_hits else "PASS",
          f"{len(sc_hits)} of {len(scored_runs)} runs had two parts of the robot touch before falling or finishing"
          + (": " + ", ".join(f"{G.scenario_label(r['rid'], r['tags'].get('label', r['rid']))} "
                              f"(t {fmt(r.get('selfcol_first_t'), 1)} s)" for r in sc_hits[:6])
             + (f" … (+{len(sc_hits) - 6})" if len(sc_hits) > 6 else "")
             + (f"; parts: {', '.join(pairs[:4])}" if pairs else "") if sc_hits else ""))

    # mud stress test: reported, never scored
    mud_ob = [r for r in by_stage.get("obstacles", []) if is_stress(r)]
    mud_mc = fam_stats.get("outdoor_mud")
    if mud_ob or mud_mc:
        parts = []
        for r in mud_ob:
            parts.append("fixed mud run: " + (f"fell at {fmt(r.get('fell_at_s'), 1)} s" if r.get("fell") else
                                              f"100 m in {fmt(r.get('t100'), 1)} s" if r.get("t100") else
                                              "did not reach 100 m"))
        if mud_mc:
            parts.append(f"random mud worlds: {mud_mc['falls']} of {mud_mc['n']} fell")
        S["mud_stress"] = {"obstacle_falls": sum(1 for r in mud_ob if r.get("fell")),
                           "mc_falls": mud_mc["falls"] if mud_mc else 0, "mc_n": mud_mc["n"] if mud_mc else 0}
        V("Mud stress test (not scored)", "INFO",
          "; ".join(parts) + ". Deep soft mud with ruts and puddles is beyond the spec and its physics is an "
          "uncalibrated estimate, so this shows the limit, not a pass / fail.")

    # sim2real
    sr = by_stage.get("sim2real", [])
    if sr:
        nomf = [r for r in sr if r["tags"]["perturb"] == "nominal" and r.get("fell")]
        pf = [r for r in sr if r["tags"]["perturb"] != "nominal" and (r.get("fell") or r.get("stalled"))]
        S["sim2real"] = {"n": sum(1 for r in sr if r["tags"]["perturb"] != "nominal"), "falls": [
            f"{G.PERTURBATIONS.get(r['tags']['perturb'], (r['tags']['perturb'],))[0].lower()} on "
            f"{SCENE_NAME.get(r['tags']['scene'], r['tags']['scene'])}" for r in pf]}
        n_ch = sum(1 for r in sr if r["tags"]["perturb"] != "nominal")
        pl = lambda r: (f"{G.PERTURBATIONS.get(r['tags']['perturb'], (r['tags']['perturb'],))[0].lower()} on "  # noqa: E731
                        f"{SCENE_NAME.get(r['tags']['scene'], r['tags']['scene'])}")
        V("Imperfect robot (sim-to-real)", "FAIL" if nomf else ("WARN" if pf else "PASS"),
          (f"{len(pf)} of {n_ch} runs with a deliberately changed robot fell or got stuck: "
           + ", ".join(pl(r) for r in pf)) if pf else
          f"all {n_ch} runs with a deliberately changed robot finished without falling. Changes tested: "
          + ", ".join(G.PERTURBATIONS.get(k, (k,))[0].lower() for k in
                      sorted({r['tags']['perturb'] for r in sr} - {"nominal"}, key=_perturb_key)))

    # joint limits
    js = joint_stats(recs)
    if js:
        S["joint_limits"] = js
        V("Joint limits", "FAIL" if (js["past"] or js["hard_per_run"] > 0) else ("WARN" if js["reach"] else "PASS"),
          f"of {js['upright']} runs that did not fall, {js['reach']} had a leg joint reach an end of its range and "
          f"{js['past']} went more than 0.01 rad past one; {js['hits_per_run']:.2f} limit hits per run on average, "
          f"{js['hard_per_run']:.2f} of them hard (faster than 3 rad/s); deepest {js['deepest_rad']:.2f} rad past, fastest "
          f"arrival {js['speed_max']:.1f} rad/s. On the real robot each end is a hard mechanical stop.")

    # beyond spec
    bs = by_stage.get("beyond_spec", [])
    if bs:
        V("Beyond envelope (stairs)", "INFO",
          "; ".join(f"{r['tags']['label']}: {outcome(r)}, reached x={fmt(r.get('x_end'), 1)} m" for r in bs))

    # README check
    rc = meta.get("readme_check")
    if rc:
        if rc.get("status") != "ok":
            V("Organisers' sanity check", "FAIL", f"scripts/eval_hs_dhav1w.sh failed: {rc.get('error', '')[:200]}")
        else:
            parts, any_flat_fall = [], False
            for p, v in rc["passes"].items():
                parts.append(f"{'flat battery' if p == 'flat' else p.replace('terrain:', 'terrain pass, ')}: "
                             f"{v['falls']} falls in {v['n']} runs")
                if p == "flat" and v["falls"]:
                    any_flat_fall = True
            terrain_falls = sum(v["falls"] for p, v in rc["passes"].items() if p != "flat")
            V("Organisers' sanity check", "FAIL" if any_flat_fall else ("WARN" if terrain_falls else "PASS"),
              "the organisers' eligibility script (scripts/eval_hs_dhav1w.sh"
              + (", with its terrain pass" if rc.get("terrain") else "") + ") — " + "; ".join(parts)
              + ". A fall in its flat battery can make a submission unscorable.")
    return {"verdicts": verdicts, "stats": S, "fam_stats": fam_stats}


# ---------------------------------------------------------------- tables
AXIS_LABEL = {"vx": "Forward speed [m/s]", "vy": "Sideways speed [m/s]", "wz": "Turn rate in place [rad/s]",
              "height": "Body height offset [m]", "pitch": "Body pitch [rad]", "roll": "Body roll [rad]"}


def table(cols, rows):
    """cols: glossary.COLUMNS keys (or (key, header-override) pairs)."""
    keys = [c if isinstance(c, str) else c[0] for c in cols]
    heads = [G.COLUMNS[c][0] if isinstance(c, str) else c[1] for c in cols]
    return {"keys": keys, "headers": heads, "rows": rows}


def _perf_cols():
    return ["scenario", "result", "t100", "peak", "best1", "cruise", "t90", "cot", "leg_ar", "wheel_ar", "dtau",
            "tau_hi", "max_y", "wheel_sat", "selfcol", "video"]


def _perf_row(r, lab):
    return [lab, outcome(r), fmt(r.get("t100")), fmt(r.get("peak_v")), fmt(r.get("best1_v")), fmt(r.get("cruise_v")),
            fmt(r.get("t_to_90")), fmt(r.get("cot"), 3), fmt(r.get("leg_ar")), fmt(r.get("wheel_ar")),
            _big(r.get("dtau_p99")), fmt(r.get("tau_hi")), fmt(r.get("max_abs_y")), pct(r.get("wheel_sat_frac_max")),
            pct(r.get("selfcol_frac"), 1), _vid(r)]


def _vid(r) -> str:
    """Link to the run's video (relative to the report), or empty when none was recorded."""
    return f"[▶](runs/{r['rid']}/{r['video']})" if r.get("video") else ""


def _big(v):
    return "–" if v is None else f"{v:,.0f}"


def build_tables(meta, recs, A) -> dict:
    T = {}
    st = lambda s: [r for r in recs if r["stage"] == s]  # noqa: E731
    T.update(_col_tables(meta, recs, A))
    T["top_speed"] = table(_perf_cols(), [
        _perf_row(r, f"Flat, command {r['cmd_vx']:g} m/s ({100 * r['tags'].get('frac', 1):.0f} % of top)")
        for r in sorted(st("top_speed"), key=lambda r: -r["cmd_vx"])])
    T["obstacles"] = table(_perf_cols(), [_perf_row(r, G.scenario_label(r["rid"], r["tags"]["label"]))
                                          for r in st("obstacles")])
    tk = sorted(st("tracking"), key=lambda r: (list(AXIS_LABEL).index(r["tags"]["axis"]), r["tags"]["cmd"]))
    rows = []
    for r in tk:
        a = r["tags"]["axis"]
        ach = r.get(f"{a}_ss") if a in ("vx", "vy", "wz") else r.get(f"{a}_ach")
        rows.append([AXIS_LABEL[a], f"{r['tags']['cmd']:+g}", fmt(ach, 3), pct(r.get(f"{a}_ratio")),
                     fmt(r.get(f"{a}_err_rms"), 3), fmt(r.get("yaw_drift_deg"), 1) if a in ("vx", "vy") else "",
                     outcome(r)])
    T["tracking"] = table(["axis", "cmd", "achieved", "ratio", "rms", "drift", "result"], rows)
    rows = []
    for r in sorted(st("control"), key=lambda r: (r["cmd_vx"], r["tags"]["kind"], r["cmd_wz"], r["cmd_vy"])):
        k = r["tags"]["kind"]
        cmd = f"turn {r['cmd_wz']:+g} rad/s" if k == "yaw" else f"sideways {r['cmd_vy']:+g} m/s"
        ach = r.get("wz_ss") if k == "yaw" else r.get("vy_ss")
        ratio = r.get("wz_ratio") if k == "yaw" else r.get("vy_ratio")
        lat = abs(r["cmd_vx"] * r["cmd_wz"]) if k == "yaw" else None
        rows.append([f"{r['cmd_vx']:g}", cmd + (" (pilot)" if r["tags"].get("pilot") else ""), fmt(ach, 3),
                     pct(ratio), fmt(r.get("vx_ss")), pct(r.get("vx_ratio")), fmt(lat, 1), outcome(r),
                     _vid(r)])
    T["control"] = table(["cmd_vx", "turn", ("achieved", "Turn / strafe achieved"), "ratio", "vx_ach", "vx_kept",
                          "lat_acc", "result", "video"], rows)
    # sim2real: one row per change, definition + result on every terrain
    sr = st("sim2real")
    scn = sorted({r["tags"]["scene"] for r in sr}, key=lambda s: (s != "flat", s))
    by = {(r["tags"]["scene"], r["tags"]["perturb"]): r for r in sr}
    rows = []
    for p in sorted({r["tags"]["perturb"] for r in sr}, key=_perturb_key):
        lab, what, why = G.PERTURBATIONS.get(p, (p, "", ""))
        row = [lab, what, why]
        for s in scn:
            r, n = by.get((s, p)), by.get((s, "nominal"))
            if r is None:
                row.append("–")
            elif r.get("fell") or r.get("stalled") or r.get("status") != "ok":
                row.append(f"**{outcome(r)}**")
            elif p == "nominal" or not n or not n.get("t100") or not r.get("t100"):
                row.append(f"{fmt(r.get('t100'))} s")
            else:
                row.append(f"{fmt(r['t100'])} s ({(r['t100'] / n['t100'] - 1) * 100:+.1f} %)")
        rows.append(row)
    T["sim2real"] = table([("perturb", "Change applied"), ("what", "What was changed in the simulation"),
                           ("why", "Why it matters on the real robot")]
                          + [(f"res_{s}", f"100 m on {SCENE_NAME.get(s, s)} (Δ vs unchanged)") for s in scn], rows)
    rows = []
    for r in sorted(sr, key=lambda r: (r["tags"]["scene"] != "flat", r["tags"]["scene"], _perturb_key(r["tags"]["perturb"]))):
        rows.append([SCENE_NAME.get(r["tags"]["scene"], r["tags"]["scene"]),
                     G.PERTURBATIONS.get(r["tags"]["perturb"], (r["tags"]["perturb"],))[0], outcome(r),
                     fmt(r.get("t100")), fmt(r.get("peak_v")), fmt(r.get("cot"), 3), _big(r.get("dtau_p99")),
                     fmt(r.get("max_abs_y")), fmt(r.get("roll_max_deg"), 0), fmt(r.get("pitch_max_deg"), 0)])
    T["sim2real_detail"] = table([("scene", "Terrain"), "perturb", "result", "t100", "peak", "cot", "dtau", "max_y",
                                  "roll_max", "pitch_max"], rows)
    # monte carlo
    fs = A["fam_stats"]
    rows = []
    for f, s in fs.items():
        lab, terr = G.MC_FAMILIES.get(f, (f, ""))
        rows.append([f"{lab}", terr, f"{s['falls']}/{s['n']}", pct(s["fall_rate"], 1),
                     f"{pct(s['ci95'][0], 1)} – {pct(s['ci95'][1], 1)}", str(s["stalls"]),
                     f"{fmt(s['t100_median'])} [{fmt(s['t100_p10'])}–{fmt(s['t100_p90'])}]", fmt(s["peak_median"]),
                     fmt(s["cot_median"], 3)])
    T["monte_carlo"] = table(["family", ("terrain", "Terrain"), "falls", "fall_rate", "ci", "stalls", "t100_dist",
                              ("peak", "Peak speed, median [m/s]"), ("cot", "CoT, median")], rows)
    rows = []
    for f, s in fs.items():
        for x in s["failed"]:
            vid = f"[▶ video]({x['dir']}/{x['video']})" if x.get("video") else ""
            rows.append([G.MC_FAMILIES.get(f, (f,))[0], f"seed {x['rid'].rsplit('_s', 1)[-1].lstrip('0') or '0'}",
                         f"{fmt(x['fell_at_s'], 1)} s" if x.get("fell_at_s") is not None else x.get("status", ""),
                         G.describe_draw(x.get("params")), vid, f"`{x['rid']}`"])
    T["mc_failed"] = table([("family", "Family"), ("seed", "Seed"), ("fell", "Fell at"),
                            ("draw", "What this seed drew"), ("video", "Video"), ("rid", "Run folder")], rows)
    T["beyond_spec"] = table(_perf_cols(), [_perf_row(r, r["tags"]["label"]) for r in st("beyond_spec")])
    return T


SCENE_NAME = {"flat": "flat", "blocks10": "10 cm blocks", "curbs": "curbs"}
_PGROUPS = ("nominal", "mass", "inertia", "motor", "kp", "kd", "delay", "sensor", "overrun", "mu", "degraded")


def _col_tables(meta, recs, A) -> dict:
    cs = A["stats"].get("collisions") or {}
    T = {}
    T["col_groups"] = table([("g", "Scenario"), ("n", "Runs"), ("h", "Runs with self-collision"), ("p", "Share"),
                             ("f", "…and also fell")],
                            [[g["group"], g["n"], g["hits"], pct(g["hits"] / g["n"]), g["falls"]]
                             for g in cs.get("groups", [])])
    T["col_parts"] = table([("a", "Parts that touched"), ("n", "Runs")], [[k, n] for k, n in cs.get("parts", [])])
    st = cs.get("state") or {}
    rows = []
    if st:
        rows = [["Forward speed", f"{fmt(st['speed'], 2)} m/s (median)"],
                ["Speed change (acceleration)", f"{fmt(st['accel'], 2)} m/s² — decelerating (< −1 m/s²) in "
                 f"{pct(st['share_decel'])}, accelerating (> +1) in {pct(st['share_accel'])}, "
                 f"almost stopped (< 0.5 m/s) in {pct(st['share_slow'])}"],
                ["Turn rate / turn command", f"{fmt(st['yaw_rate'], 2)} rad/s measured; a turn command above "
                 f"0.05 rad/s in {pct(st['share_cmd_turn'])} of the runs"],
                ["Body tilt", f"pitch {fmt(st['pitch'], 1)}°, roll {fmt(st['roll'], 1)}° (median); roll above 15° in "
                 f"{pct(st['share_roll15'])}, pitch above 15° in {pct(st['share_pitch15'])}; largest roll in the "
                 f"0.5 s before: {fmt(st['roll_max_0p5s'], 1)}°"]]
    T["col_state"] = table([("a", "State at the first contact"), ("b", "Value")], rows)
    rr = {r["rid"]: r for r in recs}
    rows = []
    for rid in cs.get("worst", []):
        r = rr[rid]
        rows.append([G.scenario_label(rid, r["tags"].get("label", rid)) if r["stage"] == "obstacles" else rid,
                     collision_group(r), fmt(r.get("selfcol_first_t"), 1), fmt(0.5 * (r.get("selfcol_steps") or 0), 0),
                     fmt(r.get("selfcol_force_N"), 0), "; ".join(_short_pair(k) for k in (r.get("selfcol_pairs") or [])[:2]),
                     outcome(r), _vid(r)])
    T["col_runs"] = table([("a", "Run"), ("b", "Scenario"), ("c", "First contact [s]"), ("d", "Contact time [ms]"),
                           ("e", "Peak force [N]"), ("f", "Parts"), ("g", "Outcome"), ("v", "Video")], rows)
    js = A["stats"].get("joint_limits")
    cols = [("a", "Joint group"), ("b", "Runs that reach a limit"), ("c", "Runs past a limit"), ("d", "Hits per run"),
            ("e", "Hard hits per run"), ("f", "Deepest past [rad]"), ("g", "Fastest arrival [rad/s]")]
    row = lambda name, b: [name, f"{b['reach']} of {b['runs']}", f"{b['past']} of {b['runs']}",  # noqa: E731
                           fmt(b["hits_per_run"]), fmt(b["hard_per_run"]), fmt(b["deepest_rad"]), fmt(b["speed_max"], 1)]
    T["joint_groups"] = table(cols, [row(k, v) for k, v in js["groups"].items()] if js else [])
    T["joint_stages"] = table([("a", "Test stage")] + cols[1:], [row(k, v) for k, v in js["stages"].items()] if js else [])
    rr = {r["rid"]: r for r in recs}
    T["joint_runs"] = table([("a", "Run"), ("b", "Hits"), ("c", "Hard hits"), ("d", "Deepest past [rad]"),
                             ("e", "Fastest arrival [rad/s]"), ("f", "Outcome"), ("v", "Video")],
                            [[rid, rr[rid]["joint_hits"], rr[rid]["joint_hard_hits"], fmt(rr[rid]["joint_past_rad"]),
                              fmt(rr[rid]["joint_hit_speed_max"], 1), outcome(rr[rid]), _vid(rr[rid])]
                             for rid in (js["worst"] if js else [])])
    return T


def _perturb_key(p):
    order = list(G.PERTURBATIONS)
    return (order.index(p) if p in order else len(order), p)


# ---------------------------------------------------------------- render
LIMIT_COLS = ["Scenario", "100 m / peak / cruise", "Leg action rate", "Joint", "Peak torque N·m (% of available)",
              "Peak speed (× no-load)", "Speed ≥95 % / ≥100 %", "Torque request ≥95 % / >100 %"]


def limits_table(recs: list[dict]) -> dict:
    """Per joint type (worst of its 4 joints): torque and speed use on the flat dashes: the deploy-top dashes of the top-speed
    stage and the fixed 6.0 / 6.5 m/s dashes of the limits stage."""
    rows = []
    dashes = sorted([r for r in recs if r["stage"] == "top_speed"], key=lambda r: -r["cmd_vx"]) \
        + sorted([r for r in recs if r["stage"] == "limits"], key=lambda r: r["cmd_vx"])
    for r in dashes:
        if r.get("status") != "ok" or r.get("lim_wheel_dq_ge95") is None:
            continue
        lab = (f"limits stage, command {r['cmd_vx']:g} m/s" if r["stage"] == "limits"
               else f"top-speed dash, command {r['cmd_vx']:g} m/s")
        head = [f"{fmt(r.get('t100'))} s / {fmt(r.get('peak_v'))} / {fmt(r.get('cruise_v'))}", fmt(r.get("leg_ar"), 1)]
        for k, jt in enumerate(("hip", "thigh", "calf", "wheel")):
            if r.get(f"lim_{jt}_dq_ge95") is None:
                continue
            rows.append([lab if k == 0 else "", head[0] if k == 0 else "", head[1] if k == 0 else "", jt,
                         f"{fmt(r.get(f'lim_{jt}_tau_peak'), 1)} ({pct(r.get(f'lim_{jt}_tau_avail'))})",
                         fmt(r.get(f"lim_{jt}_dq_peak")),
                         f"{pct(r.get(f'lim_{jt}_dq_ge95'), 1)} / {pct(r.get(f'lim_{jt}_dq_ge100'), 1)}",
                         f"{pct(r.get(f'lim_{jt}_req_ge95'), 1)} / {pct(r.get(f'lim_{jt}_req_ge100'), 1)}"])
    return {"keys": [], "headers": LIMIT_COLS, "rows": rows}


def _md_table(t, legend=True):
    if not t["rows"]:
        return ["*(not run in this profile)*", ""]
    L = ["| " + " | ".join(t["headers"]) + " |", "|" + "---|" * len(t["headers"])]
    L += ["| " + " | ".join(str(c).replace("|", "∣") for c in row) + " |" for row in t["rows"]]
    L.append("")
    if legend:
        items = [(G.COLUMNS[k][0], G.COLUMNS[k][1], G.COLUMNS[k][2]) for k in t["keys"] if k in G.COLUMNS
                 and G.COLUMNS[k][1] and k not in ("video",)]
        if items:
            L += ["<details><summary>What the columns mean</summary>", ""]
            L += [f"- **{h}** — {m}" + (f" *Better: {b}.*" if b else "") for h, m, b in items]
            L += ["", "</details>", ""]
    return L


def _section(L, key, charts=(), tables=(), extra=None):
    title, what, how, read = G.STAGES[key]
    L += [f"## {title}", "", f"**What this tests.** {what}", ""]
    if how:
        L += [f"**How it was run.** {how}", ""]
    if extra:
        L += extra
    if read:
        L += [f"**How to read it.** {read}", ""]
    for c in charts:
        if c:
            L += [f"![{title}]({c})", ""]
    for t in tables:
        L += _md_table(t)


def _glance(A, meta) -> list[str]:
    S = A["stats"]
    rows = []
    ts = S.get("top_speed") or {}
    if ts:
        rows += [("Top-speed command (from deploy.yaml)", f"{ts['cmd_vx']:g} m/s"),
                 ("Peak / cruise speed on flat", f"{fmt(ts.get('peak_v'))} / {fmt(ts.get('cruise_v'))} m/s"),
                 ("100 m flat, standing start", f"{fmt(ts.get('t100'))} s"),
                 ("Cost of transport on flat (lower = more efficient)", fmt(ts.get("cot"), 3)),
                 ("Leg jitter at top speed (action rate / torque slew p99)",
                  f"{fmt(ts.get('leg_ar'))} / {_big(ts.get('dtau_p99'))} N·m/s")]
    ob = S.get("obstacles")
    if ob:
        rows.append(("Obstacle / push / payload scenarios at top speed",
                     f"{ob['n'] - ob['falls'] - ob['stalls']} of {ob['n']} clean"))
    mc = S.get("monte_carlo")
    if mc:
        rows.append(("Randomised runs that fell", f"{mc['falls']} of {mc['n']} ({pct(mc['falls'] / mc['n'], 1)}; "
                     f"true rate likely {pct(mc['ci95'][0], 0)}–{pct(mc['ci95'][1], 0)})"))
    sr = S.get("sim2real")
    if sr:
        rows.append(("Robot-model changes that caused a fall", f"{len(sr['falls'])} of {sr['n']}"
                     + (f" ({', '.join(sr['falls'])})" if sr["falls"] else "")))
    ct = S.get("control")
    if ct and ct.get("pilot_wz_ratio_range"):
        a, b = ct["pilot_wz_ratio_range"]
        rows.append(("Small steering corrections at top speed: turn achieved", f"{pct(a)} – {pct(b)} of command"))
    jl = S.get("joint_limits")
    if jl:
        rows += [("Runs (not fallen) with a leg joint past its limit", f"{jl['past']} of {jl['upright']}"),
                 ("Joint-limit hits per run (hard hits, > 3 rad/s)", f"{jl['hits_per_run']:.2f} ({jl['hard_per_run']:.2f})"),
                 ("Course runs that stayed upright but did not reach 100 m", f"{jl['course_not_100m']} of {jl['course_n']} "
                  f"(another {jl['course_fell']} fell)")]
    if not rows:
        return []
    return ["## Key numbers", "", "| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows] + [""]


def _collision_md(A, T, charts) -> list[str]:
    """The self-collision analysis. Always present, also when nothing collided."""
    cs = A["stats"].get("collisions") or {}
    title, what, how, read = G.STAGES["collisions"]
    L = [f"## {title}", "", f"**What this tests.** {what}", "", f"**How it was run.** {how}", ""]
    if not cs.get("n"):
        return L + ["**Result.** No runs with contact data in this profile.", ""]
    lo, hi = cs["ci95"]
    L += [f"**Result.** {cs['hits']} of {cs['n']} scored runs ({pct(cs['hits'] / cs['n'], 1)}; likely "
          f"{pct(lo, 0)}–{pct(hi, 0)}) had two parts of the robot touch before they fell or finished. "
          f"On flat ground: {cs['flat']['hits']} of {cs['flat']['n']}; on rough terrain, outdoor worlds and "
          f"harsh-robot runs: {cs['rough']['hits']} of {cs['rough']['n']}; in pure turning / tracking commands: "
          f"{cs['turning']['hits']} of {cs['turning']['n']}."
          + (f" Mud stress runs (not scored): {cs['stress_hits']} of {cs['stress_n']}." if cs.get("stress_n") else ""), ""]
    if not cs["hits"]:
        return L + ["*No self-collision was observed.*", ""]
    f = cs["force"]
    L += [f"**When.** The first contact comes at a median {fmt(cs['first_t_median'], 1)} s into the run"
          + (f" (median position {fmt(cs['x_median'], 0)} m)" if cs.get("x_median") is not None else "") + ". "
          f"**How hard.** Peak force median {fmt(f['median'], 0)} N, 90th percentile {fmt(f['p90'], 0)} N; "
          f"{pct(f['gt100'])} of the runs above 100 N, {pct(f['gt500'])} above 500 N. A touch lasts a median "
          f"{fmt(0.5 * cs['steps']['median'], 0)} ms ({pct(cs['steps']['short'])} under 10 ms, "
          f"{pct(cs['steps']['long'])} longer than 250 ms).", ""]
    fa = cs["falls"]
    L += [f"**Relation to falls.** {fa['after_contact']} of the {fa['all_falls']} runs that fell touched themselves "
          f"first" + (f", a median {fmt(fa['lead_median'], 1)} s before the fall" if fa.get("lead_median") is not None else "")
          + ". Contact is often part of how balance is lost, not a separate issue.", ""]
    if cs.get("push"):
        p = cs["push"]
        L += [f"**Pushes.** Of {p['n']} randomised colliding runs, {pct(p['before'])} had their first contact before "
              f"the push, {pct(p['within3'])} within 3 s after it, {pct(p['later'])} later: pushes are not the cause.", ""]
    if read:
        L += [f"**How to read it.** {read}", ""]
    if charts.get("collisions"):
        L += [f"![Self-collision]({charts['collisions']})", ""]
    L += ["### Where", ""] + _md_table(T["col_groups"], legend=False)
    L += ["### What the robot was doing at the first contact", ""] + _md_table(T["col_state"], legend=False)
    L += ["### Which parts touch", ""] + _md_table(T["col_parts"], legend=False)
    L += ["### The 25 hardest contacts", "", "Sorted by peak force. Every run's contact numbers are in `runs.csv` "
          "(`selfcol_*` columns) and `runs/<run>/metrics.json` (`self_collision`).", ""]
    L += _md_table(T["col_runs"], legend=False)
    return L


def render_md(meta, A, T, charts, out=None) -> str:
    env = meta["envelope"]
    L = [f"# Benchmark report — {meta['submission']['name']}", "",
         f"*{meta['date']} · profile **{meta['profile']}** · {meta['n_runs']} simulated runs · "
         f"benchmark commit `{meta.get('git_commit', '?')}`*", "",
         "This report puts one policy through everything the competition scores — top speed, efficiency, "
         "smoothness, steering, obstacles, pushes, payload — and then repeats the hard cases many times with "
         "random disturbances and with a deliberately imperfect robot, to estimate how likely it is to fall on "
         "the day. Every run is a full MuJoCo physics simulation driven by the submission's own `final.pt` "
         "and `deploy.yaml`. Every section starts with what it tests, how it was run and how to read it; "
         "under every table, *What the columns mean* explains each column.", "",
         "**Sections:** Verdict · Key numbers · Top speed · Obstacles · Command tracking · Steering at speed · "
         "Randomised runs · Sim-to-real · Self-collision · Joint limits · Organisers' check · Videos · Glossary", "",
         "## Verdict", "", G.STAGES["verdict"][1], "", "| | Area | Finding |", "|---|---|---|"]
    for v in A["verdicts"]:
        L.append(f"| {STATUS_ICON[v['status']]} **{v['status']}** | {v['area']} | {v['text'].replace('|', '∣')} |")
    L += ["", "<details><summary>How each verdict is decided</summary>", ""]
    L += [f"- **{a}** — {t}" for a, t in G.VERDICT_RULES] + ["", "</details>", ""]
    L += _glance(A, meta)
    L += ["## The submission", "",
          f"- Folder `{meta['submission']['dir']}`, policy `{Path(meta['submission']['policy']).name}`.",
          f"- **Top-speed command used everywhere below: {env['lin_vel_x'][1]:g} m/s** — the maximum forward "
          f"speed the submission certifies in deploy.yaml (`twist_command.lin_vel_x`).",
          f"- Other ranges from deploy.yaml, used for the sweeps: forward {env['lin_vel_x']} m/s, sideways "
          f"{env['lin_vel_y']} m/s, turn rate {env['ang_vel_z']} rad/s"
          + (f", body height offset {list(env['pose']['height'])} m, pitch {list(env['pose']['pitch'])} rad, roll "
             f"{list(env['pose']['roll'])} rad" if env.get("pose") and "height" in env["pose"] else "") + ".",
          "- File fingerprints (SHA-256): " + ", ".join(f"`{k}` {v[:12]}…" for k, v in
                                                     meta["submission"]["files"].items()), ""]
    stand = A["stats"].get("stand")
    if stand:
        L += ["## Standing still", "",
              "**What this tests.** On the day the robot is handed over zero-calibrated in its default standing "
              "pose and starts the dash from it. A policy whose own resting pose differs lurches into it first.",
              "", "**How it was run.** Zero command for 10 s on flat; the last 5 s are measured.", "",
              f"**Result.** Mean leg-joint offset from the default pose {fmt(stand['q_dev_mean'], 3)} rad "
              f"(≈{fmt((stand['q_dev_mean'] or 0) * 57.3, 1)}°); worst joint {stand.get('worst_joint') or ''} "
              f"{fmt(stand['q_dev_max'], 3)} rad "
              f"(≈{fmt((stand['q_dev_max'] or 0) * 57.3, 1)}°); body height {fmt(stand['base_z_end'], 3)} m vs "
              f"nominal {fmt(stand['nominal_height'], 3)} m.", ""]
    _section(L, "top_speed", [charts.get("speed_top")], [T["top_speed"]])
    L += ["## Motor limits — torque and joint speed on the flat dashes", "",
          "**What this tests.** How close the policy drives each motor to its limits. The robot's real motors can only give "
          "a torque that falls with joint speed, and run out of speed at the no-load speed; a policy that keeps asking for more "
          "than that is not driving the robot it thinks it is.", "",
          "**How it was run.** The 100 m flat dashes: the top-speed dashes at the deploy.yaml command, and two fixed-command "
          "dashes at 6.0 and 6.5 m/s (stage `limits`, kept out of every verdict and count). Every simulation sample of the "
          "measured part of the run counts.", "",
          "**How to read it.** One row per joint type (hip, thigh, calf, wheel); the figure is the worst of its four joints. "
          "*Peak torque* is the largest applied torque, and the bracket is that torque as a share of what the motor could give "
          "at that speed at that moment (100 % = it reached the motor's envelope). *Peak speed* is the largest joint speed in "
          "multiples of the no-load speed. *Speed ≥95 % / ≥100 %* is the share of the run at or above that fraction of the "
          "no-load speed. *Torque request ≥95 % / >100 %* is the share of the run in which the torque the policy asked for (PD "
          "law) was at least 95 % of / above the torque available at that speed in that direction; where the available torque "
          "is zero or negative (past no-load speed) any request counts as over. Requests below 0.5 N·m are not counted.", ""]
    L += _md_table(T["limits"], legend=False)
    _section(L, "obstacles", [charts.get("speed_obstacles"), charts.get("effort_jitter")], [T["obstacles"]])
    _section(L, "tracking", [charts.get("tracking")], [T["tracking"]])
    _section(L, "control", [charts.get("control_at_speed")], [T["control"]])
    if A["fam_stats"]:
        _section(L, "monte_carlo", [charts.get("monte_carlo")], [T["monte_carlo"]])
        if T["mc_failed"]["rows"]:
            L += ["### Seeds that fell", "", "Each failed seed with what it drew. Shove directions are relative "
                  "to the course (forward = along the 100 m line, left = +90°). Replay any of them exactly with "
                  "`bash -c \"$(python -c 'import json;print(json.load(open(\"runs/<run folder>/spec.json\"))"
                  "[\"command\"])')\"`.", ""]
            L += _md_table(T["mc_failed"], legend=False)
    if T["sim2real"]["rows"]:
        _section(L, "sim2real", [charts.get("sim2real")], [T["sim2real"]])
        L += ["<details><summary>All numbers for every perturbed run</summary>", ""]
        L += _md_table(T["sim2real_detail"]) + ["</details>", ""]
    L += _collision_md(A, T, charts)
    if T["joint_groups"]["rows"]:
        _section(L, "joint_limits", [], [T["joint_groups"], T["joint_stages"]])
        if T["joint_runs"]["rows"]:
            L += ["### Runs with the most hard hits", ""]
            L += _md_table(T["joint_runs"], legend=False)
    if T["beyond_spec"]["rows"]:
        _section(L, "beyond_spec", [], [T["beyond_spec"]])
    rc = meta.get("readme_check")
    if rc and rc.get("passes"):
        title, what, how, read = G.STAGES["readme"]
        L += [f"## {title}", "", f"**What this tests.** {what}", "", f"**How it was run.** {how}", "",
              "| Pass | Runs | Falls | Which commands fell |", "|---|---|---|---|"]
        for p, v in rc["passes"].items():
            L.append(f"| {p} | {v['n']} | {v['falls']} | {'; '.join(v.get('fallen', [])) or '–'} |")
        L += ["", f"Full output: `readme_check/` (figures, runs.csv, log).", ""]
    if out is not None and (out / "command_suite.mp4").exists():
        L += ["## Command suite", "", "**What this tests.** What the policy does for every basic command, as video: always "
              "the same 21 short clips (forward -1..8 m/s, lateral +-0.5, yaw -1.5..1.5, two turns), flat checker floor, "
              "wheel mu 0.4, static camera, command / measurement overlay. Clip n is run `cs_nn`.", "",
              "[command_suite.mp4](command_suite.mp4)", ""]
    L += ["## Glossary", "", "Every column used in this report:", ""]
    L += [f"- **{h}** — {m}" + (f" *Better: {b}.*" if b else "") for h, m, b in G.COLUMNS.values() if m]
    L += ["", "**Files.** `runs/<run folder>/` holds, for every simulated run: `spec.json` (the exact command line "
          "— re-run it to reproduce the run bit-for-bit), `log.txt`, `trace.csv` (position, speed, attitude every "
          "20 ms), `metrics.json` (full torque / contact / energy analytics), `record.json` (the numbers in this "
          "report) and `video.mp4` when recorded. `runs.csv` has every run's numbers in one table; "
          "`summary.json` is the machine-readable version of this page.", ""]
    return "\n".join(L)


def render_html(md: str, out: Path, meta: dict, A: dict) -> str:
    import html as H
    import re
    body = []
    in_tbl, in_code = False, False
    for line in md.splitlines():
        if line.startswith("```"):
            body.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            body.append(H.escape(line))
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-") for c in cells):
                continue
            if not in_tbl:
                body.append('<div class="tw"><table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in cells)
                            + "</tr></thead><tbody>")
                in_tbl = True
            else:
                body.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_tbl:
            body.append("</tbody></table></div>")
            in_tbl = False
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line)
        if m:
            p = out / m.group(1)
            b64 = base64.b64encode(p.read_bytes()).decode() if p.exists() else ""
            body.append(f'<figure><img alt="chart" src="data:image/png;base64,{b64}"/></figure>')
        elif line.strip().startswith(("<details", "</details", "<summary")):
            body.append(line.strip())
        elif line.startswith("### "):
            body.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("# "):
            body.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("- "):
            body.append(f"<p class='li'>• {_inline(line[2:])}</p>")
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
    if in_tbl:
        body.append("</tbody></table></div>")
    suite_vid = out / "command_suite.mp4"
    if suite_vid.exists():
        body.append("<h2>Command suite</h2><p>The same 21 clips in every report: forward -1..8 m/s, lateral &plusmn;0.5, "
                    "yaw -1.5..1.5, two turns (flat floor, wheel &mu; 0.4, static camera). Clip n = run <code>cs_nn</code>.</p>"
                    f"<figure><video controls preload='metadata' src='{suite_vid.name}'></video>"
                    "<figcaption>command_suite.mp4</figcaption></figure>")
    vids = sorted(v for v in out.glob("runs/*/video.mp4") if not v.parent.name.startswith("cs_"))
    if vids:
        body.append("<h2>Videos</h2><div class='vids'>")
        for v in vids:
            rel = v.relative_to(out)
            body.append(f"<figure><video controls preload='none' src='{rel}'></video>"
                        f"<figcaption>{v.parent.name}</figcaption></figure>")
        body.append("</div>")
    css = f"""
:root {{ color-scheme: light; --surface:{SURFACE}; --ink:{INK}; --ink2:{INK2}; --grid:{GRID}; }}
body {{ background:var(--surface); color:var(--ink); font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;
       max-width:1280px; margin:0 auto; padding:24px 16px; }}
h1 {{ font-size:22px; margin:0 0 4px }} h2 {{ font-size:17px; margin:32px 0 8px; border-bottom:1px solid var(--grid);
padding-bottom:4px }}
p {{ margin:6px 0; color:var(--ink) }} p.li {{ margin:2px 0 2px 8px }}
.tw {{ overflow-x:auto; margin:8px 0 16px }} table {{ border-collapse:collapse; font-size:12.5px; }}
th, td {{ padding:4px 8px; border-bottom:1px solid var(--grid); text-align:left; white-space:nowrap }}
th {{ color:var(--ink2); font-weight:600 }} td:first-child {{ white-space:normal; min-width:90px }}
code {{ background:#f0efec; padding:1px 4px; border-radius:3px; font-size:12px }}
pre {{ background:#f0efec; padding:12px; overflow-x:auto; font-size:12px }}
figure {{ margin:12px 0 }} img {{ max-width:100%; height:auto }}
h3 {{ font-size:15px; margin:20px 0 6px }}
details {{ margin:4px 0 14px; padding:6px 10px; background:#f5f4f1; border-radius:4px }}
summary {{ cursor:pointer; color:var(--ink2); font-weight:600 }}
details p.li {{ white-space:normal }}
.vids {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px }}
video {{ width:100% }} figcaption {{ font-size:12px; color:var(--ink2) }}
.PASS {{ color:{GOOD}; font-weight:700 }} .FAIL {{ color:{CRIT}; font-weight:700 }}
.WARN {{ color:#a06a00; font-weight:700 }} .INFO {{ color:var(--ink2); font-weight:700 }}
"""
    html = "\n".join(body)
    for s in ("PASS", "WARN", "FAIL", "INFO"):
        html = html.replace(f"<b>{s}</b>", f"<span class='{s}'>{s}</span>")
    title = f"Benchmark — {meta['submission']['name']}"
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{H.escape(title)}</title><style>{css}</style>"
            f"</head><body>{html}</body></html>")


def _inline(s: str) -> str:
    import html as H
    import re
    s = H.escape(s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href='\2'>\1</a>", s)
    return s


def flat_csv(recs, path: Path):
    keys = []
    for r in recs:
        for k in r:
            if k not in keys and not k.startswith("_") and k != "tags":
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys + ["tags"])
        for r in recs:
            w.writerow([json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for k in keys]
                       + [json.dumps(r.get("tags"))])


def build_report(out: Path) -> dict:
    meta, contract, recs_all = load(out)
    # the command-suite clips are video only: keep them out of every verdict / count (self-collision of 262, falls of 114, ...)
    # so the scored numbers stay comparable with runs benchmarked before the clips existed; they stay in runs.csv
    recs = [r for r in recs_all if r.get("stage") not in ("command_suite", "limits")]
    A = analyse(meta, contract, recs, out)
    T = build_tables(meta, recs, A)
    T["limits"] = limits_table(recs_all)
    st = lambda s: [r for r in recs if r["stage"] == s]  # noqa: E731
    charts = {
        "speed_top": chart_speed_multiples(out, sorted(st("top_speed"), key=lambda r: -r["cmd_vx"]),
                                           "speed_top", "100 m flat dash (dashed = command)"),
        "speed_obstacles": chart_speed_multiples(out, st("obstacles"), "speed_obstacles",
                                                 "Max-command runs on obstacles / disturbances (dashed = command)"),
        "tracking": chart_tracking(out, st("tracking")),
        "control_at_speed": chart_control_heatmaps(out, st("control")),
        "monte_carlo": chart_mc(out, A["fam_stats"], st("monte_carlo")),
        "sim2real": chart_sim2real(out, recs),
        "collisions": chart_collisions(out, A["stats"].get("collisions")),
        "effort_jitter": chart_effort(out, recs),
    }
    md = render_md(meta, A, T, charts, out=out)
    (out / "report.md").write_text(md)
    (out / "report.html").write_text(render_html(md, out, meta, A))
    flat_csv(recs_all, out / "runs.csv")
    summary = {"meta": meta, "contract": contract, "verdicts": A["verdicts"], "stats": A["stats"],
               "tables": T}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: None))
    return summary


if __name__ == "__main__":
    s = build_report(Path(sys.argv[1]))
    for v in s["verdicts"]:
        print(f"{STATUS_ICON[v['status']]} {v['status']:<4s} {v['area']}: {v['text']}")
