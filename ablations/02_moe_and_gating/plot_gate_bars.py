#!/usr/bin/env python3
"""Grouped bar chart: gate weight of each expert at every commanded speed 1..10 m/s, Model 4 and the distilled policy."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports/gate_speed_table"
sys.path.insert(0, str(Path("/home/vishesh/test-time-alignment/dhav-bench/benchmark")))
import csv
PEAK = {}
for key in ("Model_4", "Distilled"):
    PEAK[key] = {}
    for rd in sorted((R / key / "peak" / "runs").glob("pk_v*")):
        rec = __import__("json").loads((rd / "record.json").read_text())
        PEAK[key][float(rd.name[4:])] = (rec.get("peak_v"), bool(rec.get("fell")))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
NAMES = ["expert 1", "expert 2", "expert 3 (fast)", "expert 4 (manoeuvre)"]
V = list(range(1, 11))
fig, axs = plt.subplots(2, 1, figsize=(16, 8.6), facecolor=SURFACE, sharex=False)
for ax, (title, key) in zip(axs, (("Model 4 (latent gate)", "Model_4"), ("Command-gated + distilled", "Distilled"))):
    W = np.array([np.load(R / key / "gate" / f"flat_v{v}_s0" / "gate.npz")["w"] for v in V], dtype=object)
    M = np.array([w[min(100, len(w) // 3):].mean(0) for w in W])
    x = np.arange(len(V)); bw = 0.2
    ax.set_facecolor(SURFACE)
    for k in range(4):
        ax.bar(x + (k - 1.5) * bw, M[:, k], bw * 0.92, color=COL[k], label=NAMES[k], zorder=3)
    ax.axhline(0.25, color="#8d8c86", lw=0.8, ls="--", zorder=2)
    ax.text(-0.62, 0.255, "uniform = 0.25", fontsize=8, color=INK2, ha="left", va="bottom")
    ax.set_ylim(0, 1.0); ax.set_ylabel("gate weight", color=INK2)
    ax.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=12)
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b9b8b2")
    ax.tick_params(colors=INK2)
    ax.set_xticks(x)
    labs = []
    for v in V:
        pk, fell = PEAK[key][float(v)]
        labs.append(f"{v} m/s\npeak {float(pk):.2f}" + (" (fell)" if fell else ""))
    ax.set_xticklabels(labs, fontsize=9)
    ax.axvline(5.5, color="#b9b8b2", lw=0.7, ls=":")
axs[0].legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=10)
axs[0].set_xlabel("commanded forward speed (flat, straight, autopilot)", color=INK2)
axs[1].set_xlabel("commanded forward speed (flat, straight, autopilot); dotted line = end of the trained range (6.8 m/s): commands to its right are extrapolation", color=INK2)
fig.suptitle("Gate weight of each expert at every commanded speed", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = R / "gate_bars.png"; fig.savefig(out, dpi=130, facecolor=SURFACE); print("wrote", out)
