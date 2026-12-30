#!/usr/bin/env python3
"""Plots of the DHAV-Hy motor model v3 (motor_model.py CURRENT BEST FIT) against the superseded v2 envelope and the
starter repo's linear law.

    python scripts/plot_motor_model.py [--out docs/figures/motor_model]

Writes
  motor_envelopes.png   torque-speed envelope per actuator group (v3 with its corner band, at the 27.5 V sweep bus and at
                        the 25.2 V nominal pack; v2; repo law)
  motor_power.png       drive-side mechanical power vs speed (hip/thigh, calf)
  motor_headroom.png    torque headroom of v3 over v2 and over the repo law vs speed, at 27.5 / 25.2 / 24.0 V
  motor_model.json      every number shown

Voltage convention: v3 leg speeds are quoted at 27.5 V (HW_V_REF), the repo law and v2 at 25.2 V (V_SPEC); every model's
no-load speed scales with V_bus / V_ref, capped at 1.0 (v4 v_scale_max: no motor runs faster than its quoted data).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from xterra_loco.mjlab.assets.dhav1w import motor_model as M  # noqa: E402
except ImportError:  # standalone "motor model/" folder
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import motor_model as M  # noqa: E402

INK, MUTED, GRID = "#1d2433", "#5b6475", "#e5e7eb"
V3, V3B, V2, REPO = "#1f6feb", "#7aa7f5", "#7a4fd6", "#c2410c"


def model(name: str, key: str):
    """(F, w_nl at its reference bus, k, V_ref) of one joint group under one model."""
    g = 2.0 if key == "calf" else 1.0
    if key == "wheel":
        if name == "repo":
            return M.WHEEL.peak_torque, M.WHEEL.no_load_speed, 0.0, M.V_SPEC
        return M.WHEEL.peak_torque, M.WHEEL.no_load_speed, M.WHEEL_CORNER_FRAC, M.V_SPEC
    if name == "repo":
        s = M.SPECS[key]
        return s.peak_torque, s.no_load_speed, 0.0, M.V_SPEC
    if name == "v2":
        return M.V2_LEG_PEAK * g, M.V2_LEG_NOLOAD / g, M.V2_CORNER_FRAC, M.V_SPEC
    return M.HW_LEG_PEAK * g, M.HW_LEG_NOLOAD / g, M.HW_CORNER_FRAC, M.HW_V_REF


def drive(w, F, vnl, k, vref, v_bus=None, cap=True):
    """Drive-side torque limit (>= 0) at speed w >= 0 and bus v_bus (default: the model's own reference)."""
    s = 1.0 if v_bus is None else v_bus / vref
    if cap:
        s = min(s, 1.0)
    v = vnl * s
    S = F / (1.0 - k)
    return np.clip(np.minimum(F, S * (1.0 - np.asarray(w, dtype=float) / v)), 0.0, None)


def envelope(w, F, vnl, k):
    S = F / (1.0 - k)
    vlim = vnl * (1 + F / S)
    wc = np.clip(w, -vlim, vlim)
    return np.maximum(-F, S * (-1 - wc / vnl)), np.minimum(F, S * (1 - wc / vnl))


def style(ax, title):
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.grid(color=GRID, lw=0.6)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel("joint speed (rad/s)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fig_envelopes(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, key in zip(axes, ("thigh", "calf", "wheel")):
        F, vnl, k, vref = model("v3", key)
        wmax = vnl * 1.35
        w = np.linspace(-wmax, wmax, 1201)
        if key != "wheel":
            lo_a, hi_a = envelope(w, F, vnl, M.HW_CORNER_BAND[0])
            lo_b, hi_b = envelope(w, F, vnl, M.HW_CORNER_BAND[1])
            ax.fill_between(w, np.minimum(hi_a, hi_b), np.maximum(hi_a, hi_b), color=V3B, alpha=0.35, lw=0,
                            label=f"v3 corner band {M.HW_CORNER_BAND[0]:.2f}-{M.HW_CORNER_BAND[1]:.2f}")
            ax.fill_between(w, np.minimum(lo_a, lo_b), np.maximum(lo_a, lo_b), color=V3B, alpha=0.35, lw=0)
            lo, hi = envelope(w, F, vnl, k)
            ax.plot(w, hi, color=V3, lw=2.2, label=f"v3 @ {vref:.1f} V (measured)")
            ax.plot(w, lo, color=V3, lw=2.2)
            lo, hi = envelope(w, F, vnl * M.V_SPEC / vref, k)
            ax.plot(w, hi, color=V3, lw=1.2, ls="--", label=f"v3 @ {M.V_SPEC} V nominal pack")
            ax.plot(w, lo, color=V3, lw=1.2, ls="--")
            F2, v2, k2, _ = model("v2", key)
            lo, hi = envelope(w, F2, v2, k2)
            ax.plot(w, hi, color=V2, lw=1.4, label="v2 (Nov 19, superseded)")
            ax.plot(w, lo, color=V2, lw=1.4)
        else:
            lo_a, hi_a = envelope(w, F, vnl, M.WHEEL_CORNER_BAND[0])
            lo_b, hi_b = envelope(w, F, vnl, M.WHEEL_CORNER_BAND[1])
            ax.fill_between(w, np.minimum(hi_a, hi_b), np.maximum(hi_a, hi_b), color=V3B, alpha=0.35, lw=0,
                            label=f"assumed corner band {M.WHEEL_CORNER_BAND[0]:.2f}-{M.WHEEL_CORNER_BAND[1]:.2f}")
            ax.fill_between(w, np.minimum(lo_a, lo_b), np.maximum(lo_a, lo_b), color=V3B, alpha=0.35, lw=0)
            lo, hi = envelope(w, F, vnl, k)
            ax.plot(w, hi, color=V3, lw=2.2, label=f"current (assumed k {k:.3f}, unchanged)")
            ax.plot(w, lo, color=V3, lw=2.2)
        Fr, vr, kr, _ = model("repo", key)
        lo, hi = envelope(w, Fr, vr, kr)
        ax.plot(w, hi, color=REPO, lw=1.4, ls=":", label="starter repo law")
        ax.plot(w, lo, color=REPO, lw=1.4, ls=":")
        ax.set_xlim(-wmax, wmax)
        ax.set_ylim(-1.3 * F, 1.3 * F)
        ax.set_ylabel("torque limit (N·m)")
        style(ax, {"thigh": "hip / thigh (G = 10)", "calf": "calf (x2 transmission)", "wheel": "wheel (QDD A2, no data)"}[key])
        ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    fig.suptitle("DHAV-Hy actuator envelopes: v3 (xTerra torque-sensor P50 fit) vs v2 vs starter repo law", color=INK)
    fig.savefig(out / "motor_envelopes.png", dpi=150)
    plt.close(fig)


def fig_power(out: Path) -> dict:
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for ax, key in zip(axes, ("thigh", "calf")):
        F, vnl, k, vref = model("v3", key)
        w = np.linspace(0, vnl * 1.02, 2000)
        res[key] = {}
        for name, col, ls in (("v3", V3, "-"), ("v2", V2, "-"), ("repo", REPO, ":")):
            p = model(name, key)
            P = drive(w, *p) * w
            ax.plot(w, P, color=col, lw=2 if name == "v3" else 1.4, ls=ls, label=name)
            res[key][name] = {"peak_w": float(P.max()), "at_rad_s": float(w[P.argmax()])}
        Pn = drive(w, F, vnl, k, vref, v_bus=M.V_SPEC) * w
        ax.plot(w, Pn, color=V3, lw=1.2, ls="--", label=f"v3 @ {M.V_SPEC} V")
        res[key]["v3_at_25.2V"] = {"peak_w": float(Pn.max()), "at_rad_s": float(w[Pn.argmax()])}
        ax.set_ylabel("drive power (W)")
        style(ax, f"{key}: mechanical power on the drive edge")
        ax.legend(fontsize=8, frameon=False)
    fig.savefig(out / "motor_power.png", dpi=150)
    plt.close(fig)
    return res


def fig_headroom(out: Path) -> dict:
    res = {}
    buses = (M.HW_V_REF, M.V_SPEC, 24.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    for col, key in enumerate(("thigh", "calf")):
        F, vnl, k, vref = model("v3", key)
        w = np.linspace(0, vnl, 1000)
        res[key] = {}
        for row, other in enumerate(("v2", "repo")):
            ax = axes[row, col]
            for vb, ls in zip(buses, ("-", "--", ":")):
                d = drive(w, *model("v3", key), v_bus=vb) - drive(w, *model(other, key), v_bus=vb)
                ax.plot(w, d, color=V3 if other == "v2" else REPO, ls=ls, lw=1.6, label=f"bus {vb:.1f} V")
                neg = w[d < -1e-6]
                res[key][f"vs_{other}_{vb:.1f}V"] = {
                    "max_gain_nm": float(d.max()), "max_loss_nm": float(-min(d.min(), 0.0)),
                    "loss_band_rad_s": [float(neg.min()), float(neg.max())] if len(neg) else None}
            ax.set_ylabel("v3 minus %s (N·m)" % other)
            style(ax, f"{key}: v3 headroom over {other} (positive = v3 stronger)")
            ax.legend(fontsize=8, frameon=False)
    fig.savefig(out / "motor_headroom.png", dpi=150)
    plt.close(fig)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "motor_model"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_envelopes(out)
    data = {
        "model": "v3 (2026-11-22): xTerra torque-sensor P50 fit, G=10 leg actuator, all 12 units",
        "legs": {"peak_nm": M.HW_LEG_PEAK, "corner_rad_s": M.HW_LEG_CORNER_SPEED, "no_load_rad_s": M.HW_LEG_NOLOAD,
                 "corner_frac": M.HW_CORNER_FRAC, "corner_band": M.HW_CORNER_BAND, "v_ref": M.HW_V_REF,
                 "saturation_nm": M.HW_LEG_PEAK / (1 - M.HW_CORNER_FRAC), "calf_transmission": 2.0,
                 "compensate_passive": M.HW_COMPENSATE_PASSIVE},
        "wheel": {"peak_nm": M.WHEEL.peak_torque, "no_load_rad_s": M.WHEEL.no_load_speed,
                  "corner_frac_assumed": M.WHEEL_CORNER_FRAC, "corner_band": M.WHEEL_CORNER_BAND, "v_ref": M.V_SPEC},
        "superseded_v2_legs": {"peak_nm": M.V2_LEG_PEAK, "no_load_rad_s": M.V2_LEG_NOLOAD, "corner_frac": M.V2_CORNER_FRAC},
        "repo_law": {"hip_thigh": [M.SPECS["thigh"].peak_torque, M.SPECS["thigh"].no_load_speed],
                     "calf": [M.SPECS["calf"].peak_torque, M.SPECS["calf"].no_load_speed]},
        "power": fig_power(out),
        "headroom": fig_headroom(out),
    }
    (out / "motor_model.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {out}/ (motor_envelopes.png, motor_power.png, motor_headroom.png, motor_model.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
