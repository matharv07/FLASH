"""Opt-in motor stress stages: single-motor dropout and thermal derate.

They are NOT part of any profile and are kept out of every verdict and count (several cases are built to break the
robot, e.g. a dead motor). Weak / slow motors, gains and delay are NOT repeated here: the sim2real stage covers them.

    python benchmark/run_benchmark.py --submission <dir> --stages motor_dropout,thermal_derate --readme none --no-video

Output: <out>/motor_stress.md, <out>/motor_stress.json and plots in <out>/motor_stress_plots/.

  motor_dropout   (17 runs) from the 2026-11-25 test: 4.5 m/s dash on flat with the heading autopilot, battery sag on,
                  one motor's torque curve scaled from t = 5 s, 12 s runs. Every front-left and rear-left motor at 0.5
                  and dead, plus the no-failure baseline (right side not run; the policy need not be symmetric). All original cases are in.
  thermal_derate  (6 runs) a no-derate reference, hot-start dash and brake and warm 10 cm blocks (2026-11-23), 60 s
                  back-to-back warm (2026-11-23), 60 s hot start at fold-back onset 0.55 (2026-11-26).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import suite

STAGES = ("motor_dropout", "thermal_derate")

LEGS = ("FL", "RL")
PARTS = ("hip", "thigh", "calf", "wheel")
FAIL_T, DROP_V, DROP_S = 5.0, 4.5, 12.0
ORIGINAL_DROPOUT = {("FL_calf", 0.5), ("FL_thigh", 0.5), ("FL_calf", 0.0), ("FL_thigh", 0.0), ("RL_calf", 0.0),
                    ("FL_hip", 0.0), ("FL_wheel", 0.0), ("RL_wheel", 0.0)}      # + the no-failure baseline
FALL_Z, FALL_DEG = 0.22, 45.0       # the original test's fall rule: base below 0.22 m, or roll / pitch past 45 deg


def _spec(rid, stage, scene, cmd, duration, autopilot=True, extra=(), **tags):
    return suite.RunSpec(rid, stage, scene, (float(cmd), 0.0, 0.0), float(duration), autopilot=autopilot, seed=0,
                         extra=list(extra), tags={"label": rid, **tags})


def specs(sub, stages) -> list:
    vmax = float(sub.vx[1])
    out = []
    if "motor_dropout" in stages:
        v = min(DROP_V, vmax)
        out.append(_spec("md_none", "motor_dropout", "flat", v, DROP_S, extra=["--sag"], joint=None, scale=1.0,
                         original=True))
        for leg in LEGS:
            for part in PARTS:
                for k in (0.5, 0.0):
                    j = f"{leg}_{part}"
                    out.append(_spec(f"md_{j}_{int(k * 100):02d}", "motor_dropout", "flat", v, DROP_S,
                                     extra=["--sag", "--joint-fail", f"{j}_joint", f"{k:g}", f"{FAIL_T:g}"],
                                     joint=j, scale=k, original=(j, k) in ORIGINAL_DROPOUT))
    if "thermal_derate" in stages:
        v = min(6.5, vmax)
        s = "thermal_derate"
        out += [
            _spec("td_reference_no_derate", s, "flat", v, 20, extra=["--sag"]),
            _spec("td_dash_hot", s, "flat", v, 20, extra=["--derate", "hot", "--sag"]),
            _spec("td_brake_hot", s, "flat", v, 16, autopilot=False,
                  extra=["--derate", "hot", "--sag", "--cmd-step-t", "10", "--cmd-step-vel", "0", "0", "0"]),
            _spec("td_blocks10_warm", s, "blocks10", v, 20, extra=["--derate", "warm", "--sag"]),
            _spec("td_back_to_back_warm_60s", s, "flat", v, 60, extra=["--derate", "warm", "--sag"]),
            _spec("td_heat_hot_60s_onset055", s, "flat", v, 60, extra=["--derate", "hot", "--derate-onset", "0.55"]),
        ]
    return out


# --------------------------------------------------------------------------- analysis


def _trace(d: Path):
    f = d / "trace.csv"
    return np.genfromtxt(f, delimiter=",", names=True) if f.exists() else None


def _v5state(d: Path) -> dict:
    f = d / "log.txt"
    if f.exists():
        for line in reversed(f.read_text(errors="ignore").splitlines()):
            if line.startswith("[V5STATE]"):
                return json.loads(line.split(" ", 1)[1])
    return {}


def score(spec, out: Path) -> dict:
    d = out / "runs" / spec.rid
    row = {"rid": spec.rid, "stage": spec.stage, "cmd": spec.cmd[0], **spec.tags}
    tr = _trace(d)
    if tr is None or tr.size < 10:
        return {**row, "error": "no trace (see log.txt)"}
    t = tr["t"]
    down = (tr["base_z"] < FALL_Z) | (np.abs(tr["roll_deg"]) > FALL_DEG) | (np.abs(tr["pitch_deg"]) > FALL_DEG)
    fell = bool(down.any())
    row.update(fell=fell, t_fall=float(t[np.argmax(down)]) if fell else None,
               v_mean_late=float(tr["vfwd_body"][t > min(6.0, t[-1] / 2)].mean()),
               distance_m=float(tr["base_x"][-1] - tr["base_x"][0]), max_roll_deg=float(np.abs(tr["roll_deg"]).max()))
    if spec.stage == "motor_dropout":
        pre, post, after = (t > 3) & (t < FAIL_T), t > 7, t > FAIL_T
        if after.any() and post.any():
            yaw = np.unwrap(np.radians(tr["yaw_deg"]))
            row.update(v_pre=float(tr["vfwd_body"][pre].mean()), v_post=float(tr["vfwd_body"][post].mean()),
                       z_post=float(tr["base_z"][post].mean()), max_roll_deg=float(np.abs(tr["roll_deg"][after]).max()),
                       lateral_m=float(tr["base_y"][-1]),
                       heading_drift_deg=float(np.degrees(yaw[-1] - yaw[after][0])))
    st = _v5state(d)
    row.update({k: st[k] for k in ("T_max", "derate_min", "derate_joint", "v_bus_mean", "v_bus_min", "i_bus_max")
                if st.get(k) is not None})
    return row


def _table(rows, cols) -> list[str]:
    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "YES" if v else "no"
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    L = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    return L + ["| " + " | ".join(fmt(r.get(k)) for _, k in cols) + " |" for r in rows]


def _plot_speed(rows, out: Path, stage: str, pdir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    nc = 4
    nr = (n + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 2.3 * nr), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, r in zip(axs.ravel(), rows):
        tr = _trace(out / "runs" / r["rid"])
        ax.set_title(r["rid"] + (f"  FELL {r['t_fall']:.1f} s" if r.get("fell") else ""), fontsize=8,
                     color="#b3261e" if r.get("fell") else "black")
        if tr is None:
            continue
        ax.plot(tr["t"], tr["cmd_vx"], color="#888888", lw=0.9, ls="--", label="command")
        ax.plot(tr["t"], tr["vfwd_body"], color="#2a6fdb", lw=1.0, label="forward speed")
        if stage == "motor_dropout" and r.get("joint"):
            ax.axvline(FAIL_T, color="#b3261e", lw=0.8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    axs[0][0].legend(fontsize=7)
    fig.supxlabel("time [s]")
    fig.supylabel("m/s")
    fig.tight_layout()
    name = f"{stage}_speed.png"
    fig.savefig(pdir / name, dpi=110)
    plt.close(fig)
    return name


def _plot_dropout_summary(rows, pdir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    joints = [f"{leg}_{p}" for leg in LEGS for p in PARTS]
    by = {(r.get("joint"), r.get("scale")): r for r in rows}
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    for ax, k, lab in ((axs[0], 0.5, "one motor at 50 % torque"), (axs[1], 0.0, "one motor dead")):
        for i, j in enumerate(joints):
            r = by.get((j, k))
            if not r or "v_post" not in r:
                continue
            ax.bar(i, r["v_post"], color="#b3261e" if r["fell"] else "#2a6fdb")
            if r["fell"]:
                ax.text(i, max(r["v_post"], 0) + 0.08, f"fell\n{r['t_fall']:.1f} s", ha="center", fontsize=7)
        base = by.get((None, 1.0))
        if base and "v_post" in base:
            ax.axhline(base["v_post"], color="#555555", lw=0.9, ls="--", label="no failure")
            ax.legend(fontsize=8)
        ax.set_title(f"{lab} from t = {FAIL_T:g} s: mean forward speed after 7 s (red = fell)", fontsize=10)
        ax.set_ylabel("m/s")
        ax.grid(axis="y", alpha=0.3)
    axs[1].set_xticks(range(len(joints)), joints, rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(pdir / "motor_dropout_summary.png", dpi=120)
    plt.close(fig)
    return "motor_dropout_summary.png"


def write(out: Path, run_specs) -> None:
    mine = [s for s in run_specs if s.stage in STAGES]
    if not mine:
        return
    pdir = out / "motor_stress_plots"
    pdir.mkdir(exist_ok=True)
    rows = [score(s, out) for s in mine]
    (out / "motor_stress.json").write_text(json.dumps(rows, indent=2))
    L = ["# Motor stress tests", "",
         "Opt-in stages, not part of any verdict. Fall rule: base below 0.22 m, or roll / pitch past 45 degrees.", ""]
    common = [("case", "rid"), ("cmd m/s", "cmd"), ("fell", "fell"), ("at s", "t_fall")]
    cols = {
        "motor_dropout": [("case", "rid"), ("motor", "joint"), ("torque x", "scale"), ("in original 9", "original"),
                          ("fell", "fell"), ("at s", "t_fall"), ("v before", "v_pre"), ("v after", "v_post"),
                          ("z after m", "z_post"), ("max roll deg", "max_roll_deg"), ("lateral m", "lateral_m"),
                          ("heading drift deg", "heading_drift_deg"), ("error", "error")],
        "thermal_derate": common + [("late m/s", "v_mean_late"), ("distance m", "distance_m"), ("T max C", "T_max"),
                                    ("lowest derate", "derate_min"), ("on joint", "derate_joint"),
                                    ("bus V mean", "v_bus_mean"), ("bus V min", "v_bus_min"),
                                    ("current max A", "i_bus_max"), ("error", "error")],
    }
    for stage in STAGES:
        sr = [r for r in rows if r["stage"] == stage]
        if not sr:
            continue
        ok = [r for r in sr if "error" not in r]
        L += [f"## {stage}", "", f"{sum(not r['fell'] for r in ok)} of {len(ok)} runs stayed up"
              + (f"; {len(sr) - len(ok)} produced no trace." if len(sr) > len(ok) else "."), ""]
        if stage == "motor_dropout":
            for k, lab in ((0.5, "at 50 %"), (0.0, "dead")):
                g = [r for r in ok if r.get("scale") == k]
                if g:
                    fallen = ", ".join(r["joint"] for r in g if r["fell"]) or "none"
                    L += [f"- One motor {lab}: stayed up in {sum(not r['fell'] for r in g)} of {len(g)}; falls: {fallen}."]
            L += ["", f"![](motor_stress_plots/{_plot_dropout_summary(ok, pdir)})", ""]
        if ok:
            L += [f"![](motor_stress_plots/{_plot_speed(ok, out, stage, pdir)})", ""]
        L += _table(sr, cols[stage]) + [""]
    (out / "motor_stress.md").write_text("\n".join(L))
    print(f"    motor stress: {out / 'motor_stress.md'}", flush=True)
