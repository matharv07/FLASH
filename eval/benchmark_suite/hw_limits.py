#!/usr/bin/env python3
"""How often does a policy ask for what the hardware cannot do? Every joint, every benchmark trial (evaluation only).

It hooks the benchmark's own logger (scripts/_analytics.py in the simulator repository) without editing it. Each trial saves
a small `limits.npz` beside its `record.json`. No model, deploy.yaml or simulator file is changed.

  bench   run the 269-trial benchmark and record the counts in the same pass (used by `bench_p2efix.sh full`)
  fill    for a FINISHED benchmark: rerun only trials missing limits.npz and keep only that file. Use the SAME machine
          and software as the benchmark: a rerun that does not reproduce the saved result is rejected
  report  tables and plots from the saved files

From the repository root (results must sit in <res>/standard/<model>/):
  XT_MOTOR_CURVE=hardware python tools/hw_limits.py bench --submission <folder> --name M --profile standard \
      --no-video --failure-videos 0 --workers 8 --out reports/limits_run/standard/M
  python tools/hw_limits.py report --res reports/limits_run M          # -> reports/limits_run/limits/
Needs the benchmark's default fork engine (Linux). Evaluation only: it reads the logger, it changes nothing.

Measures, per joint, counted per 20 ms control step (an "instance") and as % of time, before any fall, mud excluded:
  target   the policy's target is beyond the limit: legs = angle outside the robot XML range; wheels = speed above 40
  w45      wheels only: speed target above 45 rad/s (zero-torque speed)
  speed    the joint really moves faster than its limit: hip / thigh 24.3, calf 12.15 (official), wheel 40 rad/s
  torque   the torque the controller asks for is more than 0.5 N·m beyond the simulated motor's limit at that speed
  stop     legs only: the joint is really past its XML range
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# inside the simulator repository (tools/ folder), or beside it in the local workspace; XT_SIM_ROOT overrides
SIM = ROOT if (ROOT / "benchmark/run_benchmark.py").exists() else ROOT / "atharv3_baseline/repo"
if os.environ.get("XT_SIM_ROOT"):
    SIM = Path(os.environ["XT_SIM_ROOT"]).resolve()
LEG_NOLOAD = {"hip": 24.3, "thigh": 24.3, "calf": 12.15}
WHEEL_MAX, WHEEL_NOLOAD, TORQUE_TOL, ANGLE_TOL = 40.0, 45.0, 0.5, 1e-4
MEASURES = {"target": "target beyond limit", "w45": "wheel target > 45", "speed": "faster than limit",
            "torque": "torque beyond motor", "stop": "past joint stop"}
LEG_ONLY, WHEEL_ONLY = {"stop"}, {"w45"}


# --------------------------------------------------------------------------- logging hook
def install() -> None:
    """Patch the simulator's Analytics class in THIS process (fork children inherit it)."""
    # the simulator copy's own packages first (another xterra_loco may also be importable on this machine)
    for p in (str(SIM), str(SIM / "scripts")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    os.environ["PYTHONPATH"] = str(SIM)
    import _analytics
    A = _analytics.Analytics
    if getattr(A, "_xt_limits", False):
        return
    log_policy0, log_sim0, write0 = A.log_policy, A.log_sim, A.write

    def state(self):
        if not hasattr(self, "_xl"):
            kind = [nm.split("_")[1] for nm in self.names]
            jr = np.asarray(self.jrange, dtype=np.float64).reshape(len(kind), 2)
            self._xl = dict(wheel=np.array([k == "wheel" for k in kind]), lo=jr[:, 0], hi=jr[:, 1],
                            vmax=np.array([LEG_NOLOAD.get(k, WHEEL_MAX) for k in kind]), rows=[], cur=None)
        return self._xl

    def flush(L):
        if L["cur"] is not None:
            L["rows"].append(L["cur"])
            L["cur"] = None

    def log_policy(self, t, raw, clipped, target, *a, **k):
        L = state(self)
        flush(L)
        tg = np.asarray(target, dtype=np.float64)
        w = L["wheel"]
        with np.errstate(invalid="ignore"):
            ex = np.where(w, np.abs(tg) - WHEEL_MAX, np.maximum(L["lo"] - tg, tg - L["hi"]))
        n = len(tg)
        L["cur"] = dict(t=float(t), tgt=np.nan_to_num(np.maximum(ex, 0.0)), w45=w & (np.abs(tg) > WHEEL_NOLOAD + 1e-4),
                        sub=0, spd_n=np.zeros(n, np.int32), tq_n=np.zeros(n, np.int32), ang_n=np.zeros(n, np.int32),
                        spd=np.zeros(n), tq=np.zeros(n), ang=np.zeros(n))
        return log_policy0(self, t, raw, clipped, target, *a, **k)

    def log_sim(self, t, q, dq, tau_des, tau_app, lo, hi, *a, **k):
        L = state(self)
        c = L["cur"]
        if c is not None:
            n = len(q)
            spd = np.abs(dq) - L["vmax"]
            td = np.asarray(tau_des, dtype=np.float64)
            tq = np.maximum(td - np.broadcast_to(hi, n), np.broadcast_to(lo, n) - td)
            with np.errstate(invalid="ignore"):
                ang = np.where(L["wheel"], 0.0, np.maximum(L["lo"] - q, q - L["hi"]))
            ang = np.nan_to_num(ang)
            c["sub"] += 1
            c["spd_n"] += spd > 0
            c["tq_n"] += tq > TORQUE_TOL
            c["ang_n"] += ang > ANGLE_TOL
            np.maximum(c["spd"], spd, out=c["spd"])
            np.maximum(c["tq"], tq, out=c["tq"])
            np.maximum(c["ang"], ang, out=c["ang"])
        return log_sim0(self, t, q, dq, tau_des, tau_app, lo, hi, *a, **k)

    def write(self):
        out = write0(self)
        try:
            L = state(self)
            flush(L)
            R = L["rows"]
            if R:
                dest = Path(os.environ.get("XT_LIMITS_DEST") or self.dir) / (
                    Path(self.dir).name if os.environ.get("XT_LIMITS_DEST") else "")
                dest.mkdir(parents=True, exist_ok=True)
                st = lambda k, dt=np.float16: np.array([np.maximum(r[k], 0) for r in R], dtype=dt)
                np.savez_compressed(dest / "limits.npz", names=np.array(self.names), t=np.array([r["t"] for r in R]),
                                    sub=np.array([r["sub"] for r in R], np.int16), w45=st("w45", bool),
                                    tgt=st("tgt"), spd=st("spd"), tq=st("tq"), ang=st("ang"),
                                    spd_n=st("spd_n", np.int16), tq_n=st("tq_n", np.int16), ang_n=st("ang_n", np.int16))
        except Exception as e:  # noqa: BLE001  never break the benchmark itself
            print(f"[hw_limits] could not save limits: {e!r}", file=sys.stderr)
        return out

    A.log_policy, A.log_sim, A.write, A._xt_limits = log_policy, log_sim, write, True


def _need_fork() -> None:
    if os.environ.get("BENCH_EXEC", "fork") == "subprocess" or not hasattr(os, "fork"):
        raise SystemExit("[hw_limits] needs the benchmark's fork engine (unset BENCH_EXEC)")


def cmd_bench(argv: list[str]) -> None:
    """benchmark/run_benchmark.py with the hook installed (same arguments)."""
    import runpy
    _need_fork()
    install()
    sys.path.insert(0, str(SIM / "benchmark"))        # before scripts/, which has another run_benchmark.py
    script = str(SIM / "benchmark/run_benchmark.py")  # run by exact path for the same reason
    sys.argv = [script, *argv]
    runpy.run_path(script, run_name="__main__")


def same_run(old: dict, new: dict, tol_m: float = 0.05) -> bool:
    """Same outcome and same distance travelled: the rerun really is the run that was benchmarked."""
    if any(str(old.get(k)) != str(new.get(k)) for k in ("fell", "stalled")):
        return False
    a, b = old.get("distance_m"), new.get("distance_m")
    return a in (None, "") or b in (None, "") or abs(float(a) - float(b)) <= tol_m


def cmd_fill(a) -> None:
    """Rerun only the trials of a finished benchmark that have no limits.npz; keep nothing else."""
    import shutil
    _need_fork()
    install()
    sys.path.insert(0, str(SIM / "benchmark"))
    import runner
    import suite
    from spec import load_submission
    runs = Path(a.runs).resolve()
    sub = load_submission(Path(a.sub).resolve())
    todo = [s for s in suite.build(sub, "standard", video=False)
            if (runs / s.rid / "record.json").exists() and not (runs / s.rid / "limits.npz").exists()]
    print(f"{a.model}: {len(todo)} trials to record", flush=True)
    os.environ["XT_LIMITS_DEST"] = str(runs)
    tmp = runs.parent / ".limits_tmp"
    step = max(8, 2 * a.workers)
    rejected = []
    for i in range(0, len(todo), step):
        batch = todo[i:i + step]
        runner.run_all(batch, sub, tmp, a.workers, force=True)
        for s in batch:                                   # keep the counts only if the rerun is the same run
            new = tmp / "runs" / s.rid / "record.json"
            if not new.exists() or not same_run(json.loads((runs / s.rid / "record.json").read_text()),
                                                json.loads(new.read_text())):
                (runs / s.rid / "limits.npz").unlink(missing_ok=True)
                rejected.append(s.rid)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"{a.model}: {min(i + step, len(todo))} / {len(todo)}", flush=True)
    if rejected:
        print(f"{a.model}: {len(rejected)} of {len(todo)} reruns did NOT reproduce the saved result and were rejected "
              f"(different machine or software?), e.g. {rejected[:4]}")
    missing = [s.rid for s in todo if not (runs / s.rid / "limits.npz").exists() and s.rid not in rejected]
    if missing:
        raise SystemExit(f"{a.model}: {len(missing)} trials still have no limits.npz, e.g. {missing[:3]}")


# --------------------------------------------------------------------------- report
def _natural(name: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def summarise(runs: Path) -> dict | None:
    """Per joint totals over a model's trials (mud excluded, cut at a fall). None if nothing is recorded."""
    tot, names, n_trials, missing = None, None, 0, 0
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        rec_p, lim_p = d / "record.json", d / "limits.npz"
        if not rec_p.exists():
            continue
        rec = json.loads(rec_p.read_text())
        if str(rec.get("scene", "")).startswith("world_mud"):
            continue
        if not lim_p.exists():
            missing += 1
            continue
        z = np.load(lim_p)
        names = [str(x) for x in z["names"]]
        keep = z["t"] <= (float(rec["fell_at_s"]) if rec.get("fell") and rec.get("fell_at_s") not in (None, "") else 1e9)
        sub = z["sub"][keep].astype(np.int64)
        J = len(names)
        if tot is None:
            tot = {k: dict(n=np.zeros(J), time=np.zeros(J), trials=np.zeros(J), mx=np.zeros(J)) for k in MEASURES}
            tot["_steps"], tot["_sub"] = 0, 0
        n_trials += 1
        tot["_steps"] += int(keep.sum())
        tot["_sub"] += int(sub.sum())
        tgt, w45 = z["tgt"][keep].astype(np.float64), z["w45"][keep]
        flags = {"target": (tgt > ANGLE_TOL, tgt), "w45": (w45, tgt),
                 "speed": (z["spd_n"][keep] > 0, z["spd"][keep].astype(np.float64)),
                 "torque": (z["tq_n"][keep] > 0, z["tq"][keep].astype(np.float64)),
                 "stop": (z["ang_n"][keep] > 0, z["ang"][keep].astype(np.float64))}
        counts = {"speed": z["spd_n"][keep], "torque": z["tq_n"][keep], "stop": z["ang_n"][keep]}
        for k, (f, ex) in flags.items():
            T = tot[k]
            T["n"] += f.sum(0)
            T["time"] += counts[k].sum(0) if k in counts else f.sum(0)
            T["trials"] += f.any(0)
            if f.any():
                T["mx"] = np.maximum(T["mx"], np.where(f, ex, 0).max(0))
    if tot is None:
        return None
    wheel = np.array(["wheel" in nm for nm in names])
    for k, T in tot.items():
        if k.startswith("_"):
            continue
        T["pct"] = 100 * T["time"] / max(tot["_sub"] if k in ("speed", "torque", "stop") else tot["_steps"], 1)
        T["na"] = wheel if k in LEG_ONLY else ~wheel if k in WHEEL_ONLY else np.zeros(len(names), bool)
    return dict(names=names, tot=tot, trials=n_trials, missing=missing)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "text.color": "#191919",
                         "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe3fa", "#257de0", "#0b3d91"])
    return plt, cmap, PowerNorm(gamma=0.5, vmin=0, vmax=100)


def _heat(ax, V, NA, ann, rows, cols, cmap, norm):
    M = np.ma.masked_array(V, mask=NA)
    ax.set_facecolor("#e6e6e6")
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            txt = "n/a" if NA[i, j] else ann[i][j]
            dark = (not NA[i, j]) and norm(V[i, j]) > 0.55
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if dark else "#191919")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    return im


def _fmt_pct(p: float) -> str:
    return "0" if p == 0 else f"{p:.2f}%" if p < 1 else f"{p:.1f}%"


def cmd_report(a) -> None:
    res = Path(a.res).resolve()
    out = res / "limits"
    out.mkdir(parents=True, exist_ok=True)
    plt, cmap, norm = _plt()
    S = {}
    for m in sorted(a.models, key=_natural):
        s = summarise(res / "standard" / m / "runs") if (res / "standard" / m / "runs").is_dir() else None
        if s is None:
            print(f"{m}: no limits recorded yet (run: bash bench_p2efix.sh limits {m})")
            continue
        S[m] = s
        names, tot = s["names"], s["tot"]
        lines = [f"# {m}: requests the hardware cannot meet", "",
                 f"{s['trials']} trials (mud excluded, counted until a fall)"
                 + (f"; **{s['missing']} trials not recorded**" if s["missing"] else "") + ". "
                 "Cell = instances (20 ms steps) / % of time / trials affected / largest excess.", "",
                 "| joint | " + " | ".join(MEASURES.values()) + " |", "|---" * (len(MEASURES) + 1) + "|"]
        unit = {"target": ("rad", "rad/s"), "w45": ("", "rad/s"), "speed": ("rad/s", "rad/s"), "torque": ("N·m", "N·m"),
                "stop": ("rad", "")}
        for j, nm in enumerate(names):
            cells = []
            for k in MEASURES:
                T = tot[k]
                if T["na"][j]:
                    cells.append("–")
                elif T["n"][j] == 0:
                    cells.append("0")
                else:
                    u = unit[k][1 if "wheel" in nm else 0]
                    mx = T["mx"][j] + (WHEEL_MAX if k == "target" and "wheel" in nm else 0)
                    lab = f"max {mx:.1f} {u}" if k == "target" and "wheel" in nm else f"+{T['mx'][j]:.3g} {u}"
                    cells.append(f"{int(T['n'][j])} / {_fmt_pct(T['pct'][j])} / {int(T['trials'][j])} / {lab}")
            lines.append(f"| {nm.replace('_joint', '')} | " + " | ".join(cells) + " |")
        (out / f"{m}.md").write_text("\n".join(lines) + "\n")
        V = np.stack([tot[k]["pct"] for k in MEASURES], 1)
        NA = np.stack([tot[k]["na"] for k in MEASURES], 1)
        ann = [[f"{int(tot[k]['n'][j])}\n{_fmt_pct(tot[k]['pct'][j])}" if tot[k]["n"][j] else "0" for k in MEASURES]
               for j in range(len(names))]
        fig, ax = plt.subplots(figsize=(10, 9))
        im = _heat(ax, V, NA, ann, [n.replace("_joint", "") for n in names], list(MEASURES.values()), cmap, norm)
        fig.colorbar(im, ax=ax, label="% of time (square-root scale)")
        ax.set_title(f"{m}: requests the hardware cannot meet ({s['trials']} trials, before falls)\n"
                     "number = 20 ms steps affected, then % of time", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"{m}.png", dpi=110)
        plt.close(fig)
    if not S:
        raise SystemExit("nothing to report")
    models = list(S)
    names = S[models[0]]["names"]
    short = [n.replace("_joint", "") for n in names]
    for k, title in MEASURES.items():
        V = np.stack([S[m]["tot"][k]["pct"] for m in models])
        NA = np.stack([S[m]["tot"][k]["na"] for m in models])
        ann = [[_fmt_pct(V[i, j]) for j in range(len(names))] for i in range(len(models))]
        fig, ax = plt.subplots(figsize=(13, 1.2 + 0.42 * len(models)))
        im = _heat(ax, V, NA, ann, models, short, cmap, norm)
        fig.colorbar(im, ax=ax, label="% of time")
        ax.set_title(f"{title}: % of time per joint (before falls, mud excluded)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"compare_{k}.png", dpi=110)
        plt.close(fig)
    lines = ["# Requests the hardware cannot meet: all models", "",
             "Total instances (20 ms steps, summed over joints) and the worst joint (% of time).", "",
             "| model | trials | " + " | ".join(MEASURES.values()) + " |", "|---" * (len(MEASURES) + 2) + "|"]
    for m in models:
        cells = []
        for k in MEASURES:
            T = S[m]["tot"][k]
            p = np.where(T["na"], -1, T["pct"])
            j = int(p.argmax())
            cells.append("0" if T["n"].sum() == 0 else f"{int(T['n'].sum())} (worst {short[j]} {_fmt_pct(T['pct'][j])})")
        lines.append(f"| {m} | {S[m]['trials']}{' *' if S[m]['missing'] else ''} | " + " | ".join(cells) + " |")
    lines += [""] + ([r"\* some trials not recorded yet.", ""] if any(S[m]["missing"] for m in models) else []) + [
              "Limits: leg angle = robot XML range; leg speed = official no-load (hip / thigh 24.3, calf 12.15 rad/s); "
              "wheel = 40 rad/s (organisers' README; 45 = zero-torque speed); torque = the benchmark's motor model "
              "(hardware v3 curve), with 0.5 N·m tolerance."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nfiles: {out}/summary.md, <model>.md, <model>.png, compare_<measure>.png")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        cmd_bench(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fill")
    f.add_argument("--model", required=True)
    f.add_argument("--sub", required=True, help="exported model folder (final.pt + deploy.yaml)")
    f.add_argument("--runs", required=True, help="<results>/standard/<model>/runs of the finished benchmark")
    f.add_argument("--workers", type=int, default=6)
    r = sp.add_parser("report")
    r.add_argument("--res", required=True, help="results folder holding standard/<model>/runs")
    r.add_argument("models", nargs="+")
    a = ap.parse_args()
    {"fill": cmd_fill, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
