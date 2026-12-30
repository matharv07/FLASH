#!/usr/bin/env python3
"""Do the Plan A MoE experts specialise? Gate weights per terrain x speed x seed, plus a swap ablation.

(From tests/gate_expert_ablation.py of origin/main, author joel-bansal, 2026-11-15. Adapted here: any number of experts
K (read from the policy's agent.yaml, 4 for ours) instead of 3, command-gated policies (gate_input="command") supported,
rollouts on the dhav-bench simulator / scenes (current measured motor law), output in reports/gate_ablation/. Point --policy
at the RAW checkpoint (final_weights.pt next to agent.yaml): the probe patches the Python PlanANet, which TorchScript
bypasses; a final.pt path is redirected to the final_weights.pt beside it. The simplex plot only exists for K = 3.)


Stages:

  python scripts/gate_scenarios.py run   [--policy submission/final.pt] [--jobs 4] [--seeds 3]
  python scripts/gate_scenarios.py plot  [--tsne]
  python scripts/gate_scenarios.py swap-run  --jobs 4        # expert swap rollouts (needs `run` first)
  python scripts/gate_scenarios.py swap-report
  python scripts/gate_scenarios.py control-run  --jobs 4     # yaw/lateral swap rollouts (self-contained)
  python scripts/gate_scenarios.py control-report           # which expert carries yaw / lateral control
  python scripts/gate_scenarios.py all                       # run + plot

``run`` rolls the policy out on every (terrain, command speed, seed) cell with the stock
sim2sim driver and records the per-tick softmax gate weights and every expert's raw output.
Seed 0 is the nominal start; seeds >= 1 change the spawn y, spawn yaw and the wheel friction
(drawn per wheel, re-drawn every 2-5 s), so each cell has several different episodes.

``plot`` writes into ``analysis/gate_scenarios/``:
  gate_bars_by_scenario.png  mean gate weight per expert (bars +- std), rows = speed, cols = terrain
  gate_hist_by_scenario.png  histogram of each expert's weight, rows = speed, cols = terrain
  gate_hist_by_terrain.png   per expert, one histogram per terrain (pooled over speeds)
  gate_hist_vs_speed.png     2-D histogram: actual speed vs gate weight, per expert
  gate_simplex.png           every tick as a point in the (w1,w2,w3) triangle (--tsne: t-SNE)
  gate_summary.csv           per run: mean/std weights, entropy, fell, expert disagreement
  report.txt                 the numbers behind the verdict

Confounds: terrain also changes speed, tilt and body height, and the gate responds to the
state. The report fits the gate weight on a quadratic function of (speed, |roll|, |pitch|,
body height), then asks how much EXTRA variance the terrain label explains, and compares that
with what shuffled terrain labels give (shuffled at run level, Bonferroni-corrected over the
3 experts). It also asks whether that extra variance replicates in each seed separately.

``swap-run`` / ``swap-report``: for each ordered pair (i, j), replace expert i's output by
expert j's output while keeping the gate weights, and roll out the same cells. If the experts
were interchangeable, performance would not move; the report also gives how much the swap
changed the action, so "no effect" is not confused with "the swap did nothing".
"""
from __future__ import annotations

import argparse
import itertools
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/home/vishesh/test-time-alignment/dhav-bench")     # simulator, scenes and cwd of every rollout
REPO = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OUT_DEFAULT = REPO / "reports/gate_ablation"
sys.path.insert(0, str(ROOT / "benchmark"))
SCENE_KEY = {"flat": "flat", "field": "field", "field_rough": "field_rough", "blocks_h10": "blocks10",
             "blocks_h12": "blocks12", "curbs": "curbs"}

# P2-D trained on flat / field / field_rough / blocks / curbs (docs/RUNS.md).
TERRAINS = ["flat", "field", "field_rough", "blocks_h10", "blocks_h12", "curbs"]
SPEEDS = [1.0, 3.0, 5.0]
SWAP_SCENARIOS = ["flat:5", "field_rough:3", "blocks_h10:3", "curbs:3"]
# terrain:vx:vy:wz -- yaw at speed (the PS controllability criterion) and lateral strafes, on the
# infinite flat plane so a turning robot never leaves a bounded corridor.
CONTROL_SCENARIOS = ["flat:3:0:1.0", "flat:3:0:-1.0", "flat:4:0:1.0", "flat:3:0.5:0", "flat:3:-0.5:0"]
WHEEL_DIMS = [3, 7, 11, 15]
LEG_DIMS = [i for i in range(16) if i not in WHEEL_DIMS]
COLORS = ["#f4728f", "#b8943a", "#52b043", "#2ea99b", "#3da0e8", "#d45df0"]
K = int(os.environ.get("GATE_K", "4"))                         # experts (set from the policy's agent.yaml by main())
EXPERT_COLORS = ["#f4728f", "#52b043", "#3da0e8", "#e0a030", "#8a63d2", "#2ea99b"][:K]
EXPERT_NAMES = [f"expert {i + 1}" for i in range(K)]
LN3 = float(np.log(K))                                          # name kept from the 3-expert original: ln K


# --------------------------------------------------------------------------- probe
def probe() -> None:
    """Internal: sim2sim driver with the gate/expert outputs recorded every tick.

    GATE_SWAP="i:j" (0-based) makes expert i's slot use expert j's output; the gate is untouched.
    """
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    sys.path.insert(0, str(SCRIPTS))
    import torch

    from xterra_loco.mjlab.rl.plan_a_model import PlanANet
    import sim2sim_mujoco_dhav1w as drv

    swap = os.environ.get("GATE_SWAP")
    si, sj = (int(x) for x in swap.split(":")) if swap else (None, None)
    gate, outs_log, dmu_log = [], [], []

    def heads(self, h, newest):
        z = torch.cat([h, newest], dim=-1)
        if getattr(self, "gate_cmd", False):                      # command-gated mixture
            cmd = newest[:, :3] * self.cmd_std + self.cmd_mean
            if getattr(self, "gate_ver", 1) == 2:
                vx = torch.clamp(cmd[:, :1], -1.5, 8.0)
                band = -0.5 * ((vx - self.cmd_centers) / self.cmd_sigma) ** 2
                man = 7.0 * (cmd[:, 1:2].abs() + cmd[:, 2:3].abs() / 1.5) - 2.5
                w = torch.softmax(torch.cat([band, man], dim=-1) + 0.75 * torch.tanh(self.gate(cmd)), dim=-1)
            else:
                band = -0.5 * ((cmd[:, :1] - self.cmd_centers) / self.cmd_sigma) ** 2
                man = 3.0 * (cmd[:, 1:2].abs() + cmd[:, 2:3].abs() / 1.5) - 1.5
                w = torch.softmax(torch.cat([band, man], dim=-1) + self.gate(cmd), dim=-1)
        else:
            w = torch.softmax(self.gate(z), dim=-1)
        outs = torch.stack([e(z) for e in self.experts], dim=-1)  # [B, A, K]
        mu_ref = (outs * w.unsqueeze(1)).sum(dim=-1)
        if swap:
            o2 = outs.clone()
            o2[..., si] = outs[..., sj]
            mu = (o2 * w.unsqueeze(1)).sum(dim=-1)
        else:
            mu = mu_ref
        gate.append(w[0].detach().cpu().numpy())
        outs_log.append(outs[0].detach().cpu().numpy())
        dmu_log.append(float(((mu - mu_ref) ** 2).mean().sqrt() / (mu_ref.pow(2).mean().sqrt() + 1e-9)))
        return mu, w

    PlanANet.heads = heads
    adir = Path(sys.argv[sys.argv.index("--analyze-dir") + 1])
    drv.main()
    if not gate:
        print("[gate] WARNING: no gate calls recorded (not a Plan A 'mlp' policy?)")
        return
    adir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(adir / "gate.npz", w=np.asarray(gate, dtype=np.float32),
                        outs=np.asarray(outs_log, dtype=np.float32),
                        dmu=np.asarray(dmu_log, dtype=np.float32))
    for p in adir.iterdir():
        if p.name not in ("gate.npz", "timeseries_policy.csv"):
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    print(f"[gate] {len(gate)} ticks -> {adir / 'gate.npz'}" + (f"  (swap {si}->{sj})" if swap else ""))


# --------------------------------------------------------------------------- run
def seed_args(seed: int, mu_range) -> list[str]:
    """Seed 0 = nominal. Others: different spawn y / yaw and randomised wheel friction."""
    if seed == 0:
        return []
    rng = np.random.default_rng(1000 + seed)
    return ["--spawn-y", f"{rng.uniform(-1.5, 1.5):.3f}", "--spawn-yaw", f"{rng.uniform(-0.15, 0.15):.3f}",
            "--wheel-mu-random", str(mu_range[0]), str(mu_range[1]), "--mu-seed", str(seed)]


def _one(job):
    terrain, vel, seed, out, policy, duration, autopilot, mu_range, swap = job
    import scenes as _bench_scenes
    scene = _bench_scenes.ensure(SCENE_KEY[terrain])
    log = out.parent / (out.name + ".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-u", __file__, "probe",
            "--model", str(scene), "--policy", str(policy),
            "--cmd-vel", str(vel[0]), str(vel[1]), str(vel[2]), "--duration", str(duration),
            "--analyze", "--analyze-dir", str(out), "--no-analyze-rewards", "--plot-format", "none"]
    if autopilot:
        argv += ["--autopilot", "--autopilot-vx", str(vel[0])]
    argv += seed_args(seed, mu_range)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", GATE_K=str(K),
               CUDA_VISIBLE_DEVICES="")
    if swap:
        env["GATE_SWAP"] = f"{swap[0]}:{swap[1]}"
    with open(log, "w") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    velstr = f"({vel[0]:g},{vel[1]:g},{vel[2]:g})"
    tag = f"{terrain:12s} vel={velstr:14s} s{seed}" + (f" swap {swap[0] + 1}->{swap[1] + 1}" if swap else "")
    print(f"[run] {tag} {'ok' if rc == 0 else f'FAILED rc={rc} (see {log})'}", flush=True)
    return rc


def _duration(a, v):
    return a.duration or min(round(70.0 / v + 6.0), a.max_duration)


def _need_scene(t):
    if t not in SCENE_KEY:
        sys.exit(f"unknown terrain {t!r}; choose from {sorted(SCENE_KEY)}")


def _go(jobs, a):
    print(f"[run] {len(jobs)} rollouts, {a.jobs} in parallel")
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        rcs = list(ex.map(_one, jobs))
    if any(rcs):
        sys.exit("some rollouts failed; check the .log files next to each run dir")


def run(a) -> None:
    out = Path(a.out).resolve()
    jobs = []
    for t in a.terrains:
        _need_scene(t)
        for v in a.speeds:
            for s in range(a.seeds):
                d = out / f"{t}_v{v:g}_s{s}"
                if (d / "gate.npz").exists() and not a.force:
                    continue
                jobs.append((t, (v, 0.0, 0.0), s, d, a.policy, _duration(a, v), not a.no_autopilot, a.mu_range, None))
    _go(jobs, a)


def swap_run(a) -> None:
    out = Path(a.out).resolve()
    jobs = []
    scen = [(x.split(":")[0], float(x.split(":")[1])) for x in a.swap_scenarios]
    for t, v in scen:
        _need_scene(t)
    for i, j in itertools.permutations(range(K), 2):
        for t, v in scen:
            for s in range(a.seeds):
                d = out / f"swap_i{i}_by_{j}" / f"{t}_v{v:g}_s{s}"
                if (d / "gate.npz").exists() and not a.force:
                    continue
                jobs.append((t, (v, 0.0, 0.0), s, d, a.policy, _duration(a, v), not a.no_autopilot, a.mu_range, (i, j)))
    _go(jobs, a)


# --------------------------------------------------------------------------- controllability
def _parse_control(s: str):
    """'terrain:vx:vy:wz' -> (terrain, (vx, vy, wz))."""
    p = s.split(":")
    return p[0], (float(p[1]), float(p[2]), float(p[3]))


def _control_tag(t, vel):
    return f"{t}_vx{vel[0]:g}_vy{vel[1]:g}_wz{vel[2]:g}"


def control_run(a) -> None:
    """Baseline + every expert swap on yaw / lateral commands, autopilot OFF (so the
    commanded turn is what the policy must hold, not a straightened path)."""
    out = Path(a.out).resolve()
    scen = [_parse_control(s) for s in a.control_scenarios]
    for t, _ in scen:
        _need_scene(t)
    jobs = []
    for sw in [None, *itertools.permutations(range(K), 2)]:
        sub = "control" if sw is None else f"control_swap_i{sw[0]}_by_{sw[1]}"
        for t, vel in scen:
            for s in range(a.seeds):
                d = out / sub / f"{_control_tag(t, vel)}_s{s}"
                if (d / "gate.npz").exists() and not a.force:
                    continue
                jobs.append((t, vel, s, d, a.policy, a.control_duration, False, a.mu_range, sw))
    _go(jobs, a)


def load_control(a, subdir: str):
    runs = {}
    scen = [_parse_control(s) for s in a.control_scenarios]
    base = Path(a.out) / subdir
    for t, vel in scen:
        for s in range(a.seeds):
            d = base / f"{_control_tag(t, vel)}_s{s}"
            if (d / "gate.npz").exists() and (d / "timeseries_policy.csv").exists():
                r = load_run(d, a.transient, a.x_lo, a.x_hi, use_x_filter=False)
                if r["n_keep"] >= 20:
                    runs[(t, vel, s)] = r
    return runs


def control_report(a) -> None:
    out = Path(a.out).resolve()
    base = load_control(a, "control")
    if not base:
        sys.exit("no control baseline runs; run 'control-run' first")
    rows = ["swap,terrain,vx,vy,wz,seed,base_yaw_err,swap_yaw_err,yaw_err_ratio,"
            "base_lat_err,swap_lat_err,lat_err_ratio,swap_fell,action_change_pct"]
    L = [f"Controllability swap ablation. commands {sorted(set(a.control_scenarios))}, {a.seeds} seeds, autopilot OFF.",
         "yaw_err = RMS(yaw_rate - cmd_wz); lat_err = RMS(v_y - cmd_vy) over steady ticks (lower = better tracking).",
         "ratio = swap / baseline on the same cell; a swap that inflates a ratio identifies the expert carrying that axis.\n",
         f"{'swap':8s}{'n':>4s}{'yaw err ratio mean/worst':>28s}{'lat err ratio mean/worst':>28s}"
         f"{'falls':>7s}{'action chg':>12s}"]
    for i, j in itertools.permutations(range(K), 2):
        sw = load_control(a, f"control_swap_i{i}_by_{j}")
        yr, lr, f_sw, dm = [], [], 0, []
        for k, rs in sw.items():
            rb = base.get(k)
            if rb is None:
                continue
            f_sw += rs["fell_t"] is not None
            dm.append(rs["dmu_live"] * 100)
            yrr = rs["yaw_err"] / rb["yaw_err"] if rb["yaw_err"] > 1e-4 else float("nan")
            lrr = rs["lat_err"] / rb["lat_err"] if rb["lat_err"] > 1e-4 else float("nan")
            if np.isfinite(yrr):
                yr.append(yrr)
            if np.isfinite(lrr):
                lr.append(lrr)
            rows.append(",".join(str(x) for x in [
                f"{i + 1}->{j + 1}", k[0], k[1][0], k[1][1], k[1][2], k[2],
                f"{rb['yaw_err']:.4f}", f"{rs['yaw_err']:.4f}", f"{yrr:.3f}",
                f"{rb['lat_err']:.4f}", f"{rs['lat_err']:.4f}", f"{lrr:.3f}",
                rs["fell_t"] is not None, f"{dm[-1]:.1f}"]))
        if not dm:
            L.append(f"{i + 1}->{j + 1:<6d}  no runs")
            continue
        ym = f"{np.mean(yr):.2f} / {np.max(yr):.2f}" if yr else "   -   "
        lm = f"{np.mean(lr):.2f} / {np.max(lr):.2f}" if lr else "   -   "
        L.append(f"{i + 1}->{j + 1:<6d}{len(dm):>4d}{ym:>28s}{lm:>28s}{f_sw:>7d}{np.nanmean(dm):>10.1f} %")
    L.append("\nHOW TO READ IT")
    L.append("  * a swap i->j replaces expert i's output by expert j's; the gate weights are unchanged.")
    L.append("  * yaw err ratio >> 1 on yaw commands -> expert i was holding the commanded turn (yaw control).")
    L.append("  * lat err ratio >> 1 on lateral commands -> expert i was holding the strafe (lateral control).")
    L.append("  * ratio ~1 with a large action change -> that axis does not depend on which expert sits there.")
    L.append("  Slice control_summary.csv by the vx/vy/wz columns to separate the yaw rows from the lateral rows.")
    (out / "control_summary.csv").write_text("\n".join(rows) + "\n")
    txt = "\n".join(L)
    (out / "control_report.txt").write_text(txt + "\n")
    print(txt)
    print(f"\ncontrol_report.txt + control_summary.csv in {out}")


# --------------------------------------------------------------------------- load
def load_run(d: Path, transient: float, x_lo: float, x_hi: float, use_x_filter: bool = True):
    z = np.load(d / "gate.npz")
    w, outs = z["w"], z["outs"]
    dmu = z["dmu"] if "dmu" in z.files else np.zeros(len(w), dtype=np.float32)
    ts = np.genfromtxt(d / "timeseries_policy.csv", delimiter=",", names=True)
    if abs(len(w) - len(ts)) > 1:
        print(f"[load] WARNING {d.name}: {len(w)} gate rows vs {len(ts)} timeseries rows; "
              "row alignment is not guaranteed")
    n = min(len(w), len(ts))
    w, outs, dmu = w[:n], outs[:n], dmu[:n]
    t = ts["t"][:n]
    cols = ts.dtype.names
    col = lambda name: ts[name][:n] if name in cols else np.zeros(n)
    speed = np.hypot(col("v_x"), col("v_y"))
    roll, pitch, z_b = np.abs(col("roll")), np.abs(col("pitch")), col("base_z")
    bad = np.maximum(roll, pitch) > np.radians(60)
    fell_idx = int(np.argmax(bad)) if bad.any() else None
    keep = t >= transient
    have_xy = "base_x" in cols
    if have_xy and use_x_filter:
        bx = col("base_x")
        keep &= (bx >= x_lo) & (bx <= x_hi)
    if fell_idx is not None:
        keep[fell_idx:] = False
    live = np.arange(n) < (n if fell_idx is None else fell_idx)
    last = n - 1 if fell_idx is None else max(fell_idx - 1, 0)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")
    yaw_err = rms((col("w_z") - col("cmd_wz"))[keep])
    lat_err = rms((col("v_y") - col("cmd_vy"))[keep])
    return dict(w=w[keep], outs=outs[keep], speed=speed[keep], roll=roll[keep], pitch=pitch[keep],
                z=z_b[keep], dmu=dmu[keep], n_keep=int(keep.sum()),
                dmu_live=float(dmu[live].mean()) if live.any() else float("nan"),
                w_live=w[live].mean(0) if live.any() else np.full(w.shape[1], np.nan),
                fell_t=None if fell_idx is None else float(t[fell_idx]),
                yaw_err=yaw_err, lat_err=lat_err,
                progress=float(col("base_x")[last]) if have_xy else float("nan"),
                max_dy=float(np.abs(col("base_y")).max()) if "base_y" in cols else float("nan"),
                n_all=n)


def load_all(a, subdir: str = "", min_ticks: int = 20):
    runs = {}
    base = Path(a.out) / subdir
    for t in a.terrains:
        for v in a.speeds:
            for s in range(a.seeds):
                d = base / f"{t}_v{v:g}_s{s}"
                if (d / "gate.npz").exists() and (d / "timeseries_policy.csv").exists():
                    r = load_run(d, a.transient, a.x_lo, a.x_hi)
                    if len(r["w"]) >= min_ticks:
                        runs[(t, v, s)] = r
                    else:
                        print(f"[load] {d.name}: only {len(r['w'])} usable ticks, skipped")
    return runs


def pool(runs):
    """Merge seeds: {(terrain, speed): ticks pooled over seeds}."""
    cells = {}
    for (t, v, s), r in sorted(runs.items()):
        c = cells.setdefault((t, v), dict(w=[], outs=[], speed=[], n_runs=0, n_fell=0))
        c["w"].append(r["w"]); c["outs"].append(r["outs"]); c["speed"].append(r["speed"])
        c["n_runs"] += 1
        c["n_fell"] += r["fell_t"] is not None
    return {k: dict(w=np.concatenate(c["w"]), outs=np.concatenate(c["outs"]),
                    speed=np.concatenate(c["speed"]), n_runs=c["n_runs"], n_fell=c["n_fell"])
            for k, c in cells.items()}


# --------------------------------------------------------------------------- stats
def entropy(w):
    return float(-(w * np.log(np.clip(w, 1e-12, None))).sum(axis=1).mean())


def _poly2(X):
    cols = [X, X ** 2]
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.column_stack(cols)


def _prep(runs, keys):
    """Covariate design (quadratic in speed, |roll|, |pitch|, height), gate weights, run index per tick."""
    X = np.concatenate([np.column_stack([runs[k]["speed"], runs[k]["roll"], runs[k]["pitch"], runs[k]["z"]])
                        for k in keys])
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    F = np.column_stack([np.ones(len(Xs)), _poly2(Xs)])
    W = np.concatenate([runs[k]["w"] for k in keys])
    ridx = np.repeat(np.arange(len(keys)), [len(runs[k]["w"]) for k in keys])
    return F, W, ridx


def _r2(A, y):
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ beta
    return 1.0 - float((res ** 2).sum()) / max(float(((y - y.mean()) ** 2).sum()), 1e-12)


def terrain_gain(F, W, ridx, run_labels, n_terr, r2_cov=None):
    """Extra gate variance explained by terrain label beyond the covariates, per expert."""
    D = np.eye(n_terr)[np.asarray(run_labels)[ridx]]
    FD = np.column_stack([F, D])
    if r2_cov is None:
        r2_cov = np.array([_r2(F, W[:, j]) for j in range(W.shape[1])])
    gain = np.array([_r2(FD, W[:, j]) for j in range(W.shape[1])]) - r2_cov
    return gain, r2_cov


def expert_disagreement(outs):
    """RMS gap between expert pairs / RMS of the mean output, for leg and wheel dims."""
    res = {}
    for name, dims in (("leg", LEG_DIMS), ("wheel", WHEEL_DIMS)):
        o = outs[:, dims, :]
        scale = np.sqrt((o.mean(axis=2) ** 2).mean()) + 1e-9
        res[name] = {f"{i}{j}": float(np.sqrt(((o[:, :, i] - o[:, :, j]) ** 2).mean()) / scale)
                     for i in range(K) for j in range(i + 1, K)}
    return res


# --------------------------------------------------------------------------- plots
def _hist(ax, vals, color, bins, label=None):
    ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=color, label=label)
    ax.hist(vals, bins=bins, density=True, histtype="step", color=color, lw=1.2)


def fig_bars_scenarios(cells, path):
    """Rows = command speed, cols = terrain. Bars = mean gate weight per expert, whiskers = std over ticks."""
    import matplotlib.pyplot as plt
    speeds = sorted({v for _, v in cells})
    terrs = [t for t in TERRAINS if any(k[0] == t for k in cells)]
    fig, axs = plt.subplots(len(speeds), len(terrs), figsize=(3.1 * len(terrs), 2.6 * len(speeds)),
                            sharey=True, squeeze=False)
    for i, v in enumerate(speeds):
        for j, t in enumerate(terrs):
            ax = axs[i][j]
            r = cells.get((t, v))
            if r is None:
                ax.axis("off")
                continue
            ax.bar(range(1, K + 1), r["w"].mean(0), yerr=r["w"].std(0), color=EXPERT_COLORS, width=0.6, capsize=3)
            ax.axhline(1 / K, color="k", ls="--", lw=0.8)
            ax.set_ylim(0, 0.6)
            ax.set_xticks(list(range(1, K + 1)))
            if i == 0:
                ax.set_title(t, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"cmd {v:g} m/s\navg gate weight")
            if i == len(speeds) - 1:
                ax.set_xlabel("expert")
            tag = f"vx {r['speed'].mean():.1f}" + (f"  FELL {r['n_fell']}/{r['n_runs']}" if r["n_fell"] else "")
            ax.text(0.97, 0.95, tag, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    color="crimson" if r["n_fell"] else "dimgray")
    fig.suptitle("Mean gate weight per expert (bars = mean, whiskers = std over ticks, dashed = 1/3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hist_scenarios(cells, path):
    """Rows = command speed, cols = terrain. Each panel: density of every expert's weight, all ticks."""
    import matplotlib.pyplot as plt
    speeds = sorted({v for _, v in cells})
    terrs = [t for t in TERRAINS if any(k[0] == t for k in cells)]
    bins = np.linspace(0, 1, 41)
    fig, axs = plt.subplots(len(speeds), len(terrs), figsize=(2.9 * len(terrs), 2.3 * len(speeds)),
                            sharex=True, sharey=True, squeeze=False)
    for i, v in enumerate(speeds):
        for j, t in enumerate(terrs):
            ax = axs[i][j]
            r = cells.get((t, v))
            if r is None:
                ax.axis("off")
                continue
            for k in range(K):
                _hist(ax, r["w"][:, k], EXPERT_COLORS[k], bins, EXPERT_NAMES[k] if (i == 0 and j == 0) else None)
            ax.axvline(1 / K, color="k", ls="--", lw=0.8)
            if i == 0:
                ax.set_title(t, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"cmd {v:g} m/s\ndensity")
            if i == len(speeds) - 1:
                ax.set_xlabel("gate weight")
            tag = (f"n={len(r['w'])} vx {r['speed'].mean():.1f} runs {r['n_runs']}"
                   + (f"\nFELL {r['n_fell']}/{r['n_runs']}" if r["n_fell"] else ""))
            ax.text(0.97, 0.95, tag, transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                    color="crimson" if r["n_fell"] else "dimgray")
    axs[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Gate weight distribution per expert (every control tick, seeds pooled; dashed = 1/3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hist_pooled(cells, path):
    """One panel per expert: histogram of its weight, one colour per terrain, pooled over speeds."""
    import matplotlib.pyplot as plt
    terrs = [t for t in TERRAINS if any(k[0] == t for k in cells)]
    bins = np.linspace(0, 1, 41)
    fig, axs = plt.subplots(1, K, figsize=(14, 3.8), sharey=True)
    for k in range(K):
        ax = axs[k]
        for ti, t in enumerate(terrs):
            vals = np.concatenate([r["w"][:, k] for (tt, _), r in cells.items() if tt == t])
            ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.4, color=COLORS[TERRAINS.index(t)],
                    label=f"{t} (n={len(vals)})")
        ax.axvline(1 / K, color="k", ls="--", lw=0.8)
        ax.set_title(EXPERT_NAMES[k])
        ax.set_xlabel("gate weight")
    axs[0].set_ylabel("density")
    axs[0].legend(fontsize=7)
    fig.suptitle("Gate weight distribution per expert, pooled over speeds and seeds, one curve per terrain")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hist_vs_speed(cells, path):
    """2-D histogram: actual speed (x) vs gate weight (y), every tick, one panel per expert."""
    import matplotlib.pyplot as plt
    S = np.concatenate([r["speed"] for r in cells.values()])
    W = np.concatenate([r["w"] for r in cells.values()])
    xbins = np.linspace(0, max(6.0, float(S.max())), 61)
    ybins = np.linspace(0, 1, 51)
    fig, axs = plt.subplots(1, K, figsize=(14, 3.9), sharey=True)
    for k in range(K):
        h = axs[k].hist2d(S, W[:, k], bins=[xbins, ybins], cmap="magma", cmin=1)
        fig.colorbar(h[3], ax=axs[k], label="ticks")
        axs[k].axhline(1 / K, color="w", ls="--", lw=0.8)
        axs[k].set_title(EXPERT_NAMES[k])
        axs[k].set_xlabel("actual speed [m/s]")
    axs[0].set_ylabel("gate weight")
    fig.suptitle("Gate weight vs actual speed, all ticks from all terrains")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def simplex_xy(w):
    return w[:, 1] + 0.5 * w[:, 2], (np.sqrt(3) / 2) * w[:, 2]


def fig_simplex(cells, path, tsne, tsne_max):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    W = np.concatenate([r["w"] for r in cells.values()])
    ter = np.concatenate([np.full(len(r["w"]), t) for (t, _), r in cells.items()])
    spd = np.concatenate([r["speed"] for r in cells.values()])
    name, (x, y) = "simplex", simplex_xy(W)
    if tsne:
        try:
            from sklearn.manifold import TSNE
            idx = rng.choice(len(W), size=min(len(W), tsne_max), replace=False)
            e = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(W[idx])
            name, (x, y), ter, spd = "t-SNE", (e[:, 0], e[:, 1]), ter[idx], spd[idx]
        except ImportError:
            print("[plot] scikit-learn not installed -> no t-SNE (pip install scikit-learn). "
                  "The simplex panel shows the same information exactly.")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    for ti, t in enumerate(TERRAINS):
        sel = ter == t
        if sel.any():
            axs[0].scatter(x[sel], y[sel], s=2, alpha=0.25, color=COLORS[ti], label=t)
    sc = axs[1].scatter(x, y, s=2, c=spd, cmap="viridis", alpha=0.3)
    fig.colorbar(sc, ax=axs[1], label="actual speed [m/s]")
    axs[0].set_title(f"{name}: coloured by terrain ({len(x)} ticks)")
    axs[1].set_title(f"{name}: coloured by speed")
    if name == "simplex":
        cx, cy = simplex_xy(np.array([[1 / 3, 1 / 3, 1 / 3]]))
        for ax in axs:
            ax.plot(cx, cy, "k+", ms=12)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        axs[0].set_xlabel("corners: expert 1 bottom-left, expert 2 bottom-right, expert 3 top; + = uniform")
    axs[0].legend(markerscale=5, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- plot stage
def plot(a) -> None:
    out = Path(a.out).resolve()
    runs = load_all(a)
    if not runs:
        sys.exit("no usable runs; run the 'run' stage first")
    cells = pool(runs)
    fig_bars_scenarios(cells, out / "gate_bars_by_scenario.png")
    fig_hist_scenarios(cells, out / "gate_hist_by_scenario.png")
    fig_hist_pooled(cells, out / "gate_hist_by_terrain.png")
    fig_hist_vs_speed(cells, out / "gate_hist_vs_speed.png")
    if K == 3:
        fig_simplex(cells, out / "gate_simplex.png", a.tsne, a.tsne_max)
    else:
        print(f"[plot] simplex figure skipped (K = {K}, it needs 3 experts)")

    rows = ["terrain,cmd_speed,seed,ticks,mean_speed,progress_m,max_abs_y,w1,w2,w3,std1,std2,std3,"
            "entropy_over_ln3,max_dev_from_third,fell_t,leg_gap_01,leg_gap_02,leg_gap_12,"
            "wheel_gap_01,wheel_gap_02,wheel_gap_12"]
    for (t, v, s), r in sorted(runs.items()):
        w = r["w"]
        g = expert_disagreement(r["outs"])
        rows.append(",".join(str(x) for x in [
            t, v, s, len(w), f"{r['speed'].mean():.3f}", f"{r['progress']:.2f}", f"{r['max_dy']:.2f}",
            *[f"{x:.4f}" for x in w.mean(0)], *[f"{x:.4f}" for x in w.std(0)],
            f"{entropy(w) / LN3:.4f}", f"{np.abs(w - 1 / K).max():.4f}",
            "" if r["fell_t"] is None else f"{r['fell_t']:.1f}",
            *[f"{g['leg'][k]:.3f}" for k in ("01", "02", "12")],
            *[f"{g['wheel'][k]:.3f}" for k in ("01", "02", "12")]]))
    (out / "gate_summary.csv").write_text("\n".join(rows) + "\n")

    keys = list(runs)
    seeds = sorted({k[2] for k in keys})
    n_fell = sum(r["fell_t"] is not None for r in runs.values())
    allw = np.concatenate([r["w"] for r in runs.values()])
    L = [f"runs: {len(runs)} ({len(seeds)} seeds)   falls: {n_fell}   ticks: {len(allw)}   "
         f"(transient {a.transient}s dropped, base_x in [{a.x_lo}, {a.x_hi}] m, post-fall ticks dropped)",
         "\n1. HOW FAR FROM UNIFORM (1/3 each) IS THE GATE?",
         f"   pooled mean weights  : {np.round(allw.mean(0), 3)}",
         f"   entropy / ln3        : {entropy(allw) / LN3:.4f}   (1.000 = perfectly uniform)",
         f"   per-tick std of each weight: {np.round(allw.std(0), 3)}",
         f"   largest |w - 1/K| seen     : {np.abs(allw - 1 / K).max():.3f}",
         "\n2. TERRAIN EFFECT AFTER REMOVING SPEED, TILT AND HEIGHT (the specialisation test)"]

    n_terr = len(TERRAINS)
    lab = {k: TERRAINS.index(k[0]) for k in keys}
    F, W, ridx = _prep(runs, keys)
    run_labels = np.array([lab[k] for k in keys])
    gain, r2_cov = terrain_gain(F, W, ridx, run_labels, n_terr)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(a.perms):
        perm = run_labels.copy()
        for v in {k[1] for k in keys}:           # shuffle terrain labels among runs of equal command speed
            idx = [i for i, k in enumerate(keys) if k[1] == v]
            perm[idx] = rng.permutation(run_labels[idx])
        null.append(terrain_gain(F, W, ridx, perm, n_terr, r2_cov)[0])
    null = np.array(null)
    alpha = 0.05 / K                              # Bonferroni over the 3 experts
    thr = np.percentile(null, 100 * (1 - alpha), axis=0)

    seed_gain = {}
    if len(seeds) > 1:
        for s in seeds:
            ks = [k for k in keys if k[2] == s]
            Fs, Ws, rs = _prep(runs, ks)
            seed_gain[s] = terrain_gain(Fs, Ws, rs, np.array([lab[k] for k in ks]), n_terr)[0]
    need = max(1, len(seeds) - 1)
    passed = []
    for j in range(K):
        p = float((null[:, j] >= gain[j]).mean())
        sg = ""
        ok_seeds = len(seeds) == 1 or sum(seed_gain[s][j] > 0.05 for s in seeds) >= need
        if seed_gain:
            sg = "   per-seed gain: " + " ".join(f"s{s}={seed_gain[s][j]:5.1%}" for s in seeds)
        ok = bool(gain[j] > thr[j] and gain[j] > 0.05 and ok_seeds)
        passed.append(ok)
        L.append(f"   expert {j + 1}: speed/tilt/height explain {r2_cov[j]:5.1%} of gate variance; "
                 f"terrain adds {gain[j]:5.1%} (null median {np.median(null[:, j]):5.1%}, "
                 f"corrected 95th pct {thr[j]:5.1%}, p={p:.3f}){sg}  -> {'PASS' if ok else 'no'}")

    L.append("\n3. DO THE EXPERTS PRODUCE DIFFERENT ACTIONS? (RMS gap between pairs / RMS of the mean output)")
    g = expert_disagreement(np.concatenate([r["outs"] for r in runs.values()]))
    for part in ("leg", "wheel"):
        L.append(f"   {part:5s}: " + "  ".join(f"e{int(k[0]) + 1}-e{int(k[1]) + 1}={x:.2f}"
                                               for k, x in g[part].items()))
    L.append("   (near 0 = redundant copies; large = they differ but are blended by a near-uniform gate)")
    L.append("\nVERDICT (an expert PASSES if its terrain gain beats the Bonferroni-corrected shuffled-label "
             "95th pct, exceeds 5 %,\n         and holds in all but one seed):")
    L.append("   " + (f"terrain-dependent routing for expert(s) {[j + 1 for j, p in enumerate(passed) if p]}"
                      if any(passed) else "no terrain-specific routing; the gate follows speed/state only"))
    L.append("   NOTE: a gate that is not exactly 1/3 does NOT show the MoE beats a plain MLP; only a "
             "parameter-matched MLP trained the same way can show that. See swap-report for functional tests.")
    txt = "\n".join(L)
    (out / "report.txt").write_text(txt + "\n")
    print(txt)
    print(f"\nfigures + gate_summary.csv + report.txt in {out}")


# --------------------------------------------------------------------------- swap report
def swap_report(a) -> None:
    out = Path(a.out).resolve()
    base = load_all(a, min_ticks=0)
    scen = {(x.split(":")[0], float(x.split(":")[1])) for x in a.swap_scenarios}
    base = {k: r for k, r in base.items() if (k[0], k[1]) in scen}
    if not base:
        sys.exit("no baseline runs for the swap scenarios; run the 'run' stage on them first")
    rows = ["swap,terrain,cmd_speed,seed,base_progress,swap_progress,progress_ratio,base_fell,swap_fell,"
            "action_change_pct,slot_weight,action_change_per_weight,collapsed"]
    L = [f"Expert swap ablation on {sorted(scen)}, {a.seeds} seeds. progress = base_x at the end (or at the fall).",
         "Swap i->j: expert i's slot uses expert j's output; the gate weights are unchanged.",
         "action change = RMS(mu_swap - mu_orig) / RMS(mu_orig) before any fall, the size of the perturbation applied.",
         "collapsed = run ended (fell / never moved) before 2 s or before x = 3 m; counted, not dropped.\n",
         f"{'swap':8s}{'pairs':>6s}{'progress ratio (mean / worst)':>34s}{'falls swap/base':>18s}"
         f"{'collapsed':>11s}{'action change':>16s}"]
    summary = []
    for i, j in itertools.permutations(range(K), 2):
        sw = load_all(a, f"swap_i{i}_by_{j}", min_ticks=0)
        ratios, f_sw, f_b, dm, n_col = [], 0, 0, [], 0
        for k, rs in sw.items():
            rb = base.get(k)
            if rb is None:
                continue
            ratio = rs["progress"] / rb["progress"] if rb["progress"] > 0 else float("nan")
            ratios.append(ratio)
            f_sw += rs["fell_t"] is not None
            f_b += rb["fell_t"] is not None
            dm.append(rs["dmu_live"] * 100)
            slot_w = float(rs["w_live"][i])
            n_col += rs["n_keep"] < 20
            rows.append(",".join(str(x) for x in [f"{i + 1}->{j + 1}", *k, f"{rb['progress']:.2f}",
                                                  f"{rs['progress']:.2f}", f"{ratio:.3f}",
                                                  rb["fell_t"] is not None, rs["fell_t"] is not None,
                                                  f"{dm[-1]:.1f}", f"{slot_w:.3f}",
                                                  f"{dm[-1] / slot_w:.1f}", rs["n_keep"] < 20]))
        if not ratios:
            L.append(f"{i + 1}->{j + 1:<6d}  no runs")
            continue
        r = np.array(ratios)
        summary.append((i, j, np.nanmean(r), np.nanmin(r), f_sw, f_b, np.nanmean(dm)))
        L.append(f"{i + 1}->{j + 1:<6d}{len(r):>6d}{np.nanmean(r):>22.2f} / {np.nanmin(r):<9.2f}"
                 f"{f_sw:>10d} / {f_b:<5d}{n_col:>8d}{np.nanmean(dm):>12.1f} %")
    L.append("\nHOW TO READ IT")
    L.append("  * action change small  -> the two experts output nearly the same thing there: redundant.")
    L.append("  * action change large, progress ratio ~1.0 and no new falls -> experts differ but the policy does")
    L.append("    not depend on which is which: functionally interchangeable (no expertise).")
    L.append("  * action change large AND progress drops / falls appear -> the experts are distinct and the")
    L.append("    policy relies on the assignment (some functional specialisation).")
    L.append("  Ratios below ~0.9 or any extra fall deserve a look at the per-run rows in swap_summary.csv.")
    (out / "swap_summary.csv").write_text("\n".join(rows) + "\n")
    txt = "\n".join(L)
    (out / "swap_report.txt").write_text(txt + "\n")
    print(txt)
    print(f"\nswap_report.txt + swap_summary.csv in {out}")


# --------------------------------------------------------------------------- main
def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        probe()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "plot", "all", "swap-run", "swap-report",
                                      "control-run", "control-report"])
    ap.add_argument("--policy", default=str(ROOT / "submission/final.pt"))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--terrains", nargs="+", default=TERRAINS)
    ap.add_argument("--speeds", nargs="+", type=float, default=SPEEDS)
    ap.add_argument("--seeds", type=int, default=3,
                    help="episodes per cell; seed 0 nominal, others vary spawn y/yaw and wheel friction")
    ap.add_argument("--mu-range", type=float, nargs=2, default=[0.4, 1.2], help="wheel friction range for seeds >= 1")
    ap.add_argument("--swap-scenarios", nargs="+", default=SWAP_SCENARIOS, metavar="TERRAIN:SPEED")
    ap.add_argument("--control-scenarios", nargs="+", default=CONTROL_SCENARIOS, metavar="TERRAIN:VX:VY:WZ")
    ap.add_argument("--control-duration", type=float, default=12.0, help="s per controllability rollout")
    ap.add_argument("--duration", type=float, default=None, help="s per rollout (default 70/v + 6, capped)")
    ap.add_argument("--max-duration", type=float, default=40.0, help="cap on the default duration [s]")
    ap.add_argument("--no-autopilot", action="store_true",
                    help="no steering: the robot drifts sideways and leaves the 8 m corridor on long runs")
    ap.add_argument("--jobs", type=int, default=2, help="parallel rollouts")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--transient", type=float, default=2.0, help="drop the first N s (standing start)")
    ap.add_argument("--x-lo", type=float, default=3.0, help="keep ticks with base_x >= this (terrain starts at 3 m)")
    ap.add_argument("--x-hi", type=float, default=70.0)
    ap.add_argument("--perms", type=int, default=200, help="label shuffles for the null")
    ap.add_argument("--tsne", action="store_true", help="draw t-SNE instead of the simplex (needs scikit-learn)")
    ap.add_argument("--tsne-max", type=int, default=20000, help="ticks subsampled for t-SNE (it is O(n^2))")
    a = ap.parse_args()
    pol = Path(a.policy).resolve()
    if pol.name == "final.pt" and (pol.parent / "final_weights.pt").exists():
        pol = pol.parent / "final_weights.pt"                    # the probe needs the eager rebuild path
    a.policy = str(pol)
    import yaml
    cfg = next((c for c in (pol.parent / "agent.yaml", pol.parent / "params" / "agent.yaml") if c.exists()), None)
    if cfg is not None:
        global K, EXPERT_COLORS, EXPERT_NAMES, LN3
        K = int(yaml.unsafe_load(cfg.read_text())["actor"].get("num_experts", K))
        EXPERT_COLORS = (EXPERT_COLORS + ["#999999"] * K)[:K]
        EXPERT_NAMES = [f"expert {i + 1}" for i in range(K)]
        LN3 = float(np.log(K))
        os.environ["GATE_K"] = str(K)
    print(f"[gate] policy {a.policy}, {K} experts", flush=True)
    if a.stage in ("run", "all"):
        run(a)
    if a.stage in ("plot", "all"):
        plot(a)
    if a.stage == "swap-run":
        swap_run(a)
    if a.stage == "swap-report":
        swap_report(a)
    if a.stage == "control-run":
        control_run(a)
    if a.stage == "control-report":
        control_report(a)


if __name__ == "__main__":
    main()
