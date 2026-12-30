#!/usr/bin/env python3
"""Does the estimator branch matter? Experiments E1-E3 on an exported Plan A policy.

    variants   roll the original policy out in sim2sim, then write three submission folders:
                 est_orig  unchanged
                 est_mean  e replaced by its average e_bar (adapter W = 0, b <- W e_bar + b)
                 est_zero  adapters' W = 0 and b = 0
    e1         open loop: same recorded observations through the three, compare outputs (CPU)
    e2         closed loop: benchmark/run_benchmark.py on the three folders (CPU, many cores)
    e3collect  (observation, true simulator values) from the training env of the v9 code (GPU advised);
               first run scripts/ablation/prepare_v9_tree.sh
    e3probe    how well h, z, e, z+e predict base velocity / wheel terrain / wheel friction (CPU or GPU)

The est_mean arm removes the estimator's information but keeps any constant offset its adapters learned,
so est_zero vs est_mean separates "learned constant" from "information".

Decision rule (fixed before looking at full results; needs E2 AND E3, because E1 / E2 only show that the
experts DEPEND on e, not that e carries information z does not):
  * E2 est_mean no worse than est_orig            -> fold W e_bar + b into the biases, delete the branch.
  * E2 worse, E3 "z + e" about equal to "z"       -> remove it by distillation or a short fine-tune.
  * E2 worse, E3 "z + e" clearly above "z"        -> keep it.
est_zero is a diagnostic only, not a way to remove the estimator: it also throws away the learned constant.
Judge E2 on per-run margins (roll, pitch, base height, tracking, slew), not on falls alone: falls are too rare.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO / "baselines/v9_A1_P2C/checkpoints/best/P2C_m999"
DEFAULT_OUT = REPO / "analysis/estimator_ablation"
XMLS = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls"
EVAL_ENV = {"XT_ENCODER_TYPE": "fd_mlp", "XT_ACTOR_HISTORY": "20", "XT_MOTOR_CURVE": "hardware"}
ARMS = ("est_orig", "est_mean", "est_zero")

# one 60-D frame: command, gyro, gravity, joint pos, joint vel, last action, pose command (term-major history)
TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)
HISTORY = 20
# raw action -> joint units (docs/SIM2REAL.md 9.6): leg targets in rad, wheel targets in rad/s
ACTION_SCALE = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float32)
JOINT_KINDS = ("hip", "thigh", "calf", "wheel")
# slices of the 115-D "recon" group that the estimator head is trained on, with its fixed scales
TARGETS = {"base_vel": (slice(0, 3), 3.0), "wheel_terrain": (slice(67, 103), 0.1),
           "wheel_friction": (slice(111, 115), 1.0)}

# name: (scene, command, extra sim2sim arguments)
SCENARIOS = {
    "flat_dash": ("scene_bench_flat", (5, 0, 0), ["--autopilot"]),
    "blocks10": ("scene_bench_blocks10", (4, 0, 0), ["--autopilot"]),
    "curbs": ("scene_bench_curbs", (3, 0, 0), ["--autopilot"]),
    "field_rough": ("scene_field_rough", (4, 0, 0), ["--autopilot"]),
    "mu04": ("scene_bench_flat", (4, 0, 0), ["--autopilot", "--wheel-mu", "0.4"]),
    "mu_random": ("scene_bench_flat", (4, 0, 0), ["--autopilot", "--wheel-mu-random", "0.3", "1.2"]),
    "push": ("scene_bench_flat", (4, 0, 0),
             ["--push-force-n", "250", "--push-dir", "0", "1", "0", "--push-start-s", "4"]),
    "turn": ("scene_bench_flat", (3, 0, 1.0), []),
    "lateral": ("scene_bench_flat", (0, 0.8, 0), []),
    "slow": ("scene_bench_flat", (1, 0, 0), []),
}


# ------------------------------------------------------------------ policy pieces
def frame_index() -> torch.Tensor:
    idx = []
    for k in range(HISTORY):
        off = 0
        for d in TERM_DIMS:
            idx.extend(range(off + k * d, off + (k + 1) * d))
            off += HISTORY * d
    return torch.tensor(idx)


class Parts:
    """The exported TorchScript, opened up. Nothing is rebuilt from repo code."""

    def __init__(self, path: Path):
        self.m = torch.jit.load(str(path), map_location="cpu").eval()
        self.norm = getattr(self.m.inner, "0")
        self.net = getattr(self.m.inner, "1")
        self.idx = frame_index()

    @torch.no_grad()
    def features(self, x: torch.Tensor):
        """raw history [B, 1200] -> (normalized x, h [B, 64], z [B, 124], e [B, 16])"""
        xn = self.norm(x)
        f = xn[:, self.idx].view(len(x), HISTORY, sum(TERM_DIMS))
        o, o1, o2 = f[:, -1], f[:, -2], f[:, -3]
        feats = torch.cat([o, o - o1, o - 2 * o1 + o2, f[:, :-3].flatten(1)], -1)
        h = self.net.encoder(feats)
        return xn, h, torch.cat([h, o], -1), self.net.estimator(xn)

    @torch.no_grad()
    def mixture(self, z: torch.Tensor, e: torch.Tensor):
        """(gate weights, pre-filter action); mirrors PlanANet.heads"""
        w = torch.softmax(self.net.gate(z) + self.net.est_to_gate(e), -1)
        outs = [getattr(self.net.experts, str(k))(z) for k in range(w.shape[-1])]
        outs[2] = outs[2] + self.net.est_to_e3(e)
        return w, (torch.stack(outs, -1) * w[:, None, :]).sum(-1)


# ------------------------------------------------------------------ sim2sim data
def rollout(model_dir: Path, out_csv: Path, name: str, seed: int, duration: float) -> Path:
    scene, cmd, extra = SCENARIOS[name]
    if out_csv.exists():
        return out_csv
    args = [sys.executable, str(REPO / "scripts/sim2sim_mujoco_dhav1w.py"), "--model", str(XMLS / f"{scene}.xml"),
            "--policy", str(model_dir / "final.pt"), "--deploy-cfg", str(model_dir / "deploy.yaml"),
            "--cmd-vel", *map(str, cmd), "--duration", str(duration), "--sensor-noise", "--seed", str(seed),
            "--mu-seed", str(seed), "--replay-out", str(out_csv), *extra]
    env = {**os.environ, **EVAL_ENV, "OMP_NUM_THREADS": "1"}
    r = subprocess.run(args, cwd=REPO, env=env, capture_output=True, text=True)
    if r.returncode or not out_csv.exists():
        raise RuntimeError(f"sim2sim failed for {name} seed {seed}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return out_csv


def load_replay(csv: Path):
    """-> (policy input [T, 1200] in the network's layout, recorded raw action [T, 16])"""
    sys.path.insert(0, str(REPO / "scripts"))
    import yaml
    from sim2sim_mujoco_dhav1w import _policy_input, resolve_history_layout
    with open(csv) as f:
        cols = f.readline().strip().split(",")
    data = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
    hist = data[:, [i for i, c in enumerate(cols) if c.startswith("hist_")]].astype(np.float32)
    act = data[:, [i for i, c in enumerate(cols) if c.startswith("act_")]].astype(np.float32)
    with open(load_replay.deploy) as f:
        deploy = yaml.unsafe_load(f)
    layout = resolve_history_layout(deploy)
    x = np.stack([np.asarray(_policy_input(h, layout, 60, True), dtype=np.float32) for h in hist])
    return torch.from_numpy(x.copy()), torch.from_numpy(act)


def collect_replays(a, seed: int) -> dict[str, Path]:
    d = a.out / "replays" / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = {n: ex.submit(rollout, a.model, d / f"{n}.csv", n, seed, a.duration) for n in a.scenarios}
        return {n: j.result() for n, j in jobs.items()}


def check_parity(parts: Parts, x: torch.Tensor, act: torch.Tensor, name: str) -> None:
    with torch.no_grad():
        err = (parts.m(x).clamp(-100, 100) - act).abs().max().item()
    if err > 1e-3:
        raise RuntimeError(f"{name}: recorded actions differ from final.pt by {err:.3g}; observation layout is wrong")


# ------------------------------------------------------------------ variants
def cmd_variants(a) -> None:
    load_replay.deploy = a.model / "deploy.yaml"
    parts = Parts(a.model / "final.pt")
    es = []
    for name, csv in collect_replays(a, seed=0).items():      # seed 0: used only for e_bar
        x, act = load_replay(csv)
        check_parity(parts, x, act, name)
        es.append(parts.features(x)[3])
    e = torch.cat(es)
    e_bar = e.mean(0)
    print(f"[variants] e_bar from {len(e)} frames; per-dim std of e: "
          f"min {e.std(0).min().item():.3f} max {e.std(0).max().item():.3f}")

    probe = torch.cat([load_replay(c)[0] for c in collect_replays(a, seed=0).values()])[::10]
    for arm in ARMS:
        d = a.out / "variants" / arm
        d.mkdir(parents=True, exist_ok=True)
        for f in ("deploy.yaml", "agent.yaml"):
            shutil.copy(a.model / f, d / f)
        p = Parts(a.model / "final.pt")
        if arm != "est_orig":
            with torch.no_grad():
                for lin in (p.net.est_to_gate, p.net.est_to_e3):
                    shift = lin.weight @ e_bar
                    if arm == "est_mean":
                        lin.bias.add_(shift)
                    else:
                        lin.bias.zero_()
                    lin.weight.zero_()
        torch.jit.save(p.m, str(d / "final.pt"))
        with torch.no_grad():
            diff = (torch.jit.load(str(d / "final.pt"))(probe) - parts.m(probe)).abs().max().item()
        if arm == "est_orig" and diff != 0.0:
            raise RuntimeError(f"save / reload changed the original's outputs by {diff:g}")
        if arm != "est_orig" and diff == 0.0:
            print(f"[variants] WARNING: {arm} gives identical outputs to the original")
        print(f"[variants] {arm}: max |action - original| = {diff:.4f} -> {d}")
    torch.save({"e_bar": e_bar, "e_std": e.std(0)}, a.out / "variants" / "e_stats.pt")


# ------------------------------------------------------------------ E1
def cmd_e1(a) -> None:
    load_replay.deploy = a.model / "deploy.yaml"
    arms = {arm: Parts(a.out / "variants" / arm / "final.pt") for arm in ARMS}
    base = arms["est_orig"]
    report = {}
    for name, csv in collect_replays(a, seed=1).items():       # seed 1: not used for e_bar
        x, act = load_replay(csv)
        check_parity(base, x, act, name)
        xn, _, z, e = base.features(x)
        w0, mu0 = base.mixture(z, e)
        with torch.no_grad():
            ref = base.net(xn)
        if (mu0 - ref).abs().max().item() > 1e-4:
            raise RuntimeError("rebuilt mixture does not match the exported network")
        with torch.no_grad():
            raw_gate = base.net.gate(z)
            e3 = getattr(base.net.experts, "2")(z)
            r = {"frames": len(x), "gate_weight_mean": w0.mean(0).tolist(),
                 "adapter_vs_gate_logit_spread": (base.net.est_to_gate(e).std(0).mean() / raw_gate.std(0).mean()).item(),
                 "adapter_vs_expert3_spread": (base.net.est_to_e3(e).std(0).mean() / e3.std(0).mean()).item()}
        for arm in ARMS[1:]:
            p = arms[arm]
            _, _, z_, e_ = p.features(x)
            w, mu = p.mixture(z_, e_)
            with torch.no_grad():
                pre = ((mu - mu0).abs().numpy() * ACTION_SCALE).reshape(-1, 4, 4)
                post = ((p.m(x) - base.m(x)).abs().numpy() * ACTION_SCALE).reshape(-1, 4, 4)
            r[arm] = {"gate_weight_shift": (w - w0).abs().mean(0).tolist(),
                      "pre_filter_mean": dict(zip(JOINT_KINDS, pre.mean((0, 1)).round(5).tolist())),
                      "pre_filter_p99": dict(zip(JOINT_KINDS, np.percentile(pre, 99, axis=(0, 1)).round(5).tolist())),
                      "post_filter_mean": dict(zip(JOINT_KINDS, post.mean((0, 1)).round(5).tolist()))}
        report[name] = r
    (a.out / "e1.json").write_text(json.dumps(report, indent=2))
    print("E1: change in joint target vs original, before the action filter, mean (p99). legs rad, wheel rad/s")
    for arm in ARMS[1:]:
        print(f"\n{arm}\n{'scenario':12s}" + "".join(f"{k:>18s}" for k in JOINT_KINDS) + "   gate shift")
        for n, r in report.items():
            c = r[arm]
            cells = "".join(f"{c['pre_filter_mean'][k]:9.4f} ({c['pre_filter_p99'][k]:6.3f})" for k in JOINT_KINDS)
            print(f"{n:12s}{cells}   {max(c['gate_weight_shift']):.3f}")
    print("\nOpen loop understates closed-loop drift: use E2 for the verdict. Full numbers:", a.out / "e1.json")


# ------------------------------------------------------------------ E2
MARGINS = ("fell", "cruise_v", "vx_err_rms", "wz_err_rms", "roll_max_deg", "pitch_max_deg", "base_z_min",
           "dtau_p99", "cot")


def cmd_e2(a) -> None:
    out = a.out / f"e2_{a.profile}"
    cmd = [sys.executable, str(REPO / "scripts/run_benchmark.py"), "--profile", a.profile, "--no-video",
           "--workers", str(a.workers), "--vx-max", str(a.vx_max), "--out", str(out),
           "--submission", *[str(a.out / "variants" / arm) for arm in ARMS]]
    if a.stages:
        cmd += ["--stages", a.stages]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=REPO, env={**os.environ, **EVAL_ENV}, check=True)
    paired_summary(out)


def paired_summary(out: Path) -> None:
    """Same scenario and seed in every arm: mean per-run change from the original."""
    import csv
    runs = {}
    for arm in ARMS:
        with open(out / arm / "runs.csv") as f:
            runs[arm] = {r["rid"]: r for r in csv.DictReader(f)}

    def num(v):
        if v in ("True", "False"):
            return float(v == "True")
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    lines = ["stage,metric,arm,pairs,orig_mean,mean_change,worst_increase,worst_decrease"]
    for stage in sorted({r["stage"] for r in runs[ARMS[0]].values()}):
        ids = [i for i, r in runs[ARMS[0]].items() if r["stage"] == stage]
        for m in MARGINS:
            for arm in ARMS[1:]:
                pairs = np.array([(num(runs[ARMS[0]][i][m]), num(runs[arm][i][m])) for i in ids if i in runs[arm]])
                pairs = pairs[np.isfinite(pairs).all(1)] if len(pairs) else pairs
                if not len(pairs):
                    continue
                d = pairs[:, 1] - pairs[:, 0]
                lines.append(f"{stage},{m},{arm},{len(d)},{pairs[:, 0].mean():.4g},{d.mean():+.4g},"
                             f"{d.max():+.4g},{d.min():+.4g}")
    (out / "paired.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("paired summary:", out / "paired.csv")


# ------------------------------------------------------------------ E3 collect (v9 code tree)
def stage_environment(tree: Path, stage: str) -> dict[str, str]:
    r = subprocess.run(["bash", "scripts/v3/hw_chain_scratch.sh"], cwd=tree, capture_output=True, text=True,
                       env={**os.environ, "V9": "1", "DRY_ENV": stage})
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    # XT_* only: PYTORCH_JIT=0 from the chain would stop torch.jit.load
    kv = dict(line.split("=", 1) for line in r.stdout.splitlines() if line.startswith("XT_"))
    task = next(line.split("=", 1)[1] for line in r.stdout.splitlines() if line.startswith("TASK="))
    if kv.get("XT_V9") != "1":
        raise RuntimeError("stage environment has no XT_V9=1; is the v9 patch applied to this tree?")
    return {**kv, "_TASK": task}


def cmd_e3collect(a) -> None:
    tree = a.tree.resolve()
    env_vars = stage_environment(tree, a.stage)
    task = env_vars.pop("_TASK")
    os.environ.update(env_vars)
    sys.path.insert(0, str(tree))
    import xterra_loco
    if not Path(xterra_loco.__file__).resolve().is_relative_to(tree):
        raise RuntimeError(f"imported {xterra_loco.__file__}, not the v9 tree {tree}")
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    torch.manual_seed(a.seed)
    cfg = load_env_cfg(task)
    cfg.scene.num_envs, cfg.seed = a.envs, a.seed
    env = ManagerBasedRlEnv(cfg, device=a.device)
    ck = torch.load(a.model / "model_999.pt", map_location="cpu", weights_only=False)
    for k, v in (ck.get("xt_curriculum") or {}).items():      # same command range as at the checkpoint
        setattr(env, k, v)
    env.common_step_counter = int(ck["iter"]) * 24
    policy = torch.jit.load(str(a.model / "final.pt"), map_location=a.device).eval()

    obs, _ = env.reset()
    n = a.envs
    age = torch.zeros(n, dtype=torch.long, device=a.device)
    env_id = torch.arange(n, device=a.device)
    rows = {k: [] for k in ("x", "y", "y_next", "env")}
    for step in range(a.steps):
        x, y = obs["actor"].clone(), obs["recon"].clone()
        with torch.no_grad():
            act = policy(x).clamp(-100, 100)
        obs, _, terminated, truncated, _ = env.step(act)
        done = terminated | truncated
        if step % a.every == 0:
            keep = (age >= HISTORY) & ~done                    # full history, next step in the same episode
            for k, v in (("x", x), ("y", y), ("y_next", obs["recon"]), ("env", env_id)):
                rows[k].append(v[keep].cpu())
        age = torch.where(done, torch.zeros_like(age), age + 1)
        if step % 100 == 0:
            print(f"[e3collect] step {step}/{a.steps}", flush=True)
    data = {k: torch.cat(v) for k, v in rows.items()}
    if data["y"].shape[1] != 115:
        raise RuntimeError(f"recon group is {data['y'].shape[1]}-D, expected 115")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(data, a.out / "e3_data.pt")
    fr = data["y"][:, 111:115]
    q = torch.tensor([0.05, 0.5, 0.95])
    print("[e3collect] commanded vx 5/50/95 %:", [round(v, 2) for v in torch.quantile(data["y"][::7, 3], q).tolist()],
          "| actual vx:", [round(v, 2) for v in torch.quantile(data["y"][::7, 0], q).tolist()],
          "| terrain patch std [m]:", round(data["y"][:, 67:103].std().item(), 4))
    print(f"[e3collect] {len(data['x'])} samples, {len(data['env'].unique())} environments, "
          f"friction {fr.min().item():.2f}..{fr.max().item():.2f} -> {a.out / 'e3_data.pt'}")


# ------------------------------------------------------------------ E3 probes
def r2(pred: torch.Tensor, y: torch.Tensor) -> float:
    return 1.0 - ((pred - y) ** 2).sum().item() / max(((y - y.mean(0)) ** 2).sum().item(), 1e-9)


def ridge(F, Y, tr, va, te):
    A = torch.cat([F, torch.ones(len(F), 1)], 1).double()
    Yd = Y.double()
    G, b = A[tr].T @ A[tr], A[tr].T @ Yd[tr]
    best = None
    for lam in (1e-3, 1e-1, 1e1, 1e3):
        W = torch.linalg.solve(G + lam * torch.eye(len(G), dtype=torch.float64), b)
        err = ((A[va] @ W - Yd[va]) ** 2).mean().item()
        if best is None or err < best[0]:
            best = (err, W)
    return (A[te] @ best[1]).float()


def mlp_probe(F, Y, tr, va, te, epochs: int, device: str):
    F, Y = F.to(device), Y.to(device)
    mean, std = Y[tr].mean(0), Y[tr].std(0).clamp(min=1e-3)
    T = (Y - mean) / std
    net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 256), torch.nn.ELU(), torch.nn.Linear(256, 256),
                              torch.nn.ELU(), torch.nn.Linear(256, Y.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    best = None
    for _ in range(epochs):
        for batch in tr[torch.randperm(len(tr))].split(1024):
            opt.zero_grad()
            ((net(F[batch]) - T[batch]) ** 2).mean().backward()
            opt.step()
        with torch.no_grad():
            err = ((net(F[va]) - T[va]) ** 2).mean().item()
            if best is None or err < best[0]:
                best = (err, (net(F[te]) * std + mean).cpu())
    return best[1]


def head(sd: dict, prefix: str) -> torch.nn.Sequential:
    ids = sorted(int(k.split(".")[1]) for k in sd if k.startswith(prefix + ".") and k.endswith(".weight"))
    layers = []
    for i in ids:
        w = sd[f"{prefix}.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.load_state_dict({"weight": w, "bias": sd[f"{prefix}.{i}.bias"]})
        layers += [lin, torch.nn.ELU()]
    return torch.nn.Sequential(*layers[:-1])


def cmd_e3probe(a) -> None:
    torch.manual_seed(0)
    data = torch.load(a.out / "e3_data.pt")
    parts = Parts(a.model / "final.pt")
    chunks = [parts.features(c) for c in data["x"].split(8192)]
    h, z, e = (torch.cat([c[i] for c in chunks]) for i in (1, 2, 3))
    y = data["y"]

    # by environment, not episode: an environment keeps its friction (set at startup) and terrain tile
    envs = data["env"].unique()
    envs = envs[torch.randperm(len(envs))]
    n1, n2 = int(0.7 * len(envs)), int(0.85 * len(envs))
    split = [torch.isin(data["env"], s).nonzero().squeeze(1) for s in (envs[:n1], envs[n1:n2], envs[n2:])]
    tr, va, te = split
    if min(len(tr), len(va), len(te)) < 50:
        raise RuntimeError(f"too little data for a split by environment: {len(tr)}/{len(va)}/{len(te)}")
    Y = torch.cat([y[:, s] for s, _ in TARGETS.values()], 1)
    widths = [s.stop - s.start for s, _ in TARGETS.values()]

    def score(pred):
        return {n: round(r2(p, t), 3) for n, p, t in zip(TARGETS, pred.split(widths, 1), Y[te].split(widths, 1))}

    results = {}
    for name, F in (("e", e), ("h", h), ("z (h + newest frame)", z), ("h + e", torch.cat([h, e], 1)),
                    ("z + e", torch.cat([z, e], 1))):
        mu, sd_ = F[tr].mean(0), F[tr].std(0).clamp(min=1e-4)
        F = (F - mu) / sd_
        results[f"ridge from {name}"] = score(ridge(F, Y, tr, va, te))
        results[f"mlp from {name}"] = score(mlp_probe(F, Y, tr, va, te, a.epochs, a.device))

    # the heads that were actually trained, read from the raw checkpoint
    sd = torch.load(a.model / "model_999.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    raw = torch.jit.load(str(a.model / "final.pt")).state_dict()
    for k, v in raw.items():
        if "estimator." in k and not torch.equal(v, sd["mlp." + k.split(".", 2)[2]]):
            raise RuntimeError("estimator weights differ between final.pt and model_999.pt")
    with torch.no_grad():
        scales = torch.cat([torch.full((w,), s) for w, (_, s) in zip(widths, TARGETS.values())])
        results["trained estimator head (from e, this step)"] = score(head(sd, "est_decoder")(e[te]) * scales)
        dec = head(sd, "decoder")(h[te]) * sd["recon_normalizer._std"] + sd["recon_normalizer._mean"]
        dec = torch.cat([dec[:, s] for s, _ in TARGETS.values()], 1)
        nxt = torch.cat([data["y_next"][te][:, s] for s, _ in TARGETS.values()], 1)
        results["trained SWAQ decoder (from h, next step)"] = {
            n: round(r2(p, t), 3) for n, p, t in zip(TARGETS, dec.split(widths, 1), nxt.split(widths, 1))}

    (a.out / "e3.json").write_text(json.dumps(results, indent=2))
    print(f"E3: R^2 on held-out environments ({len(te)} samples); 1 = perfect, 0 = no better than the mean")
    print(f"{'predictor':46s}" + "".join(f"{n:>16s}" for n in TARGETS))
    for name, r in results.items():
        print(f"{name:46s}" + "".join(f"{r[n]:16.3f}" for n in TARGETS))
    print("\nSanity check first: the trained estimator head must be clearly above 0 on base_vel at full data size. If not,"
          "\nsuspect a scale / index problem (and check the 'est' loss in TensorBoard) before concluding anything on e.")
    print("e adds information only if 'z + e' is clearly above 'z' (z is what the gate and experts see).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("variants", "e1", "e2", "e3collect", "e3probe"))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="folder with final.pt, model_999.pt, yamls")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--duration", type=float, default=10.0, help="variants / e1: seconds per sim2sim rollout")
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--profile", default="quick", help="e2: benchmark profile (quick, then standard)")
    ap.add_argument("--stages", default=None, help="e2: subset of benchmark stages")
    ap.add_argument("--vx-max", type=float, default=5.0, help="e2: top command (P2C trained up to 5 m/s)")
    ap.add_argument("--tree", type=Path, default=REPO / "analysis/v9_tree", help="e3collect: v9 code tree")
    ap.add_argument("--stage", default="P2C")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=1500, help="e3collect: control steps (50 Hz)")
    ap.add_argument("--every", type=int, default=25, help="e3collect: keep one step in this many")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=30, help="e3probe: MLP probe epochs")
    a = ap.parse_args()
    a.model, a.out = a.model.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    {"variants": cmd_variants, "e1": cmd_e1, "e2": cmd_e2, "e3collect": cmd_e3collect,
     "e3probe": cmd_e3probe}[a.command](a)


if __name__ == "__main__":
    main()
