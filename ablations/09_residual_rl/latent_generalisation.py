#!/usr/bin/env python3
"""Latent-space check of the "VAE gives a denser, smoother representation" hypothesis.

Phase A (record): each policy drives 3 scenarios (100 m flat dash at 6.8, field_rough at 4.5, blocks10 at 4.5; 15 s each) under
4 motor conditions: old law (= training dynamics), measured curve (hardware), measured x0.8 strength, measured x0.8 no-load
speed. The sim2sim replay stream records every policy input (the 1200-number history) per control step.
Phase B (analyse), per policy, on its own recorded states:
  * noise sensitivity: relative latent change and relative action change under small observation noise
    (5 % of each input's training std): smaller = smoother map;
  * shift coverage: for the shifted-dynamics states, the nearest-neighbour distance to the same scenario's training-dynamics
    states, divided by the typical nearest-neighbour distance inside the training-dynamics set (neighbours within 0.2 s
    excluded). Computed in the latent and in the normalised input. latent/input < 1 = the encoder maps unseen dynamics closer
    to familiar states than the inputs themselves are ("denser" latent coverage).
    python scripts/latent_generalisation.py [--workers 24] [--skip-record]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BENCH = Path("/home/vishesh/test-time-alignment/dhav-bench")
POLICIES = {
    "baseline": REPO / "submissions_unified/model_9600",
    "vae1": REPO / "submissions_vae1/model_10942",
    "vae2": REPO / "submissions_vae2/model_10401",
    "model4": REPO / "submissions_ref/model4_stab_1800",
}
CONDS = {"old_law": (1.0, 1.0, True), "meas": (1.0, 1.0, False), "str0.8": (0.8, 1.0, False), "spd0.8": (1.0, 0.8, False)}
SCENS = {"dash": ("flat", 6.8), "field_rough": ("field_rough", 4.5), "blocks10": ("blocks10_s0", 4.5)}
DUR, SKIP, DEC, EXCL = 15.0, 50, 3, 10


def record(out: Path, workers: int, names) -> None:
    sys.path.insert(0, str(BENCH / "benchmark"))
    sys.path.insert(0, str(BENCH / "scripts"))
    import runner
    from spec import load_submission
    from suite import RunSpec
    for name in names:
        d = out / name
        specs = []
        for c, (s, v, old) in CONDS.items():
            for sc, (scene, V) in SCENS.items():
                rid = f"lat_{c}_{sc}"
                extra = ["--motor-strength-scale", f"{s:g}", "--motor-speed-scale", f"{v:g}",
                         "--replay-out", str(d / "runs" / rid / "replay.csv")]
                if old:
                    extra += ["--leg-motor-curve", "descriptor"]
                specs.append(RunSpec(rid, "latent", scene, (V, 0.0, 0.0), DUR, autopilot=True, extra=extra,
                                     tags={"cond": c, "scen": sc}))
        runner.run_all(specs, load_submission(POLICIES[name], name=name), d, workers, label=name + " ")


def _deploy(sub: Path):
    import torch
    import yaml
    spec = importlib.util.spec_from_file_location("ex", REPO / "scripts/export_plan_a_final.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    ck = torch.load(sub / "final_weights.pt", map_location="cpu", weights_only=False)
    return ex.build_deploy(ck, yaml.unsafe_load(open(sub / "agent.yaml"))["actor"])


def _inputs(path: Path) -> np.ndarray:
    sys.path.insert(0, str(BENCH / "scripts"))
    from sim2sim_mujoco_dhav1w import term_major_from_step_major
    head = path.open().readline().strip().split(",")
    cols = [i for i, h in enumerate(head) if h.startswith("hist_")]
    raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=cols, dtype=np.float32)
    return np.stack([term_major_from_step_major(r, 60, True) for r in raw]).astype(np.float32)


def _nn(q: np.ndarray, r: np.ndarray, excl: int | None = None) -> np.ndarray:
    d = np.sqrt(((q[:, None, :] - r[None, :, :]) ** 2).sum(-1))
    if excl is not None:
        i = np.arange(len(q))
        d[np.abs(i[:, None] - i[None, :]) <= excl // DEC] = np.inf
    return d.min(1)


def analyse(out: Path, names) -> dict:
    import torch
    res = {}
    for name in names:
        dep = _deploy(POLICIES[name])
        norm, net = dep[0], dep[1]
        std = norm._std.flatten() if hasattr(norm, "_std") else torch.ones(1200)
        lat, obs, inp = {}, {}, {}
        for c in CONDS:
            for sc in SCENS:
                p = out / name / "runs" / f"lat_{c}_{sc}" / "replay.csv"
                x = torch.from_numpy(_inputs(p)[SKIP:])
                with torch.no_grad():
                    z = norm(x)
                    h = net.encode(z)[0]
                lat[c, sc], obs[c, sc], inp[c, sc] = h.numpy(), z.numpy(), x
        # noise sensitivity on training-dynamics states
        x0 = torch.cat([inp["old_law", sc] for sc in SCENS])
        g = torch.Generator().manual_seed(0)
        eps = torch.randn(x0.shape, generator=g) * 0.05 * std
        with torch.no_grad():
            h0, h1 = net.encode(norm(x0))[0], net.encode(norm(x0 + eps))[0]
            a0, a1 = dep(x0), dep(x0 + eps)
        sens_lat = float((h1 - h0).norm(dim=1).mean() / (h0 - h0.mean(0)).norm(dim=1).mean())
        sens_act = float((a1 - a0).norm(dim=1).mean() / (a0 - a0.mean(0)).norm(dim=1).mean())
        cov = {}
        for c in ("meas", "str0.8", "spd0.8"):
            rl, ro = [], []
            for sc in SCENS:
                for space, store in (("lat", rl), ("obs", ro)):
                    D = lat if space == "lat" else obs
                    ref, q = D["old_law", sc][::DEC], D[c, sc][::DEC]
                    store.append(float(np.median(_nn(q, ref)) / np.median(_nn(ref, ref, excl=EXCL))))
            cov[c] = {"latent": float(np.mean(rl)), "input": float(np.mean(ro)), "latent/input": float(np.mean(rl) / np.mean(ro))}
        res[name] = {"noise_sens_latent": sens_lat, "noise_sens_action": sens_act, "shift_coverage": cov}
        print(name, json.dumps(res[name], indent=1), flush=True)
    (out / "latent_results.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--policies", default="baseline,vae1,vae2,model4")
    ap.add_argument("--skip-record", action="store_true")
    ap.add_argument("--out", default=str(REPO / "reports/latent_generalisation"))
    a = ap.parse_args()
    out, names = Path(a.out), a.policies.split(",")
    if not a.skip_record:
        record(out, a.workers, names)
    analyse(out, names)


if __name__ == "__main__":
    main()
