#!/usr/bin/env python3
"""Record training-simulator states for the offline encoder study (SWAQ vs teacher-student latent alignment).

Runs a frozen policy (default: the distilled policy, with its own training-time action noise) in the unified task at
stage 6 (all terrains, pushes, payload, full randomisation, cap 6.8), legs on the measured curve with braking drawn per
env (back-EMF / mirror). Saves, per policy step, for every env:
    actor   [T, N, 1200] float16   the deployed policy's input (20-frame history)
    recon   [T, N, 115]            privileged next-step target group (SWAQ)
    critic  [T, N, 414]            critic observations (height scan, contact forces, ...)
    motor   [T, N, 66]             per-joint randomisation ratios (kp, kd, strength, no-load speed) + hw-motor + brake flags
    mu      [T, N, 16]             the policy's mean action
    done    [T, N]                 episode ended at this step (the next row of that env is post-reset)

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/encoder_study/record.py --num_envs 1024 --warmup 100 --steps 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(REPO / "submissions_cmdgate_distill/model_2999/final_weights.pt"))
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(REPO / "logs/encoder_study/data.npz"))
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    st = out.parent / "start_state.json"
    st.write_text(json.dumps({"iter": 0.0, "stage": 6, "stage_start": 0.0, "cap": 6.8, "floor_start": -1.0}))
    os.environ.setdefault("XTERRA_UNI_RESUME", str(st))
    os.environ.setdefault("UNI_MEAS_LEGS", "1")
    os.environ.setdefault("MEAS_BRAKE", "random")

    import numpy as np
    import torch
    import yaml

    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.rl.plan_a_model import load_frozen_plan_a

    torch.manual_seed(a.seed)
    dev = "cuda:0"
    cfg = load_env_cfg("xTerra-Mjlab-Velocity-Unified-Dhav1w")
    cfg.scene.num_envs = a.num_envs
    cfg.seed = a.seed
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=100.0)

    pol = load_frozen_plan_a(a.policy, dev)
    sd = torch.load(a.policy, map_location=dev, weights_only=False)["actor_state_dict"]
    dist = (yaml.unsafe_load((Path(a.policy).parent / "agent.yaml").read_text())["actor"]["distribution_cfg"])
    std = torch.minimum(torch.maximum(sd["distribution.std_param"], torch.tensor(dist["std_min"], device=dev)),
                        torch.tensor(dist["std_max"], device=dev))
    print("[rec] action std", [round(float(s), 3) for s in std])

    robot = env.unwrapped.scene["robot"]

    def motor_ratios() -> torch.Tensor:
        cols = []
        for act in robot.actuators:
            d = getattr(act, "_xt_dr_default", None)
            for name in ("stiffness", "damping", "force_limit", "velocity_limit_motor"):
                cur = getattr(act, name, None)
                if cur is None:
                    continue
                ref = d[name] if d is not None else cur
                r = torch.where(ref.abs() > 1e-9, cur / ref.clamp(min=1e-9), torch.ones_like(cur))
                cols.append(r)
        u = env.unwrapped
        hw = getattr(u, "_xt_hw_motor", torch.zeros(u.num_envs, dtype=torch.bool, device=dev)).float()[:, None]
        bb = [act.brake_bemf[:, :1] for act in robot.actuators if hasattr(act, "brake_bemf")]
        return torch.cat(cols + [hw] + bb[:1], dim=1)

    obs = env.get_observations()
    names = {g: env.unwrapped.observation_manager.active_terms[g] for g in ("actor", "critic", "recon")}
    dims = {g: [list(d) for d in env.unwrapped.observation_manager.group_obs_term_dim[g]] for g in names}
    rec = {k: [] for k in ("actor", "recon", "critic", "motor", "mu", "done")}
    for t in range(a.warmup + a.steps):
        with torch.no_grad():
            mu = pol(obs["actor"])
            act = mu + std * torch.randn_like(mu)
        if t >= a.warmup:
            rec["actor"].append(obs["actor"].half().cpu())
            rec["recon"].append(obs["recon"].float().cpu())
            rec["critic"].append(obs["critic"].float().cpu())
            rec["motor"].append(motor_ratios().float().cpu())
            rec["mu"].append(mu.float().cpu())
        obs, _, dones, _ = env.step(act)
        if t >= a.warmup:
            rec["done"].append(dones.bool().cpu())
        if t % 50 == 0:
            print(f"[rec] step {t}/{a.warmup + a.steps}, done frac {float(dones.float().mean()):.3f}", flush=True)
    arr = {k: torch.stack(v).numpy() for k, v in rec.items()}
    np.savez(out, **arr, meta=json.dumps({"names": names, "dims": dims, "policy": a.policy, "seed": a.seed,
                                          "num_envs": a.num_envs, "warmup": a.warmup}))
    print("[rec] wrote", out, {k: v.shape for k, v in arr.items()}, "motor cols", arr["motor"].shape[-1])


if __name__ == "__main__":
    main()
