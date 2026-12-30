#!/usr/bin/env python3
"""Run a checkpoint in the training environment: SWAQ speed estimate vs true speed, how often ACS trims the command, command
categories, routing scores, difference to the teacher, falls.

    CUDA_VISIBLE_DEVICES=3 python scripts/v9distill/check.py <checkpoint.pt> [num_envs] [steps]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()


def main() -> None:
    import torch

    common.register()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from dataclasses import asdict
    from xterra_loco.mjlab.v9distill import TASK
    from xterra_loco.mjlab.v9distill.algo import DistillActor
    from xterra_loco.mjlab.v9distill.guard import Guard

    torch.manual_seed(0)
    n, steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1024, int(sys.argv[3]) if len(sys.argv) > 3 else 500
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = n
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=100.0)
    obs = env.get_observations()
    ac = asdict(load_rl_cfg(TASK))["actor"]
    ac.pop("class_name")
    groups = load_rl_cfg(TASK).obs_groups
    actor = DistillActor(obs, groups, "actor", 16, **ac).to("cuda:0").eval()
    sd = torch.load(sys.argv[1], map_location="cuda:0", weights_only=False)["actor_state_dict"]
    actor.load_state_dict(sd, strict=True)
    guard = Guard().to("cuda:0")
    teacher = actor._teacher[0].to("cuda:0")
    u = env.unwrapped
    err = bias = trim = dist = 0.0
    falls = 0
    tot, hit, cnt = 0, dict(slow=0.0, fast=0.0, other=0.0), dict(slow=0.0, fast=0.0, other=0.0)
    for step in range(steps):
        with torch.no_grad():
            mu = actor(obs)
            raw = obs["actor"]
            v = u.scene["robot"].data.root_link_lin_vel_b[:, 0]
            ve = actor.speed_estimate(raw)[:, 0]
            raw_w, w = actor.last_raw_w, actor.last_gate
            dist += float((mu - teacher(raw_w)).pow(2).mean())
            err += float((ve - v).abs().mean())
            bias += float((ve - v).mean())
            trim += float(((raw_w[:, 57] - raw[:, 57]).abs() > 1e-3).float().mean())
            _, cats = actor.route_targets(raw_w)
            for k, i in (("slow", 0), ("fast", 1), ("other", 2)):
                hit[k] += float(w[cats[k], i].sum())
                cnt[k] += float(cats[k].sum())
            tot += n
            obs, _, _, _ = env.step(mu)
        tm = u.termination_manager
        falls += int((tm.terminated & ~tm.time_outs).sum())
    print(f"[check] speed estimate error: mean |est - true| {err / steps:.3f} m/s, bias {bias / steps:+.3f} m/s")
    print(f"[check] ACS trimmed the newest forward command in {100 * trim / steps:.1f} % of samples")
    print("[check] categories: " + ", ".join(f"{k} {100 * cnt[k] / tot:.0f} % (routing score {hit[k] / max(cnt[k], 1):.2f})" for k in cnt))
    print(f"[check] action mse to teacher {dist / steps:.4f}; bad ends per 1000 env-s {1000 * falls / (steps * n * 0.02):.1f}")


if __name__ == "__main__":
    main()
