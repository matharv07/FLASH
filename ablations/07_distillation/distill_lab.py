#!/usr/bin/env python3
"""Distillation experiments: train a student with switchable techniques, and score it closed-loop.

Use through scripts/mjlab/distill_lab.sh, which sets the teacher's environment variables.
  train  BC + DAgger. --data-scale, --lr-decay, --loss, --copy-std are the experiment switches.
  score  Teacher and each student drive the same seeded envs (terrain levels spread over all rows);
         reports action error against the teacher, falls and speed tracking, split by situation.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
import yaml
from tensordict import TensorDict

from distill_w12 import save_stage

ACTIONS = 16


def td(x):
    return TensorDict({"actor": x}, batch_size=[len(x)])


def load_teacher(path, device):
    deploy = yaml.safe_load((path / "deploy.yaml").read_text())
    donor = torch.load(path / "final_weights.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    policy = torch.jit.load(str(path / "final.pt"), map_location=device).eval()
    return deploy, donor, policy


def make_env(args, deploy, num_envs, scoring):
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import _assert_dhav1w_deploy_contract

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = num_envs
    cfg.seed = args.seed
    cap = deploy["twist_command"]["lin_vel_x"][1]
    cfg.curriculum["speed_levels"].params.update(x_start=cap, x_max=cap)
    cfg.observations["actor"].history_length = deploy["history_size"]
    if scoring:
        # Fixed, evenly spread difficulty, so every policy is scored on the same ground.
        cfg.curriculum.pop("terrain_levels", None)
        cfg.scene.terrain.max_init_terrain_level = None
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    _assert_dhav1w_deploy_contract(env)
    return env


def check_contract(env, deploy, out):
    """The rollout observations and actions must be what the teacher was exported with."""
    from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

    dump_deploy_descriptor(env, str(out), deploy["num_one_step_obs"], deploy["raw_action_clip"])
    mine = yaml.safe_load((out / "params/deploy.yaml").read_text())
    for key in ("action_joint_order", "actions", "default_joint_pos", "observations", "policy_dt",
                "history_size", "history_layout", "raw_action_clip"):
        if mine[key] != deploy[key]:
            raise ValueError(f"Rollout {key} differs from the teacher deploy descriptor (wrong profile?)")


# ------------------------------------------------------------------ feature distillation
class FeatureLoss(torch.nn.Module):
    """Hint-style feature distillation on top of the action loss (training only, nothing here is exported).

    Three teacher features, each standardised with statistics from the first batch:
      latent     the encoder's output (student latent compared directly)
      hidden     the gate-weighted last hidden layer of the teacher's experts (from the student's, through a linear map)
      estimator  the teacher's estimator latent, if it has one (from the student's last hidden layer, linear map)
    """

    def __init__(self, student, teacher_dir, obs, deploy, jit_teacher, device):
        super().__init__()
        from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
        from xterra_loco.mjlab.rl.plan_a_model import PlanAActorModel

        cfg = yaml.full_load((teacher_dir / "agent.yaml").read_text())["actor"]
        kwargs = {k: v for k, v in cfg.items() if k != "class_name"}
        model = PlanAActorModel(obs, {"actor": ["actor"]}, "actor", ACTIONS, **kwargs).to(device)
        if float(cfg.get("action_soft_clip", 0.0)):
            model.action_filter.set_soft_bounds(*soft_bounds_from_deploy(deploy), float(cfg["action_soft_clip"]))
        weights = torch.load(teacher_dir / "final_weights.pt", map_location=device, weights_only=False)["actor_state_dict"]
        missing, _ = model.load_state_dict(weights, strict=False)
        if [k for k in missing if k.startswith(("mlp.", "obs_normalizer."))]:
            raise ValueError(f"Teacher weights missing: {missing}")
        model.eval().requires_grad_(False)
        with torch.no_grad():
            torch.testing.assert_close(model(td(obs["actor"])), jit_teacher(obs["actor"]), atol=1e-4, rtol=1e-4)
        print("Feature teacher rebuilt from weights; matches the exported policy")
        self.__dict__["teacher"], self.__dict__["student"] = model, student   # not registered as submodules

        student_width = student.mlp.experts[0][-1].in_features
        teacher_width = model.mlp.experts[0][-1].in_features
        self.hidden_map = torch.nn.Linear(student_width, teacher_width).to(device)
        self.estimator = model.mlp.estimator if getattr(model.mlp, "estimator", None) is not None else None
        self.estimator_map = None
        if self.estimator is not None:
            with torch.no_grad():
                width = self.estimator(model.obs_normalizer(obs["actor"])).shape[-1]
            self.estimator_map = torch.nn.Linear(student_width, width).to(device)
        self.stats = {}

    @staticmethod
    def _hidden_layers(model, x, latent):
        """Each expert's activations just before its output layer (computed directly: hooks would break the export)."""
        normalised = model.obs_normalizer(x)
        frames = normalised[:, model.mlp.frame_index].view(len(x), model.mlp.history, model.mlp.frame_dim)
        z = torch.cat([latent, frames[:, -1]], dim=-1)
        outputs = []
        for expert in model.mlp.experts:
            h = z
            for layer in list(expert)[:-1]:
                h = layer(h)
            outputs.append(h)
        return outputs

    @torch.no_grad()
    def _targets(self, x):
        t = self.teacher
        t(td(x))
        gate = t.last_gate
        hidden = sum(gate[:, i:i + 1] * h for i, h in enumerate(self._hidden_layers(t, x, t.last_latent)))
        out = {"latent": t.last_latent, "hidden": hidden}
        if self.estimator is not None:
            out["estimator"] = self.estimator(t.obs_normalizer(x))
        for k, v in out.items():
            if k not in self.stats:
                self.stats[k] = (v.mean(0), v.std(0).clamp(min=1e-2))
        return out

    def forward(self, x):
        """Call right after ``student(td(x))``: uses the student's cached latent and hidden layer."""
        latent = self.student.last_latent
        hidden = self._hidden_layers(self.student, x, latent)[0]
        targets = self._targets(x)
        predictions = {"latent": latent, "hidden": self.hidden_map(hidden)}
        if self.estimator is not None:
            predictions["estimator"] = self.estimator_map(hidden)
        losses = []
        for k, target in targets.items():
            mean, std = self.stats[k]
            guess = predictions[k]
            if k == "latent":
                guess = (guess - mean) / std          # same space as the teacher's latent
            losses.append((guess - (target - mean) / std).square().mean())
        self.__dict__["parts"] = {k: v.item() for k, v in zip(targets, losses)}
        return sum(losses) / len(losses)


# ------------------------------------------------------------------ train
@torch.no_grad()
def collect(env, teacher, student, steps, stride, clip, noise=None, beta=0.0, hold=25, pairs=False, drop=0):
    """Labels are always the teacher's clean action for the visited state.

    noise (DART): per-action std added to what the teacher EXECUTES in its own rollouts.
    beta (mixed DAgger): in student rollouts, every ``hold`` steps each env is handed to the teacher with this probability.
    """
    if drop:
        env.common_step_counter = 10_000_000   # step-gated terminations (self-collision) on from the start
    obs, _ = env.reset()
    n = (steps + stride - 1) // stride
    keep = torch.ones((n, env.num_envs), dtype=torch.bool)
    xn = torch.empty((n, env.num_envs, obs["actor"].shape[-1])) if pairs else None
    valid = torch.zeros((n, env.num_envs), dtype=torch.bool) if pairs else None
    prev_done = None
    xs = torch.empty((n, env.num_envs, obs["actor"].shape[-1]))
    ys = torch.empty((n, env.num_envs, ACTIONS))
    done_count = torch.zeros((), device=obs["actor"].device)
    started = time.monotonic()
    for step in range(steps):
        x = obs["actor"]
        target = teacher(x)
        if step % stride == 0:
            xs[step // stride] = x.cpu()
            ys[step // stride] = target.cpu()
        elif pairs and step % stride == 1:
            # the observation one step after a stored one; not a pair if that env was reset in between
            xn[step // stride] = x.cpu()
            valid[step // stride] = ~prev_done
        if student is None:
            actions = target if noise is None else target + torch.randn_like(target) * noise
        else:
            actions = student(obs)
            if beta > 0:
                if step % hold == 0:
                    takeover = torch.rand(env.num_envs, 1, device=actions.device) < beta
                actions = torch.where(takeover, target, actions)
        obs, _, done, _, _ = env.step(actions.clamp(-clip, clip))
        done_count += done.sum()
        prev_done = done.cpu().bool()
        if drop and prev_done.any():
            # remove the samples from the last ``drop`` steps before this termination
            first, last = max(0, (step - drop + stride) // stride), step // stride
            keep[first:last + 1, prev_done] = False
        if (step + 1) % 512 == 0 or step + 1 == steps:
            print(f"  collected {step + 1}/{steps} ({(step + 1) * env.num_envs / (time.monotonic() - started):.0f} env steps/s)")
    if not (xs.isfinite().all() and ys.isfinite().all()):
        raise ValueError("Nonfinite observation or teacher action in the rollout")
    print(f"  {n * env.num_envs:,} labels, {int(done_count)} episodes ended")
    if drop:
        print(f"  filtered out {int((~keep).sum()):,} labels within {drop} steps before a failure")
    return xs, ys, keep, xn, valid


def fit(student, datasets, weight, args, epochs, device, features=None):
    # Whole env lanes are held out; every optimiser step draws equally from each rollout.
    def split(data, validation):
        x, y, keep, xn, ok = data
        held = torch.arange(x.shape[1]) % 8 == 0
        lanes = held if validation else ~held
        rows = keep[:, lanes].flatten()
        out = [x[:, lanes].flatten(0, 1), y[:, lanes].flatten(0, 1)]
        if xn is not None:
            out += [xn[:, lanes].flatten(0, 1), ok[:, lanes].flatten()]
        return out if rows.all() else [t[rows] for t in out]

    train = [split(d, False) for d in datasets]
    valid = split(datasets[-1], True)[:2]
    mirror = student.mirror_maps(device) if args.mirror else None
    per_set = args.batch // len(train)
    updates = math.ceil(sum(len(t[0]) for t in train) / args.batch)
    parameters = list(student.parameters()) + (list(features.hidden_map.parameters()) if features else [])
    if features and features.estimator_map is not None:
        parameters += list(features.estimator_map.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates * epochs, eta_min=args.lr * 0.05)
                if args.lr_decay == "cosine" else None)
    history = []
    smooth = feature = None
    for epoch in range(1, epochs + 1):
        for _ in range(updates):
            picks = [torch.randint(len(t[0]), (per_set,)) for t in train]
            batch = [torch.cat([d[k][i] for d, i in zip(train, picks)]).to(device) for k in range(len(train[0]))]
            x, y = batch[:2]
            if mirror:
                obs_perm, obs_sign, act_perm, act_sign = mirror
                x = torch.cat([x, x[:, obs_perm] * obs_sign])
                y = torch.cat([y, y[:, act_perm] * act_sign])
            prediction = student(td(x))
            loss = ((prediction - y).square() * weight).mean()
            if features:
                feature = features(x)
                loss = loss + args.feature * feature
            if args.smooth > 0:
                # temporal smoothness: the student's own action should not jump between consecutive observations
                xn, ok = batch[2], batch[3].float()
                step_change = (student(td(xn)) - prediction[:len(xn)]).square().mean(dim=1)
                smooth = (step_change * ok).sum() / ok.sum().clamp(min=1.0)
                loss = loss + args.smooth * smooth
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if schedule:
                schedule.step()
        with torch.no_grad():
            raw = weighted = 0.0
            for x, y in zip(valid[0].split(8192), valid[1].split(8192)):
                err = (student(td(x.to(device))) - y.to(device)).square()
                raw += err.mean().item() * len(x)
                weighted += (err * weight).mean().item() * len(x)
        history.append({"epoch": epoch, "mse": raw / len(valid[0]), "weighted_mse": weighted / len(valid[0])})
        print(f"  epoch {epoch}/{epochs}: held-out MSE {history[-1]['mse']:.5f}, weighted {history[-1]['weighted_mse']:.5f}"
              + (f", action step change {smooth.item():.5f}" if smooth is not None else "")
              + (f", feature loss {feature.item():.5f} (" + ", ".join(f"{k} {v:.4f}" for k, v in features.parts.items()) + ")"
                 if feature is not None else ""))
    return history


def train(args):
    from mjlab.tasks.registry import load_rl_cfg

    from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
    from xterra_loco.mjlab.rl.plan_a_model import PlanAActorModel

    teacher_dir = args.teacher.resolve()
    deploy, donor, teacher = load_teacher(teacher_dir, args.device)
    teacher_cfg = yaml.full_load((teacher_dir / "agent.yaml").read_text())["actor"]

    bc_steps = round(args.bc_steps * args.data_scale)
    dagger_steps = round(args.dagger_steps * args.data_scale)
    labels = (math.ceil(bc_steps / args.stride) + args.rounds * math.ceil(dagger_steps / args.stride)) * args.num_envs
    gigabytes = labels * (deploy["history_size"] * deploy["num_one_step_obs"] + ACTIONS) * 4 / 1e9
    available = next(int(l.split()[1]) * 1024 / 1e9 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    print(f"Dataset: {labels:,} labels, {gigabytes:.1f} GB in host memory ({available:.1f} GB available)")
    if gigabytes > 0.75 * available:
        raise SystemExit("Dataset would not fit: lower --data-scale or --num-envs, or raise --stride")

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)
    env = make_env(args, deploy, args.num_envs, scoring=False)
    try:
        check_contract(env, deploy, args.out)
        obs, _ = env.reset()
        actor_cfg = dataclasses.asdict(load_rl_cfg(args.task).actor)
        for key in ("encoder_type", "encoder_hidden_dims", "latent_dim", "term_dims", "activation"):
            if actor_cfg[key] != teacher_cfg[key]:
                raise ValueError(f"Student and teacher differ in {key}")
        kwargs = {k: v for k, v in actor_cfg.items() if k != "class_name"}
        student = PlanAActorModel(obs, {"actor": ["actor"]}, "actor", ACTIONS, **kwargs).to(args.device)
        soft_clip = float(actor_cfg.get("action_soft_clip", 0.0))
        if soft_clip:
            student.action_filter.set_soft_bounds(*soft_bounds_from_deploy(deploy), soft_clip)

        prefixes = ("obs_normalizer.",) + (("mlp.encoder.",) if args.copy_encoder else ())
        same_head = all(tuple(actor_cfg[k]) == tuple(teacher_cfg[k]) if k == "hidden_dims"
                        else actor_cfg[k] == teacher_cfg[k] for k in ("hidden_dims", "num_experts", "has_estimator"))
        if same_head and args.copy_head:
            prefixes += ("mlp.experts.", "mlp.gate.")
        loaded = {k: v for k, v in donor.items() if k.startswith(prefixes)}
        expected = {k for k in student.state_dict() if k.startswith(prefixes)}
        if expected != loaded.keys():
            raise ValueError(f"Teacher transfer keys mismatch: {expected ^ loaded.keys()}")
        student.load_state_dict(loaded, strict=False)

        teacher_std = donor["distribution.std_param"].to(args.device).clamp(min=0.1)
        if args.copy_std:
            with torch.no_grad():
                student.distribution.std_param.copy_(teacher_std)
        weight = torch.ones(ACTIONS, device=args.device)
        if args.loss == "teacher_std":
            weight = teacher_std.pow(-2)
            weight /= weight.mean()
        print("Action loss weights:", [round(w, 2) for w in weight.tolist()])

        betas = [float(b) for b in args.beta.split(",")] if args.beta else []
        noise = args.dart_noise * teacher_std if args.dart_noise > 0 else None
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "run"}
        config.update(labels=labels, copied=list(prefixes), history={})
        features = (FeatureLoss(student, teacher_dir, obs, deploy, teacher, args.device)
                    if args.feature > 0 else None)
        datasets = []
        for round_idx in range(args.rounds + 1):
            name = "bc" if round_idx == 0 else f"dagger_{round_idx}"
            print(f"=== {name} ===")
            beta = betas[round_idx - 1] if 0 < round_idx <= len(betas) else 0.0
            if noise is not None and round_idx == 0:
                print(f"  DART: teacher action noise = {args.dart_noise} x teacher std")
            if beta:
                print(f"  mixed DAgger: teacher takeover probability {beta}")
            datasets.append(collect(env, teacher, None if round_idx == 0 else student,
                                    bc_steps if round_idx == 0 else dagger_steps, args.stride, deploy["raw_action_clip"],
                                    noise=noise, beta=beta, hold=args.beta_hold, pairs=args.smooth > 0,
                                    drop=args.drop_before_failure))
            config["history"][name] = fit(student, datasets, weight, args,
                                          args.bc_epochs if round_idx == 0 else args.dagger_epochs, args.device, features)
            save_stage(args.out / name, student, actor_cfg, teacher_dir / "deploy.yaml",
                       datasets[-1][0][0][:8].to(args.device), config["history"][name][-1]["mse"])
            (args.out / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()


# ------------------------------------------------------------------ rehearsal buffer
def buffer(args):
    """Store states the TEACHER visits, with its actions, for the XT_BC_BUFFER penalty during PPO fine-tuning.

    Set the fine-tune's XT_FT_* switches too, so the stored commands cover what the fine-tune will see.
    """
    teacher_dir = args.teacher.resolve()
    deploy, _, teacher = load_teacher(teacher_dir, args.device)
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    env = make_env(args, deploy, args.num_envs, scoring=True)     # all terrain difficulties, evenly spread
    try:
        check_contract(env, deploy, args.out)
        xs, ys, keep, _, _ = collect(env, teacher, None, args.steps, args.stride, deploy["raw_action_clip"])
        columns = env.scene.terrain.terrain_types.cpu()
        levels = env.scene.terrain.terrain_levels.cpu()
    finally:
        env.close()
    rows = keep.flatten()
    obs, actions = xs.flatten(0, 1)[rows], ys.flatten(0, 1)[rows]
    history = deploy["history_size"]
    cmd = obs[:, 3 * (history - 1):3 * history]                   # newest velocity command (vx, vy, wz)
    vx, vy, wz = cmd[:, 0], cmd[:, 1].abs(), cmd[:, 2].abs()
    shares = {"stand": (cmd.abs().amax(1) < 0.1), "reverse": vx < -0.1, "forward_0.1_to_4": (vx > 0.1) & (vx < 4),
              "forward_4_plus": vx >= 4, "sideways": vy > 0.1, "turn_in_place": (vx.abs() < 0.1) & (vy < 0.1) & (wz > 0.1)}
    summary = {"samples": len(obs), "seed": args.seed, "num_envs": args.num_envs, "steps": args.steps,
               "stride": args.stride, "teacher": str(teacher_dir),
               "command_share": {k: round(v.float().mean().item(), 4) for k, v in shares.items()},
               "command_range": {"vx": [cmd[:, 0].min().item(), cmd[:, 0].max().item()],
                                 "vy": [cmd[:, 1].min().item(), cmd[:, 1].max().item()],
                                 "wz": [cmd[:, 2].min().item(), cmd[:, 2].max().item()]},
               "terrain_columns_used": len(set(columns.tolist())),
               "terrain_levels": [int(levels.min()), int(levels.max())]}
    torch.save({"obs": obs.clone(), "teacher_action": actions.clone()}, args.out / "buffer.pt")
    (args.out / "buffer.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ------------------------------------------------------------------ score
class Meter:
    def __init__(self):
        self.sum, self.n = {}, {}

    def add(self, key, values, mask):
        self.sum[key] = self.sum.get(key, 0) + (values * mask).sum()
        self.n[key] = self.n.get(key, 0) + mask.sum()

    def result(self):
        return {k: (self.sum[k] / self.n[k]).item() for k in self.sum if self.n[k] > 0}


@torch.no_grad()
def rollout(env, driver, teacher, weight, deploy, args):
    """``driver`` controls the robot; the error is its action against the teacher's on the same observation."""
    clip = deploy["raw_action_clip"]
    history, frame = deploy["history_size"], deploy["num_one_step_obs"]
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
    columns = env.scene.terrain.terrain_types
    if env.scene.terrain.terrain_origins.shape[1] != len(names):
        names = [f"column_{i}" for i in range(env.scene.terrain.terrain_origins.shape[1])]
    levels = env.scene.terrain.terrain_levels.clone()
    rows = env.scene.terrain.terrain_origins.shape[0]
    # Some terminations switch on only after a number of env steps (P2DMid self-collision: 2400), and the counter
    # keeps running across rollouts. Pin it past every such gate so each policy is judged by the same rules.
    env.common_step_counter = 10_000_000
    obs, _ = env.reset(seed=args.seed)
    meter, ends = Meter(), {}
    fallen = torch.zeros((), device=env.device)
    timed_out = torch.zeros((), device=env.device)
    for step in range(args.warmup + args.steps):
        x = obs["actor"]
        target = teacher(x)
        action = driver(x)
        # term-major, oldest first: the 3-D velocity command is the first term of every frame
        command = x[:, 3 * (history - 1):3 * history]
        assert x.shape[1] == history * frame
        if step >= args.warmup:
            error = (action - target).square()
            weighted = (error * weight).mean(dim=1)
            error = error.mean(dim=1)
            speed, turn = command[:, 0].abs(), command[:, 2].abs()
            masks = {"all": torch.ones_like(speed, dtype=torch.bool),
                     "speed<2": speed < 2, "speed2-4": (speed >= 2) & (speed < 4), "speed>=4": speed >= 4,
                     "turning": turn > 0.5,
                     "easy_levels": levels < rows // 2, "hard_levels": levels >= rows // 2}
            masks.update({f"terrain:{n}": columns == i for i, n in enumerate(names)})
            for key, mask in masks.items():
                meter.add(f"mse/{key}", error, mask)
            meter.add("weighted_mse/all", weighted, masks["all"])
            velocity = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
            for key in ("all", "speed<2", "speed2-4", "speed>=4"):
                meter.add(f"vx_error/{key}", (velocity - command[:, 0]).abs(), masks[key])
        obs, _, _, _, _ = env.step(action.clamp(-clip, clip))
        if step >= args.warmup:
            fallen += env.termination_manager.terminated.sum()
            timed_out += env.termination_manager.time_outs.sum()
            for term in env.termination_manager.active_terms:
                ends[term] = ends.get(term, 0) + env.termination_manager.get_term(term).sum()
    minutes = args.steps * env.num_envs * deploy["policy_dt"] / 60
    return {"failures": int(fallen), "failures_per_robot_minute": fallen.item() / minutes,
            "time_outs": int(timed_out), "terminations": {k: int(v) for k, v in ends.items()},
            "robot_minutes": minutes, **meter.result()}


def score(args):
    teacher_dir = args.teacher.resolve()
    deploy, donor, teacher = load_teacher(teacher_dir, args.device)
    weight = donor["distribution.std_param"].to(args.device).clamp(min=0.1).pow(-2)
    weight /= weight.mean()
    policies = {"teacher": teacher}
    for path in args.policy:
        policies[f"{path.parent.name}/{path.name}"] = torch.jit.load(str(path / "final.pt"), map_location=args.device).eval()
    args.out.mkdir(parents=True)
    env = make_env(args, deploy, args.num_envs, scoring=True)
    results = {}
    try:
        check_contract(env, deploy, args.out)
        for name, policy in policies.items():
            results[name] = rollout(env, policy, teacher, weight, deploy, args)
            (args.out / "score.json").write_text(json.dumps(
                {"seed": args.seed, "num_envs": args.num_envs, "steps": args.steps, "policies": results}, indent=2))
            print(f"scored {name}")
    finally:
        env.close()
    keys = [k for k in results["teacher"] if k != "terminations"]
    width = max(len(k) for k in keys) + 2
    print("\n" + " " * width + "".join(f"{n[-22:]:>24s}" for n in results))
    for k in keys:
        print(f"{k:<{width}s}" + "".join(f"{r.get(k, float('nan')):24.5g}" for r in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--teacher", type=Path, required=True)
    common.add_argument("--task", required=True)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train", parents=[common])
    t.set_defaults(run=train)
    t.add_argument("--num-envs", type=int, default=128)
    t.add_argument("--bc-steps", type=int, default=2200)
    t.add_argument("--dagger-steps", type=int, default=1600)
    t.add_argument("--rounds", type=int, default=3)
    t.add_argument("--bc-epochs", type=int, default=20)
    t.add_argument("--dagger-epochs", type=int, default=12)
    t.add_argument("--stride", type=int, default=4)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--data-scale", type=float, default=1.0, help="multiplies bc and dagger rollout steps")
    t.add_argument("--lr-decay", choices=("none", "cosine"), default="none", help="cosine restarts every round")
    t.add_argument("--loss", choices=("mse", "teacher_std"), default="mse",
                   help="teacher_std weights each action by 1/teacher_std^2")
    t.add_argument("--copy-std", action=argparse.BooleanOptionalAction, default=True)

    t.add_argument("--dart-noise", type=float, default=0.0,
                   help="DART: noise on the executed teacher action in BC, as a fraction of teacher std")
    t.add_argument("--beta", default="", help="mixed DAgger: teacher takeover probability per DAgger round, e.g. 0.5,0.25,0")
    t.add_argument("--feature", type=float, default=0.0,
                   help="weight on matching the teacher's encoder latent, expert hidden layer and estimator")
    t.add_argument("--smooth", type=float, default=0.0, help="weight on the change between consecutive student actions")
    t.add_argument("--mirror", action="store_true", help="also train on the left/right mirror of every sample")
    t.add_argument("--drop-before-failure", type=int, default=0, help="drop labels this many steps before a failure")
    t.add_argument("--copy-head", action=argparse.BooleanOptionalAction, default=True,
                   help="copy the teacher's experts when the architectures match")
    t.add_argument("--copy-encoder", action=argparse.BooleanOptionalAction, default=True,
                   help="start from the teacher's encoder (the observation normaliser is always copied)")
    t.add_argument("--beta-hold", type=int, default=25, help="steps a takeover decision is held (50 steps = 1 s)")

    b = sub.add_parser("buffer", parents=[common])
    b.set_defaults(run=buffer)
    b.add_argument("--num-envs", type=int, default=128)
    b.add_argument("--steps", type=int, default=8800, help="teacher-driven policy steps (50 per second)")
    b.add_argument("--stride", type=int, default=4)

    s = sub.add_parser("score", parents=[common])
    s.set_defaults(run=score, seed=1000)
    s.add_argument("--policy", type=Path, nargs="*", default=[], help="stage folders holding final.pt")
    s.add_argument("--num-envs", type=int, default=512)
    s.add_argument("--steps", type=int, default=1500, help="scored steps per policy (50 per second)")
    s.add_argument("--warmup", type=int, default=100)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
