"""Stock PPO actor-critic runner for the xTerra mjlab velocity tasks.

Replaces the former HIM / H-Infinity runners. PPO, the actor, the critic and
the rollout loop are all inherited unchanged from
``mjlab.rl.MjlabOnPolicyRunner`` -> ``rsl_rl.runners.OnPolicyRunner``. The
actor is rsl-rl's ``MLPModel`` and it consumes the env's ``actor`` obs group
verbatim: mjlab flattens each obs term's history buffer oldest->newest and
concatenates per term, so the 360-d input is TERM-MAJOR (6 frames of a 60-d
one-step obs, each term holding its own 6 frames contiguously). There is no
history permutation and no estimator.

Only three things are added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, so the sim2sim driver and the eval
   suite read this run's true action, obs and gain contract instead of
   guessing it.
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) is
   carried through save/load, or a ``--resume`` silently restarts the speed
   ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import math
import os

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed", "_xt_s7_curriculum_state", "_xt_v3c_")


class ConvergenceEarlyStop(Exception):
    """Raised when policy convergence criteria are met to terminate training cleanly."""
    pass


class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger
        self.logger.runner = self

        # Convergence / early stopping configuration
        self._early_stop_enabled = os.environ.get("XTERRA_EARLY_STOP", "0") == "1"
        self._early_stop_patience = int(os.environ.get("XTERRA_EARLY_STOP_PATIENCE", "150"))
        self._early_stop_target_cap = float(os.environ.get("XTERRA_EARLY_STOP_TARGET_CAP", "5.0"))
        self._early_stop_rel_err = float(os.environ.get("XTERRA_EARLY_STOP_REL_ERR", "0.08"))
        self._early_stop_counter = 0

        # Deploy descriptor (shared deploy.yaml schema). Non-fatal: without it
        # the run simply has no deploy.yaml, and the eval suite says so.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=_tc.get("clip_actions"),
                )
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")
            # soft clip inside the actor, from this run's deploy.yaml clips (fatal if requested and impossible)
            _ac = (_tc.get("actor") or _tc.get("policy") or {}) if isinstance(_tc, dict) else {}
            _frac = float(_ac.get("action_soft_clip", 0.0) or 0.0)
            if _frac > 0.0:
                import yaml
                from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
                with open(os.path.join(log_dir, "params", "deploy.yaml")) as f:
                    lo, hi = soft_bounds_from_deploy(yaml.safe_load(f))
                self.alg.actor.action_filter.set_soft_bounds(lo, hi, _frac)
                print(f"[INFO] soft action clip in the actor: margin {_frac:g} of range; raw bounds lo={lo} hi={hi}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)
        # v14 (xTerra 2026-11-30: "make sure your mean_action_std in training goes under 0.3"): anneal the per-dimension std
        # CEILING of the actor's ClampedGaussianDistribution from the warm start's effective std to the end values.
        _ann = os.environ.get("XT_STD_ANNEAL", "").strip()   # "it0:it1:leg_end:wheel_end", e.g. "200:900:0.28:0.25"
        if _ann:
            self._install_std_anneal(_ann)

    # ----------------------------------------------------------- std anneal (v14)
    def _install_std_anneal(self, spec: str) -> None:
        """Linear ceiling on the action std: start = the effective std at launch (per dimension), end = leg_end / wheel_end
        (action layout [hip, thigh, calf, wheel] x 4), ramped over update calls it0 -> it1. The std stays learnable below
        the ceiling; rsl_rl logs the clamped std as Policy/mean_std ("Mean action std")."""
        import torch as _t
        from xterra_loco.mjlab.rl.plan_a_model import ClampedGaussianDistribution
        it0, it1, leg_end, wh_end = spec.split(":")
        it0, it1, leg_end, wh_end = int(it0), int(it1), float(leg_end), float(wh_end)
        ds = [m for m in self.alg.actor.modules() if isinstance(m, ClampedGaussianDistribution)]
        if not ds:
            print("[WARN] XT_STD_ANNEAL: no ClampedGaussianDistribution in the actor, NOT applied")
            return
        d = ds[0]
        n = d.std_hi.numel()
        with _t.no_grad():
            start = _t.minimum(_t.maximum(d.std_param.detach().reshape(-1), d.std_lo), d.std_hi).clone()
        end = _t.tensor(([leg_end] * 3 + [wh_end]) * (n // 4), device=start.device, dtype=start.dtype)
        end = _t.minimum(end, start)
        lo = d.std_lo.clone()
        state = {"k": 0}
        orig = self.alg.update

        def _upd(*a, **kw):
            k = state["k"]
            fr = min(max((k - it0) / max(it1 - it0, 1), 0.0), 1.0)
            d.std_hi.copy_(_t.maximum(start + (end - start) * fr, lo))
            state["k"] = k + 1
            return orig(*a, **kw)

        self.alg.update = _upd
        print(f"[INFO] std anneal: ceiling {start.mean().item():.3f} -> {end.mean().item():.3f} (mean) over updates {it0}-{it1}; "
              f"leg end {leg_end:g}, wheel end {wh_end:g}")

    # ----------------------------------------------------------- convergence
    def _check_convergence(self, it: int, extras: dict | None = None) -> None:
        """Evaluate convergence criteria and trigger early stop if stabilized."""
        if not self._early_stop_enabled:
            return
        uenv = getattr(self.env, "unwrapped", self.env)
        speed_cap = float(getattr(uenv, "_xt_speed_cap", 0.0))

        # Option B: compute live relative tracking error directly from current iteration rollout metrics
        rel_err = None
        if extras is not None and "twist/band_x_err" in extras and "twist/band_x_mag" in extras:
            mag = float(extras["twist/band_x_mag"])
            if mag > 1e-4:
                rel_err = float(extras["twist/band_x_err"]) / mag

        # Fallback to curriculum scalar if live rollout metric is not present
        if rel_err is None:
            rel_err = float(getattr(uenv, "_xt_speed_rel_err", 1.0))
            if math.isnan(rel_err):
                return

        # Track EMA of relative error for smooth convergence gating
        if getattr(self, "_early_stop_ema_err", None) is None:
            self._early_stop_ema_err = rel_err
        else:
            self._early_stop_ema_err = 0.9 * self._early_stop_ema_err + 0.1 * rel_err

        # Fall rate guard: calculate true termination fall fraction (falls / total resets)
        if extras is not None:
            n_fall = float(extras.get("Episode_Termination/fell_over", extras.get("fell_over", 0.0)))
            n_time = float(extras.get("Episode_Termination/time_out", extras.get("time_out", 0.0)))
            n_bound = float(extras.get("Episode_Termination/out_of_terrain_bounds", 0.0))
            total_resets = n_fall + n_time + n_bound
            fall_rate = (n_fall / total_resets) if total_resets > 1e-4 else 0.0
            if fall_rate > 0.05:  # require < 5% fall rate among terminating envs
                self._early_stop_counter = 0
                return

        if (
            speed_cap >= self._early_stop_target_cap
            and rel_err <= self._early_stop_rel_err
            and self._early_stop_ema_err <= self._early_stop_rel_err
        ):
            self._early_stop_counter += 1
            if self._early_stop_counter >= self._early_stop_patience:
                raise ConvergenceEarlyStop(
                    f"Speed cap reached {speed_cap:.2f} m/s (>= target {self._early_stop_target_cap:.2f} m/s) "
                    f"with live relative error {rel_err:.4f} (EMA: {self._early_stop_ema_err:.4f} <= {self._early_stop_rel_err:.4f}) "
                    f"stable across {self._early_stop_counter} consecutive iterations."
                )
        else:
            self._early_stop_counter = 0

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop with early stopping / convergence monitoring."""
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except ConvergenceEarlyStop as e:
            print(f"\n{'='*80}", flush=True)
            print(f"[CONVERGENCE] Early stopping triggered at iteration {self.current_learning_iteration}!", flush=True)
            print(f"[CONVERGENCE] Reason: {e}", flush=True)
            print(f"{'='*80}\n", flush=True)
            save_dir = getattr(self, "log_dir", None) or (self.logger.log_dir if self.logger else None)
            if save_dir is not None:
                converged_path = os.path.join(save_dir, "model_converged.pt")
                self.save(converged_path)
                import json
                uenv = getattr(self.env, "unwrapped", self.env)
                meta = {
                    "converged_iteration": self.current_learning_iteration,
                    "speed_cap": float(getattr(uenv, "_xt_speed_cap", 0.0)),
                    "rel_err": float(getattr(uenv, "_xt_speed_rel_err", 1.0)),
                    "reason": str(e),
                }
                meta_path = os.path.join(save_dir, "model_converged.json")
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
                print(f"[CONVERGENCE] Saved converged model to {converged_path} and {meta_path}", flush=True)
                if os.environ.get("XTERRA_AUTO_VIDEO", "1") == "1":
                    import subprocess
                    script = os.path.join(os.getcwd(), "scripts/render_checkpoint_videos.sh")
                    if os.path.exists(script):
                        print(f"[CONVERGENCE] Spawning automated video evaluation in background...", flush=True)
                        subprocess.Popen([script, converged_path, os.path.join(save_dir, "videos")])
            if self.logger.writer is not None:
                self.logger.stop_logging_writer()

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        try:
            # XTERRA_WARM_START_STRICT=0: donor lacks buffers the new actor adds
            # (e.g. v3 checkpoint -> ClampedGaussianDistribution std_lo/std_hi).
            # Missing keys keep their fresh init; shape mismatches still raise.
            strict = os.environ.get("XTERRA_WARM_START_STRICT", "1") != "0"
            load_cfg = dict(_WARM_START_LOAD_CFG)
            # XT_WARM_ACTOR_ONLY=1: keep the donor's policy, start a fresh critic (e.g. a 4-head
            # multi-critic donor -> single-critic run; the critic then re-learns during warm-up)
            if os.environ.get("XT_WARM_ACTOR_ONLY", "0") == "1":
                load_cfg["critic"] = False
                print("[INFO] warm start: actor only (XT_WARM_ACTOR_ONLY=1), fresh critic")
            self.load(path, load_cfg=load_cfg, strict=strict)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        print(
            "[INFO] warm start: actor + critic transferred; optimizer, "
            "iteration counter and curriculum start fresh"
        )

    # ------------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for dhav1w).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        Tensors with ndim > 1 are skipped: nothing the curriculum owns is wider
        than per-env, so a 2-D attribute is someone else's buffer.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES)
            and (not torch.is_tensor(v) or v.ndim <= 1)
        }

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1:
                # Per-env buffer (e.g. ``_xt_speed_cap_vec_x``): only valid at
                # the same fleet size, so drop it when --num_envs changed.
                if v.shape[0] != uenv.num_envs:
                    skipped.append(k)
                    continue
                v = v.to(self.device)
            elif torch.is_tensor(v):
                v = v.to(self.device)
            setattr(uenv, k, v)
        shown = {
            k: (
                float(v)
                if torch.is_tensor(v) and v.ndim == 0
                else f"<tensor{tuple(v.shape)}>"
                if torch.is_tensor(v)
                else v
            )
            for k, v in xt.items()
            if k not in skipped
        }
        print(f"[INFO] restored speed-curriculum state: {shown}")
        if skipped:
            print(
                "[WARN] curriculum per-env buffers dropped (num_envs changed): "
                f"{skipped}"
            )

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        if not xt:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["xt_curriculum"] = xt
        torch.save(ckpt, path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        try:
            infos = super().load(path, load_cfg, strict, map_location)
        except (RuntimeError, KeyError) as e:
            if strict:
                raise
            # Fallback for Net2Net growth / multi-critic head transitions
            loaded = torch.load(path, map_location=map_location or self.device, weights_only=False)
            if load_cfg is None or load_cfg.get("actor", True):
                k = "actor_state_dict" if "actor_state_dict" in loaded else "model_state_dict"
                if k in loaded:
                    self._adapt_module(self.alg.actor, loaded[k])
            if load_cfg is None or load_cfg.get("critic", True):
                if "critic_state_dict" in loaded:
                    self._adapt_module(self.alg.critic, loaded["critic_state_dict"])
            infos = loaded.get("infos", {})
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        return infos

    @staticmethod
    def _adapt_module(module: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, param in module.named_parameters():
                if name in state_dict:
                    cp = state_dict[name].to(param.device)
                    if cp.shape == param.shape:
                        param.copy_(cp)
                    elif cp.dim() == param.dim():
                        slices = tuple(slice(0, min(sc, sp)) for sc, sp in zip(cp.shape, param.shape))
                        param[slices].copy_(cp[slices])
                        if (os.environ.get("XT_WARM_ZERO_NEW", "0") == "1" and param.dim() == 2
                                and param.shape[1] > cp.shape[1]):
                            # new INPUT columns start at 0: the grown network computes exactly the old function at
                            # iteration 0 and learns to use the new inputs (v5 critic term, docs/V5_PLAN.md 10)
                            param[:, cp.shape[1]:].zero_()
                        print(f"[WARM_START] Adapted {name}: {cp.shape} -> {param.shape}")
            for name, buf in module.named_buffers():
                if name in state_dict:
                    cp = state_dict[name].to(buf.device)
                    if cp.shape == buf.shape:
                        buf.copy_(cp)
                    elif cp.dim() == buf.dim():
                        slices = tuple(slice(0, min(sc, sp)) for sc, sp in zip(cp.shape, buf.shape))
                        buf[slices].copy_(cp[slices])


class NanGuardMixin:
    """Sanitize non-finite observations instead of aborting the run.

    Paired with the ``nonfinite_state`` termination (which RESETS the diverged
    env), this keeps one bad MuJoCo-Warp world from killing a multi-hour run
    (v3 died at iteration 4709 on a NaN in the critic group). Every occurrence is
    counted and printed, so it is never silent.
    """

    def _install_nan_guard(self) -> None:
        env = self.env
        orig_step = env.step
        self._nan_events = 0

        def guarded_step(actions):
            obs, rew, dones, extras = orig_step(actions)
            bad_rows = None
            for k in list(obs.keys()):
                v = obs[k]
                nf = ~torch.isfinite(v)
                if nf.any():
                    rows = nf.view(v.shape[0], -1).any(dim=1)
                    bad_rows = rows if bad_rows is None else (bad_rows | rows)
                    obs[k] = torch.nan_to_num(v, nan=0.0, posinf=100.0, neginf=-100.0)
            if not torch.isfinite(rew).all():
                rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
            if bad_rows is not None:
                n = int(bad_rows.sum())
                self._nan_events += n
                print(f"[nan-guard] sanitized non-finite obs in {n} env(s) (total {self._nan_events})", flush=True)
                dones = torch.where(bad_rows.to(dones.device), torch.ones_like(dones), dones)
            return obs, rew, dones, extras

        env.step = guarded_step
