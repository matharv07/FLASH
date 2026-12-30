"""v3 student distillation runner (docs/PLAN_V3_EXECUTION.md, Phase 1 stage S).

rsl_rl's ``Distillation`` (DAgger: the student acts, the teacher labels every visited state) inside our runner, so
the run still writes ``params/deploy.yaml`` for the student's observation group and keeps curriculum state.

The teacher checkpoint comes from ``XT_V3_TEACHER`` (a PPO checkpoint of ``V3Teacher``: its ``actor_state_dict``
is loaded into the teacher). Its speed-curriculum state is restored too, so the student is distilled at the
command range the teacher finished at.
"""

from __future__ import annotations

import os

import torch

from rsl_rl.env import VecEnv

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import Dhav1wNanGuardRunner

TEACHER_ENV = "XT_V3_TEACHER"


class V3DistillRunner(Dhav1wNanGuardRunner):
    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kw) -> None:
        # same None-stripping mjlab does for actor / critic (MLPModel rejects empty cnn / rnn options)
        for key in ("student", "teacher"):
            if key in train_cfg:
                for opt in ("cnn_cfg", "distribution_cfg"):
                    if train_cfg[key].get(opt) is None:
                        train_cfg[key].pop(opt, None)
                if train_cfg[key].get("rnn_type") is None:
                    for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                        train_cfg[key].pop(opt, None)
        super().__init__(env, train_cfg, log_dir, device, **kw)
        path = os.environ.get(TEACHER_ENV)
        if path:
            loaded = torch.load(path, map_location=self.device, weights_only=False)
            self.alg.load(loaded, {"teacher": True}, strict=True)
            xt = loaded.get("xt_curriculum") or {}
            if xt:
                self._restore_curriculum(xt)
            print(f"[V3DistillRunner] teacher loaded from {path} (iter {loaded.get('iter')})")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not getattr(self.alg, "teacher_loaded", False):
            raise ValueError(f"no teacher loaded: set {TEACHER_ENV} to a V3Teacher checkpoint")
        super().learn(num_learning_iterations, init_at_random_ep_len)
