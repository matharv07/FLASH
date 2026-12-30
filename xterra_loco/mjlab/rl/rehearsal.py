"""Behaviour-cloning rehearsal against forgetting during fine-tuning (opt-in: XT_BC_BUFFER).

Wolczyk et al., "Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem",
arXiv 2402.02868, eq. 3: while PPO fine-tunes, keep the actor close to the pre-trained policy on a stored set of states
that the PRE-TRAINED policy visited. It is a PENALTY on the actor only.

Difference from the paper: it uses KL(teacher || student). Here it is the squared error between the mean actions,
summed over the 16 joints (the same measure as the XT_KD_* loss and the BC stage); the action spread is not compared.

The buffer file is made by ``scripts/mjlab/distill_lab.py buffer``.

  XT_BC_BUFFER  path of the buffer file (unset = off)
  XT_BC_COEF    loss weight, constant, not decayed (default 1.0)
  XT_BC_BATCH   stored states per PPO minibatch (default 4096)
"""
from __future__ import annotations

import os

import torch
from tensordict import TensorDict


class RehearsalBuffer:
    def __init__(self, path: str, coef: float, batch: int, device: str, teacher_path: str = "", seed: int = 0):
        data = torch.load(path, map_location="cpu", weights_only=True)
        obs, target = data["obs"], data["teacher_action"]
        if obs.ndim != 2 or target.ndim != 2 or len(obs) != len(target) or not len(obs):
            raise ValueError(f"Bad rehearsal buffer {path}: obs {tuple(obs.shape)}, actions {tuple(target.shape)}")
        if not (obs.isfinite().all() and target.isfinite().all()):
            raise ValueError(f"Nonfinite values in the rehearsal buffer {path}")
        if teacher_path:
            # On the CPU, so the check is in full precision like the recording (GPU training uses TF32, ~3e-3 off)
            teacher = torch.jit.load(teacher_path, map_location="cpu").eval()
            with torch.no_grad():
                worst = (teacher(obs[:4096]) - target[:4096]).abs().max().item()
            if worst > 1e-3:
                raise ValueError(f"Stored actions do not match the XT_KD_TEACHER policy (largest gap {worst:.4g})")
            print(f"[Rehearsal] stored actions match the KD teacher (largest gap {worst:.2g} on 4096 states)")
        self.obs, self.target = obs.to(device), target.to(device)
        self.coef, self.batch, self.device = coef, batch, device
        # own random stream, so PPO's sampling is not shifted by the rehearsal draws
        self._generator = torch.Generator(device=device).manual_seed(seed)
        print(f"[Rehearsal] {path}: {len(obs):,} stored teacher states; loss weight {coef:g}, {batch} per minibatch")

    @classmethod
    def from_env(cls, device: str, teacher_path: str = "") -> RehearsalBuffer | None:
        path = os.environ.get("XT_BC_BUFFER", "")
        if not path:
            return None
        return cls(path, float(os.environ.get("XT_BC_COEF", "1.0")), int(os.environ.get("XT_BC_BATCH", "4096")),
                   device, teacher_path)

    def loss(self, actor) -> torch.Tensor:
        """Unweighted. Overwrites the actor's cached last_latent / last_gate / last_est: call after all their users."""
        pick = torch.randint(len(self.obs), (self.batch,), generator=self._generator, device=self.device)
        mean = actor(TensorDict({"actor": self.obs[pick]}, batch_size=[self.batch]))
        return (mean - self.target[pick]).pow(2).sum(dim=-1).mean()
