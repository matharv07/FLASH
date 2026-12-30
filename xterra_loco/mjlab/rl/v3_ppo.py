"""PPO with Constraints-as-Terminations (Chane-Sane et al. 2024) for v3 (docs/PLAN_V3_EXECUTION.md P0.5).

The env exposes delta_t in [0, p_max] (probability that a constraint violation "ends" the episode at step t)
as the 1-D observation group ``cat`` (``mdp/v3.cat_delta``). This algorithm stores delta_t alongside each
transition and uses (1 - done_t) * (1 - delta_t) as the continuation factor in GAE: a soft termination that
discounts everything after a violation, with no extra resets. Everything else is PlanAPPO (single critic;
the multi-critic path is not supported here).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from .plan_a_ppo import PlanAPPO


class CaTPPO(PlanAPPO):
    cat_group: str = "cat"

    def __init__(self, *args, cat_group: str = "cat", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cat_group = cat_group
        if getattr(self, "multi_critic", False):
            raise ValueError("CaTPPO supports the single-critic path only")
        self._cat_buf: torch.Tensor | None = None

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor,
                         extras: dict[str, torch.Tensor]) -> None:
        st = self.storage
        if self._cat_buf is None:
            self._cat_buf = torch.zeros(st.num_transitions_per_env, rewards.shape[0], 1, device=self.device)
        if self.cat_group in obs.keys():
            d = obs[self.cat_group].reshape(-1, 1).to(self.device, torch.float32).clamp(0.0, 1.0)
        else:
            d = torch.zeros(rewards.shape[0], 1, device=self.device)
        self._cat_buf[st.step].copy_(d)
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs: TensorDict) -> None:
        if self.recon_group is not None and self.recon_group in obs.keys():
            self._bootstrap_recon = obs[self.recon_group].detach().clone()
        st = self.storage
        hidden = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=hidden)
        cat = self._cat_buf if self._cat_buf is not None else torch.zeros_like(st.values)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            cont = (1.0 - st.dones[step].float()) * (1.0 - cat[step])
            delta = st.rewards[step] + cont * self.gamma * next_values - st.values[step]
            advantage = delta + cont * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)
