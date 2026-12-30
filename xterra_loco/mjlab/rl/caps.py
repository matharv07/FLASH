"""CAPS (Mysore et al., ICRA 2021, "Regularizing Action Policies for Smooth Control with Reinforcement Learning").

Two LOSSES (penalties, minimised) on the deterministic action mean mu, added to the PPO loss:

* temporal  L_T = E || mu(s_t) - mu(s_{t+1}) ||_2      consecutive rollout states, same episode
* spatial   L_S = E || mu(s) - mu(s~) ||_2,  s~ ~ N(s, sigma)   sigma = plausible sensor noise per channel

No network change: a trained policy loads unchanged, so CAPS can be switched on at a warm start.
The spatial loss is a sampled cousin of LipsNet++'s Jacobian penalty (average vs worst input direction).

Observation layout: flat term-major actor history (7 terms, oldest first); noise is added in raw observation
units before the policy's own normaliser. Commands, past actions and pose commands are never perturbed.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)  # command, gyro, gravity, joint pos, joint vel, last action, pose command


def noise_vector(history: int, term_sigma: list[float], device) -> torch.Tensor:
    return torch.cat([torch.full((history * w,), float(s)) for w, s in zip(TERM_DIMS, term_sigma)]).to(device)


def consecutive_pairs(dones: torch.Tensor) -> torch.Tensor:
    """dones [T, N, 1] (done after the action at t) -> [M, 2] (t, n) with s_t and s_{t+1} in one episode."""
    ok = ~dones.reshape(dones.shape[0], -1)[:-1].to(torch.bool)
    t, n = ok.nonzero(as_tuple=True)
    return torch.stack((t, n), dim=-1)


def caps_losses(actor, actor_obs: torch.Tensor, pairs: torch.Tensor, sigma: torch.Tensor, samples: int):
    """actor_obs [T, N, D] in rollout order. Returns (L_T, L_S)."""
    pick = pairs[torch.randint(pairs.shape[0], (min(samples, pairs.shape[0]),), device=pairs.device)]
    t, n = pick[:, 0], pick[:, 1]
    s, s_next = actor_obs[t, n], actor_obs[t + 1, n]

    def mean(x):
        return actor(TensorDict({"actor": x}, batch_size=[x.shape[0]]))  # deterministic output

    mu = mean(s)
    temporal = (mu - mean(s_next)).norm(dim=-1).mean()
    spatial = (mu - mean(s + torch.randn_like(s) * sigma)).norm(dim=-1).mean()
    return temporal, spatial
