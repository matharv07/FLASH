"""Regime-supervised gate (XT_GATE_TYPE=regime): privileged labels used ONLY in the training loss.

The network is the unchanged softmax gate on blind proprioception; at deployment nothing here runs. During training each
state gets one of three regimes, one per expert, and the gate gets a small soft-label cross-entropy toward it:

  expert 0  flat ground, slow: standing, rolling, reverse, strafe, turning
  expert 1  flat ground, sprint: the forward command the policy is shown is above ``split`` (3.2 m/s, about where the
            wheels alone stop pushing)
  expert 2  rough ground (terrain scan under the robot spreads 3 cm or more; obs group "anchor")

The sprint test uses the command as the policy is shown it by its command window, min(cmd, max(v + 1, 2)) with the true
forward speed v: from standstill the network sees at most 2 m/s, so it cannot know a faster command yet.

A regime that (almost) does not occur is left out: the loss compares the weights only among the experts whose regime
holds at least ``min_share`` of the minibatch, and skips the samples of the others. Without this, a stage without
sprinting (v3) pushed the sprint expert to about 0.08 weight in every state, so it hardly trained before its regime
appeared.
"""
from __future__ import annotations

import torch

N_REGIMES = 3
SPLIT_VX = 3.2
SMOOTH = 0.15      # target 0.85 on the regime's expert, the rest shared by the other experts in play
MIN_SHARE = 0.02   # a regime below this share of the minibatch is left out of the loss


def regime_labels(flat: torch.Tensor, vx_cmd: torch.Tensor, vx_true: torch.Tensor, split: float = SPLIT_VX,
                  window: float = 1.0, window_free: float = 2.0) -> torch.Tensor:
    """[B] long labels from [B] bool flat, forward command and true forward speed."""
    shown = torch.minimum(vx_cmd, torch.clamp(vx_true + window, min=window_free))
    label = torch.zeros_like(vx_cmd, dtype=torch.long)
    label[flat & (shown > split)] = 1
    label[~flat] = 2
    return label


def regime_gate_loss(weights: torch.Tensor, label: torch.Tensor, smooth: float = SMOOTH,
                     min_share: float = MIN_SHARE) -> torch.Tensor:
    """Mean soft-label cross-entropy between the gate weights [B, K] and the labels [B], over the regimes present."""
    k = weights.shape[-1]
    if k != N_REGIMES:
        raise ValueError(f"the regime gate needs {N_REGIMES} experts, the network has {k}")
    share = torch.bincount(label, minlength=k).float() / max(len(label), 1)
    present = share >= min_share
    n = int(present.sum())
    if n < 2:                       # one regime only: nothing to tell apart
        return weights.sum() * 0.0
    keep = present[label]
    w = weights[keep][:, present]
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)      # weights among the experts in play
    column = torch.cumsum(present.long(), dim=0) - 1         # expert index -> column of w
    target = torch.full_like(w, smooth / (n - 1))
    target.scatter_(1, column[label[keep]].unsqueeze(1), 1.0 - smooth)
    return -(target * w.clamp(min=1e-8).log()).sum(dim=-1).mean()
