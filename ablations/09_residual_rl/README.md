# 09 · Residual Reinforcement Learning

Evaluates frozen-base latent and action-space residual heads (`±0.3 tanh`, `~33–39k` params) on both an intermediate checkpoint and a converged 3-expert MoE policy.

- **Key Result:** Strong gains on an under-converged base (`−39.2%` self-collisions, `−20.7%` random falls), but **saturated once the 3-expert MoE converged** (`+6.7%` self-collisions, `−11.1%` obstacle completion, `−3.6%` dash speed).
- **Decision in FLASH:** Excluded from the final policy.
- **Scripts:** `latent_generalisation.py`, `novel_obstacle_test.py`, `test_action_residual.py`.
