# 01 · History Encoders & State Representation

Compares **FD-MLP** (explicit first/second finite differences `d₁, d₂`) against plain MLP, GRU, LSTM, 1D-TCN, Attention, HIM-style, CHARL-style, and variational (VAE) encoders across `H ∈ {1, 2, 4, 6, 10, 15, 20}` on `210,738` held-out MuJoCo frames.

- **Key Result:** **FD-MLP** hits `R² = 0.376` (`0.370` OOD) at `~0.115 ms` x86 latency. Contrastive objectives never beat plain supervised regression (`0/12` paired comparisons). `H=20` (`0.40 s @ 50 Hz`) eliminates `H=10` payload falls. VAE latents increased noise sensitivity by `+56–58%` and degraded weak-motor success by `-6 pts`.
- **Decision in FLASH:** Keep `H=20`, **FD-MLP** actor encoder, and deterministic **MLP** state estimator (`0.104 ms`).
- **Scripts:** `record.py`, `train_eval.py`, `vae_to_plain_ckpt.py`.
