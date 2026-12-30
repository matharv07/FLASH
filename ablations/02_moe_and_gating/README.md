# 02 · Mixture-of-Experts Design & Gating

Evaluates Single MLP vs. `N ∈ {2, 3, 4, 5}` experts and compares dense softmax gating against top-k hard routing, temperature-annealed softmax, regime-supervised CE, MOORE orthonormal features, and contrastive CMoE.

- **Key Result:** `N=3` dense softmax MoE cuts action chatter **−45%**, high-frequency torque **−32%**, and mechanical CoT **−15%** vs. a parameter-matched single MLP, and removes `N=2` curb falls without extra RPi 4B latency. Every alternative gate increased `100 m` time (`+5.3–5.4%`) and DNF count (`+38–71%`).
- **Decision in FLASH:** Keep `N=3` dense softmax MoE with load-balancing (`0.01`) and entropy (`0.001`) regularization.
- **Scripts:** `eval_moe_pipeline.py`, `eval_knockout.py`, `test_gate_types.py`, `gate_expert_ablation.py`, `expert_analysis.py`, `plot_gate_bars.py`.
