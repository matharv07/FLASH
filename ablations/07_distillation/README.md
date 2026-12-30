# 07 · Distillation & Selective Behavioural Cloning

Compares **Selective BC** (regime/joint-masked cloning alongside PPO) against full-policy KD (`3:3` and `3:1`), DAgger rounds, and anti-forgetting rehearsal.

- **Key Result:** Selective BC cuts falls **`12 → 4`** and increases top speed **`5.56 → 5.76 m/s`**. Cloning on all states propagates unwanted low-speed yaw wheel lift (`1% → 58%`) and hip splay. Skipping DAgger straight to PPO consistently outperformed BC+DAgger.
- **Decision in FLASH:** Use regime- and joint-masked Selective BC (legs only, never wheels) across Stage 9.
- **Scripts:** `distill_lab.py`, `arch_probe.py`, `retention_gap.py`, `brake_test.py`.
