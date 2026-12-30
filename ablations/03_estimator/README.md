# 03 · State Estimator Pathway Ablation

Tests zeroing or mean-freezing the concurrent supervised MLP state estimator (`1200 → 128 → 64 → 16`) at inference time without retraining.

- **Key Result:** Upright balance and yaw-rate error stay intact (`0.043–0.050 rad/s`), but **reverse motion breaks completely** (`0 m/s` zeroed; `+1.0 to +1.5 m/s` drift frozen), lateral/high-speed tracking drops, and pitch RMS rises `0.041 → 0.069–0.072 rad`.
- **Decision in FLASH:** Keep the concurrent supervised MLP estimator feeding `est_to_gate`, `est_to_e3`, and ACS `v̂_x`.
- **Scripts:** `estimator_ablation.py`.
