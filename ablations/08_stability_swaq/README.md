# 08 · Stability-Guided SWAQ Inputs (`115`-D → `123`-D)

Tests appending 8 centroidal balance targets (ZMP, CMP, 3D DCM, ground support flag) to the privileged SWAQ auxiliary decoder and critic while keeping the actor blind.

- **Key Result:** Improved velocity tracking near gait transitions, but produced **more aggressive control and weaker rough-terrain robustness**.
- **Decision in FLASH:** Excluded from the final policy.
- **Scripts:** `benchmark_balance_sim2sim.py`, `widen_balance_checkpoint.py`, `prepare_swaq123_seed.py`.
