# 05 · Thermal-Aware Privileged Critic (`1138`-D vs `1211`-D)

Isolates the effect of adding 73 privileged thermal, derating, friction, damping, and rolling-resistance inputs to the asymmetric critic (`1138 → 1211`-D) while keeping the actor frozen (`n = 256,000` paired transitions).

- **Key Result:** Cuts value **MAE −14.0%** (`2.7264 → 2.3457`), **MedAE −24.3%**, **GAE MAE −12.5%**, and **|calibration bias| −93.3%** (`+1.4814 → −0.0987`).
- **Decision in FLASH:** Keep the `1211`-D thermal-aware critic (training-only, stripped at export).
- **Scripts:** `thermal_study.py`, `thermal_replay.py`.
