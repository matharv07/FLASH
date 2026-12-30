# 04 · Gait Selection & Trajectory Optimization

Direct-collocation trajectory optimization (IPOPT, trapezoidal transcription, `Δt = 0.01 s`, hardware torque-speed constraints) across 9 AllGaits families (`2–5 Hz`), replayed in 3D MuJoCo.

- **Key Result:** **2.5 Hz Amble** achieved the fastest MuJoCo replay (**`5.22 m/s`**), beating Canter (`4.91`), Trot (`4.42`), Pace (`4.32`), Pronk (`3.77`), Bound (`2.70`), and pure Rolling (`2.99`).
- **Decision in FLASH:** Confirms the amble-like stride RL naturally discovers from a trot reference is speed-optimal.
- **Scripts:** `gait_lab.py`, `stride_feasibility.py`, `check_thigh_ref.py`, `check_s7_thigh_ref.py`.
