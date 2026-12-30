# 06 · Action Smoothing: Butterworth vs. LipsNet++ vs. L2C2-v2

Compares an in-graph **10 Hz 2nd-order Butterworth filter** against training-time Jacobian/Fourier regularization (**LipsNet++**, **CAPS**) and local sensitivity regularization (**L2C2-v2**).

- **Key Result:** Steady-state stride fundamental is `f₀ = 3.56 Hz` (only `0.8%` of calf torque power sits above `15 Hz`). Butterworth passes `3.56 Hz` at gain `1.01`, covering `100 m` in **`19.18 s`** vs. `19.78 s` (LipsNet++), with lower CoT (`0.624` vs. `0.638`) and identical HF body vibration (`0.193` vs. `0.195 rad/s`).
- **Decision in FLASH:** Keep the in-graph 10 Hz Butterworth filter + `C¹` soft clip (`δ = 0.05`).
- **Scripts:** `test_action_filter.py`, `measure_speed_jitter.py`, `train_lipsnet_curriculum.py`, `train_l2c2_v2.py`.
