# Model Card — F.L.A.S.H. (`FLASH`)

**F.L.A.S.H.** (*Fast Locomotion, Agility, and Stability for Hybrid-Quadrupeds*) is a blind, proprioception-only 50 Hz RL locomotion controller for the **xTerra Robotics DHAV-Hy** 16-DOF wheeled-legged quadruped.

Developed by **IIT Kanpur — Team 7882** · **1st Place (Gold Medalist)**, Inter IIT Tech Meet 15.0 (xTerra Robotics Mid-Prep Problem Statement).

## Overview

- **Artifact:** [`final.pt`](final.pt) — deterministic, stateless TorchScript module (`1200 → 16`, loads directly with `torch.jit.load`).
- **SHA256 (`final.pt`):** `e6ded0ada96723580aed4ac46b9e8ac06dfd60af8edef271f079efe60e019def`
- **Contract:** [`deploy.yaml`](deploy.yaml) — certified envelope `vx ∈ [-2.0, 5.8] m/s`, `vy ∈ [-1.0, 1.0] m/s`, `ωz ∈ [-1.5, 1.5] rad/s`.
- **Architecture:** 20-frame FIFO history (`0.40 s @ 50 Hz`, `1200`-D) → frozen Welford normalizer → dual encoder (`FD-MLP` 64-D latent + `MLP` 16-D state estimator) → **3-expert dense softmax Mixture-of-Experts** → in-graph **10 Hz 2nd-order Butterworth filter** → `C¹` soft action clip (`δ = 0.05`, wheels `±45 rad/s`).
- **In-Graph Safety & Command Shaping:**
  - **Adaptive Command Scheduling (ACS):** `Δv_window = 1.5 m/s`, `v_floor = 2.0 m/s` (driven by the estimator's forward-speed prediction).
  - **Forward-to-Reverse Braking Guard:** holds a stop command until estimated forward speed drops below `1.5 m/s`.
  - **Stateless Command Shaper:** clamps commands to the trained box, linearly maps `5.4–5.8 m/s → 5.4–6.5 m/s`, and adds bounded proportional shortfall compensation (`≤ +0.5 m/s` forward, `≥ -0.6 m/s` reverse).
- **Onboard Latency:** `2.188 ms` mean / `2.244 ms` p99 on **Raspberry Pi 4B** CPU (`ONNX`), `0 / 3,000` missed `20 ms` ticks.

## Observation & Action Interface

| Direction | Tensor | Details |
|---|---|---|
| Input | `(B, 1200)` float32 | 20 stacked frames × 60 dims (term-major, oldest first): velocity command (3), base angular velocity (3), projected gravity (3), joint pos rel. nominal (16, wheel pos zeroed), joint vel (16), previous action (16), base pose command (3). |
| Output | `(B, 16)` float32 | 12 leg PD position targets (`q_nom + s ⊙ y`, `s = 0.125` hip, `0.25` thigh/calf; `Kp=40, Kd=1.0`) + 4 wheel velocity targets (`5.0 · y`, `Kp=0, Kd=0.5`, clamped `±45 rad/s`). |

## Evaluation Summary

- **Standard 269-run MuJoCo benchmark** (`5.8 m/s` deploy max, `33 rad/s` wheel damping spec):
  - `100 m` flat dash: **`20.56 s`** (`5.26 m/s` peak / `5.17 m/s` cruise, CoT `0.852`).
  - Model sensitivity (`44` runs): **`0` falls / `0` stalls / `5` DNF** (all DNFs on `10 cm` blocks).
  - Fixed obstacles (`20` runs): **`1` fall** (`10 kg +14 cm z` payload on `10 cm` blocks at `18.76 s`) / `4` DNF.
  - Combined randomized stress (`114` runs): `20` falls / `0` stalls / `18` DNF (`0` falls on flat ground or slippery changing grip).
  - Self-collision: `9 / 262` scored runs (`0 / 150` across flat dashes, tracking, and steering).
- **Motor-model sweep (`5.8 m/s` envelope, peak speeds):** v3.1 hardware **`5.86 m/s`**, linear wheel **`5.78 m/s`**, Motor Model 2.0 **`5.53 m/s`**, `33 rad/s` cutoff **`5.52 m/s`**.
- **41-rollout flat command-range eval:** **`41 / 41` survival (`0` falls)**, `vx_err_rms_mean = 0.0777`, `track_lin_exp_mean = 0.9167`, forward `0.5–3.0 m/s` CoT `0.181–0.394`.

Full evaluation tables are in [`../docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) and [`../docs/FLASH_technical_report.pdf`](../docs/FLASH_technical_report.pdf).

## Known Limitations

- **Blind proprioception only:** no vision or LiDAR; obstacle handling is purely reactive over the `0.40 s` IMU/joint history.
- **Top-speed ceiling:** under the `33 rad/s` wheel damping spec, flat cruise plateaus near `5.17 m/s` (`~5.77 m/s` undamped).
- **Steep stairs & extreme combined stress:** fails `L6` stairs in RoboGauge (`0.00` success), steep `25°` uphill climbs saturate around `0.34 m/s`, and combining an elevated `10 kg` off-center payload with sharp `10 cm` blocks triggers a fall.
- **Out-of-envelope commands:** lateral `±1.5 m/s` and yaw `±2.0 rad/s` clamp to the trained `±1.0 m/s` and `±1.5 rad/s` bounds.
