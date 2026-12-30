# DHAV-1W Actuator & Motor Modeling Report

**Platform:** xTerra DHAV-1W (22.914 kg wheeled quadruped, 12 leg joints + 4 hub wheels, $r_w = 0.086\text{ m}$)  
**Scope:** Complete evolution of actuator modeling for **Hips**, **Thighs**, **Calves**, and **Wheels** from the Original Repo Law through **v2.0**, **v3.0**, **v3.1**, **v3.3 / v3.3.1**, and **v3.5**  
**Prepared:** December 2026

---

## Executive Summary

Accurate actuator modeling is the primary bridge between simulation and physical hardware on the DHAV-1W. Over the course of development, our motor model evolved from a conservative linear-droop starter-kit specification (**Original Repo Law**) to an empirical, hardware-calibrated parallelogram torque-speed envelope (**v2.0** → **v3.0**), followed by a physics-corrected wheel loss model (**v3.1**) and sim-to-real critic/evaluation refinements (**v3.3 / v3.3.1** and **v3.5**).

Key outcomes of this progression:
- **Peak Mechanical Power Doubled:** Replacing the linear repo law (190.3 W/motor) with the hardware-measured v3.0/v3.1 envelope (396.7 W/motor at 27.5 V) unlocked **+108% peak power** and **+28% leg speed range** (24.3 rad/s vs. 19.03 rad/s on hips/thighs; 12.15 rad/s vs. 9.52 rad/s on calves).
- **Passive Loss De-duplication:** `compensate_passive` in v3.0 prevented double-counting MJCF joint damping ($0.1\text{ N}\cdot\text{m}\cdot\text{s/rad}$) and frictionloss ($0.2\text{ N}\cdot\text{m}$) on top of net joint-side torque-sensor measurements.
- **Wheel Rolling Fidelity:** v3.1 corrected an over-damped wheel loss model ($0.0887 \to 0.045\text{ N}\cdot\text{m}\cdot\text{s/rad}$), cutting 4-wheel rolling losses at 2 m/s from **217 W to 123 W** and matching xTerra's measured 3.44 m/s (40 rad/s) rolling speed.
- **Current-Protection Awareness:** v3.3/v3.3.1 exposed 16-joint 2 s RMS current-protection onsets (`d5_on_f`) to the asymmetric critic (`hw_privileged_v5`), enabling policies to anticipate thermal/current derates without leaking privileged sensors to the actor.

---

## 1. Chronological History & Basis

| Version | Date | Primary Basis / Data Source | Key Change |
|---|---|---|---|
| **Original Repo (v1)** | Baseline | Starter-kit `dhav1w_constants.py` & `deploy.yaml` | Linear torque-speed droop from $0\text{ rad/s}$ ($k = 0$); 40 N·m / 19.03 rad/s (hip/thigh), 80 N·m / 9.52 rad/s (calf), 14 N·m / 45 rad/s (wheel). |
| **2026-11-18 Est.** | 2026-11-18 | Preliminary trapezium hypothesis | First flat-top + sloped-edge model ($k = 0.35$, 40 N·m peak). Superseded within 24 hours. |
| **v2.0** | 2026-11-19 | Initial hardware fit (`MOTOR_MODEL_V2.md`) | Parallelogram envelope ($k = 0.585$); leg peak reduced to 34.3 N·m (−14%) with 20.0 rad/s no-load (+5%). Wheel assumed $k = 0.585$. |
| **v3.0** | 2026-11-22 | **xTerra G=10 torque-sensor P50 sweep** (12 leg units pooled @ 27.5 V) | Leg peak raised to **38.7 N·m** flat to **9.9 rad/s** ($k = 0.407$), zero-torque at **24.3 rad/s**; added `compensate_passive` and bus-voltage scaling. |
| **v3.1** | 2026-11-24 | **xTerra rolling measurement** (3.44 m/s @ 40 rad/s) + QDD A2 spec | Legs unchanged. Wheel damping lowered from $0.0887 \to 0.045\text{ N}\cdot\text{m}\cdot\text{s/rad}$; removed double-counted $C_{rr}$ from `frictionloss`. |
| **v3.3 / v3.3.1** | 2026-11-24 | `V5_PLAN.md` §10 & `SIM2REAL.md` (commits `b70dff0d`, `b8f727f9`) | Physical motor model unchanged (v3.1). Added 16-joint 2 s RMS current-protection onset (`d5_on_f`) to `hw_privileged_v5` (9-D → 25-D critic state). |
| **v3.5** | 2026-11-26 | `analysis/dash_probe/brake_gap_2026-11-26/*_v3.5` | Sim-to-real braking-gap & dash evaluation configuration running on the v3.1 motor & wheel-loss physics. |

---

## 2. Mathematical Formulation

All leg and wheel actuators follow MJLab's DC-motor parallelogram torque-speed law (`DcMotorActuatorCfg` / `dc_motor_clip`):

$$\tau_{\max}(\omega) = \min\!\Big(F,\; S \cdot \Big(1 - \frac{\omega}{\omega_{\text{nl}}}\Big)\Big), \qquad \tau_{\min}(\omega) = \max\!\Big(-F,\; S \cdot \Big(-1 - \frac{\omega}{\omega_{\text{nl}}}\Big)\Big)$$

where:
- $F$ is the current-limited flat-top torque (`effort_limit`, $\text{N}\cdot\text{m}$),
- $\omega_{\text{nl}}$ is the no-load speed (`velocity_limit`, $\text{rad/s}$),
- $k \in [0, 1)$ is the corner fraction of $\omega_{\text{nl}}$ where the flat top ends,
- $S = \frac{F}{1 - k}$ is the stall-extrapolated saturation torque (`saturation_effort`, $\text{N}\cdot\text{m}$).

In **v3.0+**, no-load speed scales linearly with bus voltage $V_{\text{bus}}$ relative to the reference voltage $V_{\text{ref}}$ (capped at $1.0\times$ in v4+):

$$\omega_{\text{nl}}(V_{\text{bus}}) = \omega_{\text{nl}}(V_{\text{ref}}) \cdot \min\!\left(1.0,\; \frac{V_{\text{bus}}}{V_{\text{ref}}}\right)$$

---

## 3. Joint-by-Joint Parameter Comparison

### 3.1 Hips & Thighs ($G = 10$ Gearbox, Position-Controlled)

| Parameter | Original Repo (v1) | v2.0 (2026-11-19) | v3.0 / v3.1 (2026-11-22+) |
|---|---|---|---|
| **Flat-top Torque $F$** | 40.0 N·m | 34.3 N·m (−14%) | **38.7 N·m** (−3% vs repo, +13% vs v2) |
| **No-Load Speed $\omega_{\text{nl}}$** | 19.0315 rad/s | 20.0 rad/s (+5%) | **24.3 rad/s** @ 27.5 V (+28% vs repo) |
| **Corner Fraction $k$** | 0.0 (linear) | 0.585 (band 0.53–0.64) | **0.407** (band 0.37–0.45, flat to 9.9 rad/s) |
| **Saturation Torque $S$** | 40.0 N·m | 82.6 N·m | **65.3 N·m** |
| **Peak Mechanical Power** | 190.3 W (@ 9.51 rad/s) | 401.2 W (@ 11.70 rad/s) | **396.7 W** (@ 12.15 rad/s, 27.5 V) / 363.6 W (25.2 V) |
| **PD Gains ($K_p$ / $K_d$)** | 40.0 / 1.0 | 40.0 / 1.0 | 40.0 / 1.0 |
| **Armature** | $0.013841\text{ kg}\cdot\text{m}^2$ | $0.013841\text{ kg}\cdot\text{m}^2$ | $0.013841\text{ kg}\cdot\text{m}^2$ |
| **Passive Compensation** | None | None | `compensate_passive` ($F_{\text{act}}=39.39$, $S_{\text{act}}=65.51$, $\omega_{\text{nl,act}}=25.32$) |

### 3.2 Calves ($G = 10 \times 2$ Knee Transmission, Position-Controlled)

| Parameter | Original Repo (v1) | v2.0 (2026-11-19) | v3.0 / v3.1 (2026-11-22+) |
|---|---|---|---|
| **Flat-top Torque $F$** | 80.0 N·m | 68.6 N·m (−14%) | **77.4 N·m** |
| **No-Load Speed $\omega_{\text{nl}}$** | 9.51575 rad/s | 10.0 rad/s (+5%) | **12.15 rad/s** @ 27.5 V |
| **Corner Fraction $k$** | 0.0 (linear) | 0.585 (flat to 5.85 rad/s) | **0.407** (flat to 4.95 rad/s) |
| **Saturation Torque $S$** | 80.0 N·m | 165.3 N·m | **130.6 N·m** |
| **Peak Mechanical Power** | 190.3 W (@ 4.76 rad/s) | 401.2 W (@ 5.85 rad/s) | **396.7 W** (@ 6.08 rad/s, 27.5 V) |
| **PD Gains ($K_p$ / $K_d$)** | 40.0 / 1.0 | 40.0 / 1.0 | 40.0 / 1.0 |

### 3.3 Wheels (QDD A2 Hub, $r_w = 0.086\text{ m}$, Velocity-Controlled)

| Parameter | Original Repo (v1) | v2.0 & v3.0 | v3.1 (2026-11-24+) |
|---|---|---|---|
| **Flat-top Torque $F$** | 14.0 N·m | 14.0 N·m | 14.0 N·m |
| **No-Load Speed $\omega_{\text{nl}}$** | 45.0 rad/s (40 reachable) | 45.0 rad/s @ 25.2 V | 45.0 rad/s @ 25.2 V |
| **Corner Fraction $k$** | 0.0 (linear) | 0.585 (assumed, band 0.45–0.65) | 0.585 (assumed, band 0.45–0.65) |
| **Saturation Torque $S$** | 14.0 N·m | 33.7 N·m | 33.7 N·m |
| **PD Gains ($K_p$ / $K_d$)** | 0.0 / 0.5 | 0.0 / 0.5 | 0.0 / 0.5 |
| **Joint Damping** | $0.0339\text{ N}\cdot\text{m}\cdot\text{s/rad}$ | $0.0887\text{ N}\cdot\text{m}\cdot\text{s/rad}$ (40 rad/s free-spin) | **0.045** (train: 0.025–0.065) |
| **Joint Frictionloss** | 0.2 N·m | $0.2 + C_{rr} m g r / 4$ (double-counted) | **0.2 N·m** (rolling friction on contacts) |
| **4-Wheel Loss @ 2 m/s** | — | 217 W | **123 W** (−43%) |

---

## 4. Visual Analysis

### 4.1 Torque-Speed Envelopes Across Versions
![Torque-Speed Envelopes](../media/figures/fig1_torque_speed_envelopes.png)

### 4.2 Mechanical Power Curves
![Mechanical Power Curves](../media/figures/fig2_mechanical_power_curves.png)

### 4.3 Torque Headroom & Wheel Loss Reduction (v3.0 vs. v3.1)
![Headroom and Wheel Losses](../media/figures/fig3_headroom_and_wheel_losses.png)

### 4.4 Key Parameter Evolution
![Parameter Evolution](../media/figures/fig4_parameter_evolution.png)

---

## 5. Verification & Sim-to-Real Notes

- **MJLab Dyno Verification (`scripts/v3/motor_dyno_mjlab.py`, 2026-11-22):** Verified v3.0 across all 12 leg units. Speed-held dyno achieved **0.19 N·m RMS error** (0.5% of plateau) on hips/thighs and **0.10 N·m RMS error** (0.13%) on calves, with exact zero-torque intercepts at **24.30 rad/s** and **12.15 rad/s**.
- **Wheel Rolling Verification (`scripts/v5/wheel_roll_check.py`, 2026-11-24):** Under v3.1, pure rolling on hard ground reached **3.50 m/s (40.8 rad/s)**, aligning with xTerra's **3.44 m/s (40 rad/s)** hardware measurement (compared to 3.24 m/s under v3.0).
- **Training Mix:** Hardware-calibrated chains retain a **15% repo-law** environment share alongside **85% v3.0/v3.1** environments so policies remain valid in the organizers' linear-law simulator.
- **v3.3 / v3.3.1 & v3.5:** Both build directly on the v3.1 physical motor and wheel-loss model, adding critic-side 2 s RMS current-protection onset (`d5_on_f`, v3.3) and dash/braking-gap evaluation probes (v3.5).

