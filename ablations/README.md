# Ablation Studies — F.L.A.S.H.

Reproducible scripts and headline results for every major architectural, training, and physics ablation reported in [`../docs/FLASH_technical_report.pdf`](../docs/FLASH_technical_report.pdf) (Sections 3.1–3.10 & 4.6).

| # | Folder | Hypothesis / Comparison | Headline Finding | Decision in F.L.A.S.H. |
|---|---|---|---|---|
| 01 | [`01_history_encoders/`](01_history_encoders/) | FD-MLP vs MLP / GRU / LSTM / 1D-TCN / Attention / HIM / CHARL (`H ∈ {1..20}`), plus VAE vs deterministic | **FD-MLP** hits `R² = 0.376` (`0.370` OOD) at **`0.115 ms`**; contrastive never beats supervised (0/12 pairs); `H=20` eliminates `H=10` payload falls; VAE adds `+56–58%` noise sensitivity | **Keep** `H=20`, FD-MLP actor encoder, deterministic MLP estimator |
| 02 | [`02_moe_and_gating/`](02_moe_and_gating/) | Single MLP vs `N ∈ {2,3,4,5}` MoE; dense softmax vs top-k, temp-annealed, regime-supervised, MOORE, CMoE | `N=3` cuts action chatter **−45%**, HF torque **−32%**, CoT **−15%** vs single MLP and removes `N=2` curb falls; dense softmax beats every alternative gate on speed, completion & posture | **Keep** `N=3` dense softmax MoE |
| 03 | [`03_estimator/`](03_estimator/) | Zeroing or mean-freezing the state estimator at test time (no retraining) | Balance & yaw hold, but **reverse breaks completely** (`0 m/s` / `+1.0 to +1.5 m/s` drift), pitch RMS rises `0.041 → 0.072 rad` | **Keep** concurrent supervised MLP estimator |
| 04 | [`04_gait_trajopt/`](04_gait_trajopt/) | Direct-collocation trajectory optimization (IPOPT) across 9 AllGaits families, replayed in 3D MuJoCo | **2.5 Hz Amble** reaches **`5.22 m/s`** in MuJoCo (vs Canter `4.91`, Trot `4.42`, Pace `4.32`, Bound `2.70`, Rolling `2.99`), matching RL's learned high-speed gait | Confirms learned stride gait is speed-optimal |
| 05 | [`05_thermal_critic/`](05_thermal_critic/) | Asymmetric critic `1138`-D vs `1211`-D (`+48` live thermal/derate + `+25` friction/damping/grip) | Value MAE **−14.0%** (`2.7264 → 2.3457`), MedAE **−24.3%**, calibration bias magnitude **−93.3%** (`+1.4814 → -0.0987`) | **Keep** `1211`-D thermal-aware critic |
| 06 | [`06_action_smoothing/`](06_action_smoothing/) | In-graph **10 Hz Butterworth** vs LipsNet++, CAPS, and L2C2-v2 | Butterworth covers `100 m` in **`19.18 s`** vs `19.78 s` (LipsNet++), lower CoT (`0.624` vs `0.638`), same HF vibration (`0.193` vs `0.195 rad/s`); passes `3.56 Hz` stride at gain `1.01` | **Keep** in-graph 10 Hz 2nd-order Butterworth |
| 07 | [`07_distillation/`](07_distillation/) | **Selective BC** vs full-policy KD (`3:3` & `3:1`), DAgger, and rehearsal | Selective BC cuts falls **`12 → 4`** and boosts speed **`5.56 → 5.76 m/s`**; naive full cloning propagates yaw lift (`1% → 58%`); skipping DAgger straight to PPO wins | **Keep** regime/joint-masked Selective BC |
| 08 | [`08_stability_swaq/`](08_stability_swaq/) | Adding 8-D centroidal balance targets (ZMP, CMP, DCM, support) to SWAQ (`115 → 123`-D) | Tighter transition tracking, but **more aggressive control & worse rough-terrain robustness** | **Excluded** from final policy |
| 09 | [`09_residual_rl/`](09_residual_rl/) | Frozen-base latent & action residual heads (`±0.3 tanh`) on intermediate vs converged policies | Great on weak Stage 5 (`−39.2%` self-col), **saturates on converged 3-expert MoE** (`+6.7%` self-col, `−11.1%` obstacles, `−3.6%` dash) | **Excluded** from final policy |

---

### Key Quantitative Reference Tables

#### Encoder Benchmark (210,738 held-out MuJoCo frames)

| Encoder | ID `R²` | OOD `R²` | Vel `R²` | Force `R²` | Push `R²` | Fric `R²` | x86 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.393 | 0.381 | 0.821 | 0.342 | 0.364 | 0.045 | 0.31 ms |
| **FD-MLP** *(Actor)* | **0.376** | **0.370** | **0.840** | **0.363** | 0.212 | **0.102** | **~0.115 ms** |
| **MLP** *(Estimator)* | 0.363 | 0.355 | 0.841 | 0.351 | 0.191 | 0.071 | **0.104 ms** |
| CHARL-style (Attn) | 0.369 | 0.357 | 0.813 | 0.330 | 0.279 | 0.052 | 0.31–0.52 ms |
| HIM-style (Attn) | 0.361 | 0.351 | 0.810 | 0.335 | 0.250 | 0.049 | 0.31 ms |
| 1D-TCN | 0.354 | 0.346 | 0.817 | 0.335 | 0.154 | 0.110 | 0.431 ms |
| GRU (windowed) | 0.348 | 0.343 | 0.828 | 0.343 | 0.158 | 0.062 | 0.418 ms |
| LSTM (windowed) | 0.341 | 0.329 | 0.827 | 0.343 | 0.157 | 0.037 | — |

#### Trajectory Optimization vs. 3D MuJoCo Replay (9 Gait Families)

| Gait Family | Freq (Hz) | TrajOpt (m/s) | MuJoCo Replay (m/s) |
|---|---:|---:|---:|
| Rolling (baseline) | – | 2.99 | 2.99 |
| **Amble** | **2.5** | **5.69** | **5.22** |
| Canter | 5.0 | 7.35 | 4.91 |
| Trot | 4.0 | 6.48† | 4.42 |
| Pace | 2.5 | 4.73† | 4.32 |
| Pronk | 5.0 | 4.58† | 3.77 |
| Bound | 4.5 | 8.00 | 2.70 |
| Lateral-seq walk | 3.5 | 1.70† | – |
| Transverse gallop | – | infeasible | – |
| Rotary gallop | 2.0 | 0.34† | – |

#### Thermal-Aware Critic (`n = 256,000` paired transitions)

| Metric | Baseline (`1138`-D) | Thermal Critic (`1211`-D) | Delta |
|---|---:|---:|---:|
| MedAE | 2.1160 | **1.6022** | **−24.3%** |
| MAE | 2.7264 | **2.3457** | **−14.0%** |
| RMSE | 3.6137 | **3.3197** | **−8.1%** |
| p90 Error | 5.9107 | **5.4175** | **−8.3%** |
| Calibration Bias (`R − V`) | +1.4814 | **−0.0987** | **−93.3% (\|bias\|)** |
| GAE MAE | 0.7380 | **0.6457** | **−12.5%** |
