# Benchmarks & Evaluation Results — F.L.A.S.H. (`FLASH`)

All headline metrics are taken from [`FLASH_technical_report.pdf`](FLASH_technical_report.pdf) (Section 4) and our 5-motor-model Azure evaluations at the certified `5.8 m/s` deployment envelope.

## 1. Standard 269-Run MuJoCo Benchmark (`5.8 m/s` deploy max, `33 rad/s` wheel damping)

| Metric | Value |
|---|---:|
| **100 m flat dash** | **20.56 s** |
| **Peak / cruise speed** | **5.26 / 5.17 m/s** |
| **Cost of transport (flat dash)** | **0.852** |
| **Model sensitivity (`44` runs)** | **0 falls / 0 stalls / 5 DNF** *(all DNFs on 10 cm blocks)* |
| **Fixed obstacles (`20` runs)** | **1 fall** *(10 kg `+14 cm z` on 10 cm blocks)* / **0 stalls / 4 DNF** |
| **Combined randomized stress (`114` runs)** | **20 falls / 0 stalls / 18 DNF** *(0 falls on flat & changing grip)* |
| **Self-collision** | **9 / 262 scored runs** *(0 / 150 across flat, tracking, steering)* |

## 2. Five Motor-Model Sweep (`5.8 m/s` certified envelope)

| Motor Configuration | Flat Dash Peak | Football Field Peak | Grassland Peak | Runs |
|---|---:|---:|---:|---:|
| **Motor Model 3.1 hardware** | **5.86 m/s** | **5.84 m/s** | **5.19 m/s** | 273 |
| Linear wheel (`14 N·m`, `45 rad/s`) | 5.78 m/s | 5.77 m/s | 5.10 m/s | 275 |
| Motor Model 2.0 | 5.53 m/s | 5.53 m/s | 4.73 m/s | 273 |
| `33 rad/s` wheel cutoff | 5.52 m/s | 5.51 m/s | 5.00 m/s | 275 |
| Slopes + `μ = 0.4` profile | n/a | n/a | n/a | 90 |

## 3. Terrain Breakdown (`5.8 m/s` cmd, `33 rad/s` wheel)

| Terrain | 100 m Time (s) | Peak (m/s) | Cruise (m/s) | CoT |
|---|---:|---:|---:|---:|
| Flat | 20.56 | 5.26 | 5.17 | 0.85 |
| Football field | 23.36 | 5.22 | 4.49 | 0.92 |
| Curb ladder (4–12 cm) | 24.24 | 4.92 | 4.27 | 0.94 |
| Mixed course | 25.40 | 4.80 | 4.03 | 0.96 |
| Rounded bumps (≤10 cm) | 27.98 | 4.29 | 3.67 | 1.00 |
| Sharp blocks (4–10 cm) | 28.56 | 4.91 | 3.52 | 1.00 |
| Worn pitch (3–5 cm ruts) | 30.02 | 4.20 | 3.44 | 1.02 |
| Hills `8°` | 30.62 | 4.49 | 3.46 | 0.96 |
| Grassland | 34.34 | 4.58 | 3.00 | 1.04 |
| Grassland after rain | 35.76 | 4.53 | 2.87 | 1.15 |
| Mud *(stress test)* | 38.10 | 4.41 | 2.66 | 1.21 |
| Desert | 41.94 | 4.59 | 2.40 | 1.24 |
| `10 kg` payload (`+14 cm z`) | 23.32 | 4.63 | 4.58 | 0.66 |
| `10 kg` payload (off-center) | 25.30 | 4.23 | 4.15 | 0.68 |
| `250 N` lateral push (L / R) | 20.62 / 20.62 | 5.29 / 5.31 | 5.16 / 5.15 | 0.85 |
| `10 kg` payload on `10 cm` blocks | FELL (18.76 s) | 4.20 | 1.44 | 0.94 |

## 4. Slope Climbing (`33 rad/s` wheel, zero falls on any slope)

| Command (m/s) | `10°` | `15°` | `20°` | `25°` |
|---:|---:|---:|---:|---:|
| `+2.0` | 1.83 | 1.23 | 0.65 | 0.34 |
| `+4.0` | 1.86 | 1.22 | 0.65 | 0.34 |
| `+6.0` | 1.86 | 1.22 | 0.65 | 0.34 |
| `−1.0` | −0.55 | −0.71 | −0.44 | 0.00 |
| `−1.5` | −1.15 | −1.17 | −0.99 | 0.02 |
| `−2.0` | −1.54 | −1.51 | −1.29 | −0.07 |

## 5. Joint Limits & Motor Use (`5.8 m/s` dash, `33 rad/s` wheel, `243` upright runs)

| Joint | Peak τ (N·m) | Torque at Limit | Peak `ω/ω_nl` | `ω ≥ 95%` | Runs Past Stop | Stop Hits (Hard) |
|---|---:|---:|---:|---:|---:|---:|
| Hip | 23.4 | 0 % | 0.09 | 0 % | 0 | 0 (0) |
| Thigh | 37.8 | 0 % | 0.47 | 0 % | 0 | 0 (0) |
| Calf | 39.9 | 9.3 % | 0.95 | 0 % | 19 | 29 (27) |
| Wheel | 7.5 | 32.4 % | 0.79 | 0 % | – | – |

## 6. Cross-Simulator (MuJoCo vs. Isaac Lab) & RoboGauge

| Metric | MuJoCo (2 kHz) | Isaac Lab (200 Hz) |
|---|---:|---:|
| Flat 100 m @ 6.5 m/s | 18.90 s (5.54 m/s) | 16.74 s (6.25 m/s) |
| CoT / torque slew p99 | 0.661 / 9,900 N·m/s | 0.606 / 3,821 N·m/s |
| Worst calf torque sat. | 46.75 % | 18.58 % |
| Obstacles clean | 12 / 13 | 19 / 20 |
| Random total falls | 4 / 80 (5.0 %) | 26 / 114 (22.8 %) |
| Hardware perturbations | 1 / 38 | **0 / 44 (0 falls)** |

**RoboGauge (5 seeds in MuJoCo):** Flat `0.832`, Stairs L3 `0.831` (`1.00` success), Stairs L6 `0.738` (`0.00`), Uneven L3/L6/L9 `0.864 / 0.861 / 0.821` (`1.00`), Wave L2/L4 `0.853 / 0.808` (`1.00`).

## 7. Raspberry Pi 4B Onboard Inference (`ONNX`, `3,000` ticks @ 50 Hz)

- **History packing + inference:** **`2.188 ms`** mean (`2.244 ms` p99)
- **Full synthetic control loop:** **`4.782 ms`** mean (`6.015 ms` peak vs. `20 ms` budget)
- **Missed deadlines:** **`0 / 3,000`**

## 8. Motor Derating & Hot-Start Endurance (`265` MuJoCo runs)

- **All 16 motors capped at 50% / 33% torque:** retains active striding at **`4.58 m/s`** and **`3.76 m/s`** (`+0.32 m/s` above wheel-only ceiling).
- **25% torque sweep (77 runs):** **0 falls**; active striding holds `100%` for `N ≤ 3` derated motors, `≥ 80%` for `N ≤ 9`, safe rolling (`2.89–3.29 m/s`) for `N ≥ 12`.
- **Uniform scaling:** striding down to `0.33×`, upright balance down to `0.20×` (`2.32 m/s`), falls only at `0.15×`.
- **60 s hot-start endurance (`6.0 m/s` cmd):** `5.17 m/s` average over `301.97 m` with **0 speed loss** vs. un-derated reference (`86.83 °C` peak winding, `0.92` min derate).
