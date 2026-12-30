<p align="center"><img src=".github/banner.png" width="100%" alt="F.L.A.S.H. — Blind high-speed locomotion for DHAV-Hy" /></p>

# F.L.A.S.H.

**Fast Locomotion, Agility, and Stability for Hybrid-Quadrupeds.**

**1st Place (Gold)** at **Inter IIT Tech Meet 15.0** — **IIT Kanpur (Team 7882)**, xTerra Robotics high-speed locomotion challenge.

<p><a href="#team"><img src="https://img.shields.io/badge/Inter%20IIT%2015.0-1st%20Place%20(Gold)-f59e0b?labelColor=000d2d" alt="Inter IIT Tech Meet 15.0" /></a> <a href="#team"><img src="https://img.shields.io/badge/IIT%20Kanpur-Team%207882-334155?labelColor=000d2d" alt="IIT Kanpur Team 7882" /></a> <a href="#how-it-works"><img src="https://img.shields.io/badge/control-50%20Hz%20Blind%20RL-1d4ed8?labelColor=000d2d" alt="Control" /></a> <a href="#evaluation"><img src="https://img.shields.io/badge/onboard-RPi%204B%202.19%20ms-059669?labelColor=000d2d" alt="Onboard" /></a> <a href="docs/FLASH_technical_report.pdf"><img src="https://img.shields.io/badge/paper-Technical%20Report-d97706?labelColor=000d2d" alt="Technical Report" /></a> <a href="docs/presentation.html"><img src="https://img.shields.io/badge/slides-Presentation-7c3aed?labelColor=000d2d" alt="Presentation" /></a> <a href="policy/final.pt"><img src="https://img.shields.io/badge/policy-TorchScript-b91c1c?labelColor=000d2d" alt="Policy" /></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-475569?labelColor=000d2d" alt="License" /></a></p>

[**Technical Report (PDF)**](docs/FLASH_technical_report.pdf) · [**Interactive Presentation**](docs/presentation.html) · [Model card](policy/MODEL_CARD.md) · [Deploy contract](policy/deploy.yaml) · [Full benchmarks](docs/BENCHMARKS.md) · [Ablations](ablations/README.md)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Demos](#demos) · [Training](#training) · [Thermal & DR](#thermal-battery--hardware-modelling) · [Evaluation](#evaluation) · [What we tested](#what-we-tested) · [Timeline](#the-40-day-sprint) · [The Team :)](#team) · [Layout](#repository-layout)

---

We present **F.L.A.S.H.**, the blind locomotion controller our team at **IIT Kanpur (Team 7882)** built for the xTerra Robotics **DHAV-Hy** wheeled quadruped at Inter IIT Tech Meet 15.0, where we ranked 1st and won Gold.

**The challenge:** DHAV-Hy is a 22.9 kg wheeled quadruped with 16 joints (four legs, each with a hip, thigh, calf, and hub wheel) whose wheels alone top out around `3 m/s`. The problem statement asked for a blind `50 Hz` proprioceptive controller — using only joint encoders, the IMU, and a velocity command (no cameras, LiDAR, or terrain maps) — that coordinates wheels and legs to sprint well past `3 m/s` across rough blocks, curbs, slopes, `250 N` lateral pushes, and `10 kg` off-center payloads while running onboard a Raspberry Pi 4B.

**Key novelties in our approach:** we packaged everything into a single **stateless 50 Hz TorchScript policy** (`policy/final.pt`, `2.19 ms` on RPi 4B) built around three core ideas:

- **Continuous dense MoE + FD-MLP + in-graph filtering:** A finite-difference temporal encoder (`FD-MLP`) feeds a 3-expert dense softmax Mixture-of-Experts whose outputs pass through an in-graph 10 Hz Butterworth filter and `C¹` soft clip — cutting action chatter by `45%` and high-frequency torque by `32%` versus a parameter-matched MLP while smoothly blending rolling and striding.
- **Selective Behavioural Cloning (SBC):** Rather than cloning a single teacher uniformly across all states and joints, SBC applies regime- and joint-masked distillation alongside PPO — pulling complementary behaviours from specialist teachers strictly on the operating regimes and joint groups where each excels, while leaving everything else free for RL optimization so unwanted habits never transfer.
- **Physics-grounded hardware survival:** We train with measured dyno torque-speed curves, per-joint winding thermal ODEs with dual derating, dynamic battery sag & brownouts, and a `1211`-D thermal-aware asymmetric critic (`−93.3%` calibration bias). The result: `0 / 44` perturbation falls, active striding even when all 16 motors are capped to `33%` torque, and **zero-shot transfer onto a Unitree Go2-W** without retraining.

![DHAV-Hy standing on a forest floor](media/photos/dhav_forest_hero.jpg)

| | |
|---|---|
| Submitted policy | [`policy/final.pt`](policy/final.pt) (self-contained TorchScript, `1200 → 16`) |
| 100 m dash (`33 rad/s` wheel spec) | `20.56 s` (`5.26 m/s` peak, `5.17 m/s` cruise, CoT `0.852`) |
| Peak speed (`v3.1` hardware curve) | `5.86 m/s` flat, `5.84 m/s` football field, `5.19 m/s` grassland |
| Robustness | `0 / 44` falls across model perturbations; `0` falls under `250 N` pushes |
| RPi 4B inference (`ONNX`) | `2.19 ms` mean (`2.24 ms` p99), `0 / 3,000` missed `20 ms` ticks |

## Quick start

### 1. Install

Python 3.10 or newer is required. To load and verify `policy/final.pt` on its own, only `torch` is needed; for simulation and training, install the package:

```bash
git clone https://github.com/matharv07/FLASH.git
cd FLASH
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Verify the policy

```bash
python train/export_policy.py --check policy/final.pt
```

### 3. Simulate in MuJoCo

```bash
python eval/sim2sim_mujoco.py \
  --model xterra_loco/mjlab/assets/dhav1w/xmls/command_suite_flat.xml \
  --policy policy/final.pt \
  --deploy-cfg policy/deploy.yaml \
  --cmd-vel 3.0 0 0 --duration 10 --motor-curve linear
```

Drop `--motor-curve linear` when `mjlab` is installed to evaluate against the full hardware torque-speed curve. To run the 41-rollout flat command-range and CoT sweep:

```bash
bash eval/eval_command_range.sh policy/final.pt
```

## How it works

Everything lives inside a single stateless TorchScript module ([`policy/final.pt`](policy/final.pt)). There is no mode switcher on the robot — one forward pass handles rolling, climbing, turning, braking, and high-speed striding:

```text
20-frame proprioceptive history (0.40 s @ 50 Hz, 1200-D)
  │
  ├─► Command shaper + ACS (1.5 m/s window) + reverse braking guard
  │
  ├─► Frozen Welford normalizer
  │     ├─► FD-MLP encoder (explicit d1, d2) ──► 64-D latent + latest frame (124-D)
  │     └─► MLP state estimator ───────────────► 16-D latent (feeds gate, Expert 3, v_est)
  │
  ├─► 3-expert dense softmax MoE (weighted blend of 16 actions)
  │
  └─► 10 Hz 2nd-order Butterworth filter + C¹ soft clip (±5% margin)
        │
        ▼
  12 leg PD position targets + 4 wheel velocity targets @ 50 Hz
```

![F.L.A.S.H. full training and control architecture](media/figures/training_architecture.png)

Why each piece stayed:

- **20-frame history (`0.40 s`)** covers roughly one full stride cycle at 2.5 Hz. Cutting it to 10 frames caused intermittent collapses under a 10 kg payload.
- **FD-MLP encoder** gives the network explicit first and second finite differences (`d1`, `d2`) so sudden impacts and pushes show up immediately, at `~0.115 ms` on CPU.
- **Supervised MLP estimator** infers base velocity, local terrain height, and wheel friction, and feeds the forward-speed estimate to Adaptive Command Scheduling (ACS) without gradients leaking back from PPO.
- **Three-expert dense softmax MoE** blends continuously instead of switching sharply: Expert 2 takes the lead while rolling (`1 m/s`), Expert 1 takes over when striding (`5 m/s`), and Expert 3 keeps a steady share across every regime.
- **10 Hz Butterworth filter + soft clip** are baked into the policy graph so RL trains directly against the smoothed commands sent to the motors.

| Robot | |
|---|---|
| Mass / Joints | `22.91 kg`, `16` = 4 × (hip, thigh, calf, wheel) |
| Control / Physics | `50 Hz` policy (`20 ms`), `200 Hz` MuJoCo training (`5 ms`) |
| Leg gains | `Kp = 40`, `Kd = 1.0` (`±38.7 N·m` hip/thigh, `±77.4 N·m` calf) |
| Wheel gains | `Kp = 0`, `Kd = 0.5` (`±14.0 N·m`, `45 rad/s` no-load) |
| Certified envelope | `vx ∈ [-2.0, 5.8] m/s`, `vy ∈ [-1.0, 1.0] m/s`, `ωz ∈ [-1.5, 1.5] rad/s` |

## Demos

| Simulation showcase | Real hardware (DHAV-Hy) |
| :---: | :---: |
| [![Simulation showcase](media/gifs/hero_sim.gif)](media/videos/hero_showcase.mp4) | [![Real hardware deployment](media/gifs/hero_hardware.gif)](media/videos/hardware_deployment.mp4) |

Click any still below to open the clip.

| Showcase reel | Real hardware | Multi-scenario reel |
| :---: | :---: | :---: |
| [![Showcase reel](media/posters/hero_showcase.jpg)](media/videos/hero_showcase.mp4) | [![Real hardware](media/posters/hardware_deployment.jpg)](media/videos/hardware_deployment.mp4) | [![Multi-scenario reel](media/posters/scenario_reel.jpg)](media/videos/scenario_reel.mp4) |
| **Zero-shot Unitree Go2-W** | **Motors derated to 50%** | **Motors derated to 25%** |
| [![Zero-shot Unitree Go2-W](media/posters/go2w_zero_shot.jpg)](media/videos/go2w_zero_shot.mp4) | [![Motors derated to 50%](media/posters/derated_50pct.jpg)](media/videos/derated_50pct.mp4) | [![Motors derated to 25%](media/posters/derated_25pct.jpg)](media/videos/derated_25pct.mp4) |

### Six unseen outdoor and industrial worlds

| Bridge | Construction | Factory |
| :---: | :---: | :---: |
| [![Bridge](media/posters/world_bridge.jpg)](media/videos/world_bridge.mp4) | [![Construction](media/posters/world_construction.jpg)](media/videos/world_construction.mp4) | [![Factory](media/posters/world_factory.jpg)](media/videos/world_factory.mp4) |
| **Ice & Snow** | **Mountain Rocks** | **Ship Deck** |
| [![Ice & Snow](media/posters/world_ice_snow.jpg)](media/videos/world_ice_snow.mp4) | [![Mountain Rocks](media/posters/world_mountain_rocks.jpg)](media/videos/world_mountain_rocks.mp4) | [![Ship Deck](media/posters/world_ship_deck.jpg)](media/videos/world_ship_deck.mp4) |

Extra Go2-W clips: [lateral strafe](media/videos/go2w_lateral.mp4) · [yaw turn](media/videos/go2w_yaw.mp4).

## Training

Dropping a randomly initialized policy onto rough terrain with 6 m/s commands and realistic motor limits fails quickly — it either falls over or gets stuck rolling at 3 m/s. We trained F.L.A.S.H. through a **9-stage warm-start curriculum** across `4,096` parallel MuJoCo Warp environments:

![F.L.A.S.H. 9-stage training pipeline](media/figures/training_pipeline.png)

1. **Stages 1–5** build a blind base policy from scratch: wheeled rolling → mixed-terrain velocity tracking → thigh-led stride imitation (IRRL) → high-speed self-collision termination → wider domain randomization (friction, latency, payloads, pushes, battery sag).
2. **Stages 6–7** refine control and freeze the actor while expanding the asymmetric critic from `1138` to `1211` dims with 73 privileged thermal, derating, and contact states.
3. **Stages 8–9** apply **Selective Behavioural Cloning** alongside PPO — pulling balanced hip/thigh posture from our earlier Dec 1 stance teacher (*never* copying wheel commands), top-end stride from a flat sprint specialist, and hardening the gait against the official torque-speed curve, habit artifacts (yaw lift, launch lift, hip splay), and `32.5–35.5 rad/s` wheel ceilings.

Reproduce the full pipeline from random initialization with one command ([manifest](train/configs/flash_pipeline.yaml), [docs](train/README.md)):

```bash
# Preview every stage and warm-start edge first
python train/train_flash.py --dry-run

# Run end-to-end on 2 GPUs (stance teacher trains in parallel on GPU 1)
bash train/train_flash.sh --gpus 0,1 --out runs/flash
```

Progress is checkpointed to `runs/flash/pipeline_state.json`, so re-running resumes after the last completed stage.

## Thermal, battery & hardware modelling

Sim-to-real transfer on a high-power wheeled quadruped depends heavily on what happens when actuators approach real electrical and thermal limits. Instead of relying only on generic Gaussian noise, we built physics-grounded hardware models directly into training (full specification in [`docs/FLASH_technical_report.pdf`](docs/FLASH_technical_report.pdf) Appendix A and [`docs/MOTOR_MODEL.md`](docs/MOTOR_MODEL.md)):

- **Measured actuator envelopes:** Legs follow the hardware-fitted torque-speed curve (`38.7 N·m` plateau up to `9.9 rad/s`, `24.3 rad/s` no-load speed, 2:1 knee transmission on the calf), wheels follow the QDD-A2 profile, `15%` of environments mix in the starter linear model, and the final stage randomizes wheel speed ceilings across `32.5–35.5 rad/s`.
- **Winding thermal dynamics & dual derating:** Each joint integrates a live thermal ODE (temperature-dependent copper Joule heating `I²R(T)`, gear/bearing friction, and speed-dependent convective cooling). Torque is clipped by both a **fast 2 s RMS `I²t` driver fold-back** (`55–90%` peak onset → `25–40%` floor) and a **slow thermal derate** (`75–95°C` knee over a `15°C` ramp). Our training-only **`1211`-D critic** sees winding heat, fast RMS current, and active derate multipliers directly — cutting value MAE by `14.0%` and calibration bias magnitude by `93.3%`.
- **Battery voltage sag & brownouts:** Bus voltage evolves as `V_bus = max(V_oc − Ī R_int, 18 V)`, shifting every motor's high-speed torque-speed corner downward under sustained sprint load. Random brownout dips (`5–10%` voltage drop for `0.2–0.5 s`, ~once every `17 s`) force the policy to stay upright when top-end torque suddenly vanishes.
- **Ground & disturbance realism:** Wet-grass compliance, blade viscous drag, rolling resistance `C_rr`, `150–250 N` impulses, `10 kg` off-center payloads, and `0–20 ms` sensor/actuation latency.

![Motor torque derating sweep across 16 actuators at 5 m/s](media/figures/motor_derating_sweep.jpg)

![Hot-start winding temperature, torque cut-back, and speed over 90 s](media/figures/thermal_hot_start_endurance.png)

## Evaluation

We built a fixed-seed **269-run MuJoCo benchmark** that tests flat dashes, command tracking, steering at speed, fixed obstacles, combined randomized stress (random-direction pushes + off-center 10 kg payloads + friction + model errors), and one-at-a-time model perturbations.

| Check | Result |
|---|---|
| `100 m` dash (`33 rad/s` wheel spec) | `20.56 s` (`5.26 m/s` peak, `5.17 m/s` cruise, CoT `0.852`) |
| `100 m` dash (`v3.1` hardware curve) | `5.86 m/s` peak flat, `5.84 m/s` field, `5.19 m/s` grassland |
| Model sensitivity (`44` runs) | `0` falls, `0` stalls, `5` DNFs (all on 10 cm blocks) |
| Fixed obstacles (`20` runs) | `1` fall (`10 kg +14 cm z` on 10 cm blocks), `4` DNFs |
| Combined randomized stress (`114` runs) | `20` falls, `0` stalls, `18` DNFs (`0` falls on flat & changing grip) |
| Global motor derating (`50%` / `33%` cap) | Still strides at `4.58 m/s` / `3.76 m/s` |
| Raspberry Pi 4B (`ONNX`, `3,000` ticks) | `2.19 ms` mean, `2.24 ms` p99, `0` missed `20 ms` deadlines |

| Motor operating limits (`5.8 m/s` dash) | Raspberry Pi 4B timing (`3,000` ticks) |
| :---: | :---: |
| ![Hardware motor limits](media/figures/hardware_motor_limits.png) | ![Raspberry Pi 4B inference timing](media/figures/rpi4_inference_timing.png) |

The full set of tables and plots — terrain breakdown, slope climbing, joint-stop audits, cross-simulator Isaac Lab comparison, RoboGauge scores, and the 265-run motor derating sweep — lives in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/FLASH_technical_report.pdf`](docs/FLASH_technical_report.pdf).

## What we tested

A big part of the month was throwing out ideas that sounded great on paper but hurt in MuJoCo. Adding ZMP/CMP/DCM balance targets to SWAQ made the robot more aggressive on rough terrain. Variational encoders blew up noise sensitivity by 56–58%. DAgger after behaviour cloning lost to skipping straight to PPO. And frozen-base residual heads helped a weak mid-stage checkpoint but saturated once the 3-expert MoE converged.

Every experiment has its code and table in [`ablations/`](ablations/README.md):

| Study | What we found | Used in final? |
|---|---|---|
| [01 · History encoders](ablations/01_history_encoders/) | FD-MLP hits `R² = 0.376` at `0.115 ms`; contrastive never beat supervised (0/12 pairs) | Yes (`FD-MLP`, `H=20`) |
| [02 · MoE & gating](ablations/02_moe_and_gating/) | `N=3` dense softmax cut chatter `−45%`, HF torque `−32%`, CoT `−15%` vs single MLP | Yes (`N=3` softmax) |
| [03 · State estimator](ablations/03_estimator/) | Zeroing the estimator breaks reverse completely and bumps pitch RMS `0.041 → 0.072 rad` | Yes (MLP estimator) |
| [04 · Gait trajopt](ablations/04_gait_trajopt/) | 2.5 Hz amble won 9-gait IPOPT + MuJoCo replay at `5.22 m/s` | Confirms learned gait |
| [05 · Thermal critic](ablations/05_thermal_critic/) | `1211`-D critic cut MAE `−14.0%`, MedAE `−24.3%`, and `|bias|` `−93.3%` | Yes (`1211`-D critic) |
| [06 · Action smoothing](ablations/06_action_smoothing/) | 10 Hz Butterworth beat LipsNet++ (`19.18 s` vs `19.78 s`, CoT `0.624` vs `0.638`) | Yes (`10 Hz` filter) |
| [07 · Distillation](ablations/07_distillation/) | Selective BC cut falls `12 → 4` and raised speed `5.56 → 5.76 m/s` | Yes (Selective BC) |
| [08 · Stability SWAQ](ablations/08_stability_swaq/) | Adding ZMP/CMP/DCM (`123`-D) hurt rough-terrain robustness | No |
| [09 · Residual RL](ablations/09_residual_rl/) | Helped weak Stage 5, saturated on converged MoE (`+6.7%` self-collisions) | No |

## The 40-day sprint

We went from reading locomotion papers on Oct 28 to pushing `6.56 m/s` in mid-November, then deliberately trading top speed back down once measured dyno curves and `33 rad/s` wheel limits arrived so the policy would actually survive hardware ([full timeline](docs/TIMELINE.md)):

| Dates | Phase | Peak speed | What happened |
|---|---|---:|---|
| Oct 28 – Nov 1 | Exploration | — | Literature review, motor dynamics, first baseline |
| Nov 2 – Nov 4 | First evaluation | `5.15 m/s` | Scripted gait refs and reward shaping |
| Nov 5 – Nov 8 | Gait experiments | `5.72 m/s` | 9-gait trajectory optimization (amble wins) and DR |
| Nov 9 – Nov 13 | Steering & self-col | `5.73 m/s` | Built the 269-run eval suite and clearance penalties |
| Nov 14 – Nov 21 | Speed push | `6.56 m/s` | Max-speed push and per-joint motor bottleneck audit |
| Nov 22 – Nov 29 | Dyno curriculum | `5.91 m/s` | Integrated Motor Model v3.1 and `1211`-D thermal critic |
| Nov 30 – Dec 2 | Distillation & guard | `5.81 m/s` | Selective BC, symmetry, and joint braking guard |
| Dec 3 – Dec 4 | Wheel-cap polish | `5.66 / 5.29 m/s` | Habit removal and `32.5–35.5 rad/s` wheel-cap DR |
| Dec 5 – Dec 6 | Final & RPi 4B | `5.37 m/s` | Technical report, presentation, `2.19 ms` on RPi 4B |

<a id="team"></a>

## The Team :)

| Final Presentation | Networking Dinner |
| :---: | :---: |
| <img src="media/photos/presentation_stage.jpg" width="100%" alt="Final Presentation" /> | <img src="media/photos/team_interiit.jpg" width="100%" alt="Networking Dinner" /> |

## Repository layout

| Path | Contents |
|---|---|
| [`policy/`](policy/) | Exported TorchScript policy ([`final.pt`](policy/final.pt)), `deploy.yaml`, `agent.yaml`, model card, and the unshaped `6.5 m/s` [`flash_highspeed`](policy/variants/flash_highspeed/) variant |
| [`train/`](train/) | Clean one-shot training pipeline ([`configs/flash_pipeline.yaml`](train/configs/flash_pipeline.yaml), [`train_flash.py`](train/train_flash.py), [`export_policy.py`](train/export_policy.py)) |
| [`xterra_loco/`](xterra_loco/) | Unified environments, RL code, DHAV-Hy and Go2-W assets, and the Isaac Lab port |
| [`eval/`](eval/) | MuJoCo sim2sim runner, 269-run benchmark suite, Go2-W transfer, Isaac Lab, RoboGauge adapters, stunt tests, and motor/thermal scripts |
| [`ablations/`](ablations/) | Nine reproducible ablation folders (`01_history_encoders` through `09_residual_rl`) |
| [`docs/`](docs/) | [`FLASH_technical_report.pdf`](docs/FLASH_technical_report.pdf), [`presentation.html`](docs/presentation.html), [`tensorboard_curves.pdf`](docs/tensorboard_curves.pdf), [`BENCHMARKS.md`](docs/BENCHMARKS.md), [`TIMELINE.md`](docs/TIMELINE.md), [`MOTOR_MODEL.md`](docs/MOTOR_MODEL.md) |
| [`media/`](media/) | Demo MP4s, posters, hero GIFs, photos, and key figures |

## License & citation

This code is released under the [Apache License 2.0](LICENSE). The DHAV-Hy robot description in [`xterra_loco/mjlab/assets/dhav1w/`](xterra_loco/mjlab/assets/dhav1w/) carries its own **DHAV-Hy Robot Description License** (non-commercial research and Inter IIT Tech Meet 15.0 only; see [`NOTICE`](NOTICE)).

```bibtex
@misc{flash2026iitk,
  title  = {F.L.A.S.H.: Fast Locomotion, Agility, and Stability for Hybrid-Quadrupeds},
  author = {{IIT Kanpur — Team 7882}},
  year   = {2026},
  note   = {1st Place (Gold), Inter IIT Tech Meet 15.0 — xTerra Robotics Mid-Prep Problem Statement}
}
```
