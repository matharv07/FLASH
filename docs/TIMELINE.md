# Engineering Timeline — F.L.A.S.H. (Oct 28 – Dec 6)

Chronicle of the **IIT Kanpur (Team 7882)** journey from problem statement release to **🥇 1st Place (Gold Medalist)** at Inter IIT Tech Meet 15.0 (*xTerra Robotics Mid-Prep Problem Statement*). Peak speeds denote the peak speed achieved in xTerra's evaluation.

| Dates | Phase | Peak Speed | Key Milestones & Pivots |
|---|---|---:|---|
| **Oct 28 – Nov 1** | **Exploration** | — | Literature review on blind quadruped locomotion & MoE; mechanical dynamics & motor analysis of wheeled quadrupeds; first curriculum and baseline policy. |
| **Nov 2 – Nov 4** | **First Evaluation** | **5.15 m/s** | Scripted gait references & reward shaping; pushed past the xTerra starter baseline; studied high-speed locomotion and retrained with diverse gait families. |
| **Nov 5 – Nov 8** | **Gait Experiments** | **5.72 m/s** | Hit the architectural speed ceiling; evaluated walk, trot, pace, amble, canter, bound via direct collocation (IPOPT) + MuJoCo replay (2.5 Hz amble = 5.22 m/s); introduced domain randomization. |
| **Nov 9 – Nov 13** | **Steering & Self-Collision** | **5.73 m/s** | Multi-terrain training surfaced stability & self-collision issues; built our **269-run evaluation suite**; added steering, braking, and clearance terms. |
| **Nov 14 – Nov 21** | **Speed Push** | **6.56 m/s** | Maximum speed push; deep per-joint motor bottleneck analysis; parallel literature study on sim-to-real transfer, FD-MLP encoders, and action filtering. |
| **Nov 22 – Nov 29** | **Hardware Dyno Curriculum** | **5.91 m/s** | Integrated xTerra's measured dyno torque-speed curves (Motor Model v3.1), thermal/derate modeling, and `1211`-D thermal-aware critic; evaluated hip motion, CoT, and controllability — intentionally trading peak speed for hardware safety. |
| **Nov 30 – Dec 2** | **Distillation & Safety Guard** | **5.81 m/s** | Combined specialized teachers via **Selective Behavioural Cloning** (leg stance only, never wheels); added symmetry, joint-range soft clipping, and braking guard to reach 0 falls / 0 self-collisions on leaderboard. |
| **Dec 3 – Dec 4** | **Wheel-Cap Optimization** | **5.66 / 5.29 m/s** | Calibrated speed vs. stability after revised `33 rad/s` wheel damping limits were published; ran habit removal (yaw lift, launch lift, hip splay) and `32.5–35.5 rad/s` wheel-cap DR (`FLASH`). |
| **Dec 5 – Dec 6** | **Final Compilation & RPi 4B** | **5.37 m/s** | Compiled logs, ablations, technical report ([`FLASH_technical_report.pdf`](FLASH_technical_report.pdf)), and presentation; verified real-time **50 Hz (`2.19 ms` mean, `0/3,000` missed ticks)** execution on **Raspberry Pi 4B**. |
