# Evaluation & Sim-to-Sim Suites

Everything required to verify, benchmark, stress-test, and transfer **F.L.A.S.H.** across simulators and embodiments.

| Folder / Script | Purpose | Quick Command |
|---|---|---|
| [`sim2sim_mujoco.py`](sim2sim_mujoco.py) | Core 200 Hz MuJoCo / 50 Hz policy closed-loop runner (with video recording & telemetry) | `python3 eval/sim2sim_mujoco.py --model xterra_loco/mjlab/assets/dhav1w/xmls/command_suite_flat.xml --policy policy/final.pt --deploy-cfg policy/deploy.yaml --cmd-vel 3.0 0 0 --duration 10` |
| [`eval_command_range.sh`](eval_command_range.sh) | 41-rollout flat command-range & CoT sweep (CSV + diagnostic plots) | `bash eval/eval_command_range.sh policy/final.pt` |
| [`benchmark_suite/`](benchmark_suite/) | Full 269-run MuJoCo sim-to-real benchmark (tracking, steering, obstacles, randomized pushes/payloads, model sensitivity, `motor_stress.py`, `hw_limits.py`) | `python3 eval/benchmark_suite/run_benchmark.py --policy policy/final.pt --deploy-cfg policy/deploy.yaml` |
| [`go2w_zero_shot/`](go2w_zero_shot/) | Zero-shot cross-embodiment transfer onto **Unitree Go2-W** in MuJoCo | See [`go2w_zero_shot/README.md`](go2w_zero_shot/README.md) |
| [`isaaclab_sim2sim/`](isaaclab_sim2sim/) | Cross-simulator verification in **Isaac Lab 0.47.2 / PhysX** | See [`isaaclab_sim2sim/README.md`](isaaclab_sim2sim/README.md) |
| [`robogauge/`](robogauge/) | Adapted 16-DOF **RoboGauge** proprioceptive scoring & tough terrain generators | See `robogauge/` (requires upstream RoboGauge installed separately) |
| [`rigorous_stunts/`](rigorous_stunts/) | Extreme slope-holding, drops, heavy-payload, and disturbance stress scripts | Browse `rigorous_stunts/` |
| [`motor_thermal/`](motor_thermal/) | Motor dyno curves, torque-speed plots, joint-limit audits, and thermal-derate replay | `python3 eval/motor_thermal/plot_motor_model.py` |
