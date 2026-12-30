# Zero-shot v12 policy on Unitree Go2-W

The MuJoCo runner loads the frozen `v12_s2_P2C_m1800` TorchScript export by default. It runs on CPU without a training step, ROS, or the Unitree SDK. The checkpoint and its `deploy.yaml` were copied from `origin/atharv3` at `50055238`. The runner targets MuJoCo simulation.

## Run it

Use the repository Python environment. From the repository root:

```bash
.venv/bin/python scripts/sim2sim_mujoco_go2w.py --cmd-vel 1 0 0 --duration 8
```

Use `python` if the environment is already active. See [repository setup](../README.md#2-setup) to install the dependencies. Add `--viewer` on a machine with a display for the live MuJoCo view. The command is forward and lateral speed in m/s, followed by yaw rate in rad/s. The first second commands zero twist by default. `--warmup` changes that interval and `--cmd-pose` specifies height offset in metres, pitch in radians, and roll in radians. The JSON printed at the end contains tracking, tilt, fall detection, and peak applied joint torque.

Use `--policy path/to/final.pt` for another TorchScript policy with the same schema-v2 60-feature observation and relative leg position action contract. The runner reads the adjacent `deploy.yaml` unless `--deploy-cfg` specifies a different path.

## Record the command suite

```bash
MUJOCO_GL=osmesa python scripts/record_command_suite.py --robot go2w \
  --out-dir videos/go2w_command_suite --workers 16
```

The recorder uses the bundled v12 checkpoint and renders 21 flat-ground command clips and six terrain clips. It writes the combined `command_suite.mp4` and the per-clip metrics in `summary.json`. The wheel friction is 0.4 by default, matching the command suite. The sweep includes commands above the Go2-W's published speed for comparison in simulation.

## Run the standard benchmark

```bash
python benchmark/run_benchmark.py --robot go2w --profile standard --no-video \
  --out reports/go2w-v12-standard
```

The Go2-W adapter runs the existing benchmark scenarios, perturbations, metrics, and report. It uses the frozen v12 descriptor for the command envelope and Unitree's model, stance, and motor limits for the robot. The 6 m/s command at the top of that envelope exceeds Unitree's published 2.5 m/s Go2-W speed. The organisers' standalone sanity check applies to DHAV-Hy. The HTML report includes the benchmark verdicts, and `runs.csv` contains each rollout's metrics.

## Robot and actuator sources

- [Unitree ROS Go2-W description](https://github.com/unitreerobotics/unitree_ros/tree/ed3803887b2690d445b534084df0c50d7507d76a/robots/go2w_description) supplies the URDF, meshes, package metadata, and joint limits. The `*_foot_joint` names in the URDF correspond to `*_wheel_joint` in the MJCF and policy.
- [Unitree MuJoCo Go2-W model](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/go2w/go2w.xml) supplies the body geometry, masses, inertias, contacts, joint friction and damping, motor actuators, and IMU. The included `flat.xml` adds a ground plane. The assembled model weighs 19.126 kg in MuJoCo.
- [Unitree Go2-W product specifications](https://www.unitree.com/mobile/go2-w/) list about 18 kg with battery, a 33.6 V system, 7-inch tires, 16 motors, 0–2.5 m/s speed, and about 45 N·m for the largest motor.
- [Unitree RL Lab Go2-W configuration](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L131-L172) supplies the standing joint references and PD gains. Each leg uses position PD with `kp=25` and `kd=0.5`. Each wheel uses velocity feedback with `kp=0` and `kd=0.5`.

The simulator takes the tighter effort limit from the URDF and MJCF. The URDF velocity limits cap wheel targets and suppress driving torque at or beyond the stated joint speed. Braking torque remains available. The public assets specify limits and rigid-body dynamics. The runner uses those published parameters as a simulation approximation for the motor and electronics.

| Joint | URDF effort (N·m) | MJCF effort (N·m) | Applied effort cap (N·m) | URDF speed (rad/s) |
|---|---:|---:|---:|---:|
| Hip | 23.7 | 23.7 | 23.7 | 30.1 |
| Thigh | 23.7 | 23.7 | 23.7 | 30.1 |
| Calf | 35.55 | 45.43 | 35.55 | 20.07 |
| Wheel | 23.7 | 15 | 15 | 30.1 |

The adapter gathers joints by name in policy order. It preserves the policy observation scaling, 50 Hz control rate, 20-frame term-major history, action scaling, and previous raw action feedback. Relative leg observations and targets use Unitree's standing pose as zero. Target limits use the Go2-W joint and wheel limits. MuJoCo updates at 500 Hz.

## Flat-ground checks

Each run used the bundled checkpoint and the one-second zero-command warm-up. Means are measured after warm-up. All runs below stayed upright.

| Command | Duration | Mean after warm-up |
|---|---:|---|
| Stand | 8 s | −0.005 m/s forward drift |
| Forward 0.5 m/s | 8 s | 0.368 m/s |
| Forward 1.0 m/s | 8 s | 0.883 m/s |
| Forward 2.5 m/s | 10 s | 2.176 m/s |
| Reverse −0.5 m/s | 8 s | −0.432 m/s |
| Yaw 0.5 rad/s | 8 s | 0.582 rad/s with translational drift |
| Lateral 0.5 m/s | 8 s | 0.382 m/s lateral with −0.220 m/s forward drift |
