# Isaac Lab environment (no training task yet)

This branch adds an Isaac Lab robot asset/config, three terrain atlases and an
interactive scene. It **does not** include PPO, rewards, command generation,
terrain promotion, domain randomization or a trained Isaac policy.

## Prerequisites and setup

Install NVIDIA Isaac Sim and Isaac Lab following [Isaac Lab's installation
guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
This configuration targets the server's Isaac Lab **0.47.2** and Isaac Sim
**5.1** APIs. Use an Isaac Lab environment with the `isaaclab` package, its `numpy`, `scipy`
and `trimesh` dependencies, and a compatible NVIDIA GPU. The repository's
`requirements.txt` only installs the **MuJoCo** stack; do not install Isaac
Sim inside that environment blindly.

From this repository root, with the Isaac Lab launcher available:

```bash
<IsaacLab>/isaaclab.sh -p scripts/isaaclab/import_dhav1w.py --headless
<IsaacLab>/isaaclab.sh -p scripts/isaaclab/smoke_scene.py --stage plan_a --headless
<IsaacLab>/isaaclab.sh -p scripts/isaaclab/smoke_scene.py --stage p2c --headless
<IsaacLab>/isaaclab.sh -p scripts/isaaclab/smoke_scene.py --stage v4 --headless
```

Install this repo into the Isaac Lab Python environment (`pip install -e . --no-deps`)
or set `PYTHONPATH` to the repository root before running the scripts. The
importer produces `xterra_loco/isaaclab/assets/generated/dhav1w.usd` and
related USD payload files locally. Those files are ignored by Git. The source
URDF/STLs under `xterra_loco/mjlab/assets/dhav1w/` are licensed separately by
xTerra Robotics; retain that directory's LICENSE and the root NOTICE for any
permitted redistribution.

## Geometry covered

`make_terrain_cfg("plan_a")` copies the 24 m Plan A tile proportions: flat,
6 cm rough, smooth multi-scale 10 cm relief, 12 cm bumps and 15° up/down
slopes. `"p2c"` supplies smooth field variants, 5–12.5 cm *mesh* blocks with
vertical sides and 2–12 cm up/down curbs. `"v4"` adds the 13 cm pitch, waves
and 12° slopes in the proportions from `v4_env_cfg.py`. All three atlases are
pre-generated with rows ordered by difficulty; there is no curriculum manager
to move a robot between rows yet. The Perlin-like noise is a geometrical
approximation, not a bit-for-bit MuJoCo heightfield.

The USD is imported from the checked-in URDF rather than the MuJoCo XML. The
Isaac config overrides the URDF's legacy 6.8 rad/s leg / 73 rad/s wheel limits
with 19.0315 / 9.51575 / 45 rad/s per current MuJoCo constants. PhysX
contacts, wheel friction, passive joint losses, motor back-EMF and battery
effects are **not** equivalent to the MuJoCo hardware layer merely because
the geometry and actuator caps match; validate those before transferring a
policy. The importer preserves the URDF's visual geometry, which differs in
some details from the corrected MJCF wheel visuals.

The scene includes four wheel contact sensors and a base-mounted terrain ray
grid. The smoke script checks the import's joint set and short-run stability;
it is not a physical-parity benchmark. No Isaac Lab installation is present in
this workspace, so run those smoke commands on the Isaac machine before
relying on the scene.

## Running a trained policy

`scripts/isaaclab/run_policy.py` drives an exported Plan A `final.pt` (default:
`scripts/isaaclab/policies/p2dmid_m1800/`, trained in MuJoCo on the v5 run A code)
on each terrain type, at half difficulty, with a light heading hold. It builds the
1200-value observation, computes joint torques itself (PD plus the torque-speed
envelope; the PhysX drives are off) and records one video per terrain with a
textured ground. `--check` prints numbers without rendering.

On a host with driver 535.309.01, Isaac Sim 5.1 misreads the version; rendering
needed `--kit_args "--/rtx/verifyDriverVersion/enabled=false"`. Kit can hang on
shutdown, so the script force-exits.

`--motor` picks the torque model: `trained` (the envelope the policy trained with,
from `motor.json`), `main_linear` (`dhav1w_constants.py` on `main`) or `main_v2`
(`main`'s `motor model/` folder). The `motor.json` of another policy must be
generated from the actuator model that policy trained with.

Forward speed at a 6.5 m/s command, mean after 4 s of a 20 s run, one run each,
2026-11-28, no falls:

| `--motor` | flat | blocks |
|---|---|---|
| `trained` | 6.22 m/s | 3.53 m/s |
| `main_linear` | 6.06 m/s | 3.57 m/s |
| `main_v2` | 5.99 m/s | 2.85 m/s |

These are not hardware or MuJoCo-benchmark figures. Rolling resistance, sensor
noise, actuator delay, thermal derate and battery sag are not modelled; friction
is 0.8; self-collision is on. Wheels reached 61-64 rad/s in these runs (no-load
speed 45) and calves about 20-23 rad/s on blocks (10-12): the simulator limits
motor torque, not how fast contact can spin a joint.
