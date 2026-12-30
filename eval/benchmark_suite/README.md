# benchmark/ — developer notes

**User documentation is the repository [README](../README.md)**: what is evaluated, every metric,
every verdict rule, the report layout, options and limitations. This file only maps the code.

| File | Role |
|---|---|
| `run_benchmark.py` | CLI and orchestration: contract check, runs the suite, the organisers' sanity check in a background thread (cached in `readme_check/result.json` by policy hash), failure-video replays, re-extraction, report |
| `spec.py` | loads a submission, reads the envelope from its `deploy.yaml`, TorchScript contract check |
| `suite.py` | `RunSpec` and `build()`: every run of every stage, generated from the envelope and the profile. `RunSpec.key()` hashes everything except `video`; a run is reused on resume only if the key matches |
| `scenes.py` | terrain corridors (110 m) built on demand from `scripts/_terrain_scenes.py` / `_scene_builder.py`, written next to the robot MJCF as `scene_bench_<key>.xml` (gitignored) |
| `runner.py` | builds the sim2sim command for a `RunSpec`, runs it in a thread pool (one process per run, CPU, `OMP_NUM_THREADS=1`), writes `spec.json` / `record.json` |
| `metrics.py` | `extract()`: one run's `trace.csv` + `metrics.json` → a flat record. Its docstring is the metric reference |
| `glossary.py` | every plain-language definition the report prints (columns, stages, perturbations, Monte-Carlo families, verdict rules). Keep it in sync with the README |
| `report.py` | `analyse()` (verdicts and key numbers), `build_tables()`, charts (matplotlib, dataviz reference palette), markdown and self-contained HTML |
| `compare.py` | side-by-side comparison of several `summary.json` |

Conventions: a fall is decided on the full trace (analytics alone skip the settle window); any
metric added to `metrics.py` needs a `COLUMNS` entry in `glossary.py`; old reports pick up new
metrics with `--report-only`.

## Joint limits

Every run records, for each leg joint, its arrivals at either end of its range (`per_joint.<joint>.stop_hits / stop_speeds /
past_stop_rad` in `metrics.json`; `joint_*` columns in `runs.csv`). The report has a "Joint limits" verdict, key numbers and
section (by joint group, by test stage, worst runs), and counts the course runs that stayed upright but did not reach 100 m.
The ranges are the model's (`dhav1w.xml`). Reports made from runs recorded before this have no joint-limit section.

## Stability-check terrain worlds

`terrain_worlds.py` adapts `terrain_envs/{ramp_rough_25,gravel_slab_26,continuous_ramps_27,winding_gravel_28}`
from `origin/lavanya-stabilitycheck` at `34fea05ac794e1754a661f420b07ee47662f1904`.
The generators and their subpackage initializers are copied unchanged;
generated previews, videos and standalone XMLs are unnecessary. Runtime dependencies are MuJoCo
with `MjSpec`, NumPy, SciPy and Pillow (in addition to the benchmark's existing dependencies).

All four run in `obstacles` in every profile, at the submission's maximum forward command,
with seed 0, the existing straight +x autopilot, outdoor-world duration and optional videos. The winding
road is evaluated with the same lane controller as other worlds; this is not a road-following task.
Their records flow through the existing obstacle metrics, verdicts, charts and resume mechanism.
The outdoor-world time budget gives slower gravel runs room to reach 100 m (50 s for a 6 m/s command).

The adapter retains source heightfields, friction tiles and visuals. It adds the robot using
`dhav1w.xml`, retaining the benchmark robot's 0.5 ms timestep and solver settings. Collision tiles
use priority 2 so their friction is not masked by the wheels' priority 1. A short flat extension
behind x=0 supports the rear wheels at spawn. Gravel's configured length is extended from 100 to
112 m to put the finish before the terrain edge; the remaining source configuration stays default.
Final collision-tile edges are extruded for 1 km beyond each source track, matching boundary
heights and friction, because the benchmark continues driving after crossing 100 m. This prevents
post-finish falls off the finite source worlds from contaminating the obstacle verdict.
Scene extent and the near clipping plane are fixed for the chase camera so that the long
runout does not clip the robot out of videos.
Gravel's visual-only full-track heightfield is sampled at 4 cm to avoid exhausting OpenGL with
over 13 million vertices; its physical collision tiles keep the original 1 cm resolution,
and its albedo texture and decorative stone meshes are retained.
Albedo textures are regenerated atomically beside `scene_bench_<key>.xml` and checked alongside
the XML for readiness. No absolute source-machine paths or pre-generated assets are required.

Run the obstacle stage with `python benchmark/run_benchmark.py --stages obstacles --readme none`.
The fine source grids and visual meshes are expensive to generate and load; use `--workers 1`
on machines with limited memory. Source subfolder READMEs describe
the original branch's standalone tools and training registrations, which are not imported here.
Use a new report directory when changing terrain generation or contact behavior: existing run
keys hash the run specification, not the contents of scene generators.

## Command suite (video, always in the report)

Stage `command_suite` is in every profile (skipped only by `--no-video`): 21 fixed clips, the same runs as `scripts/record_command_suite.py` of the rudraksh branch: forward -1..8 m/s (10), lateral +-0.5 (2), yaw -1.5..1.5 (7), and two turns (forward 5 / 6 m/s, yaw +1.5 / -1.5 from t = 5 s). 10 s per moving clip, 3 s standing, flat checker floor (`scene_bench_cmdsuite.xml`, written by `scenes.py`), wheel mu 0.4, static camera (az 135, el -10, 2 m), HUD overlay (command, measured velocity, time, base height; `--video-overlay` / `--video-clip` in `sim2sim_mujoco_dhav1w.py`). `run_benchmark.join_command_suite()` concatenates the clips (ffmpeg stream copy) into `<out>/command_suite.mp4`; the report embeds it. The clips are run ids `cs_01` ... `cs_21`.
They are excluded from every verdict and count (`report.build_report` filters the stage out) so the scored numbers stay comparable with runs made before the stage existed; they stay in `runs.csv`.
Speed: the clips go through the benchmark's worker pool, so all 21 render in parallel (about 30 s with 21 workers, against about 100 s for the original recorder at 3 workers; per clip the speed is the same). Frames now stream to the encoder instead of piling up in memory, and the overlay fonts are cached.
Render only the suite: `python benchmark/run_benchmark.py --submission <dir> --stages command_suite --workers 21 --readme none`.
`MUJOCO_EGL_DEVICE_ID` for the video rollouts comes from `BENCH_EGL_DEVICE` (default 1).

## Leg motor curve

`scripts/_actuator.py` models the legs with the measured torque-speed curve of the hardware sweep (hip / thigh `tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` to 24.3 rad/s, knee `2 tau(2 w)`; wheels keep the DC-motor law). Braking is a back-EMF estimate (`measured_bemf`, the default since 2026-11-27; a prediction, no braking data: full braking torque at every speed, forced braking above the zero-torque speed; assumptions in `scripts/_actuator.py`). `--leg-motor-curve measured` (or `BENCH_LEG_MOTOR_CURVE=measured`) gives the earlier default, braking = mirror of the motoring curve. `--leg-motor-curve descriptor` (or `BENCH_LEG_MOTOR_CURVE=descriptor`) restores the previous legs. The run cache key does not include the motor law: use a new output folder when switching.

## Motor limits (torque and joint speed)

Every run's `metrics.json` carries `per_joint[<joint>]["lim"]`: the share of the measured time with |joint speed| >= 95 % and >= 100 % of the
no-load speed, with the PD torque the policy requested >= 95 % and > 100 % of the torque the motor could give at that speed in that direction
(zero or negative available torque, i.e. past no-load speed, counts as over; requests under 0.5 N.m are ignored), and the peak applied torque as
a share of the available one. `runs.csv` has them per joint type (`lim_<hip|thigh|calf|wheel>_*`, worst of the four joints).

The stage `limits` (in the quick, standard and full profiles) runs two 100 m flat dashes at the fixed commands 6.0 and 6.5 m/s, whatever the
submission's deploy.yaml top command is; like the command-suite clips it is kept out of every verdict and count. The report's "Motor limits"
section tabulates these two dashes and the top-speed dashes.
