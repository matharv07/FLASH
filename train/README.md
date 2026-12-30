# One-Shot Training Pipeline — F.L.A.S.H. (`FLASH`)

This folder contains a **clean, self-contained, single-command training pipeline** that reproduces `policy/final.pt` (`FLASH`) from random initialization using the declarative YAML manifest [`configs/flash_pipeline.yaml`](configs/flash_pipeline.yaml) and the standalone Python orchestrator [`train_flash.py`](train_flash.py).

## Pipeline Overview

| Phase | Stages | Summary |
|---|---|---|
| **Teacher Branch** *(optional / parallel)* | `e1_*` → `e2` → `e3` → `e4` → `e5` | Produces the Dec-1 balanced-stance teacher (`stance_teacher.pt`) distilled selectively into leg joints (never wheels). |
| **Base Curriculum** | `stage_01` → `stage_06` | Wheeled rolling → velocity tracking → thigh-led stride (IRRL) → high-speed self-collision termination → DR robustness → control refinement (`4096` envs, seed `2`). |
| **Critic Expansion** | `stage_07` | Freezes the actor completely and expands the asymmetric critic `1138 → 1211` with 73 privileged thermal, derate, and contact inputs. |
| **Speed & Safety** | `stage_08a` → `stage_08b` + `sprint_teacher` → `stage_08c` | Raises cap `5.0 → 6.0 m/s`, adds self-clearance penalties, trains a flat high-speed specialist, and runs dual-teacher selective BC. |
| **Final Polish &** | `stage_09a` → `stage_09e` | Official hardware torque-speed curve, 60–85% linear-wheel DR, torque/speed barriers, habit removal (yaw lift, launch lift, hip splay), and `32.5–35.5 rad/s` wheel-cap robustness. |
| **Export** | `export_flash` | Exports deterministic TorchScript `submission/final.pt` with in-graph **ACS (`1.5 m/s`)**, **reverse braking guard (`1.5 m/s`)**, **stateless command shaper (`5.4–5.8 → 5.4–6.5 m/s`)**, and contract verification. |

## Usage

```bash
# 1. Inspect the full DAG without launching training
python3 train/train_flash.py --dry-run

# 2. Full end-to-end training on 2 GPUs (teacher branch runs in parallel on GPU 1)
bash train/train_flash.sh --gpus 0,1 --out runs/flash

# 3. Single-GPU sequential training
bash train/train_flash.sh --gpus 0 --out runs/flash

# 4. Skip the teacher branch using an existing stance_teacher.pt
bash train/train_flash.sh --gpus 0 --teacher-ckpt /path/to/stance_teacher.pt

# 5. Fast 2-iteration smoke test on a smaller GPU
bash train/train_flash.sh --gpus 0 --smoke --num-envs 64
```

## Resume & Outputs

Progress is persisted to `<out>/pipeline_state.json`. Re-running the same command automatically skips completed stages and resumes from the next unfinished stage. Per-stage logs live in `<out>/logs/<stage_id>.log`, exported teachers in `<out>/teachers/`, and the final submission package in `<out>/submission/`.
