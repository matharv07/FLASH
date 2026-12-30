"""v9 distillation (2026-11-28). `register()` adds xTerra-Mjlab-Velocity-V9Distill-Dhav1w. Use scripts/v9distill/train.py,
which sets v9's XT_* environment before any task is imported."""

import os

TASK = "xTerra-Mjlab-Velocity-V9Distill-Dhav1w"


def register() -> None:
    from mjlab.tasks.registry import register_mjlab_task

    from xterra_loco.mjlab.v9distill.env_cfg import env_cfg, runner_cfg
    from xterra_loco.mjlab.v9distill.runner import GuardRunner
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import Dhav1wNanGuardRunner

    # V9D_ENV_GUARD=1: pass actions through the joint guard in training (runs v9d, v9d2). Default: no guard; the student
    # learns the limits from its guarded teacher, and the guard is only an optional add-on at export.
    runner = GuardRunner if os.environ.get("V9D_ENV_GUARD", "0") == "1" else Dhav1wNanGuardRunner
    register_mjlab_task(task_id=TASK, env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True), rl_cfg=runner_cfg(),
                        runner_cls=runner)
