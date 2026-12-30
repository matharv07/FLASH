"""Environment shared by the v9-distill scripts. setup() must run BEFORE any xterra_loco import."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "logs/v9distill"
TEACHER = RUNS / "teacher/v9_flip_guard.pt"   # v9 + left/right flip + joint guard, built by scripts/v9distill/prepare.py
# changes to the v9 baseline's settings: our architecture (no estimator, no in-network action filter), full randomisation width,
# deploy command up to 6.5 m/s, 3 experts
OVERRIDES = {"XT_HAS_ESTIMATOR": "0", "XT_ACTION_FILTER_HZ": "0", "XT_ACTION_SOFT_CLIP": "0", "XT_CMD_WINDOW": "0",
             "XT_HW_WIDTH": "1.0", "XT_DEPLOY_VX_MAX": "6.5", "XT_NUM_EXPERTS": "3",
             # the joint penalty acts outside v9's positive-only reward clip, floored so living stays better than dying
             "XT_HW_POS_EXEMPT": "joint_beyond_95,v8_launch_pitch", "XT_HW_POS_EXEMPT_FLOOR": "20"}
# V9D_TUNE=1: start from a trained student, so no imitation-only phase, a light fixed distillation anchor, a short critic
# re-fit after the reward changes, and the two environment weights that only exist as XT_ variables
TUNE_ENV = {"XT_HW_SELFPROX_W": "-2.0", "XT_HW_HARD_SHARE": "0.3", "XT_CRITIC_WARMUP_MIN_ITERS": "20",
            "XT_CRITIC_WARMUP_MAX_ITERS": "60", "XTERRA_WARM_START_STRICT": "0", "V9D_BC_ITERS": "0", "V9D_C0": "0.25",
            "V9D_C1": "0.25",
            "XT_HW_POS_EXEMPT": "joint_beyond_95,v8_launch_pitch,stand_still"}


def setup() -> None:
    for line in (REPO / "scripts/v9distill/v9_p2c.env").read_text().splitlines():
        if line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k] = v
    os.environ.update(OVERRIDES)
    os.environ["XT_DEPLOY_VX_MAX"] = os.environ.get("V9D_VX_MAX", "6.5")
    if os.environ.get("V9D_TUNE", "0") == "1":
        os.environ.update(TUNE_ENV)
        if os.environ.get("V9D_TEACHER_SLOW"):          # two-teacher distillation: a real imitation phase again
            os.environ.update(V9D_BC_ITERS="300", V9D_C0="2.0", V9D_C1="0.5", V9D_SPEED_BARRIER="1",
                              XT_HW_POS_EXEMPT=os.environ["XT_HW_POS_EXEMPT"] + ",barrier_speed,barrier_torque")
        if os.environ.get("V9D_SMOKE", "0") == "1":      # smoke tests: update the actor from the first iteration
            os.environ.update(XT_CRITIC_WARMUP_MIN_ITERS="0", XT_CRITIC_WARMUP_MAX_ITERS="0")
    os.environ.pop("PYTORCH_JIT", None)               # the teacher is TorchScript and the export scripts the student
    os.environ.setdefault("V9D_TEACHER", str(TEACHER))
    sys.path.insert(0, str(REPO))


def register() -> None:
    import mjlab.tasks  # noqa: F401
    import xterra_loco
    import xterra_loco.mjlab.tasks  # noqa: F401
    from xterra_loco.mjlab.v9distill import register as reg

    assert str(REPO) in xterra_loco.__file__, xterra_loco.__file__
    reg()
