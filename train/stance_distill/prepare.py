#!/usr/bin/env python3
"""Inputs of the v9 distillation, built from checkpoints in this repository (no network access, no other branch):

  1. the teacher: v9 + left/right flip + joint-limit guard, from v9's raw P2C checkpoint
     (saved_checkpoints/v9_P2C/model_999.pt) with scripts/export_flip_guard.py -> logs/v9distill/teacher/v9_flip_guard.pt
  2. the student's starting checkpoint: v9's encoder, gate, experts, SWAQ decoder, normalisers and critic; its velocity
     estimator (which the student network does not have) is dropped and the action noise set to 0.3
     -> logs/v9distill/init/model_init.pt

    python scripts/v9distill/prepare.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SRC = common.REPO / "saved_checkpoints/v9_P2C"


def main() -> None:
    import shutil
    import torch

    build = common.RUNS / "teacher_build"
    subprocess.run([sys.executable, str(common.REPO / "scripts/export_flip_guard.py"), str(SRC / "model_999.pt"), "--out", str(build)],
                   cwd=common.REPO, check=True)
    common.TEACHER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build / "final.pt", common.TEACHER)
    ck = torch.load(SRC / "model_999.pt", map_location="cpu", weights_only=False)
    drop = ("mlp.estimator", "mlp.est_to_", "est_decoder")
    actor = {k: v for k, v in ck["actor_state_dict"].items() if not k.startswith(drop)}
    actor["distribution.std_param"] = torch.full_like(actor["distribution.std_param"], 0.3)
    out = common.RUNS / "init/model_init.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor_state_dict": actor, "critic_state_dict": ck["critic_state_dict"], "iter": 0, "infos": None}, out)
    print(f"[prep] teacher {common.TEACHER}; start checkpoint {out}: {len(actor)} actor tensors "
          f"(dropped {len(ck['actor_state_dict']) - len(actor)})")


if __name__ == "__main__":
    main()
