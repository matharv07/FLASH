#!/usr/bin/env python3
"""Build "v9 + left/right flip + joint-limit guard" (the teacher of the v9d3 distillation) from v9's raw checkpoint.

    python scripts/export_flip_guard.py <model_999.pt> --out <folder>              # writes final.pt and the 3 other files
    python scripts/export_flip_guard.py --check <folder>/final.pt                  # rebuild from final_weights.pt and compare

The checkpoint needs agent.yaml and deploy.yaml next to it (or in params/). Steps, all inside one stateless TorchScript
(1, 1200) -> (1, 16):
  1. the v9 network, rebuilt by scripts/export_submission.py (observation normaliser, frame-difference encoder, 3 experts,
     velocity estimator, 10 Hz action filter, soft action bound from deploy.yaml)
  2. flip: the action is the average of the network and its left/right mirror image (MirrorAveraged)
  3. guard (scripts/guard_policy.py): leg requests inside 95 % of each joint range; from joint angle + speed x 0.05 s,
     within 0.10 rad of an end the request is pulled back (gain 4), braking also inside 95 %. Wheels untouched.
Do not edit deploy.yaml: its leg clips set the network's soft action bound.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# v9's actor layout (scripts/export_submission.py reads these)
os.environ.setdefault("XT_ENCODER_TYPE", "fd_mlp")
os.environ.setdefault("XT_ACTOR_HISTORY", "20")
os.environ.setdefault("XT_MOTOR_CURVE", "hardware")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import export_submission  # noqa: E402
from guard_policy import Guarded  # noqa: E402
from xterra_loco.mjlab.rl.plan_a_model import MirrorAveraged  # noqa: E402

CLIP, MARGIN, AHEAD, GAIN = 0.95, 0.10, 0.05, 4.0


def build(ckpt: Path) -> torch.jit.ScriptModule:
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        export_submission.export_checkpoint(ckpt, Path(tmp))
        base = torch.jit.load(str(Path(tmp) / "final.pt"), map_location="cpu").eval()
    flipped = torch.jit.script(MirrorAveraged(base).eval())
    return torch.jit.script(Guarded(flipped, CLIP, MARGIN, AHEAD, GAIN, True).eval())


def save_clean(m: torch.jit.ScriptModule, path: Path) -> None:
    """TorchScript stores the source file paths of the building machine in *.debug_pkl entries; leave them out."""
    buf = io.BytesIO()
    torch.jit.save(m, buf)
    with zipfile.ZipFile(buf) as z, zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as out:
        for info in z.infolist():
            if not info.filename.endswith(".debug_pkl"):
                out.writestr(info, z.read(info.filename))


def contract(m: torch.jit.ScriptModule) -> None:
    x = torch.randn(32, 1200, generator=torch.Generator().manual_seed(0)) * 2.0
    with torch.no_grad():
        y = m(x)
        assert tuple(y.shape) == (32, 16), y.shape
        assert torch.equal(y, m(x)), "not deterministic / stateful"
        assert float((torch.cat([m(x[i:i + 1]) for i in range(32)]) - y).abs().max()) < 1e-3, "batch dependent"
        w = torch.randn(4000, 1200, generator=torch.Generator().manual_seed(1)) * 3.0
        tgt = m.default + m.scale * m(w)
        out = torch.maximum(m.clip_lo - tgt, tgt - m.clip_hi)[:, m.leg]
    assert float(out.max()) < 1e-5, f"a leg request left the 95 % range by {float(out.max())} rad"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="raw checkpoint to export, or final.pt with --check")
    ap.add_argument("--out", type=Path, default=REPO / "logs/v9_flip_guard")   # never the submission folder by default
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        final = a.path.resolve()
        shipped = torch.jit.load(str(final), map_location="cpu").eval()
        contract(shipped)
        print(f"[OK] TorchScript loads. obs 1200 -> action (1, 16); deterministic, stateless; leg requests inside 95 %")
        rebuilt = build(final.parent / "final_weights.pt")
        x = torch.randn(4096, 1200, generator=torch.Generator().manual_seed(2)) * 2.0
        with torch.no_grad():
            err = float((shipped(x) - rebuilt(x)).abs().max())
        if err > 1e-5:
            print(f"[FAIL] differs from the rebuild of final_weights.pt by {err:.2e}")
            return 1
        print(f"[OK] matches the rebuild of {final.parent.name}/final_weights.pt to {err:.1e}")
        return 0
    ckpt, out = a.path.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    m = build(ckpt)
    contract(m)
    save_clean(m, out / "final.pt")
    if ckpt != out / "final_weights.pt":
        shutil.copy2(ckpt, out / "final_weights.pt")
    for name in ("agent.yaml", "deploy.yaml"):
        src = next(p for p in (ckpt.parent / name, ckpt.parent / "params" / name) if p.exists())
        if src.resolve() != (out / name).resolve():
            shutil.copy2(src, out / name)
    print(f"[OK] wrote {out}/final.pt, final_weights.pt, agent.yaml, deploy.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
