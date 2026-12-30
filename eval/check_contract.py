#!/usr/bin/env python3
"""Compare a fine-tune run's deploy contract with its warm-start parent's.

  python scripts/check_contract.py PARENT_DEPLOY.yaml RUN_DIR_OR_DEPLOY.yaml

A warm start is only valid if the policy's inputs and outputs mean the same thing in both envs:
per-joint action scale, kind and default offset, default joint pos, action / obs joint order, obs
terms with their scales, history length and layout, PD gains. A changed action scale (e.g. thigh
0.5 -> 0.25) silently halves the parent's authority on that joint. Differences that are expected in
a fine-tune (target clips, command ranges) are listed but do not fail. Exit 1 on any hard mismatch.
"""
import _repo_path  # noqa: F401,E402  (train/common on the import path)
import sys
from pathlib import Path

import yaml

SOFT = {"clip", "lin_vel_x", "lin_vel_y", "ang_vel_z", "command_ranges", "ranges", "max", "min"}


def load(p: str) -> dict:
    p = Path(p)
    if p.is_dir():
        p = p / "params" / "deploy.yaml"
    return yaml.unsafe_load(p.read_text())


def walk(a, b, path, hard, soft):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                (soft if k in SOFT or any(s in sub for s in SOFT) else hard).append(
                    f"{sub}: only in {'parent' if k in a else 'run'}")
                continue
            walk(a[k], b[k], sub, hard, soft)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", hard, soft)
    else:
        same = a == b
        if not same and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            same = abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)))
        if not same:
            msg = f"{path}: parent={a!r} run={b!r}"
            (soft if any(s in path.split(".")[-1] or f".{s}" in path or s in path for s in SOFT) else hard).append(msg)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    par, run = load(sys.argv[1]), load(sys.argv[2])
    hard, soft = [], []
    walk(par, run, "", hard, soft)
    # history length differs by design only if the parent used another one: that is a hard mismatch
    print(f"parent: {sys.argv[1]}\nrun:    {sys.argv[2]}")
    print(f"\nexpected differences ({len(soft)}):")
    for s in soft:
        print("  ", s)
    print(f"\nCONTRACT MISMATCHES ({len(hard)}):")
    for h in hard:
        print("  ", h)
    print("\nOK: the run uses the parent's contract" if not hard else "\nFAIL: fix before trusting this run")
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
