#!/usr/bin/env bash
set -euo pipefail

# One-shot F.L.A.S.H. training launcher (wraps train/train_flash.py).
# Examples:
#   bash train/train_flash.sh --dry-run
#   bash train/train_flash.sh --gpus 0,1 --out runs/flash
#   bash train/train_flash.sh --gpus 0 --teacher-ckpt /path/to/stance_teacher.pt

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/train_flash.py" "$@"
