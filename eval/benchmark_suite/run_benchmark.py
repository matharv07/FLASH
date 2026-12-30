#!/usr/bin/env python3
"""Convenience runner for the DHAV-Hy submission benchmark suite.

Allows invoking the benchmark from the scripts/ directory:
    python scripts/run_benchmark.py --profile quick --submission submission_6.69ms
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = REPO_ROOT / "benchmark"

if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_benchmark import main

if __name__ == "__main__":
    main()
