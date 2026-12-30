#!/usr/bin/env python3
"""How different are the experts, and does the gate already route by command? (P2-I and Model 4, recorded states)

Uses the replay streams written by scripts/teacher_eval.py (flat forward runs per speed band, turning-while-running runs).
Per run: mean gate weight of each expert, gate entropy, and the spread between expert outputs: mean over experts of
||expert_k(z) - mixed action|| / ||mixed action||, and the largest pairwise expert distance relative to the action size.
    python scripts/expert_analysis.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lg", REPO / "scripts/latent_generalisation.py")
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)

OUT = REPO / "reports/teacher_eval"
TEACHERS = {"p2i": REPO / "submissions_ref/p2i", "model4_stab_1800": REPO / "submissions_ref/model4_stab_1800"}


def main() -> None:
    res = {}
    for name, sub in TEACHERS.items():
        dep = lg._deploy(sub)
        norm, net = dep[0], dep[1]
        rows = []
        for rp in sorted((OUT / name / "runs").glob("*/replay.csv")):
            x = torch.from_numpy(lg._inputs(rp)[lg.SKIP:])
            if len(x) < 20:
                continue
            with torch.no_grad():
                h, frames = net.encode(norm(x))
                zc = torch.cat([h, frames[:, -1]], dim=-1)
                w = torch.softmax(net.gate(zc), dim=-1)                       # [T, K]
                outs = torch.stack([e(zc) for e in net.experts], dim=1)      # [T, K, A]
                mu = (outs * w.unsqueeze(-1)).sum(1)
                scale = mu.norm(dim=-1).mean()
                dev = (outs - mu.unsqueeze(1)).norm(dim=-1).mean() / scale
                pair = max(float((outs[:, i] - outs[:, j]).norm(dim=-1).mean() / scale)
                           for i in range(outs.shape[1]) for j in range(i + 1, outs.shape[1]))
                ent = float(-(w.clamp(min=1e-8).log() * w).sum(-1).mean())
            rows.append({"run": rp.parent.name, "gate_mean": [round(float(v), 3) for v in w.mean(0)],
                         "gate_entropy": round(ent, 3), "max_entropy": round(float(np.log(w.shape[1])), 3),
                         "expert_dev_vs_action": round(float(dev), 3), "max_pair_vs_action": round(pair, 3)})
        res[name] = rows
        print(f"\n== {name}  (gate entropy max = ln K = {rows[0]['max_entropy'] if rows else '?'})")
        for r in rows:
            print(f"  {r['run']:<26s} gate {r['gate_mean']}  entropy {r['gate_entropy']:.2f}  "
                  f"expert spread {r['expert_dev_vs_action']:.2f}  max pair {r['max_pair_vs_action']:.2f}")
    (OUT / "expert_analysis.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
