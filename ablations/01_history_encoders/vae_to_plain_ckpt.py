#!/usr/bin/env python3
"""Convert a VAE-run checkpoint into a baseline-architecture checkpoint (deployed behaviour: posterior mean, no sampling).

The VAE encoder's last layer emits [mean | logvar]; keeping only the mean rows gives exactly the exported policy, in the plain
PlanANet layout. Use it as the frozen base of a residual-RL (ZPRL) run: ``R_BASE_CKPT=<out> bash scripts/uni_resid.sh``.
    python scripts/vae_to_plain_ckpt.py <vae checkpoint.pt> <out.pt> [latent_dim=64]
"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
lat = int(sys.argv[3]) if len(sys.argv) > 3 else 64
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["actor_state_dict"]
last = max(int(k.split(".")[2]) for k in sd if k.startswith("mlp.encoder.") and k.endswith(".weight"))
for kind in ("weight", "bias"):
    key = f"mlp.encoder.{last}.{kind}"
    assert sd[key].shape[0] == 2 * lat, f"{key} has {sd[key].shape[0]} rows, expected {2 * lat} (not a VAE checkpoint?)"
    sd[key] = sd[key][:lat].clone()
ck.pop("optimizer_state_dict", None)
torch.save(ck, dst)
print("wrote", dst, "(mean rows of mlp.encoder.%d)" % last)
