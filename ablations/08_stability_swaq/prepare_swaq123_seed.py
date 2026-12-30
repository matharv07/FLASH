"""Prepare naaam_P2DMid Checkpoint for SWAQ-123 Implicit Centroidal Balance Training.

Architecture:
- Actor input: 1200 numbers (20 frames * 60 dims, 100% unprivileged proprioception).
- Latent vector: 64 numbers.
- MoE Gate & Experts: 124 numbers (64 latent + 60 newest frame).
- SWAQ Auxiliary Decoder: 64 -> 128 -> 128 -> 123 (115 privileged terrain/physics + 8 balance).
- Critic input: 1146 numbers (1023 critic + 123 SWAQ target).
"""
from pathlib import Path
import yaml
import torch

src_path = Path("saved_checkpoints/chainE_v3/naaam_P2DMid/final_weights.pt")
dst_dir = Path("checkpoints/balance/naaam_p2d_swaq123_seed")
dst_dir.mkdir(parents=True, exist_ok=True)
dst_model = dst_dir / "model_seed.pt"

print(f"Loading base donor weights from {src_path}...")
donor = torch.load(src_path, map_location="cpu", weights_only=False)
old_actor = donor["actor_state_dict"]
old_critic = donor.get("critic_state_dict", {})

# 1. Build Actor State Dict (1200-d input, 123-d decoder)
new_actor = {}
for k, v in old_actor.items():
    if k == "decoder.4.weight":
        # Expand SWAQ output head from 115 to 123 (+8 balance metrics)
        new_actor[k] = torch.cat([v, torch.zeros(8, 128)], dim=0)
    elif k == "decoder.4.bias":
        new_actor[k] = torch.cat([v, torch.zeros(8)], dim=0)
    elif k == "recon_normalizer._mean":
        new_actor[k] = torch.cat([v, torch.zeros(1, 8)], dim=-1)
    elif k in ("recon_normalizer._var", "recon_normalizer._std"):
        new_actor[k] = torch.cat([v, torch.ones(1, 8)], dim=-1)
    else:
        new_actor[k] = v.clone()

# 2. Build Critic State Dict (expanded by +8)
new_critic = {}
for k, v in old_critic.items():
    if k == "mlp.0.weight":
        new_critic[k] = torch.cat([v, torch.zeros(512, 8)], dim=-1)
    elif k == "obs_normalizer._mean":
        new_critic[k] = torch.cat([v, torch.zeros(1, 8)], dim=-1)
    elif k in ("obs_normalizer._var", "obs_normalizer._std"):
        new_critic[k] = torch.cat([v, torch.ones(1, 8)], dim=-1)
    else:
        new_critic[k] = v.clone()

# 3. Save new checkpoint
torch.save(
    dict(
        actor_state_dict=new_actor,
        critic_state_dict=new_critic,
        iter=0,
        infos={"source": "saved_checkpoints/chainE_v3/naaam_P2DMid/final_weights.pt", "architecture": "Implicit SWAQ-123"},
    ),
    dst_model,
)
print(f"Saved naaam_P2DMid SWAQ-123 seed checkpoint to: {dst_model}")

# 4. Save agent.yaml
agent_yaml_src = Path("saved_checkpoints/chainE_v3/naaam_P2DMid/agent.yaml")
if agent_yaml_src.exists():
    with open(agent_yaml_src) as f:
        acfg = yaml.unsafe_load(f)
    acfg["actor"]["term_dims"] = [3, 3, 3, 16, 16, 16, 3]
    acfg["actor"]["recon_group"] = "recon"
    acfg["obs_groups"] = {"actor": ["actor"], "critic": ["critic", "recon"]}
    acfg["experiment_name"] = "mjlab/naaam_p2d_swaq123_balance"
    acfg["logger"] = "tensorboard"
    params_dir = dst_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    with open(params_dir / "agent.yaml", "w") as f:
        yaml.dump(acfg, f)
    print(f"Saved updated agent.yaml to: {params_dir / 'agent.yaml'}")
