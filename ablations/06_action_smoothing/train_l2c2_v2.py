cat << 'EOF' > train_l2c2_v2.py
#!/usr/bin/env python3
"""train_l2c2_v2.py: Production implementation of L2C2-v2 (Kobayashi & Yamanaka, IEEE RA-L Oct 2026).
Applied to Plan A Mixture-of-Experts policy on DHAV-1W wheeled-legged quadruped.
"""

import os
import sys
import math
from pathlib import Path
import torch
import torch.nn as nn

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import xterra_loco.mjlab.rl.plan_a_ppo as ppo_mod
import mjlab.tasks.registry as reg

WHEEL_COLS = [3, 7, 11, 15]

class PlanAPPOL2C2v2(ppo_mod.PlanAPPO):
    """PPO with Redesigned Locally Lipschitz Continuous Constraint (L2C2-v2).
    Reference: T. Kobayashi & N. Yamanaka, IEEE RA-L, Accepted Oct 2026 (arXiv:2606.13169v2).
    """
    def __init__(
        self,
        *args,
        l2c2_lambda_min=1e-5,   # lambda_lower from paper (Section V-A real robot setting)
        l2c2_lambda_max=1e-3,   # lambda_upper from paper
        l2c2_sigma=0.5,         # scaling factor for transition perturbation
        l2c2_nu=0.01,           # numerical stability denominator offset
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.l2c2_lambda_min = float(os.environ.get("L2C2_LAMBDA_MIN", str(l2c2_lambda_min)))
        self.l2c2_lambda_max = float(os.environ.get("L2C2_LAMBDA_MAX", str(l2c2_lambda_max)))
        self.l2c2_sigma = float(os.environ.get("L2C2_SIGMA", str(l2c2_sigma)))
        self.l2c2_nu = float(os.environ.get("L2C2_NU", str(l2c2_nu)))

        # Analytical power eta from paper Eq. (7): eta = (1 - lambda_min / sqrt(lambda_max * lambda_min)) * |S_active|
        # For ratio zeta = 100, sqrt(zeta) = 10 -> (1 - 1/10) = 0.9. With active step dim 60: eta = 0.9 * 60 = 54.0
        ratio = self.l2c2_lambda_max / max(self.l2c2_lambda_min, 1e-12)
        geom_mean = math.sqrt(max(ratio, 1.0))
        self.l2c2_eta = float(os.environ.get("L2C2_ETA", str(max(1.0, (1.0 - 1.0 / geom_mean) * 60.0))))

    def update(self) -> dict[str, float]:
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise NotImplementedError("PlanAPPOL2C2v2 is feed-forward only.")
        self._project_std()

        st = self.storage
        targets = self._next_step_targets()
        if targets is not None:
            nxt, mask = targets
            valid = mask.reshape(-1) > 0.5
            with torch.no_grad():
                self.actor.recon_normalizer.update(nxt.reshape(-1, nxt.shape[-1])[valid])
            nxt_flat = nxt.flatten(0, 1)
            mask_flat = mask.flatten(0, 1)

        batch_size = st.num_envs * st.num_transitions_per_env
        mb_size = batch_size // self.num_mini_batches
        observations = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        values_all = st.values.flatten(0, 1)
        returns = st.returns.flatten(0, 1)
        old_logp = st.actions_log_prob.flatten(0, 1)
        advantages = st.advantages.flatten(0, 1)
        old_params = tuple(p.flatten(0, 1) for p in st.distribution_params)

        # 1. Compute physical trajectory transition delta_x along time steps:
        with torch.no_grad():
            x_all = self.actor.get_latent(observations)
            T_steps = st.observations.shape[0] if hasattr(st.observations, "shape") else 24
            B_envs = st.num_envs
            x_seq = x_all.view(T_steps, B_envs, -1)
            delta_x_seq = torch.zeros_like(x_seq)
            delta_x_seq[:-1] = x_seq[1:] - x_seq[:-1]
            if delta_x_seq.shape[0] > 1:
                delta_x_seq[-1] = delta_x_seq[-2]
            delta_x_all = delta_x_seq.flatten(0, 1)

        acc = {k: 0.0 for k in ("value", "surrogate", "entropy", "recon", "balance", "gate_entropy", "l2c2_loss")}
        gate_usage = None
        n_upd = 0

        # Asymmetric weighting: smooth 12 leg joints; leave 4 continuous rolling wheels unhindered
        joint_weight = torch.ones(16, device=self.device)
        joint_weight[WHEEL_COLS] = 0.05

        for _ in range(self.num_learning_epochs):
            perm = torch.randperm(self.num_mini_batches * mb_size, device=self.device)
            for i in range(self.num_mini_batches):
                idx = perm[i * mb_size:(i + 1) * mb_size]
                obs_b = observations[idx]
                adv_b = advantages[idx]
                if self.normalize_advantage_per_mini_batch:
                    with torch.no_grad():
                        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

                # Standard PPO Actor evaluation
                self.actor(obs_b, stochastic_output=True)
                logp = self.actor.get_output_log_prob(actions[idx])
                values = self.critic(obs_b)
                dist_params = self.actor.output_distribution_params
                entropy = self.actor.output_entropy

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl_mean = torch.mean(
                            self.actor.get_kl_divergence(tuple(p[idx] for p in old_params), dist_params)
                        )
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for g in self.optimizer.param_groups:
                            g["lr"] = self.learning_rate

                ratio = torch.exp(logp - torch.squeeze(old_logp[idx]))
                surr = -torch.squeeze(adv_b) * ratio
                surr_c = -torch.squeeze(adv_b) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surr, surr_c).mean()

                v_old = values_all[idx]
                ret = returns[idx]
                if self.use_clipped_value_loss:
                    v_clip = v_old + (values - v_old).clamp(-self.clip_param, self.clip_param)
                    value_loss = torch.max((values - ret).pow(2), (v_clip - ret).pow(2)).mean()
                else:
                    value_loss = (ret - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                if targets is not None and self.rec_coef > 0.0:
                    rec_loss = self.actor.reconstruction_loss(nxt_flat[idx], mask_flat[idx])
                    loss = loss + self.rec_coef * rec_loss
                    acc["recon"] += rec_loss.item()
                if hasattr(self.actor, "gate_losses"):
                    bal, gent = self.actor.gate_losses()
                    loss = loss + self.balance_coef * bal + self.gate_entropy_coef * gent
                    acc["balance"] += bal.item()
                    acc["gate_entropy"] += gent.item()
                    with torch.no_grad():
                        u = self.actor.last_gate.mean(dim=0)
                        gate_usage = u if gate_usage is None else gate_usage + u

                # ==============================================================
                # === L2C2-v2: Redesigned Locally Lipschitz Regularization ===
                # ==============================================================
                if self.l2c2_lambda_min > 0.0:
                    x_b = x_all[idx]
                    delta_b = delta_x_all[idx]

                    # 1. Probe observation along physical state transition:
                    eps = torch.empty_like(x_b).uniform_(-1.0, 1.0)
                    x_tilde = x_b + self.l2c2_sigma * delta_b * eps

                    # Compute nominal vs probe mean action via Plan A encoder & heads
                    h_orig, f_orig = self.actor.mlp.encode(x_b)
                    mu_orig, _ = self.actor.mlp.heads(h_orig, f_orig[:, -1])

                    h_pert, f_pert = self.actor.mlp.encode(x_tilde)
                    mu_pert, _ = self.actor.mlp.heads(h_pert, f_pert[:, -1])

                    # 2. Power-transformed local state space distance weight w (Eq. 6-7):
                    eps_linf = torch.max(torch.abs(eps), dim=-1).values
                    w_i = self.l2c2_lambda_min / (torch.pow(eps_linf, self.l2c2_eta) + self.l2c2_nu)

                    # 3. Extended KL Divergence l_R (Eq. 8):
                    diff_sq = ((mu_pert - mu_orig) ** 2) * joint_weight
                    l_R_i = 0.5 * torch.sum(diff_sq, dim=-1)

                    # 4. Smooth Tchebycheff Tilted Loss (Eq. 9 - LogSumExp):
                    val = w_i * l_R_i
                    T_temp = torch.mean(val).detach().clamp(min=1e-6)
                    mb_count = val.shape[0]
                    l2c2_loss = T_temp * (torch.logsumexp(val / T_temp, dim=0) - math.log(mb_count))

                    loss = loss + l2c2_loss
                    acc["l2c2_loss"] += l2c2_loss.item()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self._project_std()

                acc["value"] += value_loss.item()
                acc["surrogate"] += surrogate_loss.item()
                acc["entropy"] += entropy.mean().item()
                n_upd += 1

        out = {k: v / n_upd for k, v in acc.items()}
        if gate_usage is not None:
            for k, u in enumerate((gate_usage / n_upd).tolist()):
                out[f"gate_usage_{k}"] = u
        st.clear()
        return out

# In-memory injection
ppo_mod.PlanAPPO = PlanAPPOL2C2v2

# Enforce checkpointing every 50 iterations without touching task environment configs
_orig_load_rl = reg.load_rl_cfg
def custom_load_rl(task_id):
    cfg = _orig_load_rl(task_id)
    cfg.save_interval = 50
    return cfg
reg.load_rl_cfg = custom_load_rl

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train Vishesh 5.9m/s model with true L2C2-v2.")
    parser.add_argument("--iterations", type=int, default=400, help="Iterations (default: 400)")
    parser.add_argument("--num_envs", type=int, default=2048, help="Parallel envs (default: 2048)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Compute device (default: cuda:0)")
    parser.add_argument("--warm_start", type=str, default="submission/final_weights.pt", help="Warm start checkpoint")
    args, unknown = parser.parse_known_args()

    from scripts.mjlab.train import _parity_main

    train_args = [
        "--task", "xTerra-Mjlab-Velocity-PlanAP2E-Dhav1w",
        "--warm_start", args.warm_start,
        "--max_iterations", str(args.iterations),
        "--num_envs", str(args.num_envs),
        "--device", args.device,
        "--logger", "tensorboard",
        "--experiment_name", "mjlab/dhav1w/plan_a",
        "--run_name", "vishesh_l2c2_v2",
        "--headless",
        *unknown
    ]
    print(f"\n[INFO] Launching L2C2-v2 400-iteration training on {args.device} (save_interval=50):\n       {' '.join(train_args)}\n")
    _parity_main(train_args)

if __name__ == "__main__":
    main()
