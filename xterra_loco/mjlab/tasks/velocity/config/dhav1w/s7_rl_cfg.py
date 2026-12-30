"""S7 RL and Runner Configurations (docs/REVERSED_CURRICULA_PLAN.md).

Implements PPO and soft-MoE runner configs for S7 stages (A through F):
  * Actor: PlanANet soft-MoE (3 experts in A-E, 4 in F / joint4)
  * Critic: single-head critic (multi-critic disabled)
  * Adaptive LR with stage-specific ceilings:
      - Stages A-D: 1e-3 ceiling
      - Stage E: 5e-4 ceiling
      - Stage F: 2.5e-4 fixed schedule
  * Symmetry: driven via PlanAPPO mirror loss / data augmentation (XT_MIRROR_COEF)
  * Entropy & clip:
      - Stages A-B: clip 0.2, entropy 0.005
      - Stages C-E: clip 0.2, entropy 0.003
      - Stage F: clip 0.1, entropy 0.003
"""

from __future__ import annotations

import os
from copy import deepcopy

from mjlab.rl import RslRlOnPolicyRunnerCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.plan_a_rl_cfg import (
    dhav1w_plan_a_v3_stage_ppo_runner_cfg,
)


def _s7_base_runner_cfg(
    stage: str = "A",
    variant: str = "main",
) -> RslRlOnPolicyRunnerCfg:
    """Base runner configuration for S7 stages."""
    cfg = deepcopy(dhav1w_plan_a_v3_stage_ppo_runner_cfg())

    # Single critic (multi_critic disabled to prevent gradient cancellation)
    cfg.algorithm.multi_critic = False

    # Soft-MoE configuration:
    # joint4 variant trains 4 experts jointly from scratch across all stages.
    # main / rewards_only train 3 experts in A-E, and grow 4th in Stage F.
    default_experts = 4 if (variant in ("joint4", "rs4") or stage == "F") else 3
    cfg.actor.num_experts = int(os.environ.get("XT_NUM_EXPERTS", str(default_experts)))

    leg_std_min = float(os.environ.get("XT_LEG_STD_MIN", "0.1"))
    if leg_std_min != 0.1 and hasattr(cfg.actor, "distribution_cfg"):
        leg_wheel = lambda leg, wheel: [leg, leg, leg, wheel] * 4
        cfg.actor.distribution_cfg["std_min"] = leg_wheel(leg_std_min, 0.1)

    if cfg.actor.num_experts > 3:
        cfg.algorithm.balance_coef = 0.002
        cfg.algorithm.gate_entropy_coef = 0.0
    else:
        cfg.algorithm.balance_coef = 0.01
        cfg.algorithm.gate_entropy_coef = 0.001

    # Save checkpoints every 100 iterations
    cfg.save_interval = 100
    cfg.experiment_name = f"mjlab/dhav1w/s7_stage_{stage}"

    # Stage-specific hyperparameters
    if stage in ("A", "B"):
        # rs Stage A starts from scratch and uses the same settings: pilot A6 (A5 + these) reached
        # rel_err 0.56 at it 150 where A5 was still at 0.93.
        if variant == "p1" or (stage == "A" and variant in ("rs", "rs4")) or os.environ.get("S7_RUNNER_V3", "0") == "1":
            # P1 diagnostic: V3 from-scratch exploration settings
            cfg.algorithm.entropy_coef = 0.01
            cfg.actor.distribution_cfg = {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
                "std_range": (0.1, 4.0),
            }
        else:
            cfg.algorithm.entropy_coef = 0.005
        cfg.algorithm.clip_param = 0.2
        cfg.algorithm.learning_rate = 1.0e-3
        cfg.algorithm.schedule = "adaptive"
        cfg.algorithm.desired_kl = 0.01
        cfg.max_iterations = 2500

    elif stage in ("C", "D"):
        cfg.algorithm.clip_param = 0.2
        cfg.algorithm.entropy_coef = 0.003
        cfg.algorithm.learning_rate = 1.0e-3
        cfg.algorithm.schedule = "adaptive"
        cfg.algorithm.desired_kl = 0.01
        cfg.max_iterations = 2000

    elif stage == "E":
        # Stage E top speed: tighten LR ceiling to 5e-4
        cfg.algorithm.clip_param = 0.2
        cfg.algorithm.entropy_coef = 0.003
        cfg.algorithm.learning_rate = 5.0e-4
        cfg.algorithm.schedule = "adaptive"
        cfg.algorithm.desired_kl = 0.01
        cfg.max_iterations = 1500

    elif stage == "F":
        # Stage F lock-and-grow: conservative fine-tune with 4 experts
        cfg.algorithm.clip_param = 0.1
        cfg.algorithm.entropy_coef = 0.003
        cfg.algorithm.gate_entropy_coef = 0.0
        cfg.algorithm.balance_coef = 0.0
        cfg.algorithm.learning_rate = 2.5e-4
        cfg.algorithm.schedule = "fixed"
        cfg.max_iterations = 1500

    return cfg


def dhav1w_s7_ppo_runner_cfg(stage: str = "A", variant: str = "main") -> RslRlOnPolicyRunnerCfg:
    """Runner config factory for S7 stages A through F."""
    return _s7_base_runner_cfg(stage=stage, variant=variant)
