"""Runner cfg for Plan A: encoder + soft-MoE actor, SWAQ reconstruction, MLP critic.

The extra dataclass fields flow through ``dataclasses.asdict`` into rsl_rl's
``construct_algorithm`` as kwargs of the model/algorithm classes, and are dumped
to ``params/agent.yaml`` -- which is what the evaluator reads to rebuild the
actor (PLAN_A.md 3.4).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS

from .plan_a_env_cfg import STEPS_PER_ITER
from .rl_cfg import _PPO_CFG


@dataclass
class PlanAActorCfg(RslRlModelCfg):
    class_name: str = "xterra_loco.mjlab.rl.plan_a_model:PlanAActorModel"
    hidden_dims: tuple[int, ...] = (256, 128)  # per expert
    activation: str = "elu"
    obs_normalization: bool = True
    term_dims: tuple[int, ...] = DHAV1W_TERM_DIMS
    encoder_type: str = field(default_factory=lambda: os.environ.get("XT_ENCODER_TYPE", "fd_mlp"))  # "fd_mlp" (default) | "mlp" | "gru"
    encoder_hidden_dims: tuple[int, ...] = (512, 256)
    latent_dim: int = 64
    gru_hidden_dim: int = 128
    num_experts: int = field(default_factory=lambda: int(os.environ.get("XT_NUM_EXPERTS", "3")))
    gate_hidden_dims: tuple[int, ...] = (64, 32)
    recon_group: str = "recon"
    decoder_hidden_dims: tuple[int, ...] = (128, 128)
    # Extra experts & estimator flags (Branch C2 / D)
    has_estimator: bool = field(default_factory=lambda: os.environ.get("XT_HAS_ESTIMATOR", "0") == "1")
    estimator_hidden_dims: tuple[int, ...] = (128, 64)
    estimator_dim: int = 16
    has_terrain_expert: bool = field(default_factory=lambda: os.environ.get("XT_HAS_TERRAIN_EXPERT", "0") == "1")
    terrain_expert_hidden_dims: tuple[int, ...] = (256, 128)
    has_recovery_expert: bool = field(default_factory=lambda: os.environ.get("XT_HAS_RECOVERY_EXPERT", "0") == "1")
    recovery_expert_hidden_dims: tuple[int, ...] = (256, 128)
    # 2-pole Butterworth low-pass inside the network (rl/action_filter.py); 0 = off. Recorded in agent.yaml, read by
    # the exporter and sim2sim.
    action_filter_hz: float = field(default_factory=lambda: float(os.environ.get("XT_ACTION_FILTER_HZ", "0")))
    action_filter_dt: float = 0.02
    # soft clip inside the network: margin as a fraction of each clipped joint's range (0 = off); bounds come from
    # the run's deploy.yaml clips (rl/action_filter.py soft_bounds_from_deploy)
    action_soft_clip: float = field(default_factory=lambda: float(os.environ.get("XT_ACTION_SOFT_CLIP", "0")))
    # adaptive command scheduling inside the policy (action_filter.apply_cmd_window); recorded in agent.yaml
    cmd_window: float = field(default_factory=lambda: _cmd_window())
    # the window never closes below this speed: commands up to it pass untouched (user 2026-11-29); recorded in agent.yaml
    cmd_window_free: float = field(default_factory=lambda: float(os.environ.get("XT_CMD_WINDOW_FREE", "2.0") or 2.0))
    # v14 braking mirror: command >= estimated speed - this while moving (0 = off); recorded in agent.yaml
    cmd_window_brake: float = field(default_factory=lambda: float(os.environ.get("XT_CMD_WINDOW_BRAKE", "0") or 0.0))



def _cmd_window() -> float:
    """ACS window for TRAINING. XT_CMD_WINDOW (set per stage by the chain script) unless the repo-level switch file ACS_TRAIN
    exists: its first number then applies to every stage but v3 (the estimator is still untrained there; a window it cannot
    open stalls the robot, V8 16). ACS_TRAIN is read when train.py starts, so a running chain picks it up at its next stage.
    "0" in it = ACS off for training only (the evals force it on via XT_CMD_WINDOW_OVERRIDE either way)."""
    import sys
    from pathlib import Path
    w = float(os.environ.get("XT_CMD_WINDOW", "0") or 0)
    f = Path(os.environ.get("REPO") or Path(__file__).resolve().parents[6]) / "ACS_TRAIN"
    if f.is_file() and not any("PlanAVCv3" in a for a in sys.argv):
        txt = f.read_text().split()
        if txt:
            w = float(txt[0])
            if not os.environ.get("_XT_ACS_LOGGED"):
                os.environ["_XT_ACS_LOGGED"] = "1"
                print(f"[acs] {f}: training command window {w:g} m/s (XT_CMD_WINDOW was {os.environ.get('XT_CMD_WINDOW', '0')})")
    return w


@dataclass
class PlanAPpoCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.plan_a_ppo:PlanAPPO"
    rec_coef: float = 1.0
    balance_coef: float = 0.01
    gate_entropy_coef: float = 0.001
    recon_group: str = "recon"
    multi_critic: bool = field(default_factory=lambda: os.environ.get("XT_MULTI_CRITIC", "0") == "1")



def _critic_groups() -> tuple[str, ...]:
    """v5 (XT_V5_PRIV2=1, docs/V5_PLAN.md 10): the extra privileged group goes AFTER recon, so a warm start from a
    1186-input critic keeps every old column aligned (runner._adapt_module copies the leading slice; XT_WARM_ZERO_NEW=1
    zeroes the 9 new columns)."""
    g = ("critic", "recon", "critic_v5") if os.environ.get("XT_V5_PRIV2", "0") == "1" else ("critic", "recon")
    # v6 rev 2 (docs/V5_ISSUES.md 3h PA11 / N21): reward-internal states, appended last (v5_env_cfg.v6_critic_on)
    if (os.environ.get("XT_V5", "0") == "1" and os.environ.get("XT_V6", "1") == "1"
            and os.environ.get("XT_V6_CRITIC", "1") != "0"):
        g = g + ("critic_v6",)
    if os.environ.get("XT_CRITIC_DERATE", "0") == "1":   # 48-D (hw.derate_state), appended after recon/critic_v5
        g = g + ("critic_derate",)
    if os.environ.get("XT_BAL_CRITIC", "0") == "1" and os.environ.get("XT_BAL_MODE", "swaq") == "critic":   # 8-D, last
        g = g + ("critic_bal",)
    return g

def dhav1w_plan_a_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    base = {k: getattr(_PPO_CFG, k) for k in _PPO_CFG.__dataclass_fields__ if k != "class_name"}
    base["num_mini_batches"] = 4
    return RslRlOnPolicyRunnerCfg(
        actor=PlanAActorCfg(
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
                # IRRL: trainable sigma with lower bound 0.1; the 4.0 cap is the
                # wheel free-entropy guard from rl_cfg.py.
                "std_range": (0.1, 4.0),
            },
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=PlanAPpoCfg(**base),
        obs_groups={"actor": ("actor",), "critic": _critic_groups()},
        experiment_name="mjlab/dhav1w/plan_a",
        logger=os.environ.get("XT_LOGGER", "tensorboard"),
        save_interval=int(os.environ.get("XT_SAVE_INTERVAL", "200") or 200),   # v13: 50 so every gait flip can be dash-checked
        num_steps_per_env=STEPS_PER_ITER,
        max_iterations=6000,
        clip_actions=100.0,
    )


def dhav1w_plan_a_v3_stage_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """v3 stages III/IV: per-dim std caps (legs 1.0, wheels 0.6), projected after every
    optimizer step, entropy 0.01 -> 0.005. v3's wheel std grew 0.36 -> 2.18 (PLAN_A.md 5.1)."""
    cfg = dhav1w_plan_a_ppo_runner_cfg()
    leg_wheel = lambda leg, wheel: [leg, leg, leg, wheel] * 4  # noqa: E731
    cfg.actor.distribution_cfg = {
        "class_name": "xterra_loco.mjlab.rl.plan_a_model:ClampedGaussianDistribution",
        "init_std": leg_wheel(0.8, 0.5),
        "std_min": 0.1,
        "std_max": leg_wheel(1.0, 0.6),
    }
    # v5 (docs/V5_PLAN.md 1 #14): XT_STD_MIN_LEG raises the leg std floor (v4's action std fell 0.68 -> 0.48 and the
    # stride was hard to re-enter once left). Unset = 0.1 as before.
    import os as _os
    # v8: cap on the leg exploration std (v7 P2C doubled it, 0.58 -> 1.00, with nothing pricing the noise)
    _cap = _os.environ.get("XT_STD_MAX_LEG", "").strip()
    if _cap:
        cfg.actor.distribution_cfg["std_max"] = leg_wheel(float(_cap), 0.6)
    _floor = _os.environ.get("XT_STD_MIN_LEG", "").strip()
    if _floor:
        cfg.actor.distribution_cfg["std_min"] = leg_wheel(float(_floor), 0.1)
    cfg.algorithm.entropy_coef = 0.005
    cfg.max_iterations = 3000
    return cfg


def dhav1w_plan_a_p2d_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """P2-D runner cfg: Aligned directly with model_200 proven sprint-530 hyperparams.
    - Learning rate 2.5e-4 with fixed schedule (prevents KL collapse/drift)
    - Tight clip_param 0.1
    - Lower entropy_coef 0.003
    - SWAQ latent reconstruction retained (rec_coef=1.0)
    - Frequent checkpoints: save_interval 25, max_iterations 500
    """
    cfg = dhav1w_plan_a_v3_stage_ppo_runner_cfg()
    cfg.algorithm.learning_rate = 2.5e-4
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.desired_kl = 0.005
    cfg.algorithm.clip_param = 0.1
    cfg.algorithm.entropy_coef = 0.003
    cfg.algorithm.rec_coef = 1.0
    cfg.save_interval = 25
    cfg.max_iterations = 500
    cfg.experiment_name = "mjlab/dhav1w/plan_a_p2d"
    return cfg


def dhav1w_plan_a_p2f_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """P2-F Stage 1 & 2 fine-tune PPO runner config:
    - Conservative learning rate 2.5e-4 with fixed schedule (no adaptive spikes)
    - Small clip_param 0.1 to prevent policy drift
    - Lower entropy_coef 0.003
    - SWAQ reconstruction retained (rec_coef=1.0)
    - Frequent checkpoints: save_interval 25, max_iterations 500
    """
    cfg = dhav1w_plan_a_v3_stage_ppo_runner_cfg()
    cfg.algorithm.learning_rate = 2.5e-4
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.desired_kl = 0.005
    cfg.algorithm.clip_param = 0.1
    cfg.algorithm.entropy_coef = 0.003
    cfg.algorithm.rec_coef = 1.0
    cfg.save_interval = 25
    cfg.max_iterations = 500
    return cfg


def dhav1w_plan_a_p2f_speed_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """P2-F-Speed Option B fine-tune PPO runner config:
    - Warm-start learning rate 2.0e-4 (fixed schedule)
    - Small clip_param 0.1 to avoid breaking 7/7 obstacle stability
    - Save interval 25, max_iterations 250
    """
    cfg = dhav1w_plan_a_p2f_ppo_runner_cfg()
    cfg.algorithm.learning_rate = 2.0e-4
    cfg.save_interval = 25
    cfg.max_iterations = 250
    return cfg


def dhav1w_plan_a_scratch6m_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """From-scratch PPO runner config:
    - Default fd_mlp encoder with H=10
    - Clamped distribution (legs 1.0, wheels 0.6) to prevent wheel entropy explosion
    - rec_coef=0.5 (SWAQ stays anchored without dominating value loss)
    - lr=5e-4 adaptive schedule (desired_kl=0.01)
    - save_interval=50, max_iterations=4000
    """
    cfg = dhav1w_plan_a_v3_stage_ppo_runner_cfg()
    cfg.algorithm.learning_rate = 5.0e-4
    cfg.algorithm.schedule = "adaptive"
    cfg.algorithm.desired_kl = 0.01
    cfg.algorithm.rec_coef = 0.5
    cfg.save_interval = 50
    cfg.max_iterations = 4000
    cfg.experiment_name = "mjlab/dhav1w/plan_a_scratch6m"
    return cfg




def dhav1w_plan_a_s6_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Long scratch runs (S6 / S6Old): scratch6m PPO settings, checkpoints every 250 iterations
    (each FD-MLP checkpoint is large; 20000 iterations = 80 files), 20000 iteration budget."""
    cfg = dhav1w_plan_a_scratch6m_ppo_runner_cfg()
    cfg.save_interval = 250
    cfg.max_iterations = 20000
    cfg.experiment_name = "mjlab/dhav1w/plan_a_s6"
    return cfg



# ======================================================================
# Scratch-6 runners (docs/SCRATCH_6MS_PLAN.md). Expert count and critic structure are read from
# the environment AT IMPORT (scripts/train_scratch6.sh exports them before train.py starts), so
# one task id serves every run: XT_NUM_EXPERTS (3 / 4 / 5), XT_MULTI_CRITIC (0 / 1).
# Stage 1 keeps the chain's own PPO settings (v3: the Plan A cfg; later stages: the v3-stage cfg)
# with the adaptive-LR ceiling lowered via XT_LR_MAX (P2E / p2fl / p2g peaked mid-run, then degraded).
# ======================================================================
def _s6_arch(cfg: RslRlOnPolicyRunnerCfg) -> RslRlOnPolicyRunnerCfg:
    cfg.actor.num_experts = int(os.environ.get("XT_NUM_EXPERTS", "3"))
    cfg.algorithm.multi_critic = os.environ.get("XT_MULTI_CRITIC", "0") == "1"
    # 4 experts from scratch: weak balance, no gate entropy (it merges near-identical experts)
    if cfg.actor.num_experts > 3:
        cfg.algorithm.balance_coef = 0.002
        cfg.algorithm.gate_entropy_coef = 0.0
    return cfg


def dhav1w_plan_a_s6_stage1_ppo_runner_cfg(stage: str) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_plan_a_ppo_runner_cfg() if stage == "v3" else dhav1w_plan_a_v3_stage_ppo_runner_cfg()
    cfg.save_interval = 100
    return _s6_arch(cfg)


def dhav1w_plan_a_s6_stage2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Lock-and-grow: conservative fine-tune (LR 2.5e-4 fixed, clip 0.1, entropy 0.003); the
    locking itself (XT_TRAINABLE), growth (XT_CLONE_EXTRA_FROM), anchor and routing are env flags."""
    cfg = dhav1w_plan_a_v3_stage_ppo_runner_cfg()
    cfg.algorithm.learning_rate = 2.5e-4
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.clip_param = 0.1
    cfg.algorithm.entropy_coef = 0.003
    cfg.algorithm.gate_entropy_coef = 0.0
    cfg.algorithm.balance_coef = 0.0
    cfg.save_interval = 50
    cfg.max_iterations = 2500
    return _s6_arch(cfg)
