"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

import os

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)

from .plan_a_env_cfg import (
    dhav1w_plan_a_env_cfg,
    dhav1w_plan_a_v3_env_cfg,
    dhav1w_plan_a_v3_stage_env_cfg,
    dhav1w_plan_a_v3_stride_env_cfg,
    dhav1w_plan_a_p2a_env_cfg,
    dhav1w_plan_a_p2s_env_cfg,
    dhav1w_plan_a_p2_merged_env_cfg,
    dhav1w_plan_a_p2c_env_cfg,
    dhav1w_plan_a_p2c_nobb_env_cfg,
    dhav1w_plan_a_p2c_smooth_env_cfg,
    dhav1w_plan_a_p2d_env_cfg,
    dhav1w_plan_a_p2d_arm2_env_cfg,
    dhav1w_plan_a_p2e_env_cfg,
    dhav1w_plan_a_p2f1_env_cfg,
    dhav1w_plan_a_p2f1_cap5_env_cfg,
    dhav1w_plan_a_p2f2_env_cfg,
    dhav1w_plan_a_p2f_speed_env_cfg,
    dhav1w_plan_a_stage1_aligned_env_cfg,
    dhav1w_plan_a_stage2_champion_env_cfg,
    dhav1w_plan_a_scratch6m_env_cfg,
    V3_STAGES,
)
from .plan_a_rl_cfg import (
    dhav1w_plan_a_ppo_runner_cfg,
    dhav1w_plan_a_v3_stage_ppo_runner_cfg,
    dhav1w_plan_a_p2d_ppo_runner_cfg,
    dhav1w_plan_a_p2f_ppo_runner_cfg,
    dhav1w_plan_a_p2f_speed_ppo_runner_cfg,
    dhav1w_plan_a_scratch6m_ppo_runner_cfg,
    dhav1w_plan_a_s6_ppo_runner_cfg,
    dhav1w_plan_a_s6_stage1_ppo_runner_cfg,
    dhav1w_plan_a_s6_stage2_ppo_runner_cfg,
)
from .rl_cfg import Dhav1wNanGuardRunner
from .apex_p2_env_cfg import (
    dhav1w_plan_a_p2e_env_cfg as vp2e_env_cfg,
    dhav1w_plan_a_p2f_env_cfg as vp2f_env_cfg,
    dhav1w_plan_a_p2g_env_cfg as vp2g_env_cfg,
    dhav1w_plan_a_p2f_smooth_env_cfg as vp2fs_env_cfg,
    dhav1w_plan_a_p2f_smooth_only_env_cfg as vp2fso_env_cfg,
    dhav1w_plan_a_p2f_limits_env_cfg as vp2fl_env_cfg,
    dhav1w_plan_a_p2d_ours_env_cfg as vp2dours_env_cfg,
    dhav1w_plan_a_p2d_mid_env_cfg as vp2dmid_env_cfg,
    dhav1w_plan_a_s6_env_cfg as vs6_env_cfg,
    dhav1w_plan_a_s6old_env_cfg as vs6old_env_cfg,
    dhav1w_plan_a_branch_a_env_cfg as vbranch_a_env_cfg,
    dhav1w_plan_a_branch_a_dtau_env_cfg as vbranch_a_dtau_env_cfg,
    dhav1w_plan_a_branch_b_env_cfg as vbranch_b_env_cfg,
    dhav1w_plan_a_branch_c_env_cfg as vbranch_c_env_cfg,
    dhav1w_plan_a_branch_c2_env_cfg as vbranch_c2_env_cfg,
    dhav1w_plan_a_wave1_env_cfg as vwave1_env_cfg,
    dhav1w_plan_a_wave2_env_cfg as vwave2_env_cfg,
    dhav1w_plan_a_wave3_env_cfg as vwave3_env_cfg,
    dhav1w_plan_a_wave4_env_cfg as vwave4_env_cfg,
    dhav1w_plan_a_wave5_env_cfg as vwave5_env_cfg,
    dhav1w_plan_a_branch_d1_env_cfg as vbranch_d1_env_cfg,
    dhav1w_plan_a_branch_d2_env_cfg as vbranch_d2_env_cfg,
)
from . import apex_p2_env_cfg as _vp2

# Plan A (PLAN_A.md): encoder + soft-MoE actor, SWAQ reconstruction, IRRL schedule.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanA-Dhav1w",
    env_cfg=dhav1w_plan_a_env_cfg(),
    play_env_cfg=dhav1w_plan_a_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Plan A v3 (PLAN_A.md section 4): trot-roll above 3.0 m/s, cap 4.5 m/s.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAv3-Dhav1w",
    env_cfg=dhav1w_plan_a_v3_env_cfg(),
    play_env_cfg=dhav1w_plan_a_v3_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Plan A v3 continuation (PLAN_A.md 5.2, RUNS.md): stages III and IV, warm-started from v3 model_1200.
for _stage in V3_STAGES:
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-PlanAv3S{_stage}-Dhav1w",
        env_cfg=dhav1w_plan_a_v3_stage_env_cfg(_stage),
        play_env_cfg=dhav1w_plan_a_v3_stage_env_cfg(_stage, play=True),
        rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
        runner_cls=Dhav1wNanGuardRunner,
    )

# Stage III + straight-driving fix (RUNS.md S3-straight), warm-started from S3 model_1999.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAv3S3Straight-Dhav1w",
    env_cfg=dhav1w_plan_a_v3_stage_env_cfg("3", straight=True),
    play_env_cfg=dhav1w_plan_a_v3_stage_env_cfg("3", play=True, straight=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# v3-Stride (RUNS.md): stride-roll reference on flat/field terrain, warm-started from S3 model_1999.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAv3Stride-Dhav1w",
    env_cfg=dhav1w_plan_a_v3_stride_env_cfg(),
    play_env_cfg=dhav1w_plan_a_v3_stride_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 stage A (RUNS.md P2-A): controls (pose, yaw in place, lateral, overshoot) on the
# stride policy; warm start from v3-Stride run 2 model_1200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2A-Dhav1w",
    env_cfg=dhav1w_plan_a_p2a_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2a_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 stride-more experiment (RUNS.md P2-S): progress-gated, band-boosted mimic.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2S-Dhav1w",
    env_cfg=dhav1w_plan_a_p2s_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2s_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 merged (RUNS.md P2-B): P2-A controls + P2-S stride-more mimic.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2B-Dhav1w",
    env_cfg=dhav1w_plan_a_p2_merged_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2_merged_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 stage C (RUNS.md P2-C): obstacles, variable friction, 250 N pushes at stride speeds;
# warm-started from P2-B model_1400.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2C-Dhav1w",
    env_cfg=dhav1w_plan_a_p2c_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2c_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Ablation B: P2-C with mimic band_boost 0 (see plan_a_env_cfg.py).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2CNoBB-Dhav1w",
    env_cfg=dhav1w_plan_a_p2c_nobb_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2c_nobb_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Ablation C: P2-C NoBB + Smoothness (-0.20 ungated) + Clamped Joint Acc
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2CSmooth-Dhav1w",
    env_cfg=dhav1w_plan_a_p2c_smooth_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2c_smooth_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_v3_stage_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Ablation D: P2-C NoBB + NoRecon (rec_coef=0.0)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2CNoRecon-Dhav1w",
    env_cfg=dhav1w_plan_a_p2c_nobb_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2c_nobb_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2d_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage D: Fast Warm-Start Champion (>5.5 m/s, Fixed 5.6 Cap)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2D-Dhav1w",
    env_cfg=dhav1w_plan_a_p2d_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2d_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2d_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage D Arm 2: Expanded beta=0.46, freq=2.45, s_max=0.42, shallow lift=0.018m
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2D-Arm2-Dhav1w",
    env_cfg=dhav1w_plan_a_p2d_arm2_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2d_arm2_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2d_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage E: P2-D + stuck-state terms + hard-payload oversampling
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2E-Dhav1w",
    env_cfg=dhav1w_plan_a_p2e_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2e_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2d_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage F1 (Stage 1): Smoothness fine-tune from final.pt (Fixed cap 4.7)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2F1-Dhav1w",
    env_cfg=dhav1w_plan_a_p2f1_env_cfg(ramp_penalties=False),
    play_env_cfg=dhav1w_plan_a_p2f1_env_cfg(play=True, ramp_penalties=False),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage F1-Cap5: Comparison arm with fixed cap at 5.0
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2F1Cap5-Dhav1w",
    env_cfg=dhav1w_plan_a_p2f1_cap5_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2f1_cap5_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage F1a (Stage 1a Ramp): Mild smoothness penalties (-0.10 / -0.15)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2F1a-Dhav1w",
    env_cfg=dhav1w_plan_a_p2f1_env_cfg(ramp_penalties=True),
    play_env_cfg=dhav1w_plan_a_p2f1_env_cfg(play=True, ramp_penalties=True),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage F2 (Stage 2): Targeted Stuck Fix from best P2-F1 checkpoint
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2F2-Dhav1w",
    env_cfg=dhav1w_plan_a_p2f2_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2f2_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage F-Speed (Option B): Kinematic Stride Expansion (>5.0 m/s)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2FSpeed-Dhav1w",
    env_cfg=dhav1w_plan_a_p2f_speed_env_cfg(),
    play_env_cfg=dhav1w_plan_a_p2f_speed_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2f_speed_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage 1 Aligned: Reference aligned to 5.10 m/s, Cap 5.15 m/s, mimic_final 0.25, penalties intact
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2F-Stage1-Aligned-Dhav1w",
    env_cfg=dhav1w_plan_a_stage1_aligned_env_cfg(),
    play_env_cfg=dhav1w_plan_a_stage1_aligned_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# Pipeline 2 Stage 2 Champion: Limb-lift anti-stall, speed plateau 5.30 m/s, transient acceleration grace
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAP2-Stage2-Champion-Dhav1w",
    env_cfg=dhav1w_plan_a_stage2_champion_env_cfg(),
    play_env_cfg=dhav1w_plan_a_stage2_champion_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# From-scratch training targeting 6.0 m/s (Cap 6.0, v_sat = 6.12 m/s, protected flat sprint lane)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAScratch6M-Dhav1w",
    env_cfg=dhav1w_plan_a_scratch6m_env_cfg(),
    play_env_cfg=dhav1w_plan_a_scratch6m_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_scratch6m_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


# Apex P2-E recipe (verbatim, apex_p2_env_cfg.py) and our P2-F continuation from its
# model_5000 (saved_checkpoints/apex_p2e_m5000). Warm start needs XT_ENCODER_TYPE=mlp.
for _tid, _fn in (("xTerra-Mjlab-Velocity-PlanAVP2E-Dhav1w", vp2e_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVP2F-Dhav1w", vp2f_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVP2G-Dhav1w", vp2g_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVP2FSmooth-Dhav1w", vp2fs_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVP2FSmoothOnly-Dhav1w", vp2fso_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVP2FLimits-Dhav1w", vp2fl_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVCP2DOurs-Dhav1w", vp2dours_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAVCP2DMid-Dhav1w", vp2dmid_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchA-Dhav1w", vbranch_a_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchADtau-Dhav1w", vbranch_a_dtau_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchB-Dhav1w", vbranch_b_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchC-Dhav1w", vbranch_c_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchC2-Dhav1w", vbranch_c2_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAWave1Branch-Dhav1w", vwave1_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAWave2Branch-Dhav1w", vwave2_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAWave3Branch-Dhav1w", vwave3_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAWave4Branch-Dhav1w", vwave4_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanAWave5Branch-Dhav1w", vwave5_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchD1-Dhav1w", vbranch_d1_env_cfg),
                  ("xTerra-Mjlab-Velocity-PlanABranchD2-Dhav1w", vbranch_d2_env_cfg)):
    if "Branch" not in _tid:
        # chain / P2E stages: hardware overrides by env var (XT_HW_*), a no-op when none is set
        _st = {"xTerra-Mjlab-Velocity-PlanAVCP2DMid-Dhav1w": "P2DMid", "xTerra-Mjlab-Velocity-PlanAVP2E-Dhav1w": "P2E"}.get(_tid)
        _fn = (lambda f, st: lambda play=False: _vp2.hw_overrides(f(play=play), play=play, v4_stage=st))(_fn, _st)
    register_mjlab_task(
        task_id=_tid,
        env_cfg=_fn(),
        play_env_cfg=_fn(play=True),
        # Branch tasks fine-tune a converged policy: conservative runner (lr 2.5e-4 fixed, clip 0.1,
        # entropy 0.003). The default stage cfg (lr 1e-3 adaptive up to 1e-2, clip 0.2) is what
        # p2e / p2fl trained with, and both peaked mid-run then degraded.
        # XT_V13_LR_FIXED=1: P2DMid only, the conservative fine-tune runner (lr 2.5e-4 fixed, clip 0.1) instead of the adaptive 1e-3 stage runner
        rl_cfg=(dhav1w_plan_a_p2f_ppo_runner_cfg()
                if ("Branch" in _tid or (_st == "P2DMid" and os.environ.get("XT_V13_LR_FIXED", "0") == "1"))
                else dhav1w_plan_a_v3_stage_ppo_runner_cfg()),
        runner_cls=Dhav1wNanGuardRunner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAVS6-Dhav1w",
    env_cfg=vs6_env_cfg(),
    play_env_cfg=vs6_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_s6_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-PlanAVS6Old-Dhav1w",
    env_cfg=vs6old_env_cfg(),
    play_env_cfg=vs6old_env_cfg(play=True),
    rl_cfg=dhav1w_plan_a_s6_ppo_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)


# Apex FULL stage chain with rewards verbatim, run with the encoder swapped (fd_mlp, H=10):
#   export XT_ENCODER_TYPE=fd_mlp XT_ACTOR_HISTORY=10   (every stage; warm starts chain strictly)
#   v3 (scratch, take model_1200) -> S3 -> Stride -> P2S -> P2B -> P2C -> P2D -> PlanAVP2E
_VC = (("v3", _vp2.dhav1w_plan_a_v3_env_cfg, dhav1w_plan_a_ppo_runner_cfg),
       ("S3", lambda play=False: _vp2.dhav1w_plan_a_v3_stage_env_cfg("3", play=play), dhav1w_plan_a_v3_stage_ppo_runner_cfg),
       ("Stride", _vp2.dhav1w_plan_a_v3_stride_env_cfg, dhav1w_plan_a_v3_stage_ppo_runner_cfg),
       ("P2S", _vp2.dhav1w_plan_a_p2s_env_cfg, dhav1w_plan_a_v3_stage_ppo_runner_cfg),
       ("P2B", _vp2.dhav1w_plan_a_p2_merged_env_cfg, dhav1w_plan_a_v3_stage_ppo_runner_cfg),
       ("P2C", _vp2.dhav1w_plan_a_p2c_env_cfg, dhav1w_plan_a_v3_stage_ppo_runner_cfg),
       ("P2D", _vp2.dhav1w_plan_a_p2d_env_cfg, dhav1w_plan_a_v3_stage_ppo_runner_cfg))
for _n, _fn, _rl in _VC:
    _fn = (lambda f, st: lambda play=False: _vp2.hw_overrides(f(play=play), play=play, v4_stage=st))(_fn, _n)  # XT_HW_*
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-PlanAVC{_n}-Dhav1w",
        env_cfg=_fn(),
        play_env_cfg=_fn(play=True),
        rl_cfg=_rl(),
        runner_cls=Dhav1wNanGuardRunner,
    )


# ======================================================================
# Scratch-6 (docs/SCRATCH_6MS_PLAN.md): one task per (variant, stage). Expert count and critic
# structure come from XT_NUM_EXPERTS / XT_MULTI_CRITIC (scripts/train_scratch6.sh).
#   xTerra-Mjlab-Velocity-S6-<variant>-<stage>-Dhav1w   variant in base | hound | flick | hard
#   xTerra-Mjlab-Velocity-S6-<variant>-Stage2-Dhav1w    lock-and-grow hard-terrain stage
# ======================================================================
for _v in _vp2.S6_VARIANTS:
    for _s in _vp2.S6_STAGES:
        register_mjlab_task(
            task_id=f"xTerra-Mjlab-Velocity-S6-{_v}-{_s}-Dhav1w",
            env_cfg=_vp2.dhav1w_plan_a_s6_stage1_env_cfg(_s, variant=_v),
            play_env_cfg=_vp2.dhav1w_plan_a_s6_stage1_env_cfg(_s, variant=_v, play=True),
            rl_cfg=dhav1w_plan_a_s6_stage1_ppo_runner_cfg(_s),
            runner_cls=Dhav1wNanGuardRunner,
        )
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-S6-{_v}-Stage2-Dhav1w",
        env_cfg=_vp2.dhav1w_plan_a_s6_stage2_env_cfg(variant=_v),
        play_env_cfg=_vp2.dhav1w_plan_a_s6_stage2_env_cfg(variant=_v, play=True),
        rl_cfg=dhav1w_plan_a_s6_stage2_ppo_runner_cfg(),
        runner_cls=Dhav1wNanGuardRunner,
    )


# ======================================================================
# S7: Reversed Curricula Pipeline (docs/REVERSED_CURRICULA_PLAN.md)
# Tasks: xTerra-Mjlab-Velocity-S7-<variant>-<stage>-Dhav1w
#   variants: main | rewards_only | joint4
#   stages:   A | B | C | D | E | F
# ======================================================================
from .s7_env_cfg import dhav1w_s7_env_cfg, S7_STAGES, S7_VARIANTS
from .s7_rl_cfg import dhav1w_s7_ppo_runner_cfg

for _v in S7_VARIANTS:
    for _s in S7_STAGES:
        register_mjlab_task(
            task_id=f"xTerra-Mjlab-Velocity-S7-{_v}-{_s}-Dhav1w",
            env_cfg=dhav1w_s7_env_cfg(stage=_s, variant=_v),
            play_env_cfg=dhav1w_s7_env_cfg(stage=_s, variant=_v, play=True),
            rl_cfg=dhav1w_s7_ppo_runner_cfg(stage=_s, variant=_v),
            runner_cls=Dhav1wNanGuardRunner,
        )



# ======================================================================
# v3 (docs/PLAN_V3_EXECUTION.md): hardware-first pipeline. Privileged teacher, PPO + Constraints-as-Terminations.
# ======================================================================
from .v3_env_cfg import dhav1w_v3_teacher_env_cfg, dhav1w_v3_teacher_runner_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-V3Teacher-Dhav1w",
    env_cfg=dhav1w_v3_teacher_env_cfg(),
    play_env_cfg=dhav1w_v3_teacher_env_cfg(play=True),
    rl_cfg=dhav1w_v3_teacher_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

from .v3_env_cfg import dhav1w_v3_student_env_cfg, dhav1w_v3_student_runner_cfg
from xterra_loco.mjlab.rl.v3_distill import V3DistillRunner

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-V3Student-Dhav1w",
    env_cfg=dhav1w_v3_student_env_cfg(),
    play_env_cfg=dhav1w_v3_student_env_cfg(play=True),
    rl_cfg=dhav1w_v3_student_runner_cfg(),
    runner_cls=V3DistillRunner,
)

from .v3_variants import dhav1w_v3_teacher_flat_env_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-V3TeacherFlat-Dhav1w",
    env_cfg=dhav1w_v3_teacher_flat_env_cfg(),
    play_env_cfg=dhav1w_v3_teacher_flat_env_cfg(play=True),
    rl_cfg=dhav1w_v3_teacher_runner_cfg(),
    runner_cls=Dhav1wNanGuardRunner,
)

# v3 phased curriculum (mdp/v3_phases.py, config/dhav1w/v3_phased_env_cfg.py)
from .v3_phased_env_cfg import dhav1w_v3_phased_env_cfg, dhav1w_v3_phased_runner_cfg

for _tid, _kw in (("V3Phased", {"start_phase": "R"}),
                  ("V3PhasedS", {"start_phase": "S"}),
                  ("V3PhasedS5ms", {"start_phase": "S", "physics_5ms": True}),
                  ("V3PhasedT", {"start_phase": "T", "terrain": "full"}),
                  # warm start straight into the push phase (adaptive ceiling = measured speed + 0.6)
                  ("V3PhasedP", {"start_phase": "P"}),
                  ("V3PhasedP5ms", {"start_phase": "P", "physics_5ms": True})):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-{_tid}-Dhav1w",
        env_cfg=dhav1w_v3_phased_env_cfg(**_kw),
        play_env_cfg=dhav1w_v3_phased_env_cfg(play=True, **_kw),
        rl_cfg=dhav1w_v3_phased_runner_cfg(),
        runner_cls=Dhav1wNanGuardRunner,
    )


# ======================================================================
# v4 "P2F robust" fix stage (docs/V4_P2F_ROBUST.md): warm start from chain E's eval-cluster P2DMid model_1999.
# Fine-tune runner: lr 2.5e-4 FIXED (not adaptive-KL, APPROACH_V3 E7), clip 0.1, entropy 0.003, save every 25.
# Needs the chain's P2E-stage XT_HW_* environment: launch with scripts/v4/train_p2f_robust.sh.
# ======================================================================
from .v4_env_cfg import VARIANTS as _V4_VARIANTS, dhav1w_v4_p2f_robust_env_cfg

# xTerra-Mjlab-Velocity-V4P2F-<Variant>-Dhav1w for every gait variant (base / stroke / roll / robust); the original id is
# kept as an alias of "base".
for _tid, _var in ([("xTerra-Mjlab-Velocity-V4P2FRobust-Dhav1w", "base")]
                   + [(f"xTerra-Mjlab-Velocity-V4P2F-{_v.capitalize()}-Dhav1w", _v) for _v in _V4_VARIANTS]):
    register_mjlab_task(
        task_id=_tid,
        env_cfg=dhav1w_v4_p2f_robust_env_cfg(variant=_var),
        play_env_cfg=dhav1w_v4_p2f_robust_env_cfg(play=True, variant=_var),
        rl_cfg=dhav1w_plan_a_p2f_ppo_runner_cfg(),
        runner_cls=Dhav1wNanGuardRunner,
    )
