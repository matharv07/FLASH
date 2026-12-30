"""PPO + SWAQ next-step reconstruction + MoE gate regularizers + Multi-Critic (Plan A / Scratch-6).

Total loss per minibatch:
    L = L_PPO(enc, gate, experts, critic)
        + rec_coef          * L_rec(enc, decoder)            # y_{t+1} from h_t
        + balance_coef      * KL(mean gate || uniform)
        + gate_entropy_coef * mean H(gate)
        + anchor_coef       * mean_{straight} |mu(s) - mu_teacher(s)|^2
        + routing_coef      * L_route(gate, privileged terrain/turn labels)
        + mirror_coef       * L_mirror(actor, mirrored_obs)

Multi-Critic (Scratch Plan v2, R2..R4):
  4 distinct reward groups:
    G1 Speed (weight 1.0)
    G2 Control (weight 1.0)
    G3 Safety (weight 1.5)
    G4 Regularisation (weight 0.7)
  Shared critic trunk with 4 value heads.
  Per-group GAE, per-group advantage normalisation, then weighted sum feeds PPO.
  Sparse safety/fall penalties are never drowned by dense speed rewards.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups

try:  # present in the installed rsl_rl; kept optional for older builds
    from rsl_rl.algorithms.ppo import resolve_rnd_config, resolve_symmetry_config
except ImportError:  # pragma: no cover
    from rsl_rl.utils import resolve_rnd_config, resolve_symmetry_config  # type: ignore

N_CRITIC_GROUPS = 4

# Reward term NAME (the key in cfg.rewards) -> critic group. Names are the ones our env cfgs
# actually use (apex_p2_env_cfg / env_cfgs / scratch6); unmapped names go to G3 and are printed
# once at start-up so a new term cannot silently land in the wrong group.
#   G0 speed | G1 control | G2 safety & motor limits | G3 regularisation & style
CRITIC_GROUPS: dict[str, int] = {
    # G0 speed
    "track_lin_vel_x": 0, "track_lin_vel_x_lin": 0, "track_avg_lin_vel_xy": 0, "directional_progress": 0,
    "off_direction": 0, "rough_progress": 0, "step_response_rise_bonus": 0, "hind_stroke": 0,
    # G1 control (velocity, heading and pose-command tracking, standing posture)
    "track_lin_vel_y": 1, "track_lin_vel_y_lin": 1, "track_ang_vel_z": 1, "track_ang_vel_z_lin": 1,
    "yaw_drift_window": 1, "heading_integral": 1, "base_height": 1, "flat_orientation": 1,
    "stand_still": 1, "no_command_motion": 1, "joint_pos_penalty": 1, "yaw_overshoot": 1,
    # G2 safety: falls, self-collision, impacts, body stability, motor limits
    "termination": 2, "self_collisions": 2, "self_proximity": 2, "self_clearance": 2,
    "lin_vel_z": 2, "ang_vel_xy": 2, "wheel_air_dwell": 2, "soft_landing": 2, "touchdown_vel": 2,
    "swing_clearance": 2, "ground_reaction_force_moving": 2, "wheel_overload": 2, "infeasible_torque": 2, "over_no_load": 2,
    # v6 (2026-11-27, docs/V5_ISSUES.md register): clearance / height floor / wheel targets are safety, the rest style
    "wheel_clearance": 2, "ride_height_floor": 2, "wheel_target_clip": 2,
    "hip_still": 3, "front_stroke_centre": 3, "long_jerk": 3, "no_stall": 0, "grounded_wheel_speed": 3,
    # G3 regularisation / style: jitter, effort, imitation, gait style
    "action_rate": 3, "smoothness": 3, "wheel_action_rate": 3, "wheel_action_smoothness": 3,
    "joint_torques": 3, "leg_torque_slew": 3, "thigh_torque_slew": 3, "cost_of_transport": 3, "joint_deviation_hip": 3,
    "wheel_contact_cycles": 3, "trot_roll_mimic": 3, "rolling_mimic": 3, "diag_gait": 3,
    "wheel_overspeed_contact": 3,
}
# Groups whose rewards are (almost) all penalties: a terminal state ends their penalties, which
# would make falling look GOOD to that critic. compute_returns adds a per-step survival offset
# (the rollout's mean penalty) to these groups so living longer is never worse than dying.
PENALTY_GROUPS = (2, 3)


class PlanAPPO(PPO):
    def __init__(
        self,
        *args,
        rec_coef: float = 1.0,
        balance_coef: float = 0.01,
        gate_entropy_coef: float = 0.001,
        recon_group: str = "recon",
        multi_critic: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.rec_coef = rec_coef
        self.balance_coef = balance_coef
        self.gate_entropy_coef = gate_entropy_coef
        self.recon_group = recon_group
        self._bootstrap_recon: torch.Tensor | None = None

        # Multi-Critic configuration (Scratch Plan v2)
        _mc_env = os.environ.get("XT_MULTI_CRITIC", "1" if multi_critic else "0")
        self.multi_critic = (_mc_env == "1") or multi_critic
        # advantage weights per group (speed, control, safety, regularisation); after per-group
        # normalisation each group's share is w_g / sum(w), independent of its raw reward scale
        self.critic_group_weights = tuple(float(x) for x in os.environ.get("XT_CRITIC_GROUP_WEIGHTS", "1.0,1.0,1.5,0.7").split(","))
        assert len(self.critic_group_weights) == 4, "XT_CRITIC_GROUP_WEIGHTS needs 4 values"
        self._env_ref = None

        # Critic-only warm-up parameters (variance-gated)
        self.critic_warmup_min_iters = int(os.environ.get("XT_CRITIC_WARMUP_MIN_ITERS", "0"))
        self.critic_warmup_max_iters = int(os.environ.get("XT_CRITIC_WARMUP_MAX_ITERS", "15"))
        self.critic_warmup_ev_threshold = float(os.environ.get("XT_CRITIC_WARMUP_EV_THRESHOLD", "0.85"))
        self._iteration_count = 0
        # v7 (docs/V7_PLAN.md): the alive bonus shifts every value by ~+80..120. The clipped value loss moves a prediction
        # by <= clip_param per iteration, so where the loaded critic has not seen the bonus (the first positive-reward
        # stage, P2C, or a fresh critic) the actor stays frozen, the value loss is unclipped, and the warm-up ends only when
        # mean(return - value) is small as well. Keyed on env vars each stage's process reads itself.
        # v8 changes the reward's whole scale, so the same critic re-fit runs wherever a loaded critic meets it first
        self._v7_reshift = ((os.environ.get("XT_V7", "0") == "1" and os.environ.get("XT_HW_POS_REWARD", "0") == "1"
                             and (os.environ.get("XT_V5_STAGE", "") == "P2C" or os.environ.get("XT_WARM_ACTOR_ONLY", "0") == "1"))
                            or (os.environ.get("XT_V8", "0") == "1" and os.environ.get("XT_V8_REFIT", "0") == "1"))
        self._v7_unclipped_iters = int(os.environ.get("XT_V7_UNCLIPPED_ITERS", "100"))
        self._v7_offset_tol = float(os.environ.get("XT_V7_OFFSET_TOL", "0.05"))
        self._v7_exit_iter = 0
        if self._v7_reshift:
            self.critic_warmup_min_iters = max(self.critic_warmup_min_iters, int(os.environ.get("XT_V7_WARMUP_MIN", "30")))
            self.critic_warmup_max_iters = max(self.critic_warmup_max_iters, int(os.environ.get("XT_V7_WARMUP_MAX", "150")))
            print(f"[PlanAPPO] v7 critic re-fit: actor frozen {self.critic_warmup_min_iters}-{self.critic_warmup_max_iters} it, "
                  f"unclipped value loss until {self._v7_unclipped_iters} it after release", flush=True)
        # v16 J (2026-12-01): XT_V16_WARMUP_UNCLIPPED=1 = unclipped value loss during the critic warm-up and for
        # XT_V16_UNCLIPPED_AFTER iterations after it (without the v7 re-shift gate); pair with XT_CRITIC_WARMUP_MIN/MAX_ITERS
        self._v16_unclipped = os.environ.get("XT_V16_WARMUP_UNCLIPPED", "0") == "1"
        self._v16_unclipped_after = int(os.environ.get("XT_V16_UNCLIPPED_AFTER", "0"))
        self._v16_exit_iter = 0
        if self._v16_unclipped:
            print(f"[PlanAPPO] v16 critic warm-up: actor frozen {self.critic_warmup_min_iters}-{self.critic_warmup_max_iters} it, "
                  f"unclipped value loss until {self._v16_unclipped_after} it after release", flush=True)
        # v16 J: XT_V16_KL_COEF = beta * KL(warm-start actor || actor) on EVERY sample (full distribution, all 16 actions):
        # a soft trust region in place of the stage I leg-mean MSE; XT_V16_EPOCHS = PPO epochs per update (cfg: 5)
        self.kl_ref_coef = float(os.environ.get("XT_V16_KL_COEF", "0") or 0)
        self.kl_high_scale = float(os.environ.get("XT_V17_KL_HIGH_SCALE", "1.0") or 1.0)
        self.kl_high_vx = float(os.environ.get("XT_V17_KL_HIGH_VX", "5.2") or 5.2)
        # stage R (2026-12-03): KL-to-reference scale where the wheel runs a speed cap (obs group "rcap", hw.wheel_capped); the
        # fast-dash teacher (XT_V16_DISTILL2) never acts there (it rides an uncapped wheel at 37 rad/s). 1.0 = off.
        self.r_kl_cap = float(os.environ.get("XT_R_KL_CAP", "1.0") or 1.0)
        if os.environ.get("XT_V16_EPOCHS"):
            self.num_learning_epochs = int(os.environ["XT_V16_EPOCHS"])
            print(f"[PlanAPPO] v16 PPO epochs {self.num_learning_epochs}", flush=True)
        if self.kl_ref_coef > 0.0:
            print(f"[PlanAPPO] v16 KL to the warm-start actor, coef {self.kl_ref_coef:g}"
                  + (f" (high_vx>{self.kl_high_vx:g} scale {self.kl_high_scale:g})" if self.kl_high_scale != 1.0 else ""),
                  flush=True)
        # v16 J hedge: XT_V16_DISTILL_TEACHER=<final.pt> (TorchScript, same deploy contract: flat 1200-D term-major history
        # -> 16-D action) + XT_V16_DISTILL_COEF: MSE of the 12 leg action means to the teacher's legs on NON-flat samples
        self.distill_coef = float(os.environ.get("XT_V16_DISTILL_COEF", "0") or 0)
        # v16 stage M (2026-12-01): regime-split two-teacher distillation (on the student's own samples, legs only).
        #   XT_V16_DISTILL_REGION rough (default, J4's terrain-only distillation) | notfast (every sample that is NOT a fast-dash
        #   sample, i.e. the safe teacher covers terrain, turns, launches and everything below XT_V16_FAST_VX)
        #   XT_V16_DISTILL2_TEACHER / _COEF: the FAST teacher on flat (anchor label), straight (|vy|, |wz| <= 0.1), cmd_x > XT_V16_FAST_VX
        self.distill_region = os.environ.get("XT_V16_DISTILL_REGION", "rough")
        # v16 WD: per-joint distillation weights (hip, thigh, calf) so only the stance is copied, not the stroke; region "all" = every state
        self.distill_jw = [float(x) for x in os.environ.get("XT_V16_DISTILL_JW", "1,1,1").split(",")]
        self.fast_vx = float(os.environ.get("XT_V16_FAST_VX", "5.2") or 5.2)
        self.fast_vmeas = float(os.environ.get("XT_V16_FAST_VMEAS", "0") or 0)   # needs XT_V16_ANCHOR_VX=1 (anchor[:, 1])
        self.distill2_coef = float(os.environ.get("XT_V16_DISTILL2_COEF", "0") or 0)
        # v18 21:15 (user: "distill the wheels"): wheel distillation from the fast teacher with the eval-law limit applied to the
        # TARGET: the teacher's wheel velocity target clipped to [w - f*law_dn/kd, w + f*law_up/kd] (law: 14 N.m at 0 -> 0 at 45
        # rad/s, kd 0.5, action scale 5 rad/s), w = the newest measured wheel speed in the actor obs (joint_vel_rel, scale 0.05).
        # MSE on the 4 wheel action means, EVERY sample. A training loss (the deployed policy carries no clamp).
        self.wdist_coef = float(os.environ.get("XT_V18_WDIST_COEF", "0") or 0)
        self.wdist_frac = float(os.environ.get("XT_V18_WDIST_FRAC", "0.95") or 0.95)
        self.wdist_off = int(os.environ.get("XT_V18_WDIST_OFF", "724"))   # 20*(3+3+3+12) + 19*16: newest joint_vel_rel frame
        self._wdist_logged = False
        self.wdist_mask = os.environ.get("XT_V18_WDIST_MASK", "0") == "1"   # 1: loss only on wheels whose teacher target was clipped
        self._teacher2 = None
        if self.distill2_coef > 0.0:
            self._teacher2 = torch.jit.load(os.environ["XT_V16_DISTILL2_TEACHER"], map_location=self.device).eval()
            print(f"[PlanAPPO] v16 M fast-dash distillation from {os.environ['XT_V16_DISTILL2_TEACHER']}, coef {self.distill2_coef:g}"
                  f" (flat, straight, cmd_x > {self.fast_vx:g}, measured vx >= {self.fast_vmeas:g}); safe-teacher region {self.distill_region}", flush=True)
        self._teacher = None
        if self.distill_coef > 0.0:
            self._teacher = torch.jit.load(os.environ["XT_V16_DISTILL_TEACHER"], map_location=self.device).eval()
            print(f"[PlanAPPO] v16 terrain distillation from {os.environ['XT_V16_DISTILL_TEACHER']}, coef {self.distill_coef:g}",
                  flush=True)
        # v19 habits (docs/V19_HABITS.md, 2026-12-03): surgical removal of the v9d3-distillation habits (front-hip splay, wheel lift
        # in in-place yaw, early launch stride, sprint pitch bounce) while the robust stance / terrain skill is kept.
        #   regimes (privileged, flat ground only, anchor[:, 0]): in-place yaw = |cmd vx| < 0.3, |cmd vy| < 0.3, |cmd wz| >= XT_V19_YAW_WZ;
        #     launch = measured vx (anchor[:, 1], needs XT_V16_ANCHOR_VX=1) < XT_V19_LAUNCH_V and cmd vx > 0.5
        #   XT_V19_HAB_TEACHER (+ _YAW_TEACHER, default the same): TorchScript teacher(s) with the smooth habits (M1 400 / P2C s2 1800)
        #   XT_V19_HIP_COEF: MSE of the 4 hip means to the habit teacher on EVERY sample (the splay)
        #   XT_V19_HAB_COEF: MSE of the 12 leg means to the habit teacher on launch samples, _YAW_COEF (default = HAB) on in-place yaw
        #   XT_V19_KL_HIP: weight of the hip dims in the KL to the warm start (1 = unchanged); XT_V19_KL_REGIME: weight of the leg
        #     dims on regime samples (so the KL does not pull the habits back)
        #   XT_V19_DISTILL_EXCL=1: the v16 (v9d3) distillation skips regime samples
        self.v19_hip_coef = float(os.environ.get("XT_V19_HIP_COEF", "0") or 0)
        self.v19_hab_coef = float(os.environ.get("XT_V19_HAB_COEF", "0") or 0)
        self.v19_yaw_coef = float(os.environ.get("XT_V19_YAW_COEF", str(self.v19_hab_coef)) or 0)
        self.v19_kl_hip = float(os.environ.get("XT_V19_KL_HIP", "1") or 1)
        self.v19_kl_reg = float(os.environ.get("XT_V19_KL_REGIME", "1") or 1)
        self.v19_launch_v = float(os.environ.get("XT_V19_LAUNCH_V", "2.0") or 2.0)
        self.v19_yaw_wz = float(os.environ.get("XT_V19_YAW_WZ", "0.2") or 0.2)
        self.v19_dist_excl = os.environ.get("XT_V19_DISTILL_EXCL", "0") == "1"
        self.v19_hip_flat = os.environ.get("XT_V19_HIP_FLAT", "0") == "1"   # hip teacher + hip KL release on flat samples only
        # v19 v4: XT_V19_SPLAYFREE=1 -> the KL to P3 and the v16 (v9d3) hip copy see only the COMMON-MODE hip action per axle
        #   ((a_left + a_right) / 2: lean / steering), not the splay ((a_left - a_right) / 2), so the splay penalty has nothing to fight.
        #   XT_V19_KL_LAUNCH / XT_V19_KL_YAW: leg-dim KL weight on launch / in-place-yaw samples (default XT_V19_KL_REGIME); wheels stay x1.
        self.v19_splayfree = os.environ.get("XT_V19_SPLAYFREE", "0") == "1"
        # v19 v5 (user 11:35: "I just don't want the wheels out when rolling"): direct loss on the SPLAY part of the hip action mean
        #   ((a_left - a_right) / 2 per axle, target 0 = hips at default) on flat rolling samples (XT_V19_SPLAY_VMIN <= cmd vx <=
        #   XT_V19_SPLAY_VMAX, |vy|, |wz| < 0.3). Steering (common mode) is untouched. Rewards (v3b splay -40) could not move it.
        self.v19_splay_act = float(os.environ.get("XT_V19_SPLAY_ACT", "0") or 0)
        self.v19_splay_vmin = float(os.environ.get("XT_V19_SPLAY_VMIN", "0.3") or 0.3)
        self.v19_splay_vmax = float(os.environ.get("XT_V19_SPLAY_VMAX", "3.5") or 3.5)
        # v19 v6: XT_V19_SPLAY_FB = FEEDBACK version (v5 showed P3 commands the hips INWARD to hold the wheels in line, so a zero action
        #   target released the front): each update pushes the splay command against the MEASURED joint splay (newest frame, beyond 0.02
        #   rad), target = stopgrad(own splay) - q_splay / 0.125 (hip action scale), same rolling mask; converges where joint splay ~ 0.
        self.v19_splay_fb = float(os.environ.get("XT_V19_SPLAY_FB", "0") or 0)
        # v6b (12:05): v6 diverged (target relative to the policy's OWN detached command = an integrator; kl_ref 0.04 -> 2500 by it 75).
        #   Fixed target per state: P3's (reference actor) splay command - XT_V19_SPLAY_GAIN x measured splay / 0.125, clamped +-2 units,
        #   only where |measured splay| < 0.35 rad. With the joint following the command ~1:1 the splay settles at q_P3 / (1 + gain).
        self.v19_splay_gain = float(os.environ.get("XT_V19_SPLAY_GAIN", "3") or 3)
        # v6c (12:25): v6b at |wz| < 0.3 broke small turns at speed (3.25 m/s +-0.1: 0.04-0.20 vs P3 0.71-0.77): the splay push only
        #   while going STRAIGHT (|cmd wz| <= XT_V19_SPLAY_WZMAX)
        self.v19_splay_wzmax = float(os.environ.get("XT_V19_SPLAY_WZMAX", "0.3") or 0.3)
        # v6d (13:00): wheels in line take away skid-steer authority (P3 at 3.25 m/s, wz 0.1: rear splay 0.036 -> 0.057, rear track wider;
        #   Y26 keeps the rear at 0 and turns 0.033 of 0.1 with the same wheel-speed difference). XT_V19_SPLAY_TURN: on flat MOVING TURN
        #   samples (cmd vx >= 1, XT_V19_SPLAY_WZMAX < |cmd wz| < 0.5) pull the splay command to P3's (reference actor) own: straight =
        #   in line, turning = P3's wide steering stance.
        self.v19_splay_turn = float(os.environ.get("XT_V19_SPLAY_TURN", "0") or 0)
        # v6e (13:20): copying P3's splay COMMAND in turns does not give P3's turn stance (Y28 rear stays 0.00 in a 0.1 rad/s turn at 3.25
        #   m/s; P3's 0.057 comes from load drift, not from its command). XT_V19_SPLAY_TURN_Q="front,rear" = JOINT splay targets in those
        #   turns, same feedback form as the straight push: target = P3 command - gain x (measured splay - q_target) / 0.125.
        # v8 (14:40): XT_V19_SPLAY_TURN_VMAX = the turn copy acts only up to this cmd vx (default: no limit). P3's gentle turns at 6.5 m/s
        #   reach 0.72-0.81 of the command; copying P3's splay command there pins that behaviour.
        self.v19_splay_turn_vmax = float(os.environ.get("XT_V19_SPLAY_TURN_VMAX", "1e9") or 1e9)
        _tq = os.environ.get("XT_V19_SPLAY_TURN_Q", "").strip()
        self.v19_splay_turn_q = tuple(float(x) for x in _tq.split(",")) if _tq else None
        self.v19_kl_launch = float(os.environ.get("XT_V19_KL_LAUNCH", "") or self.v19_kl_reg)
        self.v19_kl_yaw = float(os.environ.get("XT_V19_KL_YAW", "") or self.v19_kl_reg)
        self.v19_hip_wzmax = float(os.environ.get("XT_V19_HIP_WZMAX", "0") or 0)   # > 0: hip teacher / hip KL release only at |cmd wz| <= this (P3 hips keep steering)
        self.v19_dist_hip_rough = os.environ.get("XT_V19_DISTILL_HIP_ROUGH", "0") == "1"   # v16 (v9d3) hip copy off on flat samples only
        self._hab_teacher = self._yaw_teacher = None
        if os.environ.get("XT_V19_HAB_TEACHER"):
            self._hab_teacher = torch.jit.load(os.environ["XT_V19_HAB_TEACHER"], map_location=self.device).eval()
            self._yaw_teacher = self._hab_teacher
            if os.environ.get("XT_V19_YAW_TEACHER"):
                self._yaw_teacher = torch.jit.load(os.environ["XT_V19_YAW_TEACHER"], map_location=self.device).eval()
            print(f"[PlanAPPO] v19 habit teacher {os.environ['XT_V19_HAB_TEACHER']} (yaw teacher "
                  f"{os.environ.get('XT_V19_YAW_TEACHER', 'same')}): hip coef {self.v19_hip_coef:g} (all samples), launch legs "
                  f"{self.v19_hab_coef:g} (flat, v < {self.v19_launch_v:g}), in-place yaw legs {self.v19_yaw_coef:g} "
                  f"(flat, |wz| >= {self.v19_yaw_wz:g}); KL hip x{self.v19_kl_hip:g}, KL regime legs x{self.v19_kl_reg:g}, "
                  f"v16 distill excludes regimes {self.v19_dist_excl}, hips flat-only {self.v19_hip_flat}, v9d3 hip copy terrain-only {self.v19_dist_hip_rough}", flush=True)
        self._v19_on = (self._hab_teacher is not None or self.v19_kl_hip != 1.0 or self.v19_kl_reg != 1.0 or self.v19_dist_excl
                        or self.v19_splayfree or self.v19_kl_launch != 1.0 or self.v19_kl_yaw != 1.0)
        self._v19_warned = False
        self._is_warming_up = self.critic_warmup_min_iters > 0

        # Expert locking / freezing ("lock-and-grow")
        self.freeze_expert_1_2 = os.environ.get("XT_FREEZE_EXPERT_1_2", "0") == "1"
        self.trainable_spec = [t.strip() for t in os.environ.get("XT_TRAINABLE", "").split(",") if t.strip()]
        if self.trainable_spec:
            self._apply_trainable_set(self.trainable_spec)
        elif self.freeze_expert_1_2:
            self._apply_expert_freezing()
        # v16 J: XT_V16_FREEZE_NORM=1 keeps the warm-start obs normaliser fixed (fine-tune; the anchor reference uses it too)
        self._freeze_norm = self.freeze_expert_1_2 or bool(self.trainable_spec) or os.environ.get("XT_V16_FREEZE_NORM", "0") == "1"

        # Routing loss: privileged labels push gate toward terrain/control expert(s)
        self.routing_loss_coef = float(os.environ.get("XT_ROUTING_COEF", os.environ.get("XT_GATE_YAW_COEF", "0.0")))
        self.route_rough_expert = int(os.environ.get("XT_ROUTE_ROUGH_EXPERT", "3"))
        self.route_turn_expert = int(os.environ.get("XT_ROUTE_TURN_EXPERT", "-1"))
        self.route_target = float(os.environ.get("XT_ROUTE_TARGET", "0.6"))

        # Mirror symmetry loss (removes left/right turn asymmetry)
        self.mirror_coef = float(os.environ.get("XT_MIRROR_COEF", "0.0"))
        # Symmetry by data augmentation (Mittal et al., ICRA 2024: more effective than a mirror loss for on-policy RL):
        # every minibatch is also trained on its left/right mirror (actor obs + actions mirrored, same advantage, old
        # log-prob of the original sample as in rsl_rl's symmetry module). The critic trains on the originals only.
        self.sym_aug = os.environ.get("XT_SYM_AUG", "0") == "1"

        # Adaptive LR ceiling
        self.lr_max = float(os.environ.get("XT_LR_MAX", "1e-2"))  # 1e-2 = rsl_rl default; Scratch-6 sets 1e-3

        # v8 (docs/V8_PLAN.md): differentiable losses on the policy MEAN. v6 / v7 priced the noise-free mean action through
        # the REWARD; a reward that does not depend on the sampled action carries (almost) no policy gradient in PPO, so
        # action-rate, smoothness and wheel-target limits barely taught anything. These losses act on the network directly.
        _v8 = os.environ.get("XT_V8", "0") == "1"
        self.bound_coef = float(os.environ.get("XT_V8_BOUND_COEF", "0.01")) if _v8 else 0.0
        # rate / accel OFF by default (2026-11-28 ablation): at 0.01 / 0.004 and at a quarter of that, one axle stopped
        # stepping within 28 actor iterations (the loss pulls the mean to the last executed action, against the stride)
        self.rate_coef = float(os.environ.get("XT_V8_RATE_COEF", "0")) if _v8 else 0.0
        self.accel_coef = float(os.environ.get("XT_V8_ACCEL_COEF", "0")) if _v8 else 0.0
        self.wheel_limit = float(os.environ.get("XT_V8_WHEEL_LIMIT", "42.0"))   # rad/s: wheel_target_clip's own limit
        self.wheel_scale = float(os.environ.get("XT_V8_WHEEL_ACT_SCALE", "5.0"))  # deploy.yaml wheel action scale
        self._v8_logged = False
        if _v8:
            print(f"[PlanAPPO] v8 actor losses: bounds {self.bound_coef:g} (wheel limit {self.wheel_limit:g} rad/s), "
                  f"mean action rate {self.rate_coef:g}, mean action accel {self.accel_coef:g}", flush=True)

        # Estimator supervision
        self.est_coef = float(os.environ.get("XT_EST_COEF", "1.0"))

        # Net2Net expert cloning from donor
        self.clone_extra_src = int(os.environ.get("XT_CLONE_EXTRA_FROM", "-1"))
        self._extra_cloned = False

        # Fixed learning-rate override
        _lr_env = os.environ.get("XT_LR")
        if _lr_env:
            self.learning_rate = float(_lr_env)
            for _g in self.optimizer.param_groups:
                _g["lr"] = self.learning_rate
            print(f"[PlanAPPO] XT_LR override: learning_rate = {self.learning_rate:g}")

        # Straight-line anchor
        self.anchor_coef = float(os.environ.get("XT_ANCHOR_COEF", "0"))
        self.anchor_vx_min = float(os.environ.get("XT_ANCHOR_VX_MIN", "3.0"))
        self.anchor_yaw_max = float(os.environ.get("XT_ANCHOR_YAW_MAX", "0.02"))
        # v15 final (2026-12-01): XT_ANCHOR_VX_MAX = anchor only commands up to this vx (keep the donor's gait below it);
        # XT_ANCHOR_LEGS=1 = anchor the 12 leg actions only (wheels free for tracking). Both off by default.
        self.anchor_vx_max = float(os.environ["XT_ANCHOR_VX_MAX"]) if os.environ.get("XT_ANCHOR_VX_MAX") else None
        self.anchor_legs_only = os.environ.get("XT_ANCHOR_LEGS", "0") == "1"
        # v16: XT_ANCHOR_TR_COEF = trust-region pull to the warm-start actor off the straight anchor (see the loss); 0 = off
        self.anchor_tr_coef = float(os.environ.get("XT_ANCHOR_TR_COEF", "0") or 0)
        self._ref_actor = None
        self._anchor_logged = False
        self._actor_param_grad_flags = [p.requires_grad for p in self.actor.parameters()]

        # Dedicated critic optimizer
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate)
        # 2026-11-27: the actor's learning rate at construction; restored when the critic warm-up ends (see update)
        self._lr_init = float(self.learning_rate)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "PlanAPPO":
        """rsl_rl PPO.construct_algorithm with a 4-head critic and [T, N, 4] value / return / reward
        storage when ``multi_critic`` is on (single critic: identical to rsl_rl)."""
        alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
        actor_class = resolve_callable(cfg["actor"].pop("class_name"))
        critic_class = resolve_callable(cfg["critic"].pop("class_name"))
        multi_critic = bool(cfg["algorithm"].get("multi_critic", False))
        n_val = N_CRITIC_GROUPS if multi_critic else 1

        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        if cfg["algorithm"].pop("share_cnn_encoders", None):
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", n_val, **cfg["critic"]).to(device)
        print(f"[PlanAPPO] critic heads: {n_val} ({'multi-critic' if multi_critic else 'single'})")

        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        if multi_critic:
            T, N = cfg["num_steps_per_env"], env.num_envs
            storage.values = torch.zeros(T, N, n_val, device=device)
            storage.returns = torch.zeros(T, N, n_val, device=device)
            storage.rewards = torch.zeros(T, N, n_val, device=device)

        alg = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])
        alg._env_ref = getattr(env, "unwrapped", env)
        alg.compile(cfg.get("torch_compile_mode"))
        return alg

    def _apply_expert_freezing(self) -> None:
        """Freeze encoder, expert 0 and expert 1 in PlanANet, leaving gate and expert 2 trainable."""
        net = getattr(self.actor, "net", None) or getattr(self.actor, "mlp", None)
        if net is not None and hasattr(net, "experts") and hasattr(net, "encoder"):
            print("[PlanAPPO] Freezing encoder, Expert 0 and Expert 1 (Training Expert 2 & Gate only)...")
            for p in net.encoder.parameters():
                p.requires_grad = False
            for p in net.experts[0].parameters():
                p.requires_grad = False
            for p in net.experts[1].parameters():
                p.requires_grad = False
            for p in net.experts[2].parameters():
                p.requires_grad = True
            for p in net.gate.parameters():
                p.requires_grad = True
            self.balance_coef = 0.0
            print("[PlanAPPO] Set balance_coef = 0.0 to enable specialized routing.")

    def _apply_trainable_set(self, spec: list[str]) -> None:
        net = getattr(self.actor, "net", None) or getattr(self.actor, "mlp", None)
        if net is None:
            return
        groups: dict[str, list] = {
            "encoder": [net.encoder],
            "gate": [net.gate],
            "est": [m for m in (getattr(net, "estimator", None), getattr(net, "est_to_gate", None),
                                getattr(net, "est_to_e3", None), getattr(self.actor, "est_decoder", None))
                    if m is not None],
            "terrain": [m for m in (getattr(net, "terrain_expert", None), getattr(net, "terrain_gate", None))
                        if m is not None],
            "recovery": [m for m in (getattr(net, "recovery_expert", None), getattr(net, "recovery_gate", None))
                         if m is not None],
        }
        for idx, exp in enumerate(getattr(net, "experts", [])):
            groups[f"expert{idx}"] = [exp]

        unknown = [t for t in spec if t not in groups]
        if unknown:
            raise ValueError(f"XT_TRAINABLE: unknown group(s) {unknown}; valid: {sorted(groups)}")
        for mods in groups.values():
            for m in mods:
                for p in m.parameters():
                    p.requires_grad = False
        for t in spec:
            for m in groups[t]:
                for p in m.parameters():
                    p.requires_grad = True
        self.balance_coef = 0.0
        n_tr = sum(p.numel() for p in self.actor.parameters() if p.requires_grad)
        print(f"[PlanAPPO] XT_TRAINABLE={spec}: trainable actor params = {n_tr:,}; balance_coef=0; normalizer frozen")

    def _newest_cmd(self, obs_b) -> torch.Tensor:
        """Newest frame's (vx, vy, wz) command [B, 3], in robot frame."""
        actor_obs = obs_b["actor"] if isinstance(obs_b, (TensorDict, dict)) else obs_b
        mlp = getattr(self.actor, "mlp", None)
        if mlp is not None and hasattr(mlp, "frame_index"):
            frames = actor_obs[:, mlp.frame_index].view(actor_obs.shape[0], mlp.history, mlp.frame_dim)
            return frames[:, -1, :3]
        return actor_obs[:, :3]

    def _v19_regimes(self, obs_b, cmd):
        """(in-place yaw mask, launch mask) [B] bool, flat ground only (docs/V19_HABITS.md)."""
        z = torch.zeros(cmd.shape[0], dtype=torch.bool, device=cmd.device)
        if "anchor" not in obs_b.keys():
            if not self._v19_warned:
                print("[PlanAPPO] v19: no 'anchor' obs group -> regimes off (set XT_V15_ANCHOR_FLAT=1)", flush=True)
                self._v19_warned = True
            return z, z
        an = obs_b["anchor"]
        flat = an[:, 0] > 0.5
        yaw = flat & (cmd[:, 0].abs() < 0.3) & (cmd[:, 1].abs() < 0.3) & (cmd[:, 2].abs() >= self.v19_yaw_wz)
        if an.shape[-1] >= 2:
            launch = flat & (an[:, 1] < self.v19_launch_v) & (cmd[:, 0] > 0.5) & (cmd[:, 2].abs() < self.v19_yaw_wz)
        else:
            launch = z
            if not self._v19_warned:
                print("[PlanAPPO] v19: anchor has no measured-vx column -> launch regime off (set XT_V16_ANCHOR_VX=1)", flush=True)
                self._v19_warned = True
        return yaw, launch

    def act(self, obs: TensorDict) -> torch.Tensor:
        """PPO.act, then hand the policy's MEAN action to the env (env._xt_act_mean, flagged fresh for one step) so the
        v6 smoothness / action-rate / torque-slew terms can price the deterministic policy instead of the exploration
        noise (docs/V5_ISSUES.md register RC2; mdp/v5.mean_action_wrapped). The env still executes the sample."""
        actions = super().act(obs)
        env = self._env_ref
        if env is not None:
            try:
                mu = self.transition.distribution_params[0]
                if tuple(mu.shape) == tuple(actions.shape):
                    env._xt_act_mean = mu
                    env._xt_act_mean_fresh = True
                    # the in-policy filter's recursion reads the previous EXECUTED (sampled) actions, so the mean
                    # carries ~half the last step's noise (a1 ~ -0.52 at 10 Hz / 50 Hz); the env rebuilds the
                    # noise-free sequence with these coefficients (mdp/v5._mu_hist)
                    f = getattr(self.actor, "action_filter", None)
                    env._xt_act_filter = ((float(f.a1), float(f.a2)) if f is not None and float(getattr(f, "cutoff_hz", 0.0)) > 0.0
                                          else None)
            except (AttributeError, IndexError, TypeError):
                pass
        return actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        if not self.multi_critic:
            return super().process_env_step(obs, rewards, dones, extras)
        # Same as PPO.process_env_step (normalisers, timeout bootstrap) with [N, 4] group rewards.
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        rm = self._env_ref.reward_manager
        if not getattr(self, "_mc_map_logged", False):
            unmapped = [n for n in rm._term_names if n not in CRITIC_GROUPS]
            print(f"[PlanAPPO] multi-critic groups: " + ", ".join(
                f"{n}->G{CRITIC_GROUPS.get(n, 3)}" for n in rm._term_names)
                + (f" | UNMAPPED (-> G3): {unmapped}" if unmapped else ""), flush=True)
            self._mc_map_logged = True
            idx = torch.tensor([CRITIC_GROUPS.get(n, 3) for n in rm._term_names], device=self.device)
            self._mc_onehot = torch.nn.functional.one_hot(idx, 4).float()      # [T, 4]
        # _step_reward holds weight * value (before the dt scale); env reward = sum * step_dt
        grp = (rm._step_reward.to(self.device) * float(self._env_ref.step_dt)) @ self._mc_onehot
        if "time_outs" in extras:
            grp = grp + self.gamma * self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device)
        self.transition.rewards = rewards.clone()   # placeholder; storage.rewards[step] is overwritten below
        self.transition.dones = dones
        self.storage.add_transition(self.transition)
        self.storage.rewards[self.storage.step - 1].copy_(grp)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        if self.recon_group is not None and self.recon_group in obs.keys():
            self._bootstrap_recon = obs[self.recon_group].detach().clone()
        if not self.multi_critic:
            return super().compute_returns(obs)

        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=critic_hidden_state)

        # survival offset for penalty-only groups (see PENALTY_GROUPS). OFF by default: it is a
        # constant per-step alive bonus, which made standing still the safest optimum (Scratch-6
        # stance-lock, 2026-11-11). XT_SURVIVAL_OFFSET=1 restores it.
        for g in (PENALTY_GROUPS if os.environ.get("XT_SURVIVAL_OFFSET", "0") == "1" else ()):
            off = torch.clamp(-st.rewards[..., g].mean(), min=0.0)
            st.rewards[..., g] += off
        advantage = torch.zeros_like(last_values)
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]

        # Per-group GAE advantage normalisation
        raw_adv = st.returns - st.values  # [T, N, 4]
        adv_norm = torch.zeros_like(raw_adv)
        for g in range(4):
            ag = raw_adv[..., g]
            adv_norm[..., g] = (ag - ag.mean()) / (ag.std() + 1e-8)

        # Weighted sum: G1 (1.0), G2 (1.0), G3 (1.5), G4 (0.7)
        w = torch.tensor(self.critic_group_weights, device=self.device, dtype=torch.float32)
        total_adv = (adv_norm * w).sum(dim=-1, keepdim=True)  # [T, N, 1]
        st.advantages = (total_adv - total_adv.mean()) / (total_adv.std() + 1e-8)

    def _next_step_targets(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        st = self.storage
        if (
            self.recon_group is None
            or getattr(self.actor, "decoder", None) is None
            or self.recon_group not in st.observations.keys()
            or not any(p.requires_grad for p in self.actor.decoder.parameters())
        ):
            return None
        rec = st.observations[self.recon_group]
        nxt = torch.cat([rec[1:], self._bootstrap_recon.unsqueeze(0)], dim=0)
        mask = 1.0 - st.dones.float().squeeze(-1)
        return nxt, mask

    def _v8_actor_losses(self, obs_b) -> tuple[torch.Tensor, dict]:
        """Losses on the deterministic output of the LAST actor forward (called right after actor(obs_b)).

        bounds: squared excess of the pre-bound filtered output beyond the limit, per joint, summed over joints. Legs: the
        start of the soft-saturation band (identity region edge) of each deploy.yaml clip; wheels: wheel_limit / scale,
        the threshold wheel_target_clip already charges. Joints without a clip (hips) are free.
        rate / accel (CAPS-style temporal smoothness): the mean against the previously EXECUTED actions in the
        observation history, (mu - y1)^2 and (mu - 2 y1 + y2)^2, mean over the batch, summed over joints. y1, y2 carry
        zero-mean exploration noise, which adds a constant to the loss and no bias to its gradient. Halved under
        sideways / in-place-yaw commands, where stepping is the right motion (user decision 2026-11-26)."""
        f = self.actor.action_filter
        mu = self.actor.output_distribution_params[0]
        zero = mu.new_zeros(())
        info = {}
        loss = zero
        pre = self.actor.last_pre
        if self.bound_coef > 0.0 and f.bounded and pre is not None:
            hi, lo = f.hi - f.m, f.lo + f.m
            wheel = torch.zeros_like(hi, dtype=torch.bool)
            wheel[3::4] = True   # action_joint_order: (hip, thigh, calf, wheel) per leg
            w_lim = self.wheel_limit / self.wheel_scale
            hi = torch.where(wheel, torch.full_like(hi, w_lim), hi)
            lo = torch.where(wheel, torch.full_like(lo, -w_lim), lo)
            ex = torch.relu(pre - hi) + torch.relu(lo - pre)
            l_b = ex.square().sum(-1).mean()
            loss = loss + self.bound_coef * l_b
            with torch.no_grad():
                info["v8_bounds"] = float(l_b)
                info["v8_wheel_over"] = float((ex[:, wheel] > 0).float().mean())
                info["v8_leg_over"] = float((ex[:, ~wheel] > 0).float().mean())
        if self.rate_coef > 0.0 or self.accel_coef > 0.0:
            raw = torch.cat([obs_b[g] for g in self.actor.obs_groups], dim=-1)
            y1 = raw[:, f.i1:f.i1 + f.width]
            y2 = raw[:, f.i2:f.i2 + f.width]
            cmd = self._newest_cmd(obs_b)
            stepping = ((cmd[:, 1].abs() > 0.2) | ((cmd[:, 0].abs() < 0.05) & (cmd[:, 2].abs() > 0.05))).float()
            gate = 1.0 - 0.5 * stepping
            l_r = ((mu - y1).square().sum(-1) * gate).mean()
            l_a = ((mu - 2.0 * y1 + y2).square().sum(-1) * gate).mean()
            loss = loss + self.rate_coef * l_r + self.accel_coef * l_a
            info["v8_rate"] = float(l_r.detach())
            info["v8_accel"] = float(l_a.detach())
        return loss, info

    def _project_std(self) -> None:
        dist = getattr(self.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_lo") and hasattr(dist, "std_param"):
            with torch.no_grad():
                dist.std_param.copy_(torch.minimum(torch.maximum(dist.std_param, dist.std_lo), dist.std_hi))

    def train_mode(self) -> None:
        super().train_mode()
        if (self._is_warming_up or self._freeze_norm) and hasattr(self.actor, "obs_normalizer") and hasattr(self.actor.obs_normalizer, "eval"):
            self.actor.obs_normalizer.eval()

    def update(self) -> dict[str, float]:
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise NotImplementedError("PlanAPPO is feed-forward only (stateless encoder).")

        self._iteration_count += 1

        if self.clone_extra_src >= 0 and not self._extra_cloned:
            # XT_CLONE_DST: the NEW expert indices only (default 3,4 = the 3-expert runs). A 4-expert
            # Stage 1 (T4) must pass 4, or its trained expert 3 is overwritten by the clone.
            dst = tuple(int(x) for x in os.environ.get("XT_CLONE_DST", "3,4").split(",") if x.strip())
            cloned = self.actor.mlp.clone_extra_from_expert(self.clone_extra_src, dst)
            print(f"[PlanAPPO] cloned {cloned} from expert {self.clone_extra_src} (after warm start)")
            self._extra_cloned = True

        if (self.anchor_coef > 0.0 or self.kl_ref_coef > 0.0) and self._ref_actor is None:
            import copy
            self._ref_actor = copy.deepcopy(self.actor).eval()
            for _p in self._ref_actor.parameters():
                _p.requires_grad_(False)
            print(f"[PlanAPPO] Anchor reference actor captured (coef={self.anchor_coef}, "
                  f"vx>={self.anchor_vx_min}, |wz|<={self.anchor_yaw_max}).")

        # Compute critic explained variance during warm-up and check exit criteria
        if self._is_warming_up:
            y_pred = self.storage.values.flatten(0, 1)
            y_true = self.storage.returns.flatten(0, 1)
            var_y = torch.var(y_true)
            ev = (1.0 - (torch.var(y_true - y_pred) / var_y).item()) if var_y > 1e-8 else 1.0
            off = float((y_true - y_pred).mean()); ref = float(y_true.mean())
            if self._iteration_count % 10 == 0 or self._iteration_count == 1:
                print(f"[PlanAPPO] critic warm-up it {self._iteration_count}: mean return {ref:.2f}, "
                      f"mean(return - value) {off:.2f}, explained var {ev:.3f}", flush=True)
        if self._is_warming_up and self._iteration_count > self.critic_warmup_min_iters:
            offset_ok = True
            if self._v7_reshift:
                offset_ok = abs(off) <= self._v7_offset_tol * abs(ref) + 0.5
            if (ev >= self.critic_warmup_ev_threshold and offset_ok) or self._iteration_count >= self.critic_warmup_max_iters:
                if self._v7_reshift:
                    print(f"[PlanAPPO] v7 warm-up exit: mean return {float(y_true.mean()):.2f}, "
                          f"mean(return - value) {float((y_true - y_pred).mean()):.2f}", flush=True)
                    self._v7_exit_iter = self._iteration_count
                self._v16_exit_iter = self._iteration_count
                print(f"[PlanAPPO] Exiting critic warm-up at iter {self._iteration_count} (Explained Var: {ev:.3f}); "
                      f"actor learning rate reset {self.learning_rate:.2e} -> {self._lr_init:.2e}")
                self._is_warming_up = False
                # 2026-11-27 (v6 launch, first warm-up runs): during the warm-up the frozen actor's KL is ~0 (numerical,
                # not exactly 0), so the adaptive schedule multiplied the rate by 1.5 every minibatch up to lr_max
                # (1e-2) and the FIRST actor update ran at 1e-2: falls 1-2 -> 57 per iteration, then the rate fell
                # to its 1e-5 floor. Start the actor at its configured rate instead.
                self.learning_rate = self._lr_init
                for g in self.optimizer.param_groups:
                    g["lr"] = self.learning_rate
                for p, flag in zip(self.actor.parameters(), self._actor_param_grad_flags):
                    p.requires_grad = flag
                if hasattr(self.actor, "obs_normalizer") and hasattr(self.actor.obs_normalizer, "train"):
                    self.actor.obs_normalizer.train()

        if self._is_warming_up:
            for p in self.actor.parameters():
                p.requires_grad = False
            if hasattr(self.actor, "obs_normalizer") and hasattr(self.actor.obs_normalizer, "eval"):
                self.actor.obs_normalizer.eval()
        else:
            self._project_std()
            if self._freeze_norm and hasattr(self.actor, "obs_normalizer") and hasattr(self.actor.obs_normalizer, "eval"):
                self.actor.obs_normalizer.eval()

        # v7: unclipped value loss while the critic re-fits to the shifted returns (see __init__)
        v7_unclipped = self._v7_reshift and (self._is_warming_up
                                             or self._iteration_count <= self._v7_exit_iter + self._v7_unclipped_iters)
        if self._v16_unclipped and (self._is_warming_up
                                    or self._iteration_count <= self._v16_exit_iter + self._v16_unclipped_after):
            v7_unclipped = True
        st = self.storage
        targets = self._next_step_targets()
        if targets is not None and not self._is_warming_up:
            nxt, mask = targets
            valid = mask.reshape(-1) > 0.5
            with torch.no_grad():
                self.actor.recon_normalizer.update(nxt.reshape(-1, nxt.shape[-1])[valid])
        if targets is not None:
            nxt, mask = targets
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

        acc = {k: 0.0 for k in ("value", "surrogate", "entropy", "recon", "balance", "gate_entropy")}
        gate_usage = None
        n_upd = 0
        for _ in range(self.num_learning_epochs):
            perm = torch.randperm(self.num_mini_batches * mb_size, device=self.device)
            for i in range(self.num_mini_batches):
                idx = perm[i * mb_size:(i + 1) * mb_size]
                obs_b = observations[idx]
                adv_b = advantages[idx]
                if self.normalize_advantage_per_mini_batch:
                    with torch.no_grad():
                        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

                surr_mirror = None
                if self.sym_aug and not self._is_warming_up and hasattr(self.actor, "mirror_maps"):
                    op, osg, ap, asg = self.actor.mirror_maps(self.device)
                    obs_m = obs_b.clone()
                    obs_m["actor"] = obs_b["actor"][:, op] * osg
                    self.actor(obs_m, stochastic_output=True)
                    logp_m = self.actor.get_output_log_prob(actions[idx][:, ap] * asg)
                    ratio_m = torch.exp(logp_m - torch.squeeze(old_logp[idx]))
                    a_ = torch.squeeze(adv_b)
                    surr_mirror = torch.max(-a_ * ratio_m,
                                            -a_ * torch.clamp(ratio_m, 1.0 - self.clip_param, 1.0 + self.clip_param)).mean()

                _v8_on = (self.bound_coef + self.rate_coef + self.accel_coef) > 0.0 and not self._is_warming_up
                if _v8_on:
                    self.actor.keep_pre = True
                self.actor(obs_b, stochastic_output=True)
                logp = self.actor.get_output_log_prob(actions[idx])
                v8_loss, v8_info = (None, {})
                if _v8_on:
                    v8_loss, v8_info = self._v8_actor_losses(obs_b)
                    self.actor.keep_pre = False
                    self.actor.last_pre = None
                values = self.critic(obs_b)
                dist_params = self.actor.output_distribution_params
                entropy = self.actor.output_entropy

                if self.desired_kl is not None and self.schedule == "adaptive" and not self._is_warming_up:
                    with torch.inference_mode():
                        kl_mean = torch.mean(
                            self.actor.get_kl_divergence(tuple(p[idx] for p in old_params), dist_params)
                        )
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(self.lr_max, self.learning_rate * 1.5)
                        for g in self.optimizer.param_groups:
                            g["lr"] = self.learning_rate

                ratio = torch.exp(logp - torch.squeeze(old_logp[idx]))
                surr = -torch.squeeze(adv_b) * ratio
                surr_c = -torch.squeeze(adv_b) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surr, surr_c).mean()
                if surr_mirror is not None:
                    acc["surrogate_mirror"] = acc.get("surrogate_mirror", 0.0) + surr_mirror.item()
                    surrogate_loss = 0.5 * (surrogate_loss + surr_mirror)

                v_old = values_all[idx]
                ret = returns[idx]
                if self.multi_critic:
                    if self.use_clipped_value_loss and not v7_unclipped:
                        v_clip = v_old + (values - v_old).clamp(-self.clip_param, self.clip_param)
                        val_losses = torch.max((values - ret).pow(2), (v_clip - ret).pow(2)).mean(dim=0)
                    else:
                        val_losses = (ret - values).pow(2).mean(dim=0)
                    value_loss = val_losses.sum()
                    acc["val_g1_speed"] = acc.get("val_g1_speed", 0.0) + val_losses[0].item()
                    acc["val_g2_control"] = acc.get("val_g2_control", 0.0) + val_losses[1].item()
                    acc["val_g3_safety"] = acc.get("val_g3_safety", 0.0) + val_losses[2].item()
                    acc["val_g4_reg"] = acc.get("val_g4_reg", 0.0) + val_losses[3].item()
                else:
                    if self.use_clipped_value_loss and not v7_unclipped:
                        v_clip = v_old + (values - v_old).clamp(-self.clip_param, self.clip_param)
                        value_loss = torch.max((values - ret).pow(2), (v_clip - ret).pow(2)).mean()
                    else:
                        value_loss = (ret - values).pow(2).mean()

                if self._is_warming_up:
                    loss = self.value_loss_coef * value_loss
                    # v16 J: the warm-up steps the MAIN optimizer (actor params are frozen, so only the critic moves) so the
                    # critic's Adam moments carry over at release instead of restarting in a second optimizer
                    _wopt = self.optimizer if self._v16_unclipped else self.critic_optimizer
                    _wopt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    _wopt.step()
                    acc["value"] += value_loss.item()
                    acc["surrogate"] += 0.0
                    acc["entropy"] += entropy.mean().item()
                    n_upd += 1
                    continue

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                if v8_loss is not None:
                    if n_upd == 0 and self._iteration_count % 10 == 0:   # how hard each part pushes the actor
                        ps = [p for p in self.actor.parameters() if p.requires_grad]
                        _gn = lambda L: float(torch.sqrt(sum((g.square().sum() for g in torch.autograd.grad(
                            L, ps, retain_graph=True, allow_unused=True) if g is not None), v8_loss.new_zeros(()))))
                        print(f"[PlanAPPO] v8 grad norm it {self._iteration_count}: surrogate {_gn(surrogate_loss):.4f}, "
                              f"v8 losses {_gn(v8_loss):.4f}", flush=True)
                    loss = loss + v8_loss
                    for _k, _v in v8_info.items():
                        acc[_k] = acc.get(_k, 0.0) + _v
                    if not self._v8_logged:
                        print(f"[PlanAPPO] v8 first minibatch: surrogate {surrogate_loss.item():.4f}, v8 loss "
                              f"{v8_loss.item():.4f}, " + ", ".join(f"{k} {v:.4f}" for k, v in v8_info.items()), flush=True)
                        self._v8_logged = True

                # Straight-line anchor
                if self._ref_actor is not None:
                    with torch.no_grad():
                        self._ref_actor(obs_b, stochastic_output=True)
                        ref_params = tuple(t.detach() for t in self._ref_actor.output_distribution_params)
                        ref_mean = ref_params[0]
                    cmd = self._newest_cmd(obs_b)
                    v19_yaw = v19_launch = None
                    if self._v19_on:
                        v19_yaw, v19_launch = self._v19_regimes(obs_b, cmd)
                    if self.kl_ref_coef > 0.0 and self._v19_on and (self.v19_kl_hip != 1.0 or self.v19_kl_reg != 1.0 or self.v19_splayfree
                                                                    or self.v19_kl_launch != 1.0 or self.v19_kl_yaw != 1.0) \
                            and len(ref_params) == 2 and dist_params[0].shape[-1] == 16:
                        # v19: per-dim Gaussian KL(ref || new), hip dims and regime leg dims re-weighted
                        kl_d = torch.distributions.kl_divergence(
                            torch.distributions.Normal(ref_params[0], ref_params[1]),
                            torch.distributions.Normal(dist_params[0], dist_params[1]))
                        if self.v19_splayfree:   # hips: std part + common-mode mean part only (splay free)
                            sn, sr = dist_params[1].expand_as(kl_d), ref_params[1].expand_as(kl_d)
                            dmu = dist_params[0] - ref_params[0]
                            std_part = torch.log(sn / sr) + sr.square() / (2.0 * sn.square()) - 0.5
                            kl_d = kl_d.clone()
                            for l_, r_ in ((0, 4), (8, 12)):
                                c_ = 0.5 * (dmu[:, l_] + dmu[:, r_])
                                for j_ in (l_, r_):
                                    kl_d[:, j_] = std_part[:, j_] + c_.square() / (2.0 * sn[:, j_].square())
                        w = torch.ones_like(kl_d).view(-1, 4, 4)
                        if self.v19_hip_flat and "anchor" in obs_b.keys():
                            hr_ = obs_b["anchor"][:, 0:1] > 0.5
                            if self.v19_hip_wzmax > 0.0:
                                hr_ = hr_ & (cmd[:, 2:3].abs() <= self.v19_hip_wzmax)
                            w[:, :, 0] = torch.where(hr_, self.v19_kl_hip, 1.0).to(w.dtype)
                        else:
                            w[:, :, 0] = self.v19_kl_hip
                        regw = torch.where(v19_yaw, torch.full_like(v19_yaw, self.v19_kl_yaw, dtype=w.dtype),
                                           torch.where(v19_launch, torch.full_like(v19_launch, self.v19_kl_launch, dtype=w.dtype),
                                                       torch.ones_like(v19_launch, dtype=w.dtype))).view(-1, 1)
                        w[:, :, :3] = w[:, :, :3] * regw.unsqueeze(-1)   # legs only; wheels keep x1
                        w = w.view_as(kl_d)
                        if self.kl_high_scale != 1.0:
                            high_m = (cmd[:, 0] > self.kl_high_vx) & (cmd[:, 2].abs() <= 0.1)
                            w = w * torch.where(high_m, torch.full_like(high_m, self.kl_high_scale, dtype=w.dtype),
                                                torch.ones_like(high_m, dtype=w.dtype)).unsqueeze(-1)
                        if self.r_kl_cap != 1.0 and "rcap" in obs_b.keys():
                            w = w * torch.where(obs_b["rcap"][:, 0:1] > 0.5, self.r_kl_cap, 1.0).to(w.dtype)
                        kl_ref = (kl_d * w).sum(-1).mean()
                        loss = loss + self.kl_ref_coef * kl_ref
                        acc["kl_ref"] = acc.get("kl_ref", 0.0) + kl_ref.item()
                        acc["v19_yaw_frac"] = acc.get("v19_yaw_frac", 0.0) + v19_yaw.float().mean().item()
                        acc["v19_launch_frac"] = acc.get("v19_launch_frac", 0.0) + v19_launch.float().mean().item()
                    elif self.kl_ref_coef > 0.0:
                        if self.kl_high_scale != 1.0:
                            kl_vec = self.actor.get_kl_divergence(ref_params, dist_params)
                            high_m = (cmd[:, 0] > self.kl_high_vx) & (cmd[:, 2].abs() <= 0.1)
                            if os.environ.get("XT_V17_KL_HIGH_FLAT_ONLY", "0") == "1" and "anchor" in obs_b.keys():
                                high_m = high_m & (obs_b["anchor"][:, 0] > 0.5)
                            w_kl = torch.where(high_m, torch.full_like(kl_vec, self.kl_high_scale), torch.ones_like(kl_vec))
                        else:
                            kl_vec = self.actor.get_kl_divergence(ref_params, dist_params)
                            w_kl = torch.ones_like(kl_vec)
                        if self.r_kl_cap != 1.0 and "rcap" in obs_b.keys():
                            w_kl = w_kl * torch.where(obs_b["rcap"][:, 0] > 0.5, self.r_kl_cap, 1.0).to(w_kl.dtype)
                        kl_ref = (kl_vec * w_kl).mean()
                        loss = loss + self.kl_ref_coef * kl_ref
                        acc["kl_ref"] = acc.get("kl_ref", 0.0) + kl_ref.item()
                    straight = (cmd[:, 0] >= self.anchor_vx_min) & (cmd[:, 1].abs() <= self.anchor_yaw_max) \
                        & (cmd[:, 2].abs() <= self.anchor_yaw_max)
                    if self.anchor_vx_max is not None:   # v15 final: keep the donor's motion BELOW this command only
                        straight &= cmd[:, 0] <= self.anchor_vx_max
                    if "anchor" in obs_b.keys():   # pull toward the donor's dash on FLAT ground only
                        straight &= obs_b["anchor"][:, 0] > 0.5
                    if not self._anchor_logged:
                        print(f"[PlanAPPO] anchor sanity: cmd vx range [{cmd[:,0].min():.2f}, {cmd[:,0].max():.2f}], "
                              f"straight fraction {straight.float().mean():.3f}, vx_max {self.anchor_vx_max}, "
                              f"flat group {'anchor' in obs_b.keys()}, "
                              f"flat share {(obs_b['anchor'][:, 0] > 0.5).float().mean().item() if 'anchor' in obs_b.keys() else -1:.3f}, "
                              f"legs only {self.anchor_legs_only} (action dim {dist_params[0].shape[-1]})", flush=True)
                        self._anchor_logged = True
                    if straight.any():
                        mean_new = dist_params[0]
                        d2 = (mean_new - ref_mean).pow(2)
                        if self.anchor_legs_only and d2.shape[-1] == 16:   # per leg [hip, thigh, calf, wheel]: drop wheels
                            d2 = d2.view(-1, 4, 4)[:, :, :3].reshape(d2.shape[0], 12)
                        anchor = (d2.sum(dim=-1) * straight.float()).sum() \
                            / straight.float().sum().clamp(min=1.0)
                        acc["anchor_frac"] = acc.get("anchor_frac", 0.0) + straight.float().mean().item()
                        loss = loss + self.anchor_coef * anchor
                        acc["anchor"] = acc.get("anchor", 0.0) + anchor.item()
                    # v16 (2026-12-01): trust region toward the warm-start actor on every sample the straight anchor does not
                    # cover, EXCEPT flat ground with cmd vx > 1 (flat top speed and turning at speed stay free). H fine-tunes
                    # lost blocks / harsh safety within 100 it (falls 3 -> 11-13): this holds the warm start's terrain legs.
                    if self.anchor_tr_coef > 0.0:
                        flat = obs_b["anchor"][:, 0] > 0.5 if "anchor" in obs_b.keys() else torch.zeros_like(straight)
                        tr = ~straight & ~(flat & (cmd[:, 0] > 1.0))
                        if tr.any():
                            d2t = (dist_params[0] - ref_mean).pow(2)
                            if self.anchor_legs_only and d2t.shape[-1] == 16:
                                d2t = d2t.view(-1, 4, 4)[:, :, :3].reshape(d2t.shape[0], 12)
                            trl = (d2t.sum(dim=-1) * tr.float()).sum() / tr.float().sum().clamp(min=1.0)
                            loss = loss + self.anchor_tr_coef * trl
                            acc["anchor_tr"] = acc.get("anchor_tr", 0.0) + trl.item()
                            acc["anchor_tr_frac"] = acc.get("anchor_tr_frac", 0.0) + tr.float().mean().item()

                fast_m = None
                if (self._teacher is not None or self._teacher2 is not None) and "anchor" in obs_b.keys():
                    cmd_d = self._newest_cmd(obs_b)
                    fast_m = (obs_b["anchor"][:, 0] > 0.5) & (cmd_d[:, 0] > self.fast_vx) & (cmd_d[:, 1].abs() <= 0.1) \
                        & (cmd_d[:, 2].abs() <= 0.1)
                    if self.fast_vmeas > 0.0 and obs_b["anchor"].shape[-1] >= 2:   # measured speed (launch stays safe-teacher)
                        fast_m = fast_m & (obs_b["anchor"][:, 1] >= self.fast_vmeas)
                    if "rcap" in obs_b.keys():   # stage R: no fast-dash teacher on a capped wheel
                        fast_m = fast_m & (obs_b["rcap"][:, 0] < 0.5)
                if self._teacher2 is not None and fast_m is not None and fast_m.any():
                    with torch.no_grad():
                        t2 = self._teacher2(obs_b["actor"].float())
                    d2f = (dist_params[0] - t2).pow(2).view(-1, 4, 4)[:, :, :3].reshape(t2.shape[0], 12)
                    dlf = (d2f.sum(dim=-1) * fast_m.float()).sum() / fast_m.float().sum().clamp(min=1.0)
                    loss = loss + self.distill2_coef * dlf
                    acc["distill_fast"] = acc.get("distill_fast", 0.0) + dlf.item()
                    acc["distill_fast_frac"] = acc.get("distill_fast_frac", 0.0) + fast_m.float().mean().item()
                if self.wdist_coef > 0.0 and self._teacher2 is not None:
                    xo = obs_b["actor"].float()
                    with torch.no_grad():
                        tw = self._teacher2(xo).view(-1, 4, 4)[:, :, 3] * 5.0
                        wv = xo[:, [self.wdist_off + j for j in (3, 7, 11, 15)]] / 0.05
                        up = (14.0 * (1.0 - wv / 45.0)).clamp(0.0, 14.0)
                        dn = (14.0 * (1.0 + wv / 45.0)).clamp(0.0, 14.0)
                        tgt = torch.minimum(torch.maximum(tw, wv - self.wdist_frac * dn / 0.5), wv + self.wdist_frac * up / 0.5) / 5.0
                        if not self._wdist_logged:
                            self._wdist_logged = True
                            print(f"[PlanAPPO] v18 wheel distill: obs wheel speed |w| mean {wv.abs().mean():.2f} max {wv.abs().max():.2f} rad/s; "
                                  f"teacher target clipped in {(tgt * 5.0 != tw).float().mean() * 100:.1f}% of wheel samples", flush=True)
                    sw = dist_params[0].view(-1, 4, 4)[:, :, 3]
                    if self.wdist_mask:
                        cm = (tgt * 5.0 != tw).float()
                        wl = ((sw - tgt).pow(2) * cm).sum() / cm.sum().clamp(min=1.0)
                    else:
                        wl = (sw - tgt).pow(2).sum(dim=-1).mean()
                    loss = loss + self.wdist_coef * wl
                    acc["wheel_distill"] = acc.get("wheel_distill", 0.0) + wl.item()
                if self._teacher is not None and "anchor" in obs_b.keys():
                    if self.distill_region == "all":
                        rough = torch.ones_like(obs_b["anchor"][:, 0], dtype=torch.bool)
                    else:
                        rough = (~fast_m) if self.distill_region == "notfast" else (obs_b["anchor"][:, 0] <= 0.5)
                    if self.v19_dist_excl:
                        _y, _l = self._v19_regimes(obs_b, self._newest_cmd(obs_b))
                        rough = rough & ~(_y | _l)
                    if rough.any():
                        with torch.no_grad():
                            t_act = self._teacher(obs_b["actor"].float())
                        d2d = (dist_params[0] - t_act).pow(2).view(-1, 4, 4)[:, :, :3]
                        if self.v19_splayfree:   # v9d3 hip copy on the common mode only (v9d3 splays: no splay copy)
                            dd_ = (dist_params[0] - t_act).view(-1, 4, 4)[:, :, 0]
                            cf_, cr_ = 0.5 * (dd_[:, 0] + dd_[:, 1]), 0.5 * (dd_[:, 2] + dd_[:, 3])
                            d2d = d2d.clone()
                            d2d[:, :, 0] = torch.stack([cf_, cf_, cr_, cr_], dim=-1).square()
                        d2d = d2d * d2d.new_tensor(self.distill_jw)
                        if self.v19_dist_hip_rough:   # v19: keep the v9d3 hip copy on terrain, drop it on flat ground (the splay)
                            hw_ = (obs_b["anchor"][:, 0] <= 0.5).to(d2d.dtype).view(-1, 1)
                            d2d = torch.cat([d2d[:, :, :1] * hw_.unsqueeze(-1), d2d[:, :, 1:]], dim=-1)
                        d2d = d2d.reshape(t_act.shape[0], 12)
                        dl = (d2d.sum(dim=-1) * rough.float()).sum() / rough.float().sum().clamp(min=1.0)
                        loss = loss + self.distill_coef * dl
                        acc["distill"] = acc.get("distill", 0.0) + dl.item()
                        acc["distill_frac"] = acc.get("distill_frac", 0.0) + rough.float().mean().item()

                if self._hab_teacher is not None:
                    _y, _l = self._v19_regimes(obs_b, self._newest_cmd(obs_b))
                    xo = obs_b["actor"].float()
                    with torch.no_grad():
                        th = self._hab_teacher(xo)
                        ty = th if self._yaw_teacher is self._hab_teacher else self._yaw_teacher(xo)
                    mu = dist_params[0]
                    d2h = (mu - th).pow(2).view(-1, 4, 4)[:, :, :3]
                    if self.v19_hip_coef > 0.0:
                        if self.v19_hip_flat and "anchor" in obs_b.keys():
                            hm = (obs_b["anchor"][:, 0] > 0.5).float()
                            if self.v19_hip_wzmax > 0.0:
                                hm = hm * (self._newest_cmd(obs_b)[:, 2].abs() <= self.v19_hip_wzmax).float()
                            lh = (d2h[:, :, 0].sum(-1) * hm).sum() / hm.sum().clamp(min=1.0)
                        else:
                            lh = d2h[:, :, 0].sum(-1).mean()
                        loss = loss + self.v19_hip_coef * lh
                        acc["v19_hip"] = acc.get("v19_hip", 0.0) + lh.item()
                    if self.v19_hab_coef > 0.0 and _l.any():
                        ll = (d2h.sum(dim=(1, 2)) * _l.float()).sum() / _l.float().sum().clamp(min=1.0)
                        loss = loss + self.v19_hab_coef * ll
                        acc["v19_launch"] = acc.get("v19_launch", 0.0) + ll.item()
                    if self.v19_yaw_coef > 0.0 and _y.any():
                        d2y = (mu - ty).pow(2).view(-1, 4, 4)[:, :, :3]
                        ly = (d2y.sum(dim=(1, 2)) * _y.float()).sum() / _y.float().sum().clamp(min=1.0)
                        loss = loss + self.v19_yaw_coef * ly
                        acc["v19_yaw"] = acc.get("v19_yaw", 0.0) + ly.item()

                if self.v19_splay_fb > 0.0 and "anchor" in obs_b.keys() and dist_params[0].shape[-1] == 16:
                    c_ = self._newest_cmd(obs_b)
                    m_ = ((obs_b["anchor"][:, 0] > 0.5) & (c_[:, 0] >= self.v19_splay_vmin) & (c_[:, 0] <= self.v19_splay_vmax)
                          & (c_[:, 1].abs() < 0.3) & (c_[:, 2].abs() <= self.v19_splay_wzmax)).float()
                    ao_ = obs_b["actor"]; mlp_ = self.actor.mlp
                    fr_ = ao_[:, mlp_.frame_index].view(ao_.shape[0], mlp_.history, mlp_.frame_dim)[:, -1]
                    q_ = fr_[:, 9:25]   # joint_pos_rel (default hip = 0), DHAV1W_TERM_DIMS (3, 3, 3, 16, ...)
                    a_ = dist_params[0]
                    with torch.no_grad():
                        if self._ref_actor is not None:
                            self._ref_actor(obs_b, stochastic_output=True)
                            ra_ = self._ref_actor.output_distribution_params[0].detach()
                        else:
                            ra_ = a_.detach()
                    lf_ = 0.0
                    for l_, r_ in ((0, 4), (8, 12)):
                        qraw_ = 0.5 * (q_[:, l_] - q_[:, r_])
                        m_ = m_ * (qraw_.abs() < 0.35).float()
                        qs_ = torch.sign(qraw_) * torch.relu(qraw_.abs() - 0.02)
                        as_ = 0.5 * (a_[:, l_] - a_[:, r_])
                        tgt_ = (0.5 * (ra_[:, l_] - ra_[:, r_]) - self.v19_splay_gain * qs_ / 0.125).clamp(-2.0, 2.0)
                        lf_ = lf_ + (as_ - tgt_).square()
                    lsf_ = (lf_ * m_).sum() / m_.sum().clamp(min=1.0)
                    loss = loss + self.v19_splay_fb * lsf_
                    if self.v19_splay_turn > 0.0:
                        mt_ = ((obs_b["anchor"][:, 0] > 0.5) & (c_[:, 0] >= 1.0) & (c_[:, 0] <= self.v19_splay_turn_vmax)
                               & (c_[:, 2].abs() > self.v19_splay_wzmax)
                               & (c_[:, 2].abs() < 0.5) & (c_[:, 1].abs() < 0.3)).float()
                        lt_ = 0.0
                        for k_, (l_, r_) in enumerate(((0, 4), (8, 12))):
                            tt_ = 0.5 * (ra_[:, l_] - ra_[:, r_])
                            if self.v19_splay_turn_q is not None:
                                qe_ = 0.5 * (q_[:, l_] - q_[:, r_]) - self.v19_splay_turn_q[k_]
                                tt_ = (tt_ - self.v19_splay_gain * qe_ / 0.125).clamp(-2.0, 2.0)
                            lt_ = lt_ + (0.5 * (a_[:, l_] - a_[:, r_]) - tt_).square()
                        ltt_ = (lt_ * mt_).sum() / mt_.sum().clamp(min=1.0)
                        loss = loss + self.v19_splay_turn * ltt_
                        acc["v19_splay_turn"] = acc.get("v19_splay_turn", 0.0) + ltt_.item()
                        acc["v19_splay_turn_frac"] = acc.get("v19_splay_turn_frac", 0.0) + mt_.mean().item()
                    acc["v19_splay_fb"] = acc.get("v19_splay_fb", 0.0) + lsf_.item()
                    acc["v19_splay_frac"] = acc.get("v19_splay_frac", 0.0) + m_.mean().item()
                    if not getattr(self, "_v19_fb_logged", False):
                        self._v19_fb_logged = True
                        mm_ = m_ > 0
                        print(f"[PlanAPPO] v19 splay feedback: rolling share {m_.mean().item():.3f}, joint splay front/rear mean "
                              f"{(0.5 * (q_[mm_, 0] - q_[mm_, 4])).mean().item():.3f} / {(0.5 * (q_[mm_, 8] - q_[mm_, 12])).mean().item():.3f} rad, "
                              f"action splay front/rear {(0.5 * (a_[mm_, 0] - a_[mm_, 4])).mean().item():.3f} / "
                              f"{(0.5 * (a_[mm_, 8] - a_[mm_, 12])).mean().item():.3f}", flush=True)
                if self.v19_splay_act > 0.0 and "anchor" in obs_b.keys() and dist_params[0].shape[-1] == 16:
                    c_ = self._newest_cmd(obs_b)
                    m_ = ((obs_b["anchor"][:, 0] > 0.5) & (c_[:, 0] >= self.v19_splay_vmin) & (c_[:, 0] <= self.v19_splay_vmax)
                          & (c_[:, 1].abs() < 0.3) & (c_[:, 2].abs() < 0.3)).float()
                    a_ = dist_params[0]
                    sp_ = (0.5 * (a_[:, 0] - a_[:, 4])).square() + (0.5 * (a_[:, 8] - a_[:, 12])).square()
                    ls_ = (sp_ * m_).sum() / m_.sum().clamp(min=1.0)
                    loss = loss + self.v19_splay_act * ls_
                    acc["v19_splay_act"] = acc.get("v19_splay_act", 0.0) + ls_.item()
                    acc["v19_splay_frac"] = acc.get("v19_splay_frac", 0.0) + m_.mean().item()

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

                # Privileged routing loss
                if self.routing_loss_coef > 0.0 and hasattr(self.actor, "last_gate"):
                    gate = self.actor.last_gate
                    cmd = self._newest_cmd(obs_b)
                    if "anchor" in obs_b.keys():          # privileged flat-ground label (scratch6.terrain_flat)
                        flat = obs_b["anchor"][:, 0] > 0.5
                    else:
                        flat = torch.ones(cmd.shape[0], dtype=torch.bool, device=self.device)
                    rough = ~flat
                    flat_dash = flat & (cmd[:, 0] >= 3.0) & (cmd[:, 2].abs() < 0.05)
                    l_route = torch.tensor(0.0, device=self.device)
                    # Condition 1: rough terrain -> terrain expert >= 0.6
                    if rough.any() and self.route_rough_expert < gate.shape[-1]:
                        short_r = torch.clamp(self.route_target - gate[:, self.route_rough_expert], min=0.0).pow(2)
                        l_route = l_route + (short_r * rough.float()).sum() / rough.float().sum().clamp(min=1.0)

                    # Condition 2: flat sprint -> terrain expert(s) <= 0.1
                    if flat_dash.any():
                        if self.route_rough_expert < gate.shape[-1]:
                            excess_f = torch.clamp(gate[:, self.route_rough_expert] - 0.1, min=0.0).pow(2)
                            l_route = l_route + (excess_f * flat_dash.float()).sum() / flat_dash.float().sum().clamp(min=1.0)
                        if self.route_turn_expert >= 0 and self.route_turn_expert < gate.shape[-1]:
                            excess_t = torch.clamp(gate[:, self.route_turn_expert] - 0.1, min=0.0).pow(2)
                            l_route = l_route + (excess_t * flat_dash.float()).sum() / flat_dash.float().sum().clamp(min=1.0)

                    # Condition 3: turning / in-place -> turning expert >= 0.6 (only when a dedicated turning expert exists)
                    turning = cmd[:, 2].abs() > 0.05
                    if self.route_turn_expert >= 0 and turning.any() and self.route_turn_expert < gate.shape[-1]:
                        short_t = torch.clamp(self.route_target - gate[:, self.route_turn_expert], min=0.0).pow(2)
                        l_route = l_route + (short_t * turning.float()).sum() / turning.float().sum().clamp(min=1.0)

                    loss = loss + self.routing_loss_coef * l_route
                    acc["route"] = acc.get("route", 0.0) + l_route.item()

                # Mirror symmetry loss
                if self.mirror_coef > 0.0 and hasattr(self.actor, "mirror_loss"):
                    l_mirror = self.actor.mirror_loss(obs_b["actor"] if isinstance(obs_b, (TensorDict, dict)) else obs_b)
                    loss = loss + self.mirror_coef * l_mirror
                    acc["mirror"] = acc.get("mirror", 0.0) + l_mirror.item()

                if self.est_coef > 0.0 and getattr(self.actor, "est_decoder", None) is not None \
                        and self.recon_group in obs_b.keys() \
                        and any(p.requires_grad for p in self.actor.est_decoder.parameters()):
                    est_loss = self.actor.estimator_loss(obs_b[self.recon_group])
                    loss = loss + self.est_coef * est_loss
                    acc["est"] = acc.get("est", 0.0) + est_loss.item()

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
