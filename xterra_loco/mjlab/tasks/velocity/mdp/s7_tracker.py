"""S7 Gait Tracker (docs/REVERSED_CURRICULA_PLAN.md).

Maintains a ring buffer of joint states over a rolling 0.5 s window (25 steps at 50 Hz dt=0.02s)
to compute:
  * per-leg thigh angle span (max - min) and front vs rear thigh spans;
  * calf velocity as a fraction of nominal no-load speed;
  * contact onset (touchdown detection) for landing synchronization.

Logs fleet metrics to TensorBoard:
  * Gait/rear_span
  * Gait/front_span
  * Gait/calf_pct
  * Gait/touchdown_count
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DHAV1W_NOMINAL_CALF_W_NL = 9.52  # rad/s nominal no-load speed for calf motor
_DEFAULT_WINDOW_STEPS = 25       # 0.5 s at 50 Hz control step


class S7GaitTracker:
    """Rolling window tracker attached to an env instance as ``env._xt_s7_tracker``."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        window_steps: int = _DEFAULT_WINDOW_STEPS,
        calf_w_nl: float = _DHAV1W_NOMINAL_CALF_W_NL,
    ) -> None:
        self.num_envs = num_envs
        self.device = device
        self.window_steps = window_steps
        self.calf_w_nl = calf_w_nl

        # 4 thigh joints in canonical order: FL, FR, RL, RR
        self.thigh_buf = torch.zeros(num_envs, window_steps, 4, device=device)
        self.buf_idx = 0
        self.buf_full = False

        # Last contact state for touchdown edge detection [N, 4]
        self.prev_contacts = torch.zeros(num_envs, 4, dtype=torch.bool, device=device)

        # Cached latest metrics for step-wide reward terms and TensorBoard logging
        self.front_span = torch.zeros(num_envs, device=device)
        self.rear_span = torch.zeros(num_envs, device=device)
        self.per_leg_span = torch.zeros(num_envs, 4, device=device)
        self.calf_pct = torch.zeros(num_envs, device=device)
        self.touchdown_onset = torch.zeros(num_envs, 4, dtype=torch.bool, device=device)

    def update(
        self,
        thigh_pos: torch.Tensor,       # [N, 4] FL, FR, RL, RR thigh joint positions
        calf_vel: torch.Tensor,        # [N, 4] FL, FR, RL, RR calf joint velocities
        contacts: torch.Tensor,        # [N, 4] boolean wheel contact state
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Update buffer with current step observation."""
        if reset_mask is not None and reset_mask.any():
            # Reset ring buffer slices for newly reset environments
            self.thigh_buf[reset_mask] = thigh_pos[reset_mask].unsqueeze(1)
            self.prev_contacts[reset_mask] = contacts[reset_mask]

        # Push thigh pos into ring buffer
        self.thigh_buf[:, self.buf_idx, :] = thigh_pos
        self.buf_idx = (self.buf_idx + 1) % self.window_steps
        if self.buf_idx == 0:
            self.buf_full = True

        valid_buf = self.thigh_buf if self.buf_full else self.thigh_buf[:, : max(self.buf_idx, 1), :]
        thigh_max = valid_buf.max(dim=1).values  # [N, 4]
        thigh_min = valid_buf.min(dim=1).values  # [N, 4]
        self.per_leg_span = thigh_max - thigh_min  # [N, 4]

        # Front: FL(0), FR(1); Rear: RL(2), RR(3)
        self.front_span = 0.5 * (self.per_leg_span[:, 0] + self.per_leg_span[:, 1])
        self.rear_span = 0.5 * (self.per_leg_span[:, 2] + self.per_leg_span[:, 3])

        # Calf % of no-load speed (peak across all 4 calves)
        self.calf_pct = (calf_vel.abs() / self.calf_w_nl).max(dim=-1).values

        # Touchdown detection (0 -> 1 transition)
        self.touchdown_onset = contacts & (~self.prev_contacts)
        self.prev_contacts = contacts.clone()


def get_s7_tracker(
    env: "ManagerBasedRlEnv",
    window_steps: int = _DEFAULT_WINDOW_STEPS,
    calf_w_nl: float = _DHAV1W_NOMINAL_CALF_W_NL,
) -> S7GaitTracker:
    """Retrieve or lazily initialize the singleton S7GaitTracker on the env."""
    tracker = getattr(env, "_xt_s7_tracker", None)
    if tracker is None or tracker.num_envs != env.num_envs:
        tracker = S7GaitTracker(
            num_envs=env.num_envs,
            device=env.device,
            window_steps=window_steps,
            calf_w_nl=calf_w_nl,
        )
        env._xt_s7_tracker = tracker
    return tracker


def update_s7_tracker(
    env: "ManagerBasedRlEnv",
    thigh_cfg: SceneEntityCfg | None = None,
    calf_cfg: SceneEntityCfg | None = None,
    contact_sensor: str = "wheels_ground_contact",
) -> None:
    """Called once per simulation step to keep gait buffer fresh."""
    tracker = get_s7_tracker(env)
    robot: Entity = env.scene["robot"]

    # Once per env step. Several reward terms call this (thigh_stride_mimic, weakest_leg_span,
    # touchdown_rim_match); without the guard each call pushed another sample, so the 0.5 s span
    # window shrank to 0.25 s (Stage A) or 0.17 s (Stages B-F), and every call after the first
    # cleared touchdown_onset, which made touchdown_rim_match read zero on every step.
    step = int(env.common_step_counter)
    if getattr(tracker, "_last_step", None) == step:
        return
    tracker._last_step = step

    # Cache exact joint indices for thigh and calf joints
    if getattr(tracker, "_thigh_ids", None) is None:
        thigh_names = [f"{l}_thigh_joint" for l in ("FL", "FR", "RL", "RR")]
        tracker._thigh_ids = [robot.find_joints(n)[0][0] for n in thigh_names]
        calf_names = [f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")]
        tracker._calf_ids = [robot.find_joints(n)[0][0] for n in calf_names]

    qpos = robot.data.joint_pos[:, tracker._thigh_ids]
    qvel = robot.data.joint_vel[:, tracker._calf_ids]

    sensor = env.scene[contact_sensor]
    contacts = sensor.data.found > 0  # [N, 4]

    reset_mask = env.episode_length_buf <= 1
    tracker.update(qpos, qvel, contacts, reset_mask=reset_mask)

