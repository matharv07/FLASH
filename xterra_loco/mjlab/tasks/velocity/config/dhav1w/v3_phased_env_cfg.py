"""v3 phased-curriculum tasks (mdp/v3_phases.py). Same env as V3Teacher (eval physics, hardware layer, CaT, reward set),
with the speed / IRRL / competence curricula replaced by one phase controller gated on measured real speed and
rear-thigh swing.

  xTerra-Mjlab-Velocity-V3Phased-Dhav1w        from scratch: R -> S -> P on flat / field ground
  xTerra-Mjlab-Velocity-V3PhasedS-Dhav1w       warm start (a rolling teacher): starts at S
  xTerra-Mjlab-Velocity-V3PhasedS5ms-Dhav1w    as V3PhasedS at 5 ms physics (screening, ~2x faster)
  xTerra-Mjlab-Velocity-V3PhasedT-Dhav1w       full terrain stage: starts at T (warm start from a P-phase teacher)

Runner: the V3Teacher runner with per-joint std caps (legs 1.0, wheels 0.6) and entropy 0.005 (the legacy
stage-runner fix for wheel-std blow-up).
"""

from __future__ import annotations

import dataclasses

from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import v3_phases as vp

from . import apex_p2_env_cfg as p2
from .v3_env_cfg import dhav1w_v3_teacher_env_cfg, dhav1w_v3_teacher_runner_cfg


def _physics_5ms(cfg) -> None:
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    cfg.scene.sensors = tuple(dataclasses.replace(s, history_length=4)
                              if getattr(s, "history_length", 0) and s.history_length > 1 else s
                              for s in (cfg.scene.sensors or ()))
    robot = cfg.scene.entities["robot"]
    acts = []
    for a in robot.articulation.actuators:
        wheel = any("wheel" in e for e in a.target_names_expr)
        acts.append(dataclasses.replace(a, delay_min_lag=0 if wheel else 1, delay_max_lag=4))   # 0/5-20 ms
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))


def dhav1w_v3_phased_env_cfg(play: bool = False, start_phase: str = "R", terrain: str = "flat",
                             physics_5ms: bool = False):
    cfg = dhav1w_v3_teacher_env_cfg(play=play)
    if physics_5ms:
        _physics_5ms(cfg)
    if play:
        return cfg
    if terrain == "flat":
        p2._hw_terrain(cfg, "flat")          # flat / field / rough-field, difficulty <= 0.3
    for k in ("speed_levels", "reward_phases", "v3_competence"):
        cfg.curriculum.pop(k, None)
    cfg.curriculum["phase_controller"] = CurriculumTermCfg(func=vp.phase_controller, params={
        "start_phase": start_phase, "steps_per_iter": p2.STEPS_PER_ITER})
    cfg.events["phase_metrics"] = EventTermCfg(mode="step", func=vp.phase_metrics, params={})
    start_ceiling = 3.0 if start_phase == "R" else 4.2
    cfg.commands["twist"].ranges.lin_vel_x = (-1.0, start_ceiling)
    return cfg


def dhav1w_v3_phased_runner_cfg():
    cfg = dhav1w_v3_teacher_runner_cfg()
    leg_wheel = lambda leg, wheel: [leg, leg, leg, wheel] * 4  # noqa: E731
    cfg.actor.distribution_cfg = {
        "class_name": "xterra_loco.mjlab.rl.plan_a_model:ClampedGaussianDistribution",
        "init_std": leg_wheel(0.8, 0.5), "std_min": 0.1, "std_max": leg_wheel(1.0, 0.6),
    }
    cfg.algorithm.entropy_coef = 0.005
    return cfg
