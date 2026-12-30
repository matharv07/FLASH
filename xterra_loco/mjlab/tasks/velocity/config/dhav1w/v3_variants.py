"""v3 experiment variants (kept out of v3_env_cfg.py so concurrent edits to the main config do not collide).

V3TeacherFlat: the teacher env on flat / field / rough-field ground only (no blocks or curbs, difficulty <= 0.3),
for warm starts from a V3Teacher checkpoint. Why: the resumed teacher plateaued at ~3.8 m/s real speed (cap 5.3,
at-cap error 0.29 for 1 500 iterations) while its fleet climbed to mean terrain level 3.4 with nothing that lets
it go faster on flat ground; the legacy chain learned its stride on flat / field ground only
(docs/legacy/RUNS.md, v3-Stride). Hypothesis test, not a final recipe: if the real flat speed climbs, terrain
comes back in a later stage; if it does not, the limit is elsewhere (reward balance or the stride reference).

Warm-start settings: no imitation phase (imitation_iters 0), speed cap restarts at 3.0 and climbs by tracking.
"""

from __future__ import annotations

from . import apex_p2_env_cfg as p2
from .v3_env_cfg import dhav1w_v3_teacher_env_cfg, dhav1w_v3_teacher_runner_cfg  # noqa: F401  (runner re-exported)

FLAT_START_CAP = 3.0


def dhav1w_v3_teacher_flat_env_cfg(play: bool = False):
    cfg = dhav1w_v3_teacher_env_cfg(play=play)
    if play:
        return cfg
    p2._hw_terrain(cfg, "flat")              # drops blocks / curbs / slopes, caps difficulty at 0.3
    cfg.curriculum["reward_phases"].params = {**cfg.curriculum["reward_phases"].params,
                                              "imitation_iters": 0, "relax_iters": 0}
    cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params,
                                             "x_start": FLAT_START_CAP, "start_iter": 0}
    cfg.commands["twist"].ranges.lin_vel_x = (-1.0, FLAT_START_CAP)
    return cfg


# Gait A: Long-Stance Rolling Trot screening variant (docs/GAIT_IDEAS_V3.md)
# Duty beta ~0.50 -> 0.45, f ~2.0 -> 2.5 Hz, s_max 0.22 m (wheel clearance > 20 cm, thigh torque margin +5.7 Nm)
GAIT_A_REF = {
    "beta_lo": 0.50,
    "beta_hi": 0.45,
    "f_lo": 2.0,
    "f_hi": 2.5,
    "s_max": 0.22,
    "v_roll": 3.3,
    "v_flo": 4.2,
    "v_fhi": 5.6,
    "v_ref_max": 6.2,
}


def dhav1w_v3_phased_s_gait_a_env_cfg(play: bool = False, physics_5ms: bool = True, s_exit_speed: float = 3.85):
    """V3PhasedS with Gait A (long-stance trot) reference and optional relaxed exit speed."""
    from .v3_phased_env_cfg import dhav1w_v3_phased_env_cfg

    cfg = dhav1w_v3_phased_env_cfg(play=play, start_phase="S", terrain="flat", physics_5ms=physics_5ms)
    if play:
        return cfg
    if "trot_roll_mimic" in cfg.rewards:
        cfg.rewards["trot_roll_mimic"].params.update(GAIT_A_REF)
    if "phase_controller" in cfg.curriculum:
        cfg.curriculum["phase_controller"].params["s_exit_speed"] = s_exit_speed
    return cfg

