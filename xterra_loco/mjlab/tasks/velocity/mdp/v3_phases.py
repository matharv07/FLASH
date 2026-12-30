"""v3 phased curriculum (docs/PLAN_V3_EXECUTION.md, "phased curriculum", 2026-11-19).

One controller moves a run through phases gated on MEASURED competence, never on iteration count alone:

  R  roll      rolling to ~3 m/s (imitation, then relaxation)                exit: real speed >= r_exit_speed
  S  stride    flat ground, command held in the stride band, stride reference imitated at full weight, then
               relaxed; wheel-down / CoT terms off, smoothness relaxed       exit: rear thigh swing >= s_exit_swing
                                                                                   and real speed >= s_exit_speed
  P  push      adaptive commands: ceiling = measured top speed + lead (<= 1 m/s); penalties ramp back
                                                                              exit: real speed plateau or >= p_exit_speed
  T  terrain   (separate task with full terrain) full hardware randomisation  exit: falls low, speed retained
  H  hardware  CaT strength and wheel-down / CoT terms to full

Two pieces:
* ``phase_metrics`` (step event): every policy step accumulates, over envs that are in a steady at-speed state
  (forward command >= 0.9 x ceiling, >= ``settle_s`` since the command was set, flat tile if a scan sensor exists),
  the real forward speed and the rear-thigh peak-to-peak swing over a 1 s window.
* ``phase_controller`` (curriculum term): every ``every_iters`` it reads those numbers, decides the phase, and
  sets the command ceiling and lanes, the reward weights (from captured base weights, like the IRRL schedule),
  the hardware randomisation width (``env._xt_hw.width``) and CaT p_max (``env._xt_v3["p_max"]``).
  It replaces the ``speed_levels``, ``reward_phases`` and ``v3_competence`` curriculum terms.

Phase state is mirrored into ``env._xt_v3c_phase`` etc., which the runner persists in checkpoints.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import v3 as v3m

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
PHASES = ("R", "S", "P", "T", "H")
_REAR_THIGHS = ("RL_thigh_joint", "RR_thigh_joint")

# reward scale per phase (multiplies the base weight); missing terms keep x1.
# "mimic" = the imitation term; the R / S imitation sub-phases override everything (see _weights).
PHASE_SCALES = {
    "R": {"wheel_ground_share": 0.0, "electrical_cot": 0.0, "diagonal_support": 0.0},
    "S": {"wheel_ground_share": 0.0, "electrical_cot": 0.0, "smoothness": 0.3, "wheel_action_smoothness": 0.3},
    "P": {"wheel_ground_share": 0.0},            # electrical_cot and smoothness ramp with the ceiling (see _weights)
    "T": {"wheel_ground_share": 0.5},
    "H": {},
}
STABILITY_TERMS = ("flat_orientation", "base_height")   # kept on during imitation sub-phases (legacy STRIDE_KEEP_TERMS)


def _ps(env: "ManagerBasedRlEnv") -> dict:
    s = getattr(env, "_xt_phase", None)
    if s is None:
        s = {"phase": None, "phase_it": 0.0, "last_it": -1e9, "v_sum": 0.0, "v_cnt": 0.0, "sw_sum": 0.0,
             "sw_cnt": 0.0, "v_real": float("nan"), "swing": float("nan"), "v_hist": [], "ceiling": None,
             "base_w": None, "term_ema": 0.0}
        env._xt_phase = s
    return s


# ============================================================ metrics (step event)
def phase_metrics(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    command_name: str = "twist",
    settle_s: float = 3.0,
    window_s: float = 1.0,
    flat_sensor: str = "terrain_scan",
    flat_tol: float = 0.03,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    s = _ps(env)
    asset = env.scene[asset_cfg.name]
    n, d = env.num_envs, env.device
    if "thigh_ids" not in s:
        ids, _ = asset.find_joints(list(_REAR_THIGHS), preserve_order=True)
        s["thigh_ids"] = torch.as_tensor(ids, device=d, dtype=torch.long)
        w = max(2, int(round(window_s / float(env.step_dt))))
        s["buf"] = torch.zeros(w, n, len(ids), device=d)
        s["buf_i"] = 0
        s["since"] = torch.zeros(n, device=d)
        s["prev_cmd"] = torch.zeros(n, 3, device=d)
    q = asset.data.joint_pos[:, s["thigh_ids"]]
    s["buf"][s["buf_i"] % s["buf"].shape[0]] = q
    s["buf_i"] += 1
    cmd = env.command_manager.get_command(command_name)[:, :3]
    changed = (cmd - s["prev_cmd"]).abs().amax(-1) > 1e-3
    fresh = env.episode_length_buf <= 1
    s["since"] = torch.where(changed | fresh, torch.zeros_like(s["since"]), s["since"] + float(env.step_dt))
    s["prev_cmd"] = cmd.clone()
    ceil = s["ceiling"] if s["ceiling"] is not None else float(cmd[:, 0].max())
    steady = (cmd[:, 0] >= 0.9 * ceil) & (s["since"] >= settle_s) & (cmd[:, 2].abs() < 0.1)
    if s["buf_i"] < s["buf"].shape[0]:
        steady = steady & False
    try:
        from xterra_loco.mjlab.tasks.velocity.mdp import scratch6 as s6
        if flat_sensor in env.scene.sensors:
            steady = steady & (s6.terrain_flat(env, flat_sensor, flat_tol).squeeze(-1) > 0.5)
    except Exception:  # noqa: BLE001
        pass
    k = steady.float()
    cnt = float(k.sum())
    if cnt > 0:
        vx = asset.data.root_link_lin_vel_b[:, 0]
        p2p = (s["buf"].amax(0) - s["buf"].amin(0)).mean(-1)
        s["v_sum"] += float((vx * k).sum())
        s["v_cnt"] += cnt
        s["sw_sum"] += float((p2p * k).sum())
        s["sw_cnt"] += cnt


# ============================================================ controller (curriculum term)
def _set_weights(env, s: dict, scales: dict[str, float], mimic_scale: float, task_scale: float) -> None:
    rm = env.reward_manager
    if s["base_w"] is None:
        s["base_w"] = {n: rm.get_term_cfg(n).weight for n in rm.active_terms}
    for name, w in s["base_w"].items():
        if name == s["mimic_term"]:
            sc = mimic_scale
        elif name in STABILITY_TERMS:
            sc = scales.get(name, 1.0)
        else:
            sc = scales.get(name, 1.0) * task_scale
        rm.get_term_cfg(name).weight = w * sc if abs(w * sc) > 0 else 1e-6   # zero weight would freeze stateful terms


def _set_command(env, command_name: str, ceiling: float, atcap: float, band: float, back_max: float = 1.5) -> None:
    term = env.command_manager.get_term(command_name)
    term.cfg.ranges.lin_vel_x = (-min(back_max, ceiling), ceiling)
    term.cfg.rel_atcap_envs = atcap
    term.cfg.atcap_band_frac = band
    env._xt_speed_cap = ceiling   # read by mimic / logging code that expects the legacy cap attribute


def phase_controller(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    mimic_term: str = "trot_roll_mimic",
    start_phase: str = "R",
    every_iters: int = 20,
    steps_per_iter: int = 24,
    min_samples: float = 2000.0,
    # R
    r_ceiling: float = 3.0, r_imit_iters: int = 300, r_relax_iters: int = 200, r_mimic_final: float = 0.5,
    r_exit_speed: float = 2.8,
    # S
    s_speed: float = 4.2, s_atcap: float = 0.5, s_imit_iters: int = 300, s_relax_iters: int = 200,
    s_mimic_final: float = 0.5, s_exit_swing: float = 0.5, s_exit_speed: float = 4.0, s_width: float = 0.3,
    # P
    p_lead: float = 0.6, p_max_ceiling: float = 6.5, p_exit_speed: float = 5.5, p_plateau_iters: int = 400,
    p_plateau_gain: float = 0.05, p_width: tuple[float, float] = (0.3, 0.7),
    # T / H
    t_width: tuple[float, float] = (0.7, 1.0), t_exit_term: float = 0.05, t_iters_min: int = 400,
    h_pmax: float = 0.25,
) -> dict[str, torch.Tensor]:
    s = _ps(env)
    s["mimic_term"] = mimic_term
    v3s = v3m._v3(env)
    st = getattr(env, "_xt_hw", None)
    it = env.common_step_counter / max(steps_per_iter, 1)
    if s["phase"] is None:
        s["phase"] = str(getattr(env, "_xt_v3c_phase", start_phase))
        s["phase_it"] = float(getattr(env, "_xt_v3c_phase_it", it))
        s["ceiling"] = float(getattr(env, "_xt_v3c_ceiling", r_ceiling if s["phase"] == "R" else s_speed))
    if len(env_ids) > 0:
        s["term_ema"] = 0.99 * s["term_ema"] + 0.01 * float(env.termination_manager.terminated[env_ids].float().mean())

    # ---- read metrics every every_iters
    if it - s["last_it"] >= every_iters and s["v_cnt"] >= min_samples:
        s["last_it"] = it
        s["v_real"] = s["v_sum"] / s["v_cnt"]
        s["swing"] = s["sw_sum"] / max(s["sw_cnt"], 1.0)
        s["v_sum"] = s["v_cnt"] = s["sw_sum"] = s["sw_cnt"] = 0.0
        s["v_hist"].append((it, s["v_real"]))
        s["v_hist"] = s["v_hist"][-200:]
        ph, age = s["phase"], it - s["phase_it"]
        nxt = None
        if ph == "R" and age >= r_imit_iters + r_relax_iters and s["v_real"] >= r_exit_speed:
            nxt = "S"
        elif ph == "S" and age >= s_imit_iters + s_relax_iters and s["swing"] >= s_exit_swing \
                and s["v_real"] >= s_exit_speed:
            nxt = "P"
        elif ph == "P":
            old = [v for (i, v) in s["v_hist"] if it - i >= p_plateau_iters and it - i < p_plateau_iters + every_iters * 2]
            plateau = age >= p_plateau_iters and old and (s["v_real"] - old[-1]) < p_plateau_gain
            if s["v_real"] >= p_exit_speed or plateau:
                nxt = "T"
        elif ph == "T" and age >= t_iters_min and s["term_ema"] < t_exit_term:
            nxt = "H"
        if nxt is not None:
            print(f"[phase_controller] it {it:.0f}: {ph} -> {nxt} (v_real {s['v_real']:.2f}, swing {s['swing']:.2f}, "
                  f"term {s['term_ema']:.3f})", flush=True)
            s["phase"], s["phase_it"] = nxt, it
        # adaptive ceiling in P (and T / H): measured top speed + lead, never below the stride speed
        if s["phase"] in ("P", "T", "H") and math.isfinite(s["v_real"]):
            s["ceiling"] = float(min(p_max_ceiling, max(s_speed, s["v_real"] + p_lead)))

    ph, age = s["phase"], it - s["phase_it"]
    scales = dict(PHASE_SCALES.get(ph, {}))
    mimic, task = 1.0, 1.0
    if ph == "R":
        s["ceiling"] = r_ceiling
        if age < r_imit_iters:
            mimic, task = 1.0, 0.0
        else:
            a = min(1.0, (age - r_imit_iters) / max(r_relax_iters, 1))
            mimic, task = 1.0 + a * (r_mimic_final - 1.0), max(a, 1e-6)
        width, pmax, atcap, band = 0.2, 0.05, 0.3, 0.2
    elif ph == "S":
        s["ceiling"] = s_speed
        if age < s_imit_iters:
            mimic, task = 1.0, 0.0
        else:
            a = min(1.0, (age - s_imit_iters) / max(s_relax_iters, 1))
            mimic, task = 1.0 + a * (s_mimic_final - 1.0), max(a, 1e-6)
        width, pmax, atcap, band = s_width, 0.05, s_atcap, 0.05
    elif ph == "P":
        f = min(1.0, max(0.0, (s["ceiling"] - s_speed) / max(p_max_ceiling - s_speed, 1e-6)))
        mimic = s_mimic_final * (1.0 - f) + 0.1 * f
        scales["electrical_cot"] = f
        scales["smoothness"] = scales["wheel_action_smoothness"] = 0.3 + 0.7 * f
        width, pmax, atcap, band = p_width[0] + f * (p_width[1] - p_width[0]), 0.10, 0.4, 0.15
    elif ph == "T":
        f = min(1.0, age / max(t_iters_min, 1))
        mimic = 0.1
        width, pmax, atcap, band = t_width[0] + f * (t_width[1] - t_width[0]), 0.15, 0.4, 0.15
    else:  # H
        f = min(1.0, age / 400.0)
        mimic = 0.1
        width, pmax, atcap, band = 1.0, 0.15 + f * (h_pmax - 0.15), 0.4, 0.15

    _set_weights(env, s, scales, mimic, task)
    _set_command(env, command_name, s["ceiling"], atcap, band)
    if st is not None:
        st.width = width
    v3s["p_max"] = pmax
    v3s["init"] = True
    env._xt_v3c_phase, env._xt_v3c_phase_it, env._xt_v3c_ceiling = ph, float(s["phase_it"]), float(s["ceiling"])
    env._xt_v3c_width, env._xt_v3c_pmax = float(width), float(pmax)
    return {
        "phase": torch.tensor(float(PHASES.index(ph))),
        "phase_age": torch.tensor(float(age)),
        "v_real": torch.tensor(float(s["v_real"])),
        "rear_thigh_swing": torch.tensor(float(s["swing"])),
        "ceiling": torch.tensor(float(s["ceiling"])),
        "mimic_scale": torch.tensor(float(mimic)),
        "task_scale": torch.tensor(float(task)),
        "hw_width": torch.tensor(float(width)),
        "cat_pmax": torch.tensor(float(pmax)),
        "term_rate": torch.tensor(float(s["term_ema"])),
    }
