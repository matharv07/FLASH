"""v3 MDP terms (docs/PLAN_V3_EXECUTION.md P0.5 / P0.6).

* ``cat_delta``: Constraints-as-Terminations (Chane-Sane et al. 2024). Each constraint's violation c_i >= 0 is
  scaled by an EMA of its batch maximum, and delta = max_i p_max * clip(c_i / c_i_max, 0, 1) is the
  probability that the episode "ends" here. It is returned as a 1-D observation group ``cat`` that neither
  the actor nor the critic reads. ``rl/v3_ppo.CaTPPO`` uses (1 - delta) as a soft continuation factor in GAE,
  so there are no extra resets. Violation rates are logged by ``v3_competence``.
* ``wheel_ground_share``: share of wheels on the ground at speed (old policies hop: wheel duty 0.25).
* ``v3_competence``: one controller, keyed to competence rather than iteration count. Every ``every_iters``
  it reads the at-cap tracking error, the termination rate and the constraint-violation rate, then raises
  the hardware randomisation width (``env._xt_hw.width``) and CaT p_max, and fades the imitation term as the
  speed cap passes the reference's useful range.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.dc_actuator import dc_motor_clip
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import motor_model as MM
from xterra_loco.mjlab.tasks.velocity.mdp import hw

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _v3(env: "ManagerBasedRlEnv") -> dict:
    s = getattr(env, "_xt_v3", None)
    if s is None:
        s = {"p_max": 0.05, "cmax": {}, "viol": {}, "prev_tau": None, "term_ema": 0.0, "last_it": -1e9,
             "mimic_f": 1.0}
        env._xt_v3 = s
    return s


# ============================================================ constraints
def _constraint_values(env: "ManagerBasedRlEnv", asset, st: "hw.HwState", speed_frac_leg: float,
                       speed_frac_calf: float, envelope_frac: float, slew_limit: float, thermal_leg: float,
                       thermal_wheel: float, tilt_deg: float, impact_bw: float, selfcontact_n: float,
                       contact_sensor: str, selfcol_sensor: str) -> dict[str, torch.Tensor]:
    data = asset.data
    nj = st.kcu.numel()
    out: dict[str, torch.Tensor] = {}
    zero = torch.zeros(env.num_envs, device=env.device)

    # joint speed vs the battery-scaled no-load speed, and PD request outside the motor envelope
    spd, env_v = zero.clone(), zero.clone()
    for act in asset.actuators:
        vl = getattr(act, "velocity_limit_motor", None)
        if vl is None or getattr(act, "saturation_effort", None) is None:
            continue
        ids = act.target_ids
        names = [asset.joint_names[int(i)] for i in ids]
        if all("wheel" in n for n in names):
            continue
        frac = torch.tensor([speed_frac_calf if "calf" in n else speed_frac_leg for n in names], device=env.device)
        qd = data.joint_vel[:, ids]
        vn = MM.net_noload(act)   # net no-load (the actuator-side limit carries the passive-loss compensation)
        spd = torch.maximum(spd, (torch.relu(qd.abs() - frac * vn) / vn).amax(-1))
        pos = data.joint_pos[:, ids]
        tau = act.stiffness * (data.joint_pos_target[:, ids] - pos) + act.damping * (data.joint_vel_target[:, ids] - qd)
        clipped = dc_motor_clip(tau, act.saturation_effort, act.velocity_limit_motor, act.force_limit, qd)
        env_v = torch.maximum(env_v, (torch.relu((tau - clipped).abs() - envelope_frac * act.force_limit)
                                      / act.force_limit).amax(-1))
    out["joint_speed"], out["pd_envelope"] = spd, env_v

    # torque slew at the control step (applied leg torque)
    s = _v3(env)
    tau_all = data.qfrc_actuator[:, :nj]
    legs = torch.tensor([("wheel" not in n) for n in asset.joint_names[:nj]], device=env.device)
    if s["prev_tau"] is not None and s["prev_tau"].shape == tau_all.shape:
        rate = (tau_all - s["prev_tau"]).abs()[:, legs] / float(env.step_dt)
        rate = torch.where((env.episode_length_buf <= 1)[:, None], torch.zeros_like(rate), rate)
        out["torque_slew"] = (torch.relu(rate - slew_limit) / slew_limit).amax(-1)
    else:
        out["torque_slew"] = zero.clone()
    s["prev_tau"] = tau_all.detach().clone()

    # thermal: RMS torque over ~3 s against a share of peak (legs) or an absolute (wheels)
    rms = st.tau2.sqrt()
    lim = torch.where(legs, thermal_leg * st.peak, torch.full_like(st.peak, thermal_wheel))
    out["thermal"] = (torch.relu(rms - lim) / lim).amax(-1)

    # orientation
    g = data.projected_gravity_b
    tilt = torch.acos((-g[:, 2]).clamp(-1.0, 1.0))
    out["tilt"] = torch.relu(tilt - math.radians(tilt_deg)) / math.radians(tilt_deg)

    # wheel impact and self-contact (if the sensors exist)
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1)
    try:
        f = env.scene[contact_sensor].data.force
        fn = f.reshape(env.num_envs, -1, 3)[..., 2].abs().amax(-1)
        out["impact"] = torch.relu(fn - impact_bw * mass * hw.G) / (impact_bw * mass * hw.G)
    except Exception:  # noqa: BLE001
        out["impact"] = zero.clone()
    try:
        sc = env.scene[selfcol_sensor].data
        fh = sc.force_history if getattr(sc, "force_history", None) is not None else sc.force
        fs = torch.norm(fh, dim=-1).reshape(env.num_envs, -1).amax(-1)
        out["self_contact"] = torch.relu(fs - selfcontact_n) / selfcontact_n
    except Exception:  # noqa: BLE001
        out["self_contact"] = zero.clone()
    return out


def cat_delta(
    env: "ManagerBasedRlEnv",
    speed_frac_leg: float = 0.85,
    speed_frac_calf: float = 0.90,
    envelope_frac: float = 0.10,
    # Control-step (20 ms) resolution. The 6 300 N.m/s target in TARGET_METRICS is at the benchmark's 0.5 ms
    # resolution; at 20 ms the legacy policies' p99 is ~1 400 N.m/s (analysis/smooth_probe, 'slew50').
    slew_limit: float = 2000.0,
    thermal_leg: float = 0.45,
    thermal_wheel: float = 4.5,
    tilt_deg: float = 35.0,
    impact_bw: float = 3.0,
    selfcontact_n: float = 20.0,
    ema: float = 0.97,
    contact_sensor: str = "wheels_ground_contact",
    selfcol_sensor: str = "self_collision",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    st = hw.state(env, asset_cfg)
    s = _v3(env)
    c = _constraint_values(env, asset, st, speed_frac_leg, speed_frac_calf, envelope_frac, slew_limit,
                           thermal_leg, thermal_wheel, tilt_deg, impact_bw, selfcontact_n, contact_sensor,
                           selfcol_sensor)
    delta = torch.zeros(env.num_envs, device=env.device)
    for name, v in c.items():
        v = torch.nan_to_num(v, nan=0.0, posinf=0.0)
        vmax = float(v.max())
        prev = s["cmax"].get(name, 0.0)
        s["cmax"][name] = max(ema * prev + (1.0 - ema) * vmax, 1e-6)
        delta = torch.maximum(delta, s["p_max"] * (v / s["cmax"][name]).clamp(0.0, 1.0))
        r = float((v > 0).float().mean())
        s["viol"][name] = 0.98 * s["viol"].get(name, r) + 0.02 * r
    s["delta_mean"] = float(delta.mean())
    return delta[:, None]


# ============================================================ rewards
def wheel_ground_share(env: "ManagerBasedRlEnv", command_name: str = "twist", v_from: float = 3.0,
                       sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Fraction of wheels in contact, paid only when the forward command is above v_from."""
    found = env.scene[sensor_name].data.found.reshape(env.num_envs, -1).float()
    share = (found > 0).float().mean(-1)
    cmd = env.command_manager.get_command(command_name)
    return share * (cmd[:, 0] > v_from).float()


# ============================================================ curriculum
def v3_competence(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    every_iters: int = 20,
    steps_per_iter: int = 24,
    promote_err: float = 0.25,
    max_term_rate: float = 0.15,
    width_start: float = 0.3,
    width_step: float = 0.1,
    pmax_start: float = 0.05,
    pmax_step: float = 0.02,
    pmax_final: float = 0.25,
    mimic_terms: tuple[str, ...] = ("trot_roll_mimic",),
    mimic_fade_caps: tuple[float, float] = (5.5, 6.5),
    mimic_floor: float = 0.05,
) -> dict[str, torch.Tensor]:
    s = _v3(env)
    st = getattr(env, "_xt_hw", None)
    if "init" not in s:
        s["init"] = True
        cap_val = float(getattr(env, "_xt_speed_cap", 0.0))
        # When resuming from a checkpoint without _xt_v3c_ state, align with speed cap
        default_w = width_start + (1.0 - width_start) * max(0.0, cap_val - 1.0) / 5.0 if cap_val > 1.0 else width_start
        default_p = pmax_start + (pmax_final - pmax_start) * max(0.0, cap_val - 1.0) / 5.0 if cap_val > 1.0 else pmax_start
        s["p_max"] = float(getattr(env, "_xt_v3c_pmax", default_p))
        if st is not None:
            st.width = float(getattr(env, "_xt_v3c_width", min(1.0, default_w)))
    # termination share of the envs being reset now (time-outs excluded)
    if len(env_ids) > 0:
        tm = env.termination_manager
        r = float(tm.terminated[env_ids].float().mean())
        s["term_ema"] = 0.99 * s["term_ema"] + 0.01 * r
    it = env.common_step_counter / max(steps_per_iter, 1)
    rel = float(getattr(env, "_xt_speed_rel_err", float("nan")))
    cap = float(getattr(env, "_xt_speed_cap", 0.0))
    # Cap-governed width ceiling: DR width does not outpace speed cap
    cap_w = min(1.0, width_start + (1.0 - width_start) * max(0.0, cap - 1.0) / 5.0)
    if it - s["last_it"] >= every_iters:
        s["last_it"] = it
        if math.isfinite(rel) and rel < promote_err and s["term_ema"] < max_term_rate:
            if st is not None:
                st.width = min(cap_w, st.width + width_step)
            s["p_max"] = min(pmax_final, s["p_max"] + pmax_step)
    if st is not None:
        st.width = min(st.width, cap_w)
    env._xt_v3c_pmax = float(s["p_max"])
    if st is not None:
        env._xt_v3c_width = float(st.width)
    # fade the imitation term only as the speed cap moves past the reference's useful range (>= 5.5 m/s)
    lo, hi = mimic_fade_caps
    f = 1.0 - min(max((cap - lo) / max(hi - lo, 1e-6), 0.0), 1.0)
    if math.isfinite(rel) and rel > promote_err:
        f = max(f, 0.5)
    s["mimic_f"] = max(mimic_floor, f)
    rm = env.reward_manager
    for name in mimic_terms:
        if name in rm.active_terms:
            cfg = rm.get_term_cfg(name)
            cfg.weight = max(cfg.weight * s["mimic_f"], 1e-6)
    out = {"hw_width": torch.tensor(float(st.width) if st is not None else 0.0),
           "cat_pmax": torch.tensor(s["p_max"]),
           "cat_delta_mean": torch.tensor(s.get("delta_mean", 0.0)),
           "term_rate": torch.tensor(s["term_ema"]),
           "mimic_fade": torch.tensor(s["mimic_f"])}
    for k, v in s["viol"].items():
        out[f"viol_{k}"] = torch.tensor(v)
    if st is not None:
        out["v_bus_mean"] = torch.tensor(float(st.v_bus.mean()))
        out["p_elec_mean"] = torch.tensor(float(st.p_elec.mean()))
    return out
