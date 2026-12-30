"""v3 hardware layer (docs/PLAN_V3_EXECUTION.md P0.4): what the real DHAV-Hy does that the old training env did not.

One state object per env (``env._xt_hw``), filled by two events and read by observations and rewards:

* ``hw_reset`` (mode "reset"): per-episode draws.
  - motor curve corner k (trapezium; a share of envs stays linear)
  - per-joint strength, no-load-speed spread, kp, kd
  - battery open-circuit voltage and internal resistance
  - constant gyro bias
  - ground under each wheel: rolling resistance via wheel joint frictionloss, contact softness via wheel solref
  - resets the drift tracker and the thermal state
* ``hw_step`` (mode "step"): every policy step.
  - electrical power: mechanical positive power + copper loss
  - bus sag: V = V_oc - I * R_int, plus occasional brown-outs
  - every motor's no-load speed scaled by V / V_ref: legs on the hardware envelope use MM.HW_V_REF (27.5 V, the bus
    of xTerra's torque-sensor sweep); the wheel and the repo-law envs use V_SPEC (25.2 V nominal)
  - per-joint thermal integrator (EMA of tau^2)
  - heading and lateral drift since the last command change
  - grass blade drag on grounded wheels
* observations:
  - ``gyro_biased``: actor, same width as the stock gyro term
  - ``hw_privileged``, ``drift_state``: critic only
* rewards: ``electrical_cot``, ``heading_hold``.

Randomisation width: every range shrinks toward its nominal value by ``env._xt_hw.width`` (0..1), which the v3
curriculum raises with competence.

Electrical constants come from ``assets/dhav1w/motor_model.py``. The joint-side torque constant is
K_j = 1.5 * m * V / sqrt(3) / w_noload (gear ratio cancels), copper loss 1.5 * (R_pp / 2) * (tau / K_j)^2.
The leg phase resistance is the U8-II analogue (0.32 ohm phase-phase). The wheel motor's resistance is unknown
and assumed 0.30 ohm. Both are labelled as estimates in motor_model.py.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.assets.dhav1w import motor_model as MM

# ---------------------------------------------------------------------------------------------------------- v16 W official legs
# XT_V16_LEG_OFFICIAL=1 (user 2026-12-02: "loosen the training curve to the xTerra data, make it most realistic"): hardware-env legs
# follow the organisers' official curve tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) (knee 2 tau(2 w)), written per joint as
# S (1 - x)(1 + 0.5547 x), x = w / v_nl, S = 53.34 = 1.37794 x the 38.71 peak, v_nl 24.34 (knee 12.17). Peak, strength / speed / battery
# DR and the thermal derate scale it as before (they scale peak and S together, so S / peak = 1.378 marks these legs). Braking: the
# DC law's full current limit (no braking data). No passive compensation, so net joint torque = curve - MJCF passive loss, exactly
# like the Vishesh / xTerra eval (BENCH_LEG_MOTOR_CURVE=measured_bemf). Repo-law legs (S / peak = 1), v3 legs and wheels unchanged.
LEG_OFFICIAL = os.environ.get("XT_V16_LEG_OFFICIAL", "0") == "1"
OFF_RATIO = 53.34 / 38.71
OFF_BETA = 0.5547
if LEG_OFFICIAL:
    import mjlab.actuator.dc_actuator as _dca

    def _dc_motor_clip_official(effort, saturation_effort, velocity_limit, force_limit, vel):
        off = ((saturation_effort / force_limit.clamp(min=1e-6) - OFF_RATIO).abs() < 0.01) & (velocity_limit < 30.0)
        beta = torch.where(off, torch.full_like(saturation_effort, OFF_BETA), torch.zeros_like(saturation_effort))
        vel_at = velocity_limit * (1 + force_limit / saturation_effort)
        xc = torch.clamp(vel, min=-vel_at, max=vel_at) / velocity_limit
        top = saturation_effort * (1.0 - xc) * (1.0 + beta * xc.clamp(0.0, 1.0))
        bot = saturation_effort * (-1.0 - xc) * (1.0 + beta * (-xc).clamp(0.0, 1.0))
        return torch.clamp(effort, min=bot.clamp(min=-force_limit, max=force_limit), max=top.clamp(min=-force_limit, max=force_limit))

    _dca.dc_motor_clip = _dc_motor_clip_official

# ---------------------------------------------------------------------------------------------------------- stage R wheel cap
# Stage R (user 2026-12-03 22:30, docs/V19_HABITS.md §8): the organisers cap the wheel's ACTUAL top speed at 33-35 rad/s (and
# may limit the hardware controllers). XT_R_WCAP="gov,sp,nl" = shares of ALL envs (drawn among the linear-law wheels) whose wheel
# is capped by
#   1 gov: governor = the Azure vsim_lw XT_WHEEL_VMAX patch (bench XNV33 / XNV35): drive torque fades to 0 over the last
#          XT_R_WCAP_RAMPW rad/s below the cap, braking kept;
#   2 sp : controller setpoint clip: the wheel velocity target is clamped to +-cap (torque kd (cap - w), weak near the cap);
#   3 nl : lowered no-load speed (cap x XT_R_WCAP_NL "lo,hi", so the LOADED top speed lands near the cap).
# Cap ~ lo + (hi - lo) u^XT_R_WCAP_POW (XT_R_WCAP_RANGE "lo,hi", pow > 1 weights the low end); every cap starts at
# XT_R_WCAP_START and is lowered linearly to its target over XT_R_WCAP_RAMP_IT iterations. XT_R_HWW_BOOST "lo,hi": extra
# strength factor on the hardware (v3.1 corner-law) wheels only. Default off (no patch installed).
_RCAP = tuple(float(x) for x in os.environ["XT_R_WCAP"].split(",")) if os.environ.get("XT_R_WCAP", "").strip() else None
_RCAP_RANGE = tuple(float(x) for x in os.environ.get("XT_R_WCAP_RANGE", "32.5,35.5").split(","))
_RCAP_POW = float(os.environ.get("XT_R_WCAP_POW", "1.5"))
_RCAP_START = float(os.environ.get("XT_R_WCAP_START", "42"))
_RCAP_RAMP_STEPS = float(os.environ.get("XT_R_WCAP_RAMP_IT", "200")) * 24.0
_RCAP_RAMPW = tuple(float(x) for x in os.environ.get("XT_R_WCAP_RAMPW", "0.7,2.0").split(","))
_RCAP_NL = tuple(float(x) for x in os.environ.get("XT_R_WCAP_NL", "1.08,1.15").split(","))
_RHWW = tuple(float(x) for x in os.environ["XT_R_HWW_BOOST"].split(",")) if os.environ.get("XT_R_HWW_BOOST", "").strip() else None
_RC_LIVE: dict = {}   # "st": HwState of the env whose wheel actuator registered (one env per process)


def _rcap_torque(tau, params, cmd, st, sl):
    """Wheel columns `sl` of the DC-law torque `tau` under the per-env cap (forms 1 / 2; form 3 lives in velocity_limit)."""
    t, v = tau[:, sl], cmd.vel[:, sl]
    sat, fl = params["saturation_effort"][:, sl], params["force_limit"][:, sl]
    vl = params["velocity_limit_motor"][:, sl].clamp(min=1e-3)
    top = torch.clamp(sat * (1.0 - v / vl), max=fl)
    bot = torch.clamp(sat * (-1.0 - v / vl), min=-fl)
    cap, form = st.wcap_eff[:, None], st.wform[:, None]
    g = ((cap - v.abs()) / st.wrampw[:, None]).clamp(0.0, 1.0)
    hi = torch.where(v >= 0, torch.minimum(top, top.clamp(min=0.0) * g), top)
    lo = torch.where(v < 0, torch.maximum(bot, bot.clamp(max=0.0) * g), bot)
    t_gov = torch.clamp(t, min=lo, max=hi)
    vt = torch.maximum(torch.minimum(cmd.velocity_target[:, sl], cap), -cap)
    t_sp = params["damping"][:, sl] * (vt - v) + cmd.effort_target[:, sl]
    t_sp = torch.clamp(t_sp, min=bot, max=top)
    out = torch.where(form == 1, t_gov, torch.where(form == 2, t_sp, t))
    tau = tau.clone()
    tau[:, sl] = out
    return tau


if _RCAP is not None:
    import mjlab.actuator.dc_actuator as _dca_r

    _orig_dc_law = _dca_r.DcMotorActuator.control_law

    def _dc_law_rcap(params, cmd):
        tau = _orig_dc_law(params, cmd)
        st = _RC_LIVE.get("st")
        wv = getattr(st, "wvl_view", None) if st is not None else None
        if wv is None:
            return tau
        vl = params["velocity_limit_motor"]
        if vl.untyped_storage().data_ptr() != wv.untyped_storage().data_ptr():
            return tau   # another actuator group (legs only)
        off = wv.storage_offset() - vl.storage_offset()
        if off < 0 or off + wv.shape[1] > vl.shape[1]:
            return tau
        return _rcap_torque(tau, params, cmd, st, slice(off, off + wv.shape[1]))

    _dca_r.DcMotorActuator.control_law = staticmethod(_dc_law_rcap)


def _rcap_reset(st, env_ids, wlin, p_lin: float, num_envs: int, d) -> None:
    """Draw the cap form / target / fade width per env (forms only on linear-law wheels; shares are of ALL envs)."""
    if not hasattr(st, "wform"):
        st.wform = torch.zeros(num_envs, dtype=torch.long, device=d)
        st.wcap = torch.full((num_envs,), 1e3, device=d)
        st.wcap_eff = torch.full((num_envs,), 1e3, device=d)
        st.wrampw = torch.ones(num_envs, device=d)
        st.wnl = torch.ones(num_envs, device=d)
    n = env_ids.numel()
    g, s, nl = _RCAP
    r = torch.rand(n, device=d) * max(p_lin, 1e-6)
    form = torch.zeros(n, dtype=torch.long, device=d)
    form = torch.where(wlin & (r < g), torch.ones_like(form), form)
    form = torch.where(wlin & (r >= g) & (r < g + s), torch.full_like(form, 2), form)
    form = torch.where(wlin & (r >= g + s) & (r < g + s + nl), torch.full_like(form, 3), form)
    st.wform[env_ids] = form
    lo, hi = _RCAP_RANGE
    st.wcap[env_ids] = lo + (hi - lo) * torch.rand(n, device=d) ** _RCAP_POW
    st.wrampw[env_ids] = _RCAP_RAMPW[0] + (_RCAP_RAMPW[1] - _RCAP_RAMPW[0]) * torch.rand(n, device=d)
    st.wnl[env_ids] = _RCAP_NL[0] + (_RCAP_NL[1] - _RCAP_NL[0]) * torch.rand(n, device=d)
    _rcap_update(st, None)


def _rcap_update(st, env) -> None:
    """Curriculum: cap_eff = max(target, START - (START - target) x progress); uncapped envs stay at 1e3."""
    prog = getattr(st, "_rcap_prog", 0.0)
    if env is not None:
        prog = min(1.0, float(env.common_step_counter) / max(_RCAP_RAMP_STEPS, 1.0))
        st._rcap_prog = prog
    eff = torch.clamp(_RCAP_START - (_RCAP_START - st.wcap) * prog, min=st.wcap)
    st.wcap_eff = torch.where(st.wform > 0, eff, torch.full_like(eff, 1e3))


def wheel_capped(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Stage R obs group "rcap" (not a network input): 1 where the wheel runs a speed cap (any form), else 0. (N, 1)."""
    st = state(env, asset_cfg)
    f = getattr(st, "wform", None)
    if f is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return (f > 0).float().unsqueeze(-1)


def wheel_cap_gate(env: "ManagerBasedRlEnv", vel: torch.Tensor):
    """(g, form) for the wheel torque barrier: g = governor fade (N, 4), form (N, 1); None when stage R is off."""
    st = _RC_LIVE.get("st")
    if _RCAP is None or st is None or not hasattr(st, "wform"):
        return None
    cap = st.wcap_eff[:, None]
    return ((cap - vel.abs()) / st.wrampw[:, None]).clamp(0.0, 1.0), st.wform[:, None], cap

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_WHEEL_JOINTS = tuple(f"{l}_wheel_joint" for l in ("FL", "FR", "RL", "RR"))
_WHEEL_GEOMS = tuple(f"{l}_wheel_collision" for l in ("FL", "FR", "RL", "RR"))
_WHEEL_BODIES = tuple(f"{l}_wheel" for l in ("FL", "FR", "RL", "RR"))
WHEELS = SceneEntityCfg("robot", joint_names=_WHEEL_JOINTS, geom_names=_WHEEL_GEOMS, body_names=_WHEEL_BODIES)

V_SPEC = MM.V_SPEC
MODULATION = 0.95
R_PP_LEG = MM.FOC_ANALOGUES["u8ii_bare"]["r_phase_phase_ohm"]
R_PP_WHEEL = 0.30          # assumption: no data for the QDD A2
P_IDLE = 40.0              # W, electronics + driver idle (estimate)
G = 9.81


def _joint_kt(no_load: float, v_ref: float = V_SPEC) -> float:
    return 1.5 * MODULATION * v_ref / math.sqrt(3.0) / no_load


def _res(env: "ManagerBasedRlEnv", cfg: SceneEntityCfg) -> SceneEntityCfg:
    """Resolve a SceneEntityCfg once per env (configs passed as default arguments are not resolved by the
    event / observation managers, only those in a term's params)."""
    done = env.__dict__.setdefault("_xt_hw_resolved", set())
    if id(cfg) not in done:
        cfg.resolve(env.scene)
        done.add(id(cfg))
    return cfg


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _u(n_shape, lo: float, hi: float, nom: float, width: float, device) -> torch.Tensor:
    lo_w, hi_w = nom + width * (lo - nom), nom + width * (hi - nom)
    return lo_w + torch.rand(n_shape, device=device) * (hi_w - lo_w)


class HwState:
    def __init__(self, env: "ManagerBasedRlEnv", asset) -> None:
        n, d = env.num_envs, env.device
        names = list(asset.joint_names)
        nj = len(names)
        self.width = 1.0
        self.v_oc = torch.full((n,), V_SPEC, device=d)
        self.r_int = torch.full((n,), 0.06, device=d)
        self.v_bus = torch.full((n,), V_SPEC, device=d)
        self.v_scale = torch.ones(n, device=d)
        self.brown_t = torch.zeros(n, device=d)
        self.brown_depth = torch.zeros(n, device=d)
        self.p_elec = torch.zeros(n, device=d)
        self.i_bus = torch.zeros(n, device=d)
        self.tau2 = torch.zeros(n, nj, device=d)
        self.gyro_bias = torch.zeros(n, 3, device=d)
        self.k = torch.zeros(n, device=d)
        self.strength = torch.ones(n, nj, device=d)
        self.speed = torch.ones(n, nj, device=d)
        self.kp = torch.ones(n, nj, device=d)
        self.kd = torch.ones(n, nj, device=d)
        self.crr = torch.zeros(n, 4, device=d)
        self.solref = torch.full((n, 4), 0.02, device=d)
        self.drag_c = torch.zeros(n, device=d)
        self.heading_ref = torch.zeros(n, device=d)
        self.pos0 = torch.zeros(n, 2, device=d)
        self.prev_cmd = torch.zeros(n, 3, device=d)
        self.head_err = torch.zeros(n, device=d)
        self.lat = torch.zeros(n, device=d)
        kcu, peak = [], []
        for nm in names:
            if "wheel" in nm:
                kt, r, pk = _joint_kt(C.WHEEL_NO_LOAD_SPEED), R_PP_WHEEL, C.EFFORT_WHEEL
            elif "calf" in nm:
                kt, r, pk = _joint_kt(MM.HW_LEG_NOLOAD / 2.0, MM.HW_V_REF), R_PP_LEG, 2.0 * MM.HW_LEG_PEAK
            else:
                kt, r, pk = _joint_kt(MM.HW_LEG_NOLOAD, MM.HW_V_REF), R_PP_LEG, MM.HW_LEG_PEAK
            kcu.append(1.5 * (r / 2.0) / kt ** 2)
            peak.append(pk)
        self.kcu = torch.tensor(kcu, device=d)
        self.peak = torch.tensor(peak, device=d)
        self.defaults: dict = {}
        self.vnl_base: dict = {}
        self.v_ref: dict = {}      # per actuator: (n, 1) bus voltage its no-load speed is quoted at


def state(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> HwState:
    st = getattr(env, "_xt_hw", None)
    if st is None:
        st = HwState(env, env.scene[asset_cfg.name])
        env._xt_hw = st
    return st


def electrical_power(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Estimated battery-side power [W]: sum max(tau w, 0) + copper loss + idle."""
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    tau, qd = asset.data.qfrc_actuator[:, : st.kcu.numel()], asset.data.joint_vel[:, : st.kcu.numel()]
    return torch.clamp(tau * qd, min=0.0).sum(-1) + (st.kcu * tau * tau).sum(-1) + P_IDLE


# ============================================================ events
@requires_model_fields("dof_damping", "dof_frictionloss", "geom_solref", "geom_friction")
def hw_reset(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    corner_frac: tuple[float, float] = MM.WHEEL_CORNER_BAND,  # wheel corner (assumed, nominal 0.585)
    leg_corner_frac: tuple[float, float] = MM.HW_CORNER_BAND, # hardware leg envelope corner (nominal 0.407)
    linear_frac: float = 0.15,                                # envs on the repo / organisers' linear model
    wheel_linear_frac: float = 0.0,                           # v16 W: extra envs whose WHEEL alone runs the linear 14 / 45 law
    strength: tuple[float, float] = (0.80, 1.05),
    speed_spread: tuple[float, float] = (0.95, 1.03),
    kp: tuple[float, float] = (0.85, 1.15),
    kd: tuple[float, float] = (0.85, 1.15),
    wheel_gain: tuple[float, float] = (0.85, 1.15),
    v_oc: tuple[float, float] = (24.0, 29.4),
    r_int: tuple[float, float] = (0.04, 0.08),
    gyro_bias: float = 0.02,
    grass_frac: float = 0.5,
    crr_hard: tuple[float, float] = (0.005, 0.02),
    crr_grass: tuple[float, float] = (0.03, 0.15),
    solref_grass: tuple[float, float] = (0.02, 0.06),
    drag_grass: tuple[float, float] = (0.0, 0.05),
    wheel_free_spin: float = C.WHEEL_MAX_SPEED,
    wheel_free_spin_range: tuple[float, float] | None = None,   # v4: per-env free-spin point (40 measured loaded, 45 no-load)
    width_override: float | None = None,     # fixed randomisation width (envs without the v3 curriculum)
    derate_v5: dict | None = None,           # v5 two-integrator derate (DERATE_V5 keys); None = v3 derate in hw_step
    asset_cfg: SceneEntityCfg = _ROBOT,
    wheel_cfg: SceneEntityCfg = WHEELS,
) -> None:
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    if width_override is not None:
        st.width = float(width_override)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    d, w = env.device, float(st.width)
    nj = st.kcu.numel()

    # Motor model per env (motor_model.py CURRENT BEST FIT, v3 torque-sensor fit): most envs run the hardware leg
    # envelope (38.7 N.m flat to k 0.407, no-load 24.3 rad/s at 27.5 V); ``linear_frac`` of envs run the repo linear law
    # (40 / 19.03, k = 0), which the organisers' sims and deploy.yaml describe.
    repo = torch.rand(n, device=d) < linear_frac
    k_leg = _u(n, leg_corner_frac[0], leg_corner_frac[1], MM.HW_CORNER_FRAC, w, d)
    k_leg = torch.where(repo, torch.zeros_like(k_leg), k_leg)
    k_whl = _u(n, corner_frac[0], corner_frac[1], MM.WHEEL_CORNER_FRAC, w, d)
    # v16 W: the wheel alone on the starter-kit linear law (legs keep their model) in wheel_linear_frac of the envs
    wlin = repo | (torch.rand(n, device=d) < wheel_linear_frac)
    k_whl = torch.where(wlin, torch.zeros_like(k_whl), k_whl)
    if _RCAP is not None:   # stage R: wheel speed cap form / target per env (linear-law wheels only)
        _rcap_reset(st, env_ids, wlin, 1.0 - (1.0 - linear_frac) * (1.0 - wheel_linear_frac), env.num_envs, d)
        _RC_LIVE["st"] = st
    peak_s = torch.where(repo, torch.ones(n, device=d), torch.full((n,), MM.HW_PEAK_SCALE, device=d))
    vnl_s = torch.where(repo, torch.ones(n, device=d), torch.full((n,), MM.HW_NOLOAD_SCALE, device=d))
    st.k[env_ids] = k_leg
    st.strength[env_ids] = _u((n, nj), strength[0], strength[1], 1.0, w, d)
    st.speed[env_ids] = _u((n, nj), speed_spread[0], speed_spread[1], 1.0, w, d)
    st.kp[env_ids] = _u((n, nj), kp[0], kp[1], 1.0, w, d)
    st.kd[env_ids] = _u((n, nj), kd[0], kd[1], 1.0, w, d)

    for i, act in enumerate(asset.actuators):
        if getattr(act, "saturation_effort", None) is None or getattr(act, "force_limit", None) is None:
            continue
        key = id(act)
        if key not in st.defaults:
            st.defaults[key] = {nm: getattr(act, nm).clone() for nm in
                                ("stiffness", "damping", "force_limit", "saturation_effort", "velocity_limit_motor")}
        dflt = st.defaults[key]
        ids = act.target_ids
        is_wheel = bool((dflt["stiffness"] == 0).all())
        s = st.strength[env_ids][:, ids]
        if is_wheel and _RHWW is not None:   # stage R: hardware (corner-law) wheels a bit stronger, as noise
            bst = _RHWW[0] + (_RHWW[1] - _RHWW[0]) * torch.rand(n, 1, device=d)
            s = s * torch.where(wlin[:, None], torch.ones_like(bst), bst)
        if is_wheel:
            act.damping[env_ids] = dflt["damping"][env_ids] * _u(s.shape, wheel_gain[0], wheel_gain[1], 1.0, w, d)
        else:
            act.stiffness[env_ids] = dflt["stiffness"][env_ids] * st.kp[env_ids][:, ids]
            act.damping[env_ids] = dflt["damping"][env_ids] * st.kd[env_ids][:, ids]
        k = k_whl if is_wheel else k_leg
        ps = torch.ones_like(peak_s) if is_wheel else peak_s
        vs = torch.ones_like(vnl_s) if is_wheel else vnl_s
        f_net = dflt["force_limit"][env_ids] * ps[:, None]
        s_net = f_net / (1.0 - k[:, None])
        if LEG_OFFICIAL and not is_wheel:   # v16 W: official xTerra leg curve in the hardware envs (see top)
            s_net = torch.where(repo[:, None], s_net, f_net * OFF_RATIO)
        v_net = dflt["velocity_limit_motor"][env_ids] * vs[:, None]
        if not is_wheel and MM.HW_COMPENSATE_PASSIVE and not LEG_OFFICIAL:
            # the hardware fit is net joint torque (sensor on the joint side): raise the actuator law by the MJCF passive
            # loss b w + f so that actuator - passive reproduces it (motor_model.compensate_passive); repo envs unchanged
            adr = asset.indexing.joint_v_adr[act.target_ids]
            b = env.sim.model.dof_damping[env_ids[:, None], adr[None, :]].to(f_net.dtype)
            fr = env.sim.model.dof_frictionloss[env_ids[:, None], adr[None, :]].to(f_net.dtype)
            fa, sa, va = MM.compensate_passive(f_net, s_net, v_net, b, fr, k[:, None])
            hwm = (~repo)[:, None]
            # the actuator-side velocity_limit_motor now sits above the real (net) no-load speed: record the ratio so
            # speed limits / barriers / metrics use the NET no-load (MM.net_noload)
            if getattr(act, "xt_noload_scale", None) is None:
                act.xt_noload_scale = torch.ones_like(act.force_limit)
            act.xt_noload_scale[env_ids] = torch.where(hwm, v_net / va, torch.ones_like(va))
            f_net, s_net, v_net = torch.where(hwm, fa, f_net), torch.where(hwm, sa, s_net), torch.where(hwm, va, v_net)
        fl = f_net * s
        act.force_limit[env_ids] = fl
        act.saturation_effort[env_ids] = s_net * s
        if not is_wheel:   # bases for the thermal derate in hw_step
            if not hasattr(st, "fl_base"):
                st.fl_base, st.k_base = {}, {}
            if key not in st.fl_base:
                st.fl_base[key] = act.force_limit.clone()
                st.k_base[key] = torch.zeros(act.force_limit.shape[0], device=d)
                st.sat_base = getattr(st, "sat_base", {})
                st.sat_base[key] = act.saturation_effort.clone()
            st.fl_base[key][env_ids] = fl
            st.k_base[key][env_ids] = k
            st.sat_base[key][env_ids] = act.saturation_effort[env_ids]
        if key not in st.vnl_base:
            st.vnl_base[key] = dflt["velocity_limit_motor"].clone()
        # v19 (2026-12-03): XT_V18_HW_SPD_LEGS=1 keeps the WHEELS at their nominal no-load speed while the legs take the
        # XT_V18_HW_SPD spread (motor model 2.0 = slower legs + wheel drag, not a slower wheel motor). Default off.
        sp_ = st.speed[env_ids][:, ids]
        if is_wheel and os.environ.get("XT_V18_HW_SPD_LEGS", "0") == "1":
            sp_ = torch.ones_like(sp_)
        st.vnl_base[key][env_ids] = v_net * sp_
        act.velocity_limit_motor[env_ids] = st.vnl_base[key][env_ids]
        if is_wheel and _RCAP is not None:
            st.wvl_view = act.velocity_limit_motor   # (fused) view the patched DC law keys the wheel columns on
            st.wact = act
        if key not in st.v_ref:
            st.v_ref[key] = torch.full((act.force_limit.shape[0], 1), V_SPEC, device=d)
        st.v_ref[key][env_ids, 0] = V_SPEC if is_wheel else torch.where(
            repo, torch.full((n,), V_SPEC, device=d), torch.full((n,), MM.HW_V_REF, device=d))
        if is_wheel:
            # keep the in-air free-spin balance at 40 rad/s on firm ground (MJCF requirement, motor_model.py)
            sat = act.saturation_effort[env_ids]
            vnl = act.velocity_limit_motor[env_ids]
            if wheel_free_spin_range is not None:
                fs = (wheel_free_spin_range[0] + torch.rand(n, 1, device=d)
                      * (wheel_free_spin_range[1] - wheel_free_spin_range[0]))
            else:
                fs = wheel_free_spin
            # clamp at 0: a free-spin point at or above this wheel's no-load speed needs no passive damper
            damp = ((sat * (1.0 - fs / vnl) - C.WHEEL_JOINT_FRICTIONLOSS) / fs).clamp(min=0.0)
            if MM.wheel_loss_model() == "v3.1":
                # v3.1: hardware envs get the damping directly (calibrated to xTerra's 3.44 m/s rolling figure), not
                # from an in-air free-spin point; the repo-law envs keep the starter kit's derivation (0.0339).
                lo, hi = MM.WHEEL_DAMPING_BAND
                d_hw = _u((n, 1), lo, hi, MM.WHEEL_DAMPING, w, d).expand_as(damp)
                damp = torch.where(wlin[:, None], damp, d_hw.to(damp.dtype))   # linear-law wheels: starter-kit 0.0339
            adr = asset.indexing.joint_v_adr[act.target_ids]
            env.sim.model.dof_damping[env_ids[:, None], adr[None, :]] = damp.to(env.sim.model.dof_damping.dtype)
            # bases for the v5 wheel derate (kept apart from fl_base so the v3 leg-only derate is unchanged)
            st.wfl_base = getattr(st, "wfl_base", {})
            st.wsat_base = getattr(st, "wsat_base", {})
            if key not in st.wfl_base:
                st.wfl_base[key] = act.force_limit.clone()
                st.wsat_base[key] = act.saturation_effort.clone()
            st.wfl_base[key][env_ids] = act.force_limit[env_ids]
            st.wsat_base[key][env_ids] = act.saturation_effort[env_ids]

    # battery and IMU
    st.v_oc[env_ids] = _u(n, v_oc[0], v_oc[1], V_SPEC, w, d)
    st.r_int[env_ids] = _u(n, r_int[0], r_int[1], 0.06, w, d)
    st.v_bus[env_ids] = st.v_oc[env_ids]
    st.v_scale[env_ids] = st.v_bus[env_ids] / V_SPEC
    st.brown_t[env_ids] = 0.0
    st.i_bus[env_ids] = 0.0
    st.gyro_bias[env_ids] = (torch.rand(n, 3, device=d) * 2.0 - 1.0) * gyro_bias * w
    st.tau2[env_ids] = 0.0
    if derate_v5 is not None:
        _derate_v5_reset(env, st, env_ids, {**DERATE_V5, **derate_v5}, nj, w)

    # ground under the wheels
    resample_ground(env, env_ids, grass_frac, crr_hard, crr_grass, solref_grass, drag_grass, asset_cfg, wheel_cfg)

    # drift tracker
    root = asset.data
    st.heading_ref[env_ids] = _yaw(root.root_link_quat_w[env_ids])
    st.pos0[env_ids] = root.root_link_pos_w[env_ids, :2]
    st.head_err[env_ids] = 0.0
    st.lat[env_ids] = 0.0
    try:
        st.prev_cmd[env_ids] = env.command_manager.get_command("twist")[env_ids, :3]
    except Exception:  # noqa: BLE001  command manager not built yet at the very first reset
        pass


def _rolling_contacts() -> bool:
    """True when the wheel contacts carry MuJoCo rolling friction (condim 6, XT_EVAL_CONTACTS=1) and the v3.1 loss
    model owns it (resample_ground writes it per env; the reset-mode wheel_rolling_friction DR event is dropped)."""
    return os.environ.get("XT_EVAL_CONTACTS", "0") == "1" and MM.wheel_loss_model() == "v3.1"


@requires_model_fields("dof_frictionloss", "geom_solref", "geom_friction")
def _store_roll_crr(env, st, env_ids, crr_env) -> None:
    """Per-env effective rolling-resistance coefficient (mean over the wheels), read by mdp/v5._roll_fade."""
    if getattr(st, "roll_crr", None) is None:
        st.roll_crr = torch.full((env.num_envs,), 0.0125, device=env.device)
    st.roll_crr[env_ids] = crr_env.to(st.roll_crr.dtype)


def resample_ground(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    grass_frac: float = 0.5,
    crr_hard: tuple[float, float] = (0.005, 0.02),
    crr_grass: tuple[float, float] = (0.03, 0.15),
    solref_grass: tuple[float, float] = (0.02, 0.06),
    drag_grass: tuple[float, float] = (0.0, 0.05),
    asset_cfg: SceneEntityCfg = _ROBOT,
    wheel_cfg: SceneEntityCfg = WHEELS,
) -> None:
    """Per-wheel ground: rolling resistance (wheel joint frictionloss = base + Crr m g / 4 r), contact time
    constant (wheel geom solref; wheels have contact priority) and blade drag coefficient. Also usable as an
    interval event for patchy ground."""
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    wheel_cfg = _res(env, wheel_cfg)
    d, w = env.device, float(st.width)
    grass = torch.rand(n, device=d) < grass_frac * w
    env._xt_grass_last = (env_ids, grass)   # v14 resample_ground_pitch re-draws a share of these around the pitch mode
    hard_crr = _u((n, 4), crr_hard[0], crr_hard[1], crr_hard[0], 1.0, d)
    grass_crr = _u((n, 4), crr_grass[0], crr_grass[1], crr_grass[0], w, d)
    crr = torch.where(grass[:, None], grass_crr, hard_crr)
    sol = torch.where(grass[:, None], _u((n, 4), solref_grass[0], solref_grass[1], 0.02, w, d),
                      torch.full((n, 4), 0.02, device=d))
    st.crr[env_ids], st.solref[env_ids] = crr, sol
    st.drag_c[env_ids] = torch.where(grass, _u(n, drag_grass[0], drag_grass[1], 0.0, w, d), torch.zeros(n, device=d))
    mass = env.sim.model.body_mass[env_ids][:, asset.indexing.body_ids].sum(-1)
    dof = asset.indexing.joint_v_adr[wheel_cfg.joint_ids]
    gid = asset.indexing.geom_ids[wheel_cfg.geom_ids]
    r_w = getattr(C, "DHAV1W_WHEEL_RADIUS", 0.086)
    if _rolling_contacts():
        # v3.1 with condim-6 wheel contacts: the surface's Crr goes into the contact's rolling friction (length =
        # Crr r) and the joint keeps only its own frictionloss; a share of envs keeps the organisers' eval-XML value.
        # (v3 added Crr to the frictionloss ON TOP of the contact model's 0.005-0.015 m: rolling counted twice.)
        org = torch.rand(n, device=d) < MM.WHEEL_ORGANISER_CONTACT_FRAC
        roll = torch.where(org[:, None], torch.full_like(crr, MM.WHEEL_ORGANISER_ROLLING), crr * r_w)
        _store_roll_crr(env, st, env_ids, (roll / r_w).mean(-1))   # v5 rolling window (mdp/v5._roll_fade)
        env.sim.model.geom_friction[env_ids[:, None], gid[None, :], 2] = roll.to(env.sim.model.geom_friction.dtype)
        fl = torch.full_like(crr, C.WHEEL_JOINT_FRICTIONLOSS)
    else:
        fl = C.WHEEL_JOINT_FRICTIONLOSS + crr * (mass[:, None] * G / 4.0) * r_w
        _store_roll_crr(env, st, env_ids, crr.mean(-1))
    env.sim.model.dof_frictionloss[env_ids[:, None], dof[None, :]] = fl.to(env.sim.model.dof_frictionloss.dtype)
    env.sim.model.geom_solref[env_ids[:, None], gid[None, :], 0] = sol.to(env.sim.model.geom_solref.dtype)


# ============================================================ v5 thermal model + derate (docs/V5_PLAN.md 2.1c)
# Toyota-style (arXiv 2611.22231) heat model adapted to our case, per joint, in deg C:
#   C dT/dt = kcu tau^2 (1 + alpha (T - 25)) + f_fric |qd| - (T - T_amb) (1 + c_v |v|) / R
# kcu = this joint's copper-loss constant (HwState.kcu, joint side, so the calf's x2 transmission is inside), alpha the
# copper resistance coefficient, f_fric the MJCF joint frictionloss (friction heat), c_v forced convection with body
# speed. Derate: a soft knee, torque fades linearly from 1 at T_k1 to `floor` at T_k1 + knee_k (drivers ramp, they do
# not cut). Plus the driver's fast current protection (EMA of tau^2, tau_f ~2 s, onset fast_on x own peak).
# Shared robots (2-3 robots for 23 teams): every episode starts at a temperature drawn from a cool / warm / hot mixture.
# No xTerra data: C, R, T_k1, floor are physically plausible RANGES (time constant R C = 4-30 min, as the Go2 / A1
# papers show overheating over minutes), randomised per env.
DERATE_V5 = {
    "fast_tau_s": 2.0, "fast_on": (0.55, 0.90), "fast_ramp": 0.10, "release": 0.05,   # 0.55: drivers often fold back at 50-60 % of peak
    "C_leg": (250.0, 600.0), "C_wheel": (300.0, 600.0),          # J/K
    "R": (1.0, 3.0),                                              # K/W to ambient at standstill
    "c_v": 0.15,                                                  # convection gain per m/s of body speed
    "alpha": 0.0039, "t_amb": (15.0, 40.0),
    "t_knee": (75.0, 95.0), "knee_k": 15.0, "floor": (0.25, 0.40),
    "start_mix": (0.4, 0.4, 0.2),                                 # P(cool, warm, hot) at episode start
    "wheel": False,
}


def _derate_v5_reset(env, st, env_ids, P, nj, w):
    d, n = env.device, env_ids.numel()
    names = list(env.scene[_ROBOT.name].joint_names)[:nj]
    is_w = torch.tensor([nm.endswith("_wheel_joint") for nm in names], device=d)
    if getattr(st, "d5", None) is None:
        N = env.num_envs
        st.d5 = dict(P)
        st.d5_mask = ~is_w | bool(P["wheel"])
        st.d5_wheel = is_w
        for k in ("t2f", "on_f", "floor", "C", "R", "T", "t_amb", "t_k1", "pbar"):
            setattr(st, "d5_" + k, torch.zeros(N, nj, device=d))
        st.d5_latch = torch.zeros(N, nj, dtype=torch.bool, device=d)
        st.derate = torch.ones(N, nj, device=d)
    mid = lambda r: 0.5 * (r[0] + r[1])
    u = lambda r, shape=(n, nj): _u(shape, r[0], r[1], mid(r), w, d)
    st.d5_on_f[env_ids] = u(P["fast_on"])
    st.d5_floor[env_ids] = u(P["floor"])
    st.d5_C[env_ids] = torch.where(is_w, u(P["C_wheel"]), u(P["C_leg"]))
    st.d5_R[env_ids] = u(P["R"])
    t_amb = u(P["t_amb"], (n, 1)).expand(n, nj)
    t_k1 = u(P["t_knee"], (n, 1)).expand(n, nj)          # one driver firmware per robot
    st.d5_t_amb[env_ids], st.d5_t_k1[env_ids] = t_amb, t_k1
    # start temperature: cool [0, 0.15], warm [0.3, 0.7], hot [0.75, 0.95] of the way from ambient to the knee,
    # one draw per robot plus +-5 % per joint (the previous team loaded some joints more)
    pc, pw, _ = P["start_mix"]
    r = torch.rand(n, 1, device=d)
    lo = torch.where(r < pc, 0.0, torch.where(r < pc + pw, 0.3, 0.75))
    hi = torch.where(r < pc, 0.15, torch.where(r < pc + pw, 0.7, 0.95))
    h = (lo + torch.rand(n, 1, device=d) * (hi - lo) + 0.05 * (torch.rand(n, nj, device=d) * 2 - 1)).clamp(0.0, 0.97)
    st.d5_T[env_ids] = t_amb + h * (t_k1 - t_amb)
    st.d5_t2f[env_ids] = 0.0
    st.d5_pbar[env_ids] = 0.0
    st.d5_latch[env_ids] = False
    st.derate[env_ids] = 1.0


def _derate_v5_step(asset, st, tau, dt):
    P = st.d5
    qd = asset.data.joint_vel[:, : tau.shape[1]]
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=-1, keepdim=True)
    # heat in / out (deg C), integrated at the control step
    p_heat = st.kcu * tau * tau * (1.0 + P["alpha"] * (st.d5_T - 25.0)) + C.WHEEL_JOINT_FRICTIONLOSS * qd.abs()
    p_cool = (st.d5_T - st.d5_t_amb) * (1.0 + P["c_v"] * v) / st.d5_R
    st.d5_T = st.d5_T + dt * (p_heat - p_cool) / st.d5_C
    a1 = min(1.0, dt / 1.0)                     # 1 s EMA of the heat input (Toyota: gait-averaged input)
    st.d5_pbar.mul_(1.0 - a1).add_(a1 * p_heat)
    # driver fast current protection
    a_f = min(1.0, dt / P["fast_tau_s"])
    st.d5_t2f.mul_(1.0 - a_f).add_(a_f * tau * tau)
    pk = (st.peak * st.strength).clamp(min=1e-3)
    rel = P["release"] * st.d5_latch.float()
    xf = st.d5_t2f.sqrt() / pk - (st.d5_on_f - rel)
    f_fast = (1.0 - xf / P["fast_ramp"] * (1.0 - st.d5_floor)).clamp(min=0.0)
    # thermal soft knee
    f_th = 1.0 - (1.0 - st.d5_floor) * ((st.d5_T - st.d5_t_k1) / P["knee_k"]).clamp(0.0, 1.0)
    f = torch.maximum(torch.minimum(torch.minimum(f_fast, f_th), torch.ones_like(f_th)), st.d5_floor)
    f = torch.where(st.d5_mask, f, torch.ones_like(f))
    st.d5_latch = (xf > 0.0) & st.d5_mask
    st.derate = f
    for bases in ((getattr(st, "fl_base", {}), getattr(st, "sat_base", {})),
                  (getattr(st, "wfl_base", {}), getattr(st, "wsat_base", {}))):
        for act in asset.actuators:
            kb = bases[0].get(id(act))
            if kb is None:
                continue
            fa = f[:, act.target_ids]
            act.force_limit[:] = kb * fa
            act.saturation_effort[:] = bases[1][id(act)] * fa


def derate_state(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic-only (v5): per joint [heat fraction (T - T_amb) / (T_knee - T_amb), fast rms / own peak, derate factor]."""
    st = state(env, asset_cfg)
    if getattr(st, "d5", None) is None:
        return torch.zeros(env.num_envs, 3 * st.peak.numel(), device=env.device)
    pk = (st.peak * st.strength).clamp(min=1e-3)
    heat = ((st.d5_T - st.d5_t_amb) / (st.d5_t_k1 - st.d5_t_amb).clamp(min=1.0)).clamp(-0.5, 2.0)
    return torch.cat([heat, (st.d5_t2f.sqrt() / pk).clamp(max=2.0), st.derate], -1)


def hw_step(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    brown_rate_hz: float = 0.1,
    brown_depth: tuple[float, float] = (0.05, 0.10),
    brown_dur_s: tuple[float, float] = (0.2, 0.5),
    thermal_tau_s: float = 3.0,
    derate_on: float = 0.55,
    derate_full: float = 0.85,
    derate_min: float = 0.7,
    current_tau_s: float = 0.1,
    v_min: float = 18.0,
    v_scale_max: float | None = None,
    command_name: str = "twist",
    contact_sensor: str = "wheels_ground_contact",
    asset_cfg: SceneEntityCfg = _ROBOT,
    wheel_cfg: SceneEntityCfg = WHEELS,
) -> None:
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    d, dt, w = env.device, float(env.step_dt), float(st.width)
    nj = st.kcu.numel()
    tau, qd = asset.data.qfrc_actuator[:, :nj], asset.data.joint_vel[:, :nj]

    # battery sag and brown-outs
    st.p_elec = electrical_power(env, asset_cfg)
    # the pack and the bus capacitors filter current spikes (landings): low-pass the current, tau ~0.1 s
    ai = min(1.0, dt / current_tau_s)
    st.i_bus = (1.0 - ai) * st.i_bus + ai * st.p_elec / st.v_bus.clamp(min=v_min)
    v = st.v_oc - st.i_bus * st.r_int
    start = (st.brown_t <= 0) & (torch.rand(env.num_envs, device=d) < brown_rate_hz * w * dt)
    if start.any():
        m = int(start.sum())
        st.brown_t[start] = brown_dur_s[0] + torch.rand(m, device=d) * (brown_dur_s[1] - brown_dur_s[0])
        st.brown_depth[start] = brown_depth[0] + torch.rand(m, device=d) * (brown_depth[1] - brown_depth[0])
    active = st.brown_t > 0
    v = torch.where(active, v * (1.0 - st.brown_depth), v)
    st.brown_t = (st.brown_t - dt).clamp(min=0.0)
    st.v_bus = v.clamp(min=v_min)
    st.v_scale = st.v_bus / V_SPEC
    # v4 v_scale_max (1.0): never run a motor faster than its measured / quoted no-load speed (motors derate above the data)
    if v_scale_max is not None:
        st.v_scale = st.v_scale.clamp(max=float(v_scale_max))
    for act in asset.actuators:
        base = st.vnl_base.get(id(act))
        if base is not None:
            vs = st.v_bus[:, None] / st.v_ref.get(id(act), torch.full_like(base[:, :1], V_SPEC))
            if v_scale_max is not None:
                vs = vs.clamp(max=float(v_scale_max))
            act.velocity_limit_motor[:] = base * vs
    if _RCAP is not None and hasattr(st, "wform"):   # stage R: cap curriculum + lowered-no-load form (3)
        _rcap_update(st, env)
        wa = getattr(st, "wact", None)
        if wa is not None:
            nlm = (st.wform == 3)[:, None]
            vcap = (st.wcap_eff * st.wnl)[:, None]
            wa.velocity_limit_motor[:] = torch.where(nlm, torch.minimum(wa.velocity_limit_motor, vcap), wa.velocity_limit_motor)

    # thermal integrator (EMA of tau^2)
    a = min(1.0, dt / thermal_tau_s)
    st.tau2.mul_(1.0 - a).add_(a * tau * tau)
    # thermal / current-protection derate (drivers cut peak current when a motor runs hot): legs only. rms torque
    # (EMA, tau thermal_tau_s) above derate_on x peak lowers that joint's peak torque linearly, down to derate_min x at
    # derate_full x peak. Sustained overuse therefore costs real torque, as on hardware.
    if getattr(st, "d5", None) is not None:
        _derate_v5_step(asset, st, tau, dt)
    elif derate_min < 1.0 and hasattr(st, "fl_base"):
        r = st.tau2.sqrt() / st.peak.clamp(min=1e-3)
        f = (1.0 - (r - derate_on) / max(derate_full - derate_on, 1e-3) * (1.0 - derate_min)).clamp(derate_min, 1.0)
        st.derate = f
        for act in asset.actuators:
            kb = st.fl_base.get(id(act))
            if kb is None:
                continue
            fa = f[:, act.target_ids]
            act.force_limit[:] = kb * fa
            act.saturation_effort[:] = st.sat_base[id(act)] * fa

    # drift tracker: heading and lateral offset since the last command change
    root = asset.data
    try:
        cmd = env.command_manager.get_command(command_name)[:, :3]
    except Exception:  # noqa: BLE001
        cmd = None
    yaw = _yaw(root.root_link_quat_w)
    pos = root.root_link_pos_w[:, :2]
    if cmd is not None:
        changed = (cmd - st.prev_cmd).abs().amax(-1) > 1e-3
        fresh = env.episode_length_buf <= 1
        reset = changed | fresh
        st.heading_ref = torch.where(reset, yaw, st.heading_ref + cmd[:, 2] * dt)
        st.pos0 = torch.where(reset[:, None], pos, st.pos0)
        st.prev_cmd = cmd.clone()
        st.head_err = _wrap(yaw - st.heading_ref)
        rel = pos - st.pos0
        lat = -torch.sin(st.heading_ref) * rel[:, 0] + torch.cos(st.heading_ref) * rel[:, 1]
        straight = (cmd[:, 2].abs() < 0.05) & (cmd[:, 1].abs() < 0.05)
        st.lat = torch.where(straight, lat, torch.zeros_like(lat))

    # grass blade drag on grounded wheels: F = -c |v_h| v_h
    if bool((st.drag_c > 0).any()):
        wheel_cfg = _res(env, wheel_cfg)
        bids = wheel_cfg.body_ids
        vel = root.body_link_lin_vel_w[:, bids, :]
        vh = vel.clone()
        vh[..., 2] = 0.0
        f = -st.drag_c[:, None, None] * vh.norm(dim=-1, keepdim=True) * vh
        try:
            found = env.scene[contact_sensor].data.found
            f = f * (found.reshape(env.num_envs, -1)[:, : f.shape[1], None] > 0).float()
        except Exception:  # noqa: BLE001  no contact sensor: apply always
            pass
        asset.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=bids)


# ============================================================ observations
def gyro_biased(env: "ManagerBasedRlEnv", sensor_name: str = "robot/imu_ang_vel") -> torch.Tensor:
    """Body angular velocity from the IMU plus this episode's constant gyro bias (actor; same width as the stock term)."""
    from mjlab.envs import mdp as envs_mdp

    g = envs_mdp.builtin_sensor(env, sensor_name=sensor_name)
    st = getattr(env, "_xt_hw", None)
    return g if st is None else g + st.gyro_bias


def hw_privileged(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic-only: everything the hardware layer randomised plus its live state (95-D for 16 joints)."""
    st = state(env, asset_cfg)
    therm = (st.tau2.sqrt() / st.peak).clamp(max=2.0)
    return torch.cat([
        st.v_scale[:, None], st.k[:, None], st.r_int[:, None] * 10.0, (st.brown_t > 0).float()[:, None],
        st.strength, st.speed, st.kp, st.kd, st.crr * 10.0, st.solref * 20.0, st.gyro_bias * 20.0, therm,
        st.drag_c[:, None] * 20.0,
    ], dim=-1)


def hw_privileged_v5(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT,
                     wheel_cfg: SceneEntityCfg = WHEELS) -> torch.Tensor:
    """Critic-only (v5, XT_V5_PRIV2=1; docs/V5_PLAN.md 10): the per-env quantities v5's rewards depend on that
    hw_privileged does not carry (9-D + 16 current-protection onsets = 25-D): wheel friction mu per wheel (4; the grip-limited speed reference uses it), the
    EFFECTIVE rolling-resistance coefficient x 10 (1; the per-env rolling window uses it; hw_privileged's crr misses the
    organisers'-contact override) and the wheel joint damping / 0.05 per wheel (4; the main rolling loss, v3.1 band
    0.025-0.065)."""
    asset_cfg, wheel_cfg = _res(env, asset_cfg), _res(env, wheel_cfg)
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    gid = asset.indexing.geom_ids[wheel_cfg.geom_ids]
    dof = asset.indexing.joint_v_adr[wheel_cfg.joint_ids]
    mu = env.sim.model.geom_friction[:, gid, 0].float()
    damp = env.sim.model.dof_damping[:, dof].float() / 0.05
    crr = getattr(st, "roll_crr", None)
    crr = torch.full((env.num_envs,), 0.0125, device=env.device) if crr is None else crr
    # + the driver current-protection onset per joint (fraction of own peak on the 2 s RMS; 0 when the v5 derate model is
    # off): the one derate a 100 m dash can reach (a dash heats a winding 1-2 K; docs/V5_PLAN.md 10). Lets the value
    # function tell a push that will trip from one that will not; the actor stays blind (no such sensor).
    nj = st.peak.numel()
    on_f = st.d5_on_f.float() if getattr(st, "d5", None) is not None else torch.zeros(env.num_envs, nj, device=env.device)
    return torch.cat([mu, crr[:, None].float() * 10.0, damp, on_f], -1).clamp(-10.0, 10.0)


def drift_state(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic-only: heading error and lateral offset since the last command change (rad, m)."""
    st = state(env, asset_cfg)
    return torch.stack([st.head_err, st.lat.clamp(-5.0, 5.0)], dim=-1)


# ============================================================ rewards
def electrical_cot(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 0.5,
                   clip: float = 3.0, cmd_threshold: float = 0.1,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Electrical cost of transport P_elec / (m g max(|v_xy|, v_min)), only while motion is commanded.
    Holding torque at a limit costs copper loss here, as it costs heat on the robot."""
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1)
    v = asset.data.root_link_lin_vel_b[:, :2].norm(dim=-1).clamp(min=v_min)
    cmd = env.command_manager.get_command(command_name)[:, :3]
    moving = (cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs()) > cmd_threshold
    return ((st.p_elec - P_IDLE) / (mass * G * v)).clamp(max=clip) * moving.float()


def heading_hold(env: "ManagerBasedRlEnv", lat_weight: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """|heading error| + lat_weight * |lateral offset| while the command is straight (zero yaw and lateral)."""
    st = state(env, asset_cfg)
    return st.head_err.abs() + lat_weight * st.lat.abs()


def actuation_privileged(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic-only: where each motor sits on its envelope (32-D for 16 joints).

    [0:16]  applied torque / this env's peak torque (signed)
    [16:32] joint speed / this env's no-load speed (signed): nominal no-load per joint (hip, thigh 20; calf 10;
            wheel 45 rad/s, leg order hip / thigh / calf / wheel) x this env's speed scale
    Lets the value function see how close each motor is to its limits, which the envelope / CoT terms depend on.
    """
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    st = state(env, asset_cfg)
    nj = st.peak.shape[-1]
    tau, qd = asset.data.qfrc_actuator[:, :nj], asset.data.joint_vel[:, :nj]
    nl = torch.tensor([20.0, 20.0, 10.0, 45.0] * (nj // 4), device=qd.device) * st.speed
    return torch.cat([(tau / st.peak.clamp(min=1e-3)).clamp(-3, 3), (qd / nl.clamp(min=1e-3)).clamp(-3, 3)], -1)


# On the robot this term is the plain gyro; the bias is a training-time corruption only.
gyro_biased.__deploy_name__ = "builtin_sensor"


# ---------------------------------------------------------------- soft limits (reward shaping, no hard clamp)
_LEG_RANGES = {"thigh": (-1.7169, 2.5758), "calf": (-2.80, -0.86)}   # joint ranges (= the old hard clip set)


def _range_tensors(env, asset):
    key = "_xt_range_cache"
    c = getattr(env, key, None)
    if c is None:
        names = list(asset.joint_names)
        ids, lo, hi = [], [], []
        for i, n in enumerate(names):
            for k, (a, b) in _LEG_RANGES.items():
                if f"_{k}_joint" in n:
                    ids.append(i); lo.append(a); hi.append(b)
        wid = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
        d = env.device
        c = (torch.tensor(ids, device=d), torch.tensor(lo, device=d), torch.tensor(hi, device=d),
             torch.tensor(wid, device=d))
        setattr(env, key, c)
    return c


def target_beyond_range(env: "ManagerBasedRlEnv", margin_scale: float = 0.1, wheel_soft: float = 40.0,
                        wheel_scale: float = 2.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Soft replacement for the hard target clip.

    legs:   sum over thigh / calf of (excess / margin_scale)^2, excess = how far the PD position target lies
            beyond the joint range (driving a joint into its end stop at stall current)
    wheels: sum of (relu(|w_target| - wheel_soft) / wheel_scale)^2 (velocity targets past 40 rad/s)
    Quadratic: a brief, small excursion is cheap (it can still use the headroom on an obstacle), a sustained or large one
    is not. 0.1 rad beyond the range costs 1 per joint; 44 rad/s costs 4 per wheel.
    """
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    ids, lo, hi, wid = _range_tensors(env, asset)
    tgt = asset.data.joint_pos_target[:, ids]
    ex = torch.relu(tgt - hi) + torch.relu(lo - tgt)
    out = torch.square(ex / margin_scale).sum(-1)
    wt = asset.data.joint_vel_target[:, wid].abs()
    return out + torch.square(torch.relu(wt - wheel_soft) / wheel_scale).sum(-1)


def thermal_overload(env: "ManagerBasedRlEnv", onset: float = 0.6, scale: float = 0.1,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum over joints of (relu(rms_tau / peak - onset) / scale)^2, rms from the hardware layer's thermal EMA.
    Torque spikes are free; sustained torque above ~60 % of peak (a continuous-rating proxy) is not."""
    st = state(env, _res(env, asset_cfg))
    r = st.tau2.sqrt() / st.peak.clamp(min=1e-3)
    return torch.square(torch.relu(r - onset) / scale).sum(-1)


def physics_privileged(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic-only mechanical features (24-D):
    [0:16]  mechanical power per joint tau * qdot / 100 W
    [16:20] wheel longitudinal slip (w * r - v_hub_fwd) / max(|v_hub_fwd|, 0.5), v_hub_fwd = wheel-hub velocity
            along the base heading
    [20]    total positive mechanical power / 500 W
    [21]    kinetic energy of the base 0.5 m v^2 / 500 J
    [22:24] base forward / lateral acceleration (change of base velocity per control step) / 10 m/s^2
    """
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    d = asset.data
    st = state(env, asset_cfg)
    nj = st.peak.shape[-1]
    p = d.qfrc_actuator[:, :nj] * d.joint_vel[:, :nj]
    names = list(asset.joint_names)
    wid = [i for i, n in enumerate(names) if n.endswith("_wheel_joint")]
    bids = asset.find_bodies(list(_WHEEL_BODIES), preserve_order=True)[0]
    v_hub = d.body_link_lin_vel_w[:, bids]                       # [B, 4, 3]
    fwd = d.root_link_quat_w.new_zeros(env.num_envs, 3)
    q = d.root_link_quat_w                                       # (w, x, y, z)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fwd[:, 0] = 1 - 2 * (y * y + z * z); fwd[:, 1] = 2 * (x * y + w * z)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_f = (v_hub[..., :2] * fwd[:, None, :2]).sum(-1)
    r = 0.086
    slip = (d.joint_vel[:, wid] * r - v_f) / v_f.abs().clamp(min=0.5)
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids].sum(-1)
    v = d.root_link_lin_vel_w
    ke = 0.5 * mass * (v * v).sum(-1)
    prev = getattr(env, "_xt_prev_vb", None)
    vb = d.root_link_lin_vel_b[:, :2]
    acc = torch.zeros_like(vb) if prev is None or prev.shape != vb.shape else (vb - prev) / env.step_dt
    env._xt_prev_vb = vb.clone()
    return torch.cat([p / 100.0, slip.clamp(-5, 5), (torch.relu(p).sum(-1) / 500.0)[:, None],
                      (ke / 500.0)[:, None], (acc / 10.0).clamp(-5, 5)], -1)



def joint_pos_soft_limit(env: "ManagerBasedRlEnv", soft: float = 0.9, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """legged_gym-style: sum over thigh / calf of how far the ACTUAL joint position lies outside the central
    ``soft`` fraction of its range (rad). Keeps the joints off their mechanical stops."""
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    ids, lo, hi, _ = _range_tensors(env, asset)
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * soft
    q = asset.data.joint_pos[:, ids]
    return (torch.relu(q - (c + h)) + torch.relu((c - h) - q)).sum(-1)


def joint_stop_hit(env: "ManagerBasedRlEnv", soft: float = 0.95, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Hardware stops are hard clamps: inside the outer (1 - soft) band of a thigh / calf range, penalise
    depth past the band x (1 + speed toward the stop), so only fast arrivals at the end are priced, not the working range."""
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    ids, lo, hi, _ = _range_tensors(env, asset)
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * soft
    q, qd = asset.data.joint_pos[:, ids], asset.data.joint_vel[:, ids]
    up, dn = torch.relu(q - (c + h)), torch.relu((c - h) - q)
    return (up * (1.0 + torch.relu(qd)) + dn * (1.0 + torch.relu(-qd))).sum(-1)


def stance_width(env: "ManagerBasedRlEnv", command_name: str = "twist", front_min: float = 0.05, rear_min: float = -0.03,
                 scale: float = 0.10, sym_w: float = 1.0, vx_min: float = 4.0, vx_full: float = 5.0,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Wide, symmetric base at speed (|cmd vx| > vx_min). Outward abduction = +q_hip (left) / -q_hip (right).
    Hinge: ((min - outward) / scale)^2 for fronts below front_min and rears below rear_min, plus
    sym_w * ((out_FL - out_FR)^2 + (out_RL - out_RR)^2) / scale^2. Fronts wider than rears keeps a lateral offset
    between same-side wheels (the legacy policies' way of avoiding front-calf / rear-wheel contact), while both pairs
    stay at or outside neutral (legacy w11 / w12 tucked the rears in by up to 0.22 rad, asymmetrically)."""
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    key = "_xt_hip_ids"
    hid = getattr(env, key, None)
    if hid is None:
        names = list(asset.joint_names)
        hid = torch.tensor([names.index(f"{l}_hip_joint") for l in ("FL", "FR", "RL", "RR")], device=env.device)
        setattr(env, key, hid)
    q = asset.data.joint_pos[:, hid]
    out = q * torch.tensor([1.0, -1.0, 1.0, -1.0], device=env.device)
    mins = torch.tensor([front_min, front_min, rear_min, rear_min], device=env.device)
    pen = torch.square(torch.relu(mins - out) / scale).sum(-1)
    pen = pen + sym_w * (torch.square(out[:, 0] - out[:, 1]) + torch.square(out[:, 2] - out[:, 3])) / scale ** 2
    cmd = env.command_manager.get_command(command_name)
    # ramps in between vx_min and vx_full (sprint speeds only). Config E v1 gated it at 2 m/s with front_min 0.10 /
    # rear_min 0 / scale 0.05 / weight -0.3: the rolling stage's speed cap stalled at 2.0-2.2 (config A: 3.5).
    return pen * ((cmd[:, 0].abs() - vx_min) / max(vx_full - vx_min, 1e-3)).clamp(0.0, 1.0)



def forward_speed_band(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.15, scale: float = 0.5,
                       vx_min: float = 1.0, wz_max: float = 0.3, lin_k: float = 0.0, lin_tol_rel: float = 0.03,
                       lin_tol_min: float = 0.05, lin_vmax: float = 4.5, both_dirs: bool = False,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Symmetric forward-speed tracking band: ((|v_x - cmd_vx| - tol)+ / scale)^2 for non-turning forward commands
    (cmd vx > vx_min, |cmd wz| < wz_max). The exp / linear trackers saturate for large errors and are flat inside the
    std; this keeps pulling the speed onto the command from both sides (P2B probes: +16 % over at cmd 3, -9 % under at 5)."""
    asset_cfg = _res(env, asset_cfg)
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    err = (vx - cmd[:, 0]).abs()
    # both_dirs (v9): reverse commands are judged too (|cmd vx| > vx_min); chain E's band only saw forward > 1 m/s
    fwd = cmd[:, 0].abs() > vx_min if both_dirs else cmd[:, 0] > vx_min
    gate = (fwd & (cmd[:, 2].abs() < wz_max)).float()
    out = torch.square(torch.relu(err - tol) / scale)
    if lin_k > 0.0:
        # v5 (docs/V5_PLAN.md 10, 2026-11-24): the 0.15 m/s dead zone and the flat quadratic let rolling run 5-10 % slow.
        # A linear term beyond lin_tol_rel x cmd (floored) below lin_vmax: a constant pull near the target, bounded far
        # from it (1 m/s error -> lin_k, vs 11.6 for the quadratic). Dash commands (>= lin_vmax) are unchanged.
        c = cmd[:, 0].abs()
        tol_l = (c * lin_tol_rel).clamp(min=lin_tol_min)
        out = out + lin_k * torch.relu(err - tol_l) * (c < lin_vmax).float()
    return out * gate


def torque_slew(env: "ManagerBasedRlEnv", thr: float = 700.0, scale: float = 700.0,
                asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Leg torque slew penalty (the graded D term): mean over the selected joints of (relu(|d tau / dt| - thr) / scale)^2,
    tau = the applied actuator torque (qfrc_actuator, after the motor layer) once per CONTROL step (20 ms).
    Scale: the benchmark's dtau_p99 is taken at the 0.5 ms eval physics step, where it is dominated by the PD torque
    step that every 50 Hz action change causes; at the 20 ms control step the same effect is ~7x smaller but moves with
    it (eval-cluster probes, thigh + calf mean p99: P2B 1070, P2C 1380, P2DMid 1730 N.m/s, against bench leg-mean 8960 /
    12880 / 12530). thr 700 N.m/s is the control-step level of the D aspiration (6300 at the physics step); the 11000
    cap is ~1300. The first step of an episode is skipped (the previous torque belongs to the last episode)."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    prev = getattr(env, "_xt_slew_prev", None)
    if prev is None or prev.shape != tau.shape:
        prev = tau.clone()
    d = (tau - prev).abs() / env.step_dt
    d = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(d), d)
    env._xt_slew_prev = tau.clone()
    return torch.square(torch.relu(d - thr) / scale).mean(dim=-1)

