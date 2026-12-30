"""v14 reward / event terms (docs/V14_STATE.md). P2DMid from v12 P2C s2 1800 / h10 1600.

- under_speed_smooth: wave2.under_speed with v4.terrain_smooth as the ground gate instead of the 3 cm flat spread. The 3 cm gate
  reads the football pitch (bench "field", 6 cm undulation, and field_rough's 0.5-3 cm clumps) as NOT flat, so the dash speed
  pressure never reached grass; terrain_smooth still excludes block / curb / stair edges (neighbouring-ray jump > 3.5 cm).
- reverse_under_speed: the reverse lane's deficit max(0, |cmd| - (-v_x)) for cmd < -rev_from, after a grace (the robot first has
  to brake from its forward speed). P2C s2 tracks -1 at -0.65 and a reversal from 5 m/s ends at -0.38 (acsprobe 2026-11-30).
- resample_ground_pitch: hw.resample_ground, then a share of the grass draws is re-drawn around the Guwahati December pitch mode
  (dry season, firm worn turf): rolling Crr triangular(0.03, 0.06, 0.12), blade drag triangular(0.02, 0.04, 0.12), contact
  time constant triangular(0.02, 0.03, 0.05). The rest keep hw's uniform ranges (DR intact).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw
from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def under_speed_smooth(env: "ManagerBasedRlEnv", command_name: str, v_from: float = 5.5, sensor_name: str = "terrain_scan",
                       step_tol: float = 0.035, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """wave2.under_speed (turn-relaxed deficit above v_from) gated by v4.terrain_smooth. Negative weight."""
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as _w2
    short = _w2.under_speed(env, command_name, v_from=v_from, sensor_name=None, asset_cfg=asset_cfg)
    if sensor_name in env.scene.sensors:
        short = short * _v4.terrain_smooth(env, sensor_name, step_tol).reshape(-1)
    return short


def under_speed_v14(env: "ManagerBasedRlEnv", command_name: str, v_from: float = 5.5, sensor_name: str = "terrain_scan",
                    tol: float = 0.03, smooth: bool = False, knee: float = 0.0, tail: float = 1.0,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """wave2.under_speed with (a) optionally the v4.terrain_smooth gate and (b) a concave shape past ``knee`` m/s of deficit:
    d -> knee + tail * (d - knee). At weight -12 and a collapsed 10 kg roll (deficit 2.5-3 m/s) the linear term alone (30-36 /s)
    sits at the 30 /s exempt floor, so the floor flattens the basin and no gradient leads back to the stride (v14 hypothesis).
    knee 0 = linear (unchanged)."""
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as _w2
    from xterra_loco.mjlab.tasks.velocity.mdp.wave2 import terrain_flat
    short = _w2.under_speed(env, command_name, v_from=v_from, sensor_name=None, asset_cfg=asset_cfg)
    if sensor_name in env.scene.sensors:
        g = _v4.terrain_smooth(env, sensor_name).reshape(-1) if smooth else terrain_flat(env, sensor_name, tol).reshape(-1)
        short = short * g
    if knee > 0.0:
        short = torch.where(short > knee, knee + tail * (short - knee), short)
    return short


def speed_band_side(env: "ManagerBasedRlEnv", command_name: str = "twist", side: str = "under", vx_min: float = 0.3,
                    wz_max: float = 0.3, tol: float = 0.05, scale: float = 0.5, lin_k: float = 0.5, lin_tol_rel: float = 0.02,
                    lin_tol_min: float = 0.05, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v5.speed_band_v6 restricted to one side of the command. "under" = |v| short of |cmd| in the command's direction
    (too slow; the v14 hypothesis is that this side, clipped inside the positive-only sum, is what lets the 10 kg roll win:
    S2b, which exempted the whole band, kept 10 kg at 4.68 m/s while every clipped-band v14 arm collapsed); "over" = past it
    (too fast / not braking; kept INSIDE the clip, as E1, whose clipped band had no braking falls)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    c = cmd[:, 0]
    sgn = torch.sign(c)
    short = (c - vx) * sgn                      # > 0: slower than the command (in its direction)
    err = torch.relu(short) if side == "under" else torch.relu(-short)
    gate = ((c.abs() > vx_min) & (cmd[:, 2].abs() < wz_max)).float()
    out = torch.square(torch.relu(err - tol) / scale)
    tol_l = (c.abs() * lin_tol_rel).clamp(min=lin_tol_min)
    out = out + lin_k * torch.relu(err - tol_l)
    return out * gate


def reverse_under_speed(env: "ManagerBasedRlEnv", command_name: str, rev_from: float = 0.3, grace_s: float = 1.5,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """max(0, |cmd_x| - (-v_x)) while cmd_x < -rev_from has been held for more than grace_s (per-env timer). Negative weight."""
    asset = env.scene[asset_cfg.name]
    vc = env.command_manager.get_command(command_name)[:, 0]
    rev = vc < -rev_from
    t = getattr(env, "_xt_v14_rev_t", None)
    if t is None or t.shape != vc.shape:
        t = torch.zeros_like(vc)
    t = torch.where(rev, t + float(env.step_dt), torch.zeros_like(t))
    env._xt_v14_rev_t = t
    short = ((-vc) - (-asset.data.root_link_lin_vel_b[:, 0])).clamp(min=0.0)
    return short * (rev & (t > grace_s)).float()


def _tri(n_shape, lo: float, mode: float, hi: float, device) -> torch.Tensor:
    u = torch.rand(n_shape, device=device)
    c = (mode - lo) / (hi - lo)
    a = lo + torch.sqrt(u * (hi - lo) * (mode - lo))
    b = hi - torch.sqrt((1.0 - u) * (hi - lo) * (hi - mode))
    return torch.where(u < c, a, b)


def resample_ground_pitch(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, grass_frac: float = 0.3,
                          mode_frac: float = 0.6, crr_mode: tuple[float, float, float] = (0.03, 0.06, 0.12),
                          drag_mode: tuple[float, float, float] = (0.02, 0.04, 0.12),
                          sol_mode: tuple[float, float, float] = (0.02, 0.03, 0.05), **kw) -> None:
    """hw.resample_ground, then `mode_frac` of the grass envs re-drawn from the Guwahati-pitch triangular laws."""
    _hw.resample_ground(env, env_ids, grass_frac=grass_frac, **kw)
    asset_cfg = kw.get("asset_cfg", _hw._ROBOT)
    wheel_cfg = _hw._res(env, kw.get("wheel_cfg", _hw.WHEELS))
    st = _hw.state(env, asset_cfg)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    d = env.device
    gl = getattr(env, "_xt_grass_last", None)
    if gl is None or gl[0].numel() != n:
        return
    grass = gl[1]
    sel = grass & (torch.rand(n, device=d) < mode_frac)
    if not bool(sel.any()):
        return
    ids = env_ids[sel]
    m = ids.numel()
    crr = _tri((m, 4), *crr_mode, d)
    sol = _tri((m, 4), *sol_mode, d)
    st.crr[ids], st.solref[ids] = crr, sol
    st.drag_c[ids] = _tri(m, *drag_mode, d)
    asset = env.scene[asset_cfg.name]
    dof = asset.indexing.joint_v_adr[wheel_cfg.joint_ids]
    gid = asset.indexing.geom_ids[wheel_cfg.geom_ids]
    r_w = getattr(_hw.C, "DHAV1W_WHEEL_RADIUS", 0.086)
    if _hw._rolling_contacts():
        roll = crr * r_w
        _hw._store_roll_crr(env, st, ids, crr.mean(-1))
        env.sim.model.geom_friction[ids[:, None], gid[None, :], 2] = roll.to(env.sim.model.geom_friction.dtype)
    else:
        mass = env.sim.model.body_mass[ids][:, asset.indexing.body_ids].sum(-1)
        fl = _hw.C.WHEEL_JOINT_FRICTIONLOSS + crr * (mass[:, None] * _hw.G / 4.0) * r_w
        _hw._store_roll_crr(env, st, ids, crr.mean(-1))
        env.sim.model.dof_frictionloss[ids[:, None], dof[None, :]] = fl.to(env.sim.model.dof_frictionloss.dtype)
    env.sim.model.geom_solref[ids[:, None], gid[None, :], 0] = sol.to(env.sim.model.geom_solref.dtype)


# ---------------------------------------------------------------- v14e: high-speed gait reference, rough-ground speed (16:30 IST)
_REF_CACHE: dict = {}


def _ref_tables(env: "ManagerBasedRlEnv", path: str, asset) -> dict:
    """Load the gait table (scripts/v14/build_gait_ref.py) once per (file, device) and map its 16 joint columns to the asset
    by NAME (the table is in sim2sim POLICY_JOINT_NAMES order; the asset order is never assumed)."""
    key = (path, str(env.device), id(asset))
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    import numpy as np

    z = np.load(path)
    names = [str(n) for n in z["names"]]
    an = list(asset.joint_names)
    idx = torch.tensor([an.index(n) for n in names], device=env.device, dtype=torch.long)
    leg = torch.tensor([i for i, n in enumerate(names) if "wheel" not in n], device=env.device, dtype=torch.long)
    wh = torch.tensor([i for i, n in enumerate(names) if "wheel" in n], device=env.device, dtype=torch.long)
    P = z["q"].shape[1]
    th = torch.arange(P, device=env.device, dtype=torch.float32) * (2 * torch.pi / P)
    T = {"v": torch.tensor(z["v"], device=env.device), "f": torch.tensor(z["f"], device=env.device),
         "q": torch.tensor(z["q"], device=env.device), "dq": torch.tensor(z["dq"], device=env.device),
         "idx": idx, "leg": leg, "wh": wh, "cos": torch.cos(th), "sin": torch.sin(th)}
    _REF_CACHE[key] = T
    return T


def ref_gait_mimic(env: "ManagerBasedRlEnv", command_name: str, path: str, v0: float = 4.6, v1: float = 5.2,
                   margin: float = 0.6, tau: float = 0.02, pos_k: float = 10.0, vel_k: float = 0.01, wz_max: float = 0.3,
                   sensor_name: str = "terrain_scan", flat_tol: float = 0.03,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Phase-free match to a RECORDED high-speed gait (user 2026-11-30: v9d3's gait as the reference above P2C speeds).
    Table rows are indexed by the reference's achieved speed; the row used is at v_ref = min(cmd, v_base + margin), so the
    reference grows with the robot's actual speed (no 6 m/s gait from a standstill). Joint speeds in the table are clipped
    to 0.95x no-load at build time. Reward = (0.25 exp(-pos_k pos_err) + 0.75 exp(-vel_k vel_err)) x (0.5 + 0.5 progress)
    x ramp(cmd, v0 -> v1) on flat ground (3 cm gate, as the faded stride terms) and straight commands only.
    Measured (scripts/v14/eval_gait_ref.py, pos_k 10 / vel_k 0.005-0.01): v9d3's own gait 0.94-0.96, H600's 0.65-0.73."""
    from xterra_loco.mjlab.tasks.velocity.mdp.wave2 import terrain_flat

    asset = env.scene[asset_cfg.name]
    T = _ref_tables(env, path, asset)
    cmd = env.command_manager.get_command(command_name)
    c = cmd[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    s = ((c - v0) / (v1 - v0)).clamp(0.0, 1.0) * (cmd[:, 2].abs() < wz_max).float()
    if sensor_name in env.scene.sensors:
        s = s * terrain_flat(env, sensor_name, flat_tol).reshape(-1)
    vt = T["v"]
    K = vt.numel()
    vr = torch.minimum(c, vx + margin).clamp(float(vt[0]), float(vt[-1]))
    i1 = torch.bucketize(vr, vt).clamp(1, K - 1)
    i0 = i1 - 1
    a = ((vr - vt[i0]) / (vt[i1] - vt[i0]).clamp(min=1e-6)).clamp(0.0, 1.0)
    a3 = a.view(-1, 1, 1)
    qR = T["q"][i0] * (1 - a3) + T["q"][i1] * a3           # [B, P, 16]
    dqR = T["dq"][i0] * (1 - a3) + T["dq"][i1] * a3
    fR = T["f"][i0] * (1 - a) + T["f"][i1] * a
    q = asset.data.joint_pos[:, T["idx"]]
    dq = asset.data.joint_vel[:, T["idx"]]
    L, W = T["leg"], T["wh"]
    dist = torch.sum(torch.square(q[:, None, L] - qR[:, :, L]), dim=-1)    # [B, P]
    w = torch.softmax(-dist / tau, dim=-1)
    pos_err = torch.sum(w * dist, dim=-1)
    dq_ref = torch.einsum("bp,bpj->bj", w, dqR)
    vel_err = torch.sum(torch.square(dq[:, L] - dq_ref[:, L]), dim=-1) + torch.sum(torch.square(dq[:, W] - dq_ref[:, W]), dim=-1)
    phi = torch.atan2(w @ T["sin"], w @ T["cos"])
    prev = getattr(env, "_xt_v14_ref_phi", None)
    if prev is None or prev.shape != phi.shape:
        prev = phi.clone()
    prev = torch.where(env.episode_length_buf <= 1, phi, prev)
    dphi = torch.remainder(phi - prev + torch.pi, 2 * torch.pi) - torch.pi
    env._xt_v14_ref_phi = phi.detach().clone()
    prog = (dphi / (2 * torch.pi * fR * env.step_dt).clamp(min=1e-6)).clamp(0.0, 1.0)
    base = 0.25 * torch.exp(-pos_k * pos_err) + 0.75 * torch.exp(-vel_k * vel_err)
    return base * (0.5 + 0.5 * prog) * s


def under_speed_rough(env: "ManagerBasedRlEnv", command_name: str, v_cap: float = 3.8, v_from: float = 1.0,
                      sensor_name: str = "terrain_scan", tol: float = 0.03, wz_max: float = 0.3,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """max(0, min(cmd_x, v_cap) - v_x) on NOT-flat ground (complement of under_speed's 3 cm gate), straight commands.
    The 269 bench's DNFs are timed 100 m dashes on blocks / harsh / curbs / outdoor (25-31 s): H600 stops 1-25 m short at a
    median cruise of 2.85 m/s, and nothing in training charged a shortfall off flat ground. v_cap 3.8 ~ the 31 s budget
    (100 m from standstill needs ~3.3 mean, ~3.6 cruise). Negative weight; wrap in v4.steady_gated like under_speed."""
    from xterra_loco.mjlab.tasks.velocity.mdp.wave2 import terrain_flat

    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    c = cmd[:, 0]
    tgt = torch.minimum(c, torch.full_like(c, v_cap))
    short = (tgt - asset.data.root_link_lin_vel_b[:, 0]).clamp(min=0.0)
    short = short * ((c > v_from) & (cmd[:, 2].abs() < wz_max)).float()
    if sensor_name in env.scene.sensors:
        short = short * (1.0 - terrain_flat(env, sensor_name, tol).reshape(-1))
    return short


def calf_speed_soft(env: "ManagerBasedRlEnv", r0: float = 0.85, r_lim: float = 0.95, w: float = 0.03, cap: float = 5.0,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v4.barrier_speed restricted to the CALF joints with an earlier onset (user 2026-11-30: "don't game the calf no-load
    limit, try thighs for some speed"). At cmd 6 the calf is the binding joint (H600 0.93x of its 12.15 rad/s geared
    no-load, v9d3 1.07x) while the thigh runs at ~0.5x of 24.3 rad/s: pricing calf speed from 0.85x moves the extra stroke
    to the thigh. Live no-load (DR, sag) as in v4. Negative weight, keep outside the clip."""
    from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4m

    asset = env.scene[asset_cfg.name]
    names = list(asset.joint_names)
    out = torch.zeros(env.num_envs, device=env.device)
    for act in _v4m._legs(asset):
        ids = act.target_ids
        il = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        m = torch.tensor([1.0 if "calf" in names[i] else 0.0 for i in il], device=env.device)
        if float(m.sum()) == 0.0:
            continue
        r = asset.data.joint_vel[:, ids].abs() / _v4m._MM.net_noload(act).clamp(min=1e-3)
        out += (_v4m._barrier(r, r0, r_lim, w, cap) * m).sum(dim=-1)
    return out


def over_speed_rough(env: "ManagerBasedRlEnv", v_cap: float = 4.0, sensor_name: str = "terrain_scan", step_tol: float = 0.035,
                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """v18: max(0, v_x - v_cap) off smooth ground (1 - v4.terrain_smooth): a soft speed ceiling on blocks / curbs / stairs.
    Every v16 WD2 fall is a pitch-over at 4.5-5 m/s on a block or curb edge. Negative weight, keep outside the clip."""
    vx = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
    over = (vx - v_cap).clamp(min=0.0)
    if sensor_name in env.scene.sensors:
        over = over * (1.0 - _v4.terrain_smooth(env, sensor_name, step_tol).reshape(-1))
    return over


def stand_creep(env: "ManagerBasedRlEnv", command_name: str = "twist", cmd_tol: float = 0.05, wheel_w: float = 0.02,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """v18 (user 2026-12-02: "prevent dhav rolling down a ramp when cmd = 0"; organisers: creep at standstill on 15 / 25 deg):
    |v_xy world| + wheel_w * mean |wheel speed| (rad/s) while the twist command is ~0. Linear, so 2 cm/s of creep is priced (the
    tracking exp kernel barely separates 0 from 0.05 m/s, and stand_still_pose switches OFF above 0.05 m/s). Negative weight,
    keep outside the positive-only clip (XT_V92_EXEMPT_EXTRA)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :2], dim=1) + cmd[:, 2].abs()) < cmd_tol
    v = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1)
    cache = env.__dict__.setdefault("_xt_v18_wheel_ids", {})
    if "ids" not in cache:
        cache["ids"] = [i for i, n in enumerate(asset.joint_names) if "wheel" in n]
    wv = asset.data.joint_vel[:, cache["ids"]].abs().mean(dim=1)
    return (v + wheel_w * wv) * still.float()


def cruise_smooth(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 3.0, track_tol: float = 0.5,
                  sigma_pitch: float = 0.6, sigma_acc: float = 2.0, a_dead: float = 0.5,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), **_unused) -> torch.Tensor:
    """v18 Z (user 2026-12-03: "instead of penalties reward-shape the behaviour that reduces the wobble"): a BOUNDED POSITIVE bonus, paid
    only while sprinting on target (forward command >= v_min and measured v_x within track_tol of it):
        exp(-(pitch_rate / sigma_pitch)^2) * exp(-(max(|a_x| - a_dead, 0) / sigma_acc)^2)        in [0, 1]
    Why not the cruise_wobble penalty: that one is charged only while cruising, so the policy can lower it by NOT cruising (tracking
    worse / slowing). This bonus is earned only by being at speed AND smooth, so it pulls the same way as tracking, and it saturates
    (cannot dominate on rough ground or near a fall). P3 100 sprint: pitch rate rms ~0.56 rad/s (32 deg/s), accel sd ~1.9 m/s2 ->
    bonus ~0.3-0.4 today, 1.0 for a perfectly level, constant-speed sprint. Positive weight; fine inside the positive-only clip."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cruise = ((cmd[:, 0] >= v_min) & ((cmd[:, 0] - vx).abs() < track_tol)).float()
    wy = asset.data.root_link_ang_vel_b[:, 1]
    cache = env.__dict__.setdefault("_xt_v18_smooth_prev", {})
    prev = cache.get("v")
    ok = cache.get("step") == int(env.common_step_counter) - 1 and prev is not None and prev.shape == vx.shape
    acc = (vx - prev) / env.step_dt if ok else torch.zeros_like(vx)
    acc = acc * (env.episode_length_buf > 1).float()
    cache["v"], cache["step"] = vx.clone(), int(env.common_step_counter)
    ex = torch.relu(acc.abs() - a_dead)
    return torch.exp(-(wy / sigma_pitch) ** 2) * torch.exp(-(ex / sigma_acc) ** 2) * cruise


def cruise_wobble(env: "ManagerBasedRlEnv", command_name: str = "twist", kind: str = "pitch", v_min: float = 1.5,
                  track_tol: float = 0.6, a_dead: float = 0.5, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                  **_unused) -> torch.Tensor:
    """v18 (user 2026-12-02: wobble + jerky acceleration in the G1 100 video): G1 100 pumps its legs at 6.4 Hz at cruise (pitch 3.3 deg
    peak-to-peak, forward accel +-1.3 m/s2, jerk p95 47 m/s3). Penalises, only while cruising (forward command >= v_min and the
    measured forward speed within track_tol of it, so launches / braking / obstacles are free):
      kind=pitch : body pitch rate^2 (rad/s)^2 (body-frame angular velocity y)
      kind=acc   : forward acceleration^2 (m/s2)^2 beyond a_dead (finite difference of body-frame v_x over one control step)
    Negative weight, keep outside the positive-only clip (XT_V92_EXEMPT_EXTRA)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cruise = ((cmd[:, 0] >= v_min) & ((cmd[:, 0] - vx).abs() < track_tol)).float()
    if kind == "pitch":
        return asset.data.root_link_ang_vel_b[:, 1] ** 2 * cruise
    cache = env.__dict__.setdefault("_xt_v18_vx_prev", {})
    prev = cache.get("v")
    ok = cache.get("step") == int(env.common_step_counter) - 1 and prev is not None and prev.shape == vx.shape
    acc = (vx - prev) / env.step_dt if ok else torch.zeros_like(vx)
    fresh = env.episode_length_buf > 1
    acc = acc * fresh.float()
    cache["v"], cache["step"] = vx.clone(), int(env.common_step_counter)
    return torch.relu(acc.abs() - a_dead) ** 2 * cruise


def inplace_yaw_lift(env: "ManagerBasedRlEnv", command_name: str = "twist", sensor_name: str = "wheels_ground_contact",
                     wz_min: float = 0.2, vx_max: float = 0.3, vy_max: float = 0.3, **_unused) -> torch.Tensor:
    """v19 habits (docs/V19_HABITS.md): number of wheels OFF the ground during an in-place yaw command (|cmd wz| >= wz_min,
    |cmd vx| < vx_max, |cmd vy| < vy_max), else 0. The rolling-gait terms stand down in in-place turns (v5._not_inplace_yaw), so
    nothing priced the diagonal trot-pivot the v9d3 stance distillation imported (P3 100: a wheel airborne 46 % of a wz 1.5 spin,
    up to 40 mm; P2C s2 1800 / M1 400: 0-11 %, <= 15 mm). Negative weight; put it in XT_V92_EXEMPT_EXTRA (outside the clip)."""
    cmd = env.command_manager.get_command(command_name)
    gate = ((cmd[:, 2].abs() >= wz_min) & (cmd[:, 0].abs() < vx_max) & (cmd[:, 1].abs() < vy_max)).float()
    found = env.scene[sensor_name].data.found
    air = (found.view(found.shape[0], -1)[:, :4] <= 0).float().sum(-1)
    return air * gate


def launch_lift(env: "ManagerBasedRlEnv", command_name: str = "twist", sensor_name: str = "wheels_ground_contact",
                v_max: float = 2.0, cmd_min: float = 0.5, wz_max: float = 0.2, **_unused) -> torch.Tensor:
    """v19 habits v2 (docs/V19_HABITS.md): number of wheels OFF the ground while launching forward (cmd vx > cmd_min, |cmd wz| <
    wz_max, measured forward speed < v_max), else 0. P3 100 strides from ~1 m/s; P2C / M1 roll to ~2.4 m/s first. Replaces the
    M1 launch-leg teacher (which also imported M1's slower launch). Negative weight; smooth-gate it on flat ground; exempt it."""
    cmd = env.command_manager.get_command(command_name)
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    gate = ((cmd[:, 0] > cmd_min) & (cmd[:, 2].abs() < wz_max) & (vx < v_max)).float()
    found = env.scene[sensor_name].data.found
    air = (found.view(found.shape[0], -1)[:, :4] <= 0).float().sum(-1)
    return air * gate


def hip_splay(env: "ManagerBasedRlEnv", command_name: str = "twist", tol: float = 0.02, lin_k: float = 1.0, vx_min: float = 0.3,
              wz_max: float = 0.3, vy_max: float = 0.2, **_unused) -> torch.Tensor:
    """v19 v3 (docs/V19_HABITS.md): SPLAY only = the symmetric hip component per axle, s = (q_left - q_right) / 2 (outward > 0:
    FL +, FR - when splayed), sum over axles of relu(|s| - tol)^2 + lin_k relu(|s| - tol). The common-mode part (both hips of an
    axle the same sign = body lean / steering) is free: the all-hips hip_zero / M1 hip teacher of v1-v2 cost small turns at speed
    (Y10 100: +-0.1 rad/s at 3.25 m/s 0.47-0.51 vs P3 0.71-0.77). Moving only (|cmd vx| >= vx_min: in-place yaw untouched),
    |cmd wz| < wz_max, |cmd vy| < vy_max. Negative weight; smooth-gate; exempt."""
    asset = env.scene["robot"]
    ids = getattr(env, "_xt_v19_hip_ids", None)
    if ids is None:
        names = list(asset.joint_names)
        ids = torch.tensor([names.index(f"{l}_hip_joint") for l in ("FL", "FR", "RL", "RR")], device=env.device)
        env._xt_v19_hip_ids = ids
    q = asset.data.joint_pos[:, ids]
    s = torch.stack([(q[:, 0] - q[:, 1]) * 0.5, (q[:, 2] - q[:, 3]) * 0.5], dim=-1)
    x = torch.relu(s.abs() - tol)
    cmd = env.command_manager.get_command(command_name)
    gate = ((cmd[:, 0].abs() >= vx_min) & (cmd[:, 2].abs() < wz_max) & (cmd[:, 1].abs() < vy_max)).float()
    return (x.square() + lin_k * x).sum(-1) * gate


def yaw_band_moving(env: "ManagerBasedRlEnv", command_name: str = "twist", vx_min: float = 1.0, lo: float = 0.95, hi: float = 1.05,
                    abs_tol: float = 0.01, min_cmd: float = 0.05, **_unused) -> torch.Tensor:
    """v19 v3: v4.yaw_ratio_band (under + over side) only while moving (|cmd vx| >= vx_min). The user's priority: P3's in-place yaw
    is the best seen and stays untouched; the blue band is small turns at speed (P3 +-0.1-0.3 at 6.5 m/s: 72-81 %, +-0.1 at
    3.25: 71-77 %). Negative weight; exempt."""
    cmd = env.command_manager.get_command(command_name)
    band = _v4.yaw_ratio_band(env, command_name=command_name, lo=lo, hi=hi, abs_tol=abs_tol, min_cmd=min_cmd)
    return band * (cmd[:, 0].abs() >= vx_min).float()


def inplace_pose(env: "ManagerBasedRlEnv", command_name: str = "twist", wz_min: float = 0.2, vx_max: float = 0.3, vy_max: float = 0.3,
                 tol: float = 0.05, lin_k: float = 1.0, **_unused) -> torch.Tensor:
    """v19 v3 (user 10:00: "a rolling position like the reference ... stays fairly straight"): leg joints (hip / thigh / calf) away from
    the default rolling pose beyond tol during an in-place yaw command, sum of relu(|dq| - tol)^2 + lin_k relu(|dq| - tol). P3 spins
    with the hips at 0.26 / -0.19 rad (track +107 / +91 mm, diagonal trot-pivot); P2C s2 1800 rolls the spin near nominal (+64 / +4 mm,
    no lift). A reward, not a teacher: P3's in-place yaw TRACKING (95-107 %, the best seen) stays the KL reference. Negative; exempt."""
    asset = env.scene["robot"]
    ids = getattr(env, "_xt_v19_leg_ids", None)
    if ids is None:
        names = list(asset.joint_names)
        ids = torch.tensor([names.index(f"{l}_{j}_joint") for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")],
                           device=env.device)
        env._xt_v19_leg_ids = ids
    dq = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    x = torch.relu(dq.abs() - tol)
    cmd = env.command_manager.get_command(command_name)
    gate = ((cmd[:, 2].abs() >= wz_min) & (cmd[:, 0].abs() < vx_max) & (cmd[:, 1].abs() < vy_max)).float()
    return (x.square() + lin_k * x).sum(-1) * gate


def pitch_level(env: "ManagerBasedRlEnv", command_name: str = "twist", pose_name: str = "base_pose", tol_deg: float = 1.0,
                vx_min: float = 0.5, wz_max: float = 0.3, pose_tol: float = 0.02, **_unused) -> torch.Tensor:
    """v19 v3 (user: the rear rises and the body pitches): |body pitch| beyond tol_deg, in degrees, linear, while rolling forward
    (|cmd vx| >= vx_min, |cmd wz| < wz_max) with a level pose command (|pitch cmd| < pose_tol). P3 at 3 m/s rides 3.7 deg nose-down
    (rear wheels 37 mm lower than the front in the body frame, rear legs straightened by the v9d3 copy; P2C 0 deg); the quadratic
    flat_orientation (-3.5) prices that at ~0. Use on flat ground only (smooth gate, spread 3 cm). Negative; exempt."""
    asset = env.scene["robot"]
    g = asset.data.projected_gravity_b
    pitch = torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2])).abs()
    cmd = env.command_manager.get_command(command_name)
    pose = env.command_manager.get_command(pose_name)
    gate = ((cmd[:, 0].abs() >= vx_min) & (cmd[:, 2].abs() < wz_max) & (pose[:, 1].abs() < pose_tol)).float()
    return torch.relu(pitch - tol_deg) * gate
