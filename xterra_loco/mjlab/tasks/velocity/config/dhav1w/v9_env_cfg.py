"""v9 (docs/V9_PLAN.md section 15): chain E's v3 recipe plus the v4-v8 changes the results kept. XT_V9=1, stage from
XT_V9_STAGE (scripts/v3/hw_chain_scratch.sh exports both when V9=1). Applied LAST in apex_p2_env_cfg.hw_overrides, on
top of the chain's own stage config; with XT_V9 unset nothing here runs.

Every change reuses existing code (v4 yaw band, v5 commands / derate / thermal horizon, v6 terrain schedule and
mean-action smoothness). Domain randomisation is chain E's (widths 0.3 / 0.6 / 0.8, unchanged). Not here on purpose:
v5's -2000 termination at 20 / 10 N (stalls), v5's sampled-action smoothness x2 and stepping gate (lost strafe), v6's
death -200 / v7 alive / v8 factor (P2C collapses), DR widening (user: equal to v3 / v5).

Knobs (defaults = v9.0):
  XT_V9_REVERSE   2.0   reverse command range [m/s], every stage with a speed curriculum (chain E: 1.5)
  XT_V9_BRAKE     0.5   braking-lane share of mid-episode changes from P2B (full stop after a forward command above 3 m/s)
  XT_V9_MIDSWITCH 0.3   share of commands replaced after 4-8 s (v6), from P2B. XT_V9_MIDSWITCH=0 XT_V9_BRAKE=0.15 is the
                        (broken) lane A1 trained with: no braking practice
  XT_V9_YAWBAND   1     symmetric yaw band replaces the one-sided undershoot term (where it exists: P2B on)
  XT_V9_TERRAIN   1     demote on falls only + stepped-level floor (P2C 5, P2DMid 7), from P2C
  XT_V9_SMOOTH    1     action rate / smoothness priced on the MEAN action from P2B, x XT_V9_SMOOTH_MULT (2.0), plus
                        torque slew of the mean action, weight XT_V9_SLEW_W (-10) above XT_V9_SLEW_THR (500 N.m/s)
  XT_V9_DERATE    1     v5 two-integrator derate on the LEGS (wheels keep v3's terms) + thermal_horizon (-2, 20 s)
                        replacing v3's thermal_overload; every stage
  XT_V9_P2DMID_GATE 0.25  P2DMid speed-cap promote error, measured after the launch (transient_steps 125)
  XT_V9_CONTACT   0     test arm: weight of a one-off penalty per new self-contact (0 = off)
v9.1 (XT_V91=1, set by V91=1 in the chain; docs/V9_PLAN.md 17; see _apply_v91):
  XT_V91_MOTOR    1     leg barrier_speed (XT_V91_BSPD_W -1) + barrier_torque (XT_V91_BTQ_W -0.5); wheels keep over_no_load
  XT_V91_RIDE_W   -3    ride_height_floor from P2B (0 = off); dash floor XT_V91_HDASH 0.36
  XT_V91_HIP_W    -2    hip_zero below 3 m/s, faded off by 4 m/s (0 = off)
  XT_V91_BAND     1     forward_speed_band on smooth ground only; band + under_speed skip XT_V91_GRACE_S (2 s) after a
                        command change (v4 steady_gated / smooth_gated)
  clip-exempt set / floor: XT_V91_EXEMPT / XT_V91_EXEMPT_FLOOR (20) in scripts/v3/hw_chain_scratch.sh
"""
from __future__ import annotations

import os

from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import hw as _hw
from xterra_loco.mjlab.tasks.velocity.mdp import v4
from xterra_loco.mjlab.tasks.velocity.mdp import v5

STAGES = ("v3", "S3", "Stride", "P2S", "P2B", "P2C", "P2DMid", "P2E")
STEPS_PER_ITER = 24
STEPPED_FLOOR = {"P2C": 5, "P2DMid": 7, "P2E": 7}


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default) or default)


def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


def _at(stage: str, first: str) -> bool:
    return stage in STAGES and STAGES.index(stage) >= STAGES.index(first)


def _wrap(term: RewardTermCfg, func, extra: dict) -> None:
    """Same as v5_env_cfg._wrap: inner term called through a v5 wrapper; scene-entity params stay top level."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, "command_name": "twist",
                   **extra, **ents}
    term.func = func


def apply_v9(cfg, stage: str, play: bool = False):
    assert stage in STAGES, f"XT_V9_STAGE must be one of {STAGES}, got {stage!r}"
    R = cfg.rewards
    tw = cfg.commands["twist"]
    log = []

    # 1. reverse to -XT_V9_REVERSE (speed_by_tracking rewrites the x range from x_back_max at every reset)
    rev = _f("XT_V9_REVERSE", "2.0")
    if "speed_levels" in cfg.curriculum:
        # range becomes (-min(cap, rev), cap): reverse grows with the cap, up to rev
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "x_back_max": rev}
    if "forward_speed_band" in R:   # chain E's band judged forward commands > 1 m/s only
        R["forward_speed_band"].params = {**R["forward_speed_band"].params, "both_dirs": True, "vx_min": 0.5}
    log.append(f"reverse {rev}")

    # 2. braking lane from P2B (commands.py _apply_v5_lanes; chain E had none and flips braking from 6 m/s)
    # FIX (2026-11-28 evening): the lane needs mid-episode command changes. Resampling and episodes are both 14 s, so without
    # mid_switch every "stop" fired 0.02 s before the reset (brakeprobe.py: 0 of 58 stops from > 3 m/s lasted 1 s): A1 and
    # every v9.x run before this fix never practised braking. v5 / v6 set mid_switch together with the lane; v9 had not.
    brk = _f("XT_V9_BRAKE", "0.5")
    ms = _f("XT_V9_MIDSWITCH", "0.3")
    if brk > 0 and _at(stage, "P2B") and not play:
        tw.rel_brake_envs, tw.brake_vmin = brk, 3.0
        tw.brake_mid_only = ms > 0
        if ms > 0:
            tw.mid_switch_frac, tw.mid_switch_s = ms, (4.0, 8.0)   # v6's values
            # longer than the episode: with 14 = 14 an un-switched command expired at 13.98 s, one step before the reset
            # (not through reset(), so brake_mid_only let a useless stop through: 30 of 68 P2C stops)
            tw.resampling_time_range = (float(cfg.episode_length_s) + 6.0,) * 2
            # the speed-cap gate judges steady state only: transients after the new changes would stall the cap
            tw.transient_steps = 125
        log.append(f"brake lane {brk} mid-only, mid-switch {ms}")

    # 3. symmetric yaw band (v4.yaw_ratio_band, v5's values) in place of the one-sided undershoot term
    if _on("XT_V9_YAWBAND") and "yaw_undershoot" in R:
        R["yaw_undershoot"].func = v4.yaw_ratio_band
        R["yaw_undershoot"].params = {"command_name": "twist", "lo": 0.85, "hi": 1.15, "abs_tol": 0.015, "min_cmd": 0.01,
                                      "inplace_window_s": 0.5, "inplace_vx": 1.0e9}
        log.append("yaw band")

    # 4. terrain: demote on falls only, stepped-level floor (v6 R2 / N13), from P2C
    if _on("XT_V9_TERRAIN") and _at(stage, "P2C") and "terrain_levels" in cfg.curriculum:
        # v16 J (2026-12-01): XT_V16_FLOOR_RAMP=0 = full stepped floor from it 0 (a warm start resets common_step_counter, so
        # the default 600-it ramp put the floor back at 0 for H / I although the warm checkpoint trained at floor 7)
        ramp = int(os.environ.get("XT_V16_FLOOR_RAMP", "600"))
        tl = {"command_name": "twist", "v_step": 3.0, "steps_per_iter": STEPS_PER_ITER, "floor_ramp_iters": ramp}
        if stage in STEPPED_FLOOR:
            tl["stepped_floor"] = STEPPED_FLOOR[stage]
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=v5.terrain_levels_v6, params=tl)
        log.append(f"terrain floor {STEPPED_FLOOR.get(stage, 0)}" + (f" (ramp {ramp} it)" if ramp != 600 else ""))

    # 5. smoothness on the mean action from P2B (v6 N2; chain E breaches the 11k slew cap on the hardware curve)
    if _on("XT_V9_SMOOTH") and _at(stage, "P2B") and not play:
        # XT_V9_SMOOTH_MEAN=0 (v10): action rate / smoothness stay on the SAMPLED action at chain E's weights (the mean carries
        # almost no PPO gradient, V8 2 / 11); the torque-slew term below is kept either way
        mult = _f("XT_V9_SMOOTH_MULT", "2.0") if _on("XT_V9_SMOOTH_MEAN") else 1.0
        if _on("XT_V9_SMOOTH_MEAN"):
            for k in ("action_rate", "smoothness"):
                if k in R:
                    _wrap(R[k], v5.mean_action_wrapped, {})
                    R[k].weight = float(R[k].weight) * mult
        sw = _f("XT_V9_SLEW_W", "-10")
        if sw != 0.0:
            R["torque_slew"] = RewardTermCfg(func=v5.torque_slew_mean, weight=sw, params={
                "thr": _f("XT_V9_SLEW_THR", "500"), "scale": 700.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_thigh_joint", ".*_calf_joint"))})
        log.append(f"{'mean' if _on('XT_V9_SMOOTH_MEAN') else 'sampled'}-action smoothness x{mult:g}, slew {sw:g}")

    # 6. legs: v5 derate model + thermal horizon; wheels keep v3's terms (target_beyond_range, over_no_load, ...)
    if _on("XT_V9_DERATE") and "hw_reset" in cfg.events:
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, "derate_v5": {**_hw.DERATE_V5, "wheel": False}}
        if not play:
            R.pop("thermal_overload", None)   # replaced, no double counting
            R["barrier_thermal"] = RewardTermCfg(func=v5.thermal_horizon, weight=_f("XT_V9_THERMAL_W", "-2.0"), params={
                "command_name": "twist", "h_run": 20.0, "lead_k": 3.0, "conv_speed": "achieved"})
        log.append("v5 leg derate + thermal horizon")

    # 7. P2DMid speed gate: promote at 0.25, judged after the launch (chain E's cap stalled at 5.8 under 0.20 pooled)
    if stage == "P2DMid" and "speed_levels" in cfg.curriculum:
        g = _f("XT_V9_P2DMID_GATE", "0.25")
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params,
                                                 "promote_rel_err": g, "demote_rel_err": g + 0.2}
        tw.transient_steps = 125
        log.append(f"P2DMid gate {g} steady")

    # 8. test arm: one-off penalty per new self-contact (rising edge), never a per-step charge
    cw = _f("XT_V9_CONTACT", "0")
    if cw != 0.0 and not play and "self_collisions" in R:
        R["self_contact_onset"] = RewardTermCfg(func=v5.self_contact_onset, weight=cw, params={
            "sensor_name": R["self_collisions"].params.get("sensor_name", "self_collision"), "threshold": 10.0})
        log.append(f"contact onset {cw:g}")

    if os.environ.get("XT_V91", "0") == "1":
        log += _apply_v91(cfg, stage, play)
    if os.environ.get("XT_V10", "0") == "1":
        log += _apply_v10(cfg, stage, play)
    if os.environ.get("XT_BAL_CRITIC", "0") == "1":
        log += add_balance_critic(cfg)
    if (os.environ.get("XT_V5_PRIV2", "0") == "1" or os.environ.get("XT_CRITIC_DERATE", "0") == "1") and "critic" in cfg.observations:
        from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
        if os.environ.get("XT_V5_PRIV2", "0") == "1" and "critic_v5" not in cfg.observations:
            cfg.observations["critic_v5"] = ObservationGroupCfg(
                terms={"hw_priv_v5": ObservationTermCfg(func=_hw.hw_privileged_v5)},
                concatenate_terms=True, enable_corruption=False)
            log.append("critic_v5 (25-D)")
        if os.environ.get("XT_CRITIC_DERATE", "0") == "1" and "critic_derate" not in cfg.observations:
            cfg.observations["critic_derate"] = ObservationGroupCfg(
                terms={"derate_state": ObservationTermCfg(func=_hw.derate_state)},
                concatenate_terms=True, enable_corruption=False)
            log.append("critic_derate (48-D)")
    # v15 final (2026-12-01): privileged flat-ground label (obs group "anchor", not a policy / critic input) so the PlanAPPO
    # action anchor (XT_ANCHOR_COEF / XT_ANCHOR_VX_MAX) keeps the donor's gait on FLAT ground only; blocks / curbs stay free
    if _on("XT_V15_ANCHOR_FLAT", "0") and not play and "anchor" not in cfg.observations:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import apex_p2_env_cfg as _ap2
        _ap2._s6_flat_label_group(cfg)
        log.append("v15 flat label group 'anchor' (terrain_scan spread < 3 cm)")
        if _on("XT_V16_ANCHOR_VX", "0"):   # v16 M: + measured base vx column (anchor[:, 1]) for the fast-dash teacher gate
            from mjlab.managers.observation_manager import ObservationTermCfg as _OTM
            from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as _paM
            cfg.observations["anchor"].terms["vx"] = _OTM(func=_paM.base_vx, params={})
            log.append("v16 M anchor group + measured vx")
    # v16 H (2026-12-01): warm starts restart the terrain curriculum from levels 0..3 (G4: mean 1.47 at it 0 vs the warm
    # checkpoint's 5.6), so the policy re-trains on easy ground first and drifts. XT_V16_TERRAIN_INIT=<n> draws the initial
    # level from 0..n instead (9 -> mean ~4.5, the curriculum settles within ~100 it). Default off.
    if os.environ.get("XT_V16_TERRAIN_INIT") and not play and cfg.scene.terrain is not None \
            and cfg.scene.terrain.terrain_generator is not None:
        n = int(os.environ["XT_V16_TERRAIN_INIT"])
        cfg.scene.terrain.max_init_terrain_level = min(n, cfg.scene.terrain.terrain_generator.num_rows - 1)
        log.append(f"v16 terrain init level 0..{cfg.scene.terrain.max_init_terrain_level}")
    if _on("XT_V11_STRAFE", "0"):
        log += _apply_v11_strafe(cfg, stage, play)
    if _on("XT_V12_TRACK", "0"):
        log += _apply_v12_track(cfg, stage, play)
    if _on("XT_V13_CAP", "0"):
        log += _apply_v13_cap(cfg, stage, play)
    if _on("XT_V13_STRIDE", "0"):
        log += _apply_v13_stride(cfg, stage, play)
    if _on("XT_V13_MONITOR", "0") and not play:
        from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4m
        cfg.curriculum["v4_monitor"] = CurriculumTermCfg(func=_v4m.v4_monitor, params={"command_name": "twist"})
        log += ["v4_monitor on (Curriculum/v4_monitor/clip_bind_*)"]
    if os.environ.get("XT_V13_PAY_HARD", "") or os.environ.get("XT_V13_PAY_ZERO", ""):
        log += _apply_v13_pay_hard(cfg)
    log += _apply_v14(cfg, stage, play)
    log += _apply_v17(cfg, stage, play)
    log += _apply_v18(cfg, stage, play)
    log += _apply_r(cfg, stage, play)
    print(f"[v9] {stage}: " + "; ".join(log), flush=True)
    return cfg


def _apply_v14(cfg, stage: str, play: bool) -> list[str]:
    """v14 (docs/V14_STATE.md), from P2DMid. Every knob off by default.
      XT_V14_PITCH       0    share of the terrain grid given to the Guwahati football-pitch tile (v14_terrain), taken half from
                              flat, half from field
      XT_V14_GRASS_MODE  0    share of grass draws re-drawn around the Guwahati December pitch mode (mdp/v14.resample_ground_pitch)
      XT_V14_GRASS_FRAC  -    grass share of envs (hw default 0.3)
      XT_V14_SMOOTH_GATE 0    under_speed and the flat-only dash fades use v4.terrain_smooth (pitch relief counts as dash ground)
      XT_V14_REV_W       0    weight of mdp/v14.reverse_under_speed (negative); add it to XT_V92_EXEMPT_EXTRA to keep it outside the clip
      XT_V14_REV_GRACE   1.5  seconds a reverse command is held before the deficit is charged
      XT_V14_US_KNEE     0    concave under_speed past this deficit (m/s), slope XT_V14_US_TAIL (0.25) after it
      XT_V14_BAND_SPLIT  0    split forward_speed_band into over (kept) + forward_speed_band_under (put it in XT_V92_EXEMPT_EXTRA)
      XT_V14_FLOOR       -    stepped-terrain floor override (P2C 5, P2DMid 7)
      XT_V14_IDLE_W      0    v5.idle_leg_dash weight (wheel trigger XT_V14_IDLE_WHEEL 25 rad/s, cmd > XT_V14_IDLE_VMIN 3.5)
      XT_V14_REF_W       0    mdp/v14.ref_gait_mimic weight (v9d3 recorded gait, data/v14_gaitref_v9d3.npz; XT_V14_REF_FILE,
                              _V0 / _V1 fade-in 4.6 / 5.2, _MARGIN 0.6, _POSK 10, _VELK 0.01)
      XT_V14_FLATGATE    0    speed cap error scored on flat ground only, steady from XT_V14_GATE_STEADY (250) steps
      XT_V14_CAP_PROMOTE -    speed_levels promote threshold override (applied after XT_V13_CAP)
      XT_V14_US_FROM     -    under_speed v_from (flat ground, after its grace)
      XT_V14_ROUGH_W     0    mdp/v14.under_speed_rough weight (target min(cmd, XT_V14_ROUGH_CAP 3.8) off flat ground);
                              add under_speed_rough to XT_V92_EXEMPT_EXTRA
      XT_V14_STAND_VTH   -    stand_still measured-speed gate (default 0.05 m/s); exempt it via XT_V92_EXEMPT_EXTRA
      XT_V14_CALF_W      0    mdp/v14.calf_speed_soft weight (calf speed priced from XT_V14_CALF_R0 0.85x live no-load)
      XT_V14_PAY_CAP     -    "m0:m1:v" payload-aware forward cap (commands._apply_v14_payload_cap): above m0 kg the forward
                              command is capped, from the curriculum cap at m0 down to v m/s at m1 kg and up; envs above m0
                              never certify the x cap (the governor follows the light robots' tracking)"""
    if not _at(stage, "P2DMid"):
        return []
    from xterra_loco.mjlab.tasks.velocity.mdp import v14 as _v14
    from xterra_loco.mjlab.tasks.velocity.mdp import wave2 as _w2
    log = []
    R = cfg.rewards
    share = _f("XT_V14_PITCH", "0")
    if share > 0:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.v14_terrain import GuwahatiPitchTerrainCfg
        gen = cfg.scene.terrain.terrain_generator
        st = gen.sub_terrains
        if "pitch" not in st and "flat" in st and "field" in st:
            take = min(share / 2, st["flat"].proportion - 0.02, st["field"].proportion - 0.02)
            st["flat"].proportion -= take
            st["field"].proportion -= take
            st["pitch"] = GuwahatiPitchTerrainCfg(proportion=2 * take)
            log.append(f"pitch tile {2 * take:.2f} (flat {st['flat'].proportion:.3f}, field {st['field'].proportion:.3f})")
    gm = _f("XT_V14_GRASS_MODE", "0")
    if gm > 0 and hasattr(cfg, "events"):
        for name, ev in cfg.events.items():
            if getattr(ev, "func", None) is _hw.resample_ground:
                p = dict(ev.params)
                p["mode_frac"] = gm
                if os.environ.get("XT_V14_GRASS_FRAC"):
                    p["grass_frac"] = _f("XT_V14_GRASS_FRAC", "0.3")
                ev.params, ev.func = p, _v14.resample_ground_pitch
                log.append(f"grass Guwahati mode {gm:g} in {name} (grass_frac {p.get('grass_frac', 0.5)})")
    if _on("XT_V14_SMOOTH_GATE", "0"):
        n = 0
        us = R.get("under_speed")
        if us is not None and us.func is _w2.under_speed:
            us.func = _v14.under_speed_smooth
            n += 1
        elif us is not None and str(us.params.get("inner", "")).endswith("wave2:under_speed"):   # v4.steady_gated wrapper (grace)
            us.params = {**us.params, "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:under_speed_smooth"}
            n += 1
            log.append("under_speed inner -> smooth gate")
        for name, t in R.items():
            if t.func is _w2.fast_faded and t.params.get("flat_only") and not t.params.get("gate"):
                t.params = {**t.params, "gate": "xterra_loco.mjlab.tasks.velocity.mdp.v4:terrain_smooth"}
                n += 1
        log.append(f"smooth gate on {n} terms")
    knee = _f("XT_V14_US_KNEE", "0")
    if knee > 0:   # concave under_speed (keeps the collapsed-10 kg deficit below the exempt floor)
        us = R.get("under_speed")
        if us is not None and "inner" in us.params:
            ip = dict(us.params.get("inner_params", {}))
            ip.update(smooth=_on("XT_V14_SMOOTH_GATE", "0"), knee=knee, tail=_f("XT_V14_US_TAIL", "0.25"))
            us.params = {**us.params, "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:under_speed_v14", "inner_params": ip}
            log.append(f"under_speed concave knee {knee:g} tail {ip['tail']:g} (smooth {ip['smooth']})")
    iw = _f("XT_V14_IDLE_W", "0")
    if iw != 0 and not play:   # v5 A's anti-roll term, wheel trigger lowered to the collapsed 10 kg roll (~2.5 m/s = 29 rad/s)
        R["idle_leg_dash"] = RewardTermCfg(func=v5.idle_leg_dash, weight=iw, params={
            "command_name": "twist", "v_min": _f("XT_V14_IDLE_VMIN", "3.5"), "wheel_min": _f("XT_V14_IDLE_WHEEL", "25")})
        log.append(f"idle_leg_dash {iw:g} (wheel > {_f('XT_V14_IDLE_WHEEL', '25'):g} rad/s)")
    if _on("XT_V14_BAND_SPLIT", "0") and "forward_speed_band" in R:   # under side -> forward_speed_band_under (exempt it), over side stays
        import copy as _copy

        def _swap(params, side):
            if str(params.get("inner", "")).endswith("v5:speed_band_v6"):
                params["inner"] = "xterra_loco.mjlab.tasks.velocity.mdp.v14:speed_band_side"
                params["inner_params"] = {**params.get("inner_params", {}), "side": side}
                return True
            ip = params.get("inner_params")
            return isinstance(ip, dict) and _swap(ip, side)
        t = R["forward_speed_band"]
        under = _copy.deepcopy(t)
        ok_o, ok_u = _swap(t.params, "over"), _swap(under.params, "under")
        if ok_o and ok_u:
            R["forward_speed_band_under"] = under
            log.append("band split: under side -> forward_speed_band_under, over side kept as forward_speed_band")
        else:
            log.append("band split: NOT applied (speed_band_v6 not found)")
    if os.environ.get("XT_V14_FLOOR") and "terrain_levels" in cfg.curriculum:   # stepped-terrain floor (P2C 5, P2DMid 7)
        tl = cfg.curriculum["terrain_levels"]
        if "stepped_floor" in tl.params:
            tl.params = {**tl.params, "stepped_floor": int(_f("XT_V14_FLOOR", "7"))}
            log.append(f"stepped floor {tl.params['stepped_floor']}")
    rw = _f("XT_V14_REV_W", "0")
    if rw != 0 and not play:
        R["reverse_under_speed"] = RewardTermCfg(func=_v14.reverse_under_speed, weight=rw, params={
            "command_name": "twist", "grace_s": _f("XT_V14_REV_GRACE", "1.5")})
        log.append(f"reverse under_speed {rw:g}")
    # ---- v14e (16:30 IST): v9d3 high-speed gait reference, flat cap gate, tracking from lower speeds, rough-ground speed, standing
    refw = _f("XT_V14_REF_W", "0")
    if refw != 0 and not play:
        path = os.environ.get("XT_V14_REF_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                                                  "v14_gaitref_v9d3.npz")
        R["ref_gait_mimic"] = RewardTermCfg(func=_v14.ref_gait_mimic, weight=refw, params={
            "command_name": "twist", "path": path, "v0": _f("XT_V14_REF_V0", "4.6"), "v1": _f("XT_V14_REF_V1", "5.2"),
            "margin": _f("XT_V14_REF_MARGIN", "0.6"), "pos_k": _f("XT_V14_REF_POSK", "10"), "vel_k": _f("XT_V14_REF_VELK", "0.01")})
        log.append(f"ref_gait_mimic {refw:g} ({os.path.basename(path)}, fade-in {_f('XT_V14_REF_V0', '4.6'):g}-"
                   f"{_f('XT_V14_REF_V1', '5.2'):g}, pos_k {_f('XT_V14_REF_POSK', '10'):g} vel_k {_f('XT_V14_REF_VELK', '0.01'):g})")
    if _on("XT_V14_FLATGATE", "0") and "twist" in cfg.commands:   # cap error scored on flat ground, steady from N steps
        tw = cfg.commands["twist"]
        tw.band_flat_sensor = "terrain_scan"
        tw.transient_steps = int(_f("XT_V14_GATE_STEADY", "250"))
        log.append(f"cap gate on flat ground, steady from {tw.transient_steps} steps")
    pc = os.environ.get("XT_V14_PAY_CAP", "").strip()   # v14f (17:50 IST): loaded envs kept at the cap where the stride held
    if pc and not play and "twist" in cfg.commands:
        m0, m1, v = (float(x) for x in pc.split(":"))
        cfg.commands["twist"].v14_pay_cap = (m0, m1, v)
        log.append(f"payload cap: forward command capped above {m0:g} kg, down to {v:g} m/s at {m1:g} kg and up; "
                   f"x cap certified by envs <= {m0:g} kg")
    if os.environ.get("XT_V14_CAP_PROMOTE") and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params,
                                                 "promote_rel_err": _f("XT_V14_CAP_PROMOTE", "0.10")}
        log.append(f"cap promote < {_f('XT_V14_CAP_PROMOTE', '0.10'):g}")
    if os.environ.get("XT_V14_US_FROM"):   # under_speed (flat, after its grace) from this command up (P2C 4.8 / wave2 5.5)
        us = R.get("under_speed")
        if us is not None and "inner_params" in us.params:
            us.params = {**us.params, "inner_params": {**us.params["inner_params"], "v_from": _f("XT_V14_US_FROM", "2.5")}}
            log.append(f"under_speed from {_f('XT_V14_US_FROM', '2.5'):g} m/s")
        elif us is not None:
            us.params = {**us.params, "v_from": _f("XT_V14_US_FROM", "2.5")}
            log.append(f"under_speed (direct) from {_f('XT_V14_US_FROM', '2.5'):g} m/s")
    roughw = _f("XT_V14_ROUGH_W", "0")
    if roughw != 0 and not play and "under_speed" in R:
        import copy as _copy
        t = _copy.deepcopy(R["under_speed"])
        rp = {"command_name": "twist", "v_cap": _f("XT_V14_ROUGH_CAP", "3.8"), "v_from": 1.0}
        if "inner" in t.params:
            t.params = {**t.params, "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:under_speed_rough", "inner_params": rp}
        else:
            t.func, t.params = _v14.under_speed_rough, rp
        t.weight = roughw
        R["under_speed_rough"] = t
        log.append(f"under_speed_rough {roughw:g} (target min(cmd, {rp['v_cap']:g}) off flat ground; add to XT_V92_EXEMPT_EXTRA)")
    # v16 J (expert 2026-12-01). XT_V16_CLOSE_W (negative): plan_a.self_clearance_closing on the same-side wheel pairs
    # (closer than XT_V16_CLOSE_D0 0.23 m AND approaching); keep it in the contact bucket (XT_V16_CONTACT_FLOOR).
    clw = _f("XT_V16_CLOSE_W", "0")
    if clw != 0 and not play and "self_clearance" in R:
        from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as _pa16
        import copy as _copy16
        R["self_clearance_closing"] = RewardTermCfg(func=_pa16.self_clearance_closing, weight=clw, params={
            "asset_cfg": _copy16.deepcopy(R["self_clearance"].params["asset_cfg"]), "d0": _f("XT_V16_CLOSE_D0", "0.23")})
        log.append(f"v16 closing clearance {clw:g} (d < {_f('XT_V16_CLOSE_D0', '0.23'):g} m and closing)")
    # v16 stage L (2026-12-01): XT_V16_REAR_W (negative): plan_a.rear_stance_back (rear wheels' stroke centre behind
    # XT_V16_REAR_X -0.34 m base frame, ramped in from cmd XT_V16_REAR_V0 3.5 to _V1 4.5); contact bucket.
    # XT_V16_CLEAR_IPSI: self_clearance same-side onset (recipe 0.28 m xy between axle sites).
    rw = _f("XT_V16_REAR_W", "0")
    if rw != 0 and not play and "self_clearance" in R:
        from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as _paL
        import copy as _copyL
        R["rear_stance_back"] = RewardTermCfg(func=_paL.rear_stance_back, weight=rw, params={
            "asset_cfg": _copyL.deepcopy(R["self_clearance"].params["asset_cfg"]), "command_name": "twist",
            "x_max": _f("XT_V16_REAR_X", "-0.34"), "tau": _f("XT_V16_REAR_TAU", "0.3"),
            "v0": _f("XT_V16_REAR_V0", "3.5"), "v1": _f("XT_V16_REAR_V1", "4.5"),
            "gate": os.environ.get("XT_V16_REAR_GATE", "cmd"), "spread_min": _f("XT_V16_SPREAD", "0")})
        log.append(f"v16 L rear stance {rw:g} (rear axle x ema > {_f('XT_V16_REAR_X', '-0.34'):g} m, "
                   f"spread >= {_f('XT_V16_SPREAD', '0'):g} m (0 = rear-x mode), {os.environ.get('XT_V16_REAR_GATE', 'cmd')} "
                   f"{_f('XT_V16_REAR_V0', '3.5'):g}->{_f('XT_V16_REAR_V1', '4.5'):g})")
    lw = _f("XT_V16_LAT_W", "0")   # v16 stage G: plan_a.same_side_lateral (front wheels outboard of the rears at speed); contact bucket
    if lw != 0 and not play and "self_clearance" in R:
        from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as _paG
        import copy as _copyG
        R["same_side_lateral"] = RewardTermCfg(func=_paG.same_side_lateral, weight=lw, params={
            "asset_cfg": _copyG.deepcopy(R["self_clearance"].params["asset_cfg"]), "command_name": "twist",
            "dy_min": _f("XT_V16_LAT_DY", "0.06"), "v0": _f("XT_V16_LAT_V0", "2.0"), "v1": _f("XT_V16_LAT_V1", "3.5")})
        log.append(f"v16 G lateral offset {lw:g} (front wheels >= {_f('XT_V16_LAT_DY', '0.06'):g} m outboard of the rears, cmd "
                   f"{_f('XT_V16_LAT_V0', '2.0'):g}->{_f('XT_V16_LAT_V1', '3.5'):g})")
    cdw = _f("XT_V16_CAD_W", "0")   # v16 stage C: plan_a.cadence_deficit (stride cadence push on the flat straight dash)
    if cdw != 0 and not play:
        from xterra_loco.mjlab.tasks.velocity.mdp import plan_a as _paC
        R["cadence_deficit"] = RewardTermCfg(func=_paC.cadence_deficit, weight=cdw, params={
            "command_name": "twist", "f_target": _f("XT_V16_CAD_F", "3.10"), "v0": _f("XT_V16_CAD_V0", "5.0"),
            "v1": _f("XT_V16_CAD_V1", "5.6")})
        log.append(f"v16 C cadence {cdw:g} (target {_f('XT_V16_CAD_F', '3.10'):g} Hz, flat straight, measured vx "
                   f"{_f('XT_V16_CAD_V0', '5.0'):g}->{_f('XT_V16_CAD_V1', '5.6'):g}; add cadence_deficit to XT_V92_EXEMPT_EXTRA)")
    tw = os.environ.get("XT_V16_THIGH_W")   # weight of the existing thigh_stride (flat_thigh_stride_drive) term, recipe 2
    if tw and "thigh_stride" in R:
        R["thigh_stride"].weight = float(tw)
        log.append(f"v16 L thigh_stride weight {float(tw):g}")
    # v16 MF (23:55, M1 400 self-collision analysis): the bench's harsh-robot self-collisions draw kp x1.14 / kd x0.94 / delay 10.5 ms
    # on average vs 0.93 / 1.00 / 7.3 for the clean seeds; this stage trains kp / kd only +-15 % (hw_reset default) and no missed
    # control steps (bench: overrun 0-25 %). XT_V16_PDDR="lo,hi" widens kp AND kd (bench +-25 %: "0.75,1.25");
    # XT_V16_MISSED="p_max,share" adds v5.missed_step_reset (repeat the previous action with p ~ U(0, p_max) in `share` of envs).
    # XT_V16_YAW_W: yaw_undershoot (yaw_ratio_band) weight (stage default -10).
    pd = os.environ.get("XT_V16_PDDR", "").strip()
    if pd and not play and "hw_reset" in cfg.events:
        lo_, hi_ = (float(x) for x in pd.split(","))
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, "kp": (lo_, hi_), "kd": (lo_, hi_)}
        log.append(f"v16 MF kp / kd DR {lo_:g}-{hi_:g}")
    wk = os.environ.get("XT_V16_WHEEL_K", "").strip()   # v16 LG3: wheel torque-speed corner band (0 = starter-kit linear 14 / 45 law)
    if wk and not play and "hw_reset" in cfg.events:
        lo_, hi_ = (float(x) for x in wk.split(","))
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, "corner_frac": (lo_, hi_)}
        log.append(f"v16 LG3 wheel corner band {lo_:g}-{hi_:g} (nominal 0.585; width-scaled)")
    wl = os.environ.get("XT_V16_WHEEL_LINEAR", "").strip()   # v16 W: share of envs whose wheel runs the linear 14 / 45 law
    if wl and not play and "hw_reset" in cfg.events:
        cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, "wheel_linear_frac": float(wl)}
        log.append(f"v16 W wheel-only linear law in {float(wl):g} of the envs (+ the repo-law share; legs unchanged)")
    wc = os.environ.get("XT_V16_WHEEL_CLIP", "").strip()     # v16 W: wheel velocity-target clip (rad/s), emitted into deploy.yaml
    if wc:
        for name_, act_ in cfg.actions.items():
            if name_.startswith("Vel_"):
                act_.clip = {".*_wheel_joint": (-float(wc), float(wc))}
        log.append(f"v16 W wheel velocity target clip +-{float(wc):g} rad/s ({float(wc) / 45.0:.2f}x no-load)")
    ms = os.environ.get("XT_V16_MISSED", "").strip()
    if ms and not play:
        from mjlab.managers.event_manager import EventTermCfg as _ETM
        pm_, sh_ = (float(x) for x in ms.split(","))
        cfg.events["v16_missed_steps"] = _ETM(mode="reset", func=v5.missed_step_reset, params={"p_max": pm_, "share": sh_})
        log.append(f"v16 MF missed control steps p ~ U(0, {pm_:g}) in {sh_:g} of envs")
    yw = os.environ.get("XT_V16_YAW_W", "").strip()
    if yw and "yaw_undershoot" in R:
        R["yaw_undershoot"].weight = float(yw)
        log.append(f"v16 MF yaw_undershoot weight {float(yw):g}")
    ylo = os.environ.get("XT_V19_YAW_LO", "").strip()     # v19: free zone of the yaw undershoot side (stage 0.85)
    if ylo and "yaw_undershoot" in R:
        R["yaw_undershoot"].params = {**R["yaw_undershoot"].params, "lo": float(ylo)}
        log.append(f"v19 yaw_undershoot lo {float(ylo):g}")
    ci = os.environ.get("XT_V16_CLEAR_IPSI")
    if ci and "self_clearance" in R:
        R["self_clearance"].params = {**R["self_clearance"].params, "min_ipsilateral": float(ci)}
        log.append(f"v16 L self_clearance same-side onset {float(ci):g} m")
    # XT_V16_FADE_KEEP: share of the leg action-rate / smoothness penalties kept at dash commands (fast_faded keep,
    # default 0.5 from cmd 5.0 to 5.8): lower = a milder smoothness hold on the top-speed stride
    fk = os.environ.get("XT_V16_FADE_KEEP")
    if fk:
        n = 0
        for k in ("action_rate", "smoothness"):
            t = R.get(k)
            if t is not None and getattr(t.func, "__name__", "") == "fast_faded":
                t.params = {**t.params, "keep": float(fk)}
                n += 1
        log.append(f"v16 dash fade keep {float(fk):g} on {n} terms")
    cw = _f("XT_V14_CALF_W", "0")
    if cw != 0 and not play:
        R["calf_speed_soft"] = RewardTermCfg(func=_v14.calf_speed_soft, weight=cw, params={"r0": _f("XT_V14_CALF_R0", "0.85"),
                                                                                         "r_lim": _f("XT_V14_CALF_RLIM", "0.95")})
        log.append(f"calf_speed_soft {cw:g} from {_f('XT_V14_CALF_R0', '0.85'):g}x no-load (add to XT_V92_EXEMPT_EXTRA)")
    vth = os.environ.get("XT_V14_STAND_VTH")
    if vth and "stand_still" in R:
        R["stand_still"].params = {**R["stand_still"].params, "velocity_threshold": float(vth)}
        log.append(f"stand_still velocity gate {float(vth):g} m/s")
    return log


# v11 strafe (2026-11-29, docs/V10_FINAL_PLAN.md 10): v5's sideways lane + strafe2 + lat_fade, which v9 left out ("keep chain
# E's command set": chain E learnt to strafe in S3 without them). No v11 chain ever strafed (vy 0.00 from S3 on). Training-env
# probe, v11 S3 rewards: chain E's S3 strafe nets +2.69 /s at vy 0.5, ignoring the command +2.47 (margin 0.22, too thin to
# discover); ride_profile charges the strafe -0.20 /s (vy 0.5) / -0.44 (vy 1.0), trot_roll_mimic pays standing +0.57 vs +0.38.
# Gates are v5's: "stepping" = sideways (|vy cmd| >= 0.3, full weight <= 0.15) at |vx cmd| <= 1.5 m/s (faded out by 2.5,
# v5._lat_slow: the gate without vx zeroed stride imitation in fast drifting dashes, C / A2 2026-11-25) or an in-place turn.
STRAFE_KEEP = ("track_lin_vel_y", "track_lin_vel_y_lin", "track_ang_vel_z", "track_ang_vel_z_lin")
# NOT faded (unlike v5 / v6): action_rate (jitter is a top priority; its strafe cost is 0.09 /s) and self_proximity (contacts are
# a top priority; it costs the strafe 0.002-0.005 /s in the probe, and v6's stronger 0.2 fade ran with more contacts)
STRAFE_FADE = {"trot_roll_mimic": 0.0, "wheel_air_dwell": 0.0, "ride_profile": 0.0, "ride_height_floor": 0.0}
STRAFE_BOOST = {"track_lin_vel_y": 2.0, "track_lin_vel_y_lin": 2.0}


def _apply_v11_strafe(cfg, stage: str, play: bool) -> list[str]:
    """XT_V11_STRAFE=1, every stage from S3 (the lane must stay on: Stride imitation and P2C terrain erode a strafe):
      XT_V11_LAT_ENVS 0.15  sideways lane share (|vy| 0.3-1.5, vx 0-1.5, |wz| <= 0.3; commands._apply_v5_lanes)
      keep   STRAFE_KEEP x1 through IRRL imitation under stepping commands only (v5.stepping_kept, masked keep)
      fade   STRAFE_FADE to 0 under stepping commands: the rolling reference / wheel airtime / ride floors charge every step
             a strafe takes (v5 lat_fade); smoothness and contact terms untouched
      boost  sideways tracking x2 under sideways commands (v5 strafe2_boost)"""
    if play or not _at(stage, "S3"):
        return []
    R, tw, log = cfg.rewards, cfg.commands["twist"], []
    lat = _f("XT_V11_LAT_ENVS", "0.15")
    assert hasattr(tw, "rel_lateral_envs"), "v11 strafe: twist command has no lateral lane"
    tw.rel_lateral_envs = lat
    log.append(f"lateral lane {lat:g}")
    if "reward_phases" in cfg.curriculum:
        p = dict(cfg.curriculum["reward_phases"].params)
        keep = list(p.get("keep_terms", ()))
        for k in STRAFE_KEEP:
            if k in R and k not in keep:
                _wrap(R[k], v5.stepping_kept, {})
                keep.append(k)
        p["keep_terms"] = tuple(keep)
        cfg.curriculum["reward_phases"].params = p
        log.append("strafe / yaw tracking kept through imitation in stepping envs")
    done = []
    for k, kl, lat_only in ([(k, v, False) for k, v in STRAFE_FADE.items()] + [(k, v, True) for k, v in STRAFE_BOOST.items()]):
        if k in R:
            _wrap(R[k], v5.lateral_scaled, {"k_lat": float(kl), "lateral_only": lat_only})
            done.append(f"{k} x{kl:g}")
    log.append("stepping: " + ", ".join(done))
    return log


def _apply_v13_pay_hard(cfg) -> list[str]:
    """XT_V13_PAY_HARD=<frac>: oversample the heaviest payload / highest COM corner (P2E's hard_frac 0.15) already in P2D."""
    bi = cfg.events.get("base_inertia") if hasattr(cfg, "events") else None
    if bi is None:
        return ["payload hard corner: NOT applied (no base_inertia event)"]
    p = dict(bi.params)
    msg = []
    if os.environ.get("XT_V13_PAY_HARD", ""):
        p.update(hard_frac=float(os.environ["XT_V13_PAY_HARD"]), hard_z_min_frac=0.7)
        msg.append(f"payload hard corner: hard_frac {p['hard_frac']}")
    if os.environ.get("XT_V13_PAY_ZERO", ""):   # fraction of envs kept at nominal mass (1.0 = base bot only, speed-first arm)
        p["zero_frac"] = float(os.environ["XT_V13_PAY_ZERO"])
        msg.append(f"payload zero_frac {p['zero_frac']}")
    bi.params = p
    return msg


def _apply_v13_stride(cfg, stage: str, play: bool) -> list[str]:
    """XT_V13_STRIDE=1 (v13 round C), from P2DMid: keep the stride reference through the dash range (v5's P2DMid fix, never ported to
    the v9-v12 recipe). In the saved P2DMid config trot_roll_mimic (weight 2) is faded to ZERO on flat ground for commands 5.0-5.8
    (wave2.fast_faded v0 5.0, v1 5.8, keep 0.0, flat_only) with stroke s_max 0.30: exactly where the cap has to go, so the stride loses
    its shaping and the policy rolls at the ~3 m/s wheel ceiling (round A: every arm flipped to 2.7-3.1 m/s once the cap passed ~5).
    v5 (docs/V5_PLAN.md 2.4 item 2): mimic not faded at 5.0-5.8, stroke s_max 0.30 -> 0.40 so it stops capping the stride.
      XT_V13_MIMIC_KEEP  1.0   fraction of the mimic kept at/above v1 (was 0.0)
      XT_V13_SMAX        0.30  reference stroke. Default unchanged: the P2C policy's own dash stroke matches the 0.30 orbit
                               (front thigh 1.04 rad vs 0.89 / 1.15 for 0.30 / 0.40; front calf 0.42 vs 0.47 / 0.65), so 0.40 would ask
                               for more leg motion than it makes through P2C
      XT_V13_MIMIC_V0/V1       fade window (5.0 / 5.8), XT_V13_MIMIC_W weight (2.0; 0 = reference-free)"""
    if play or not _at(stage, "P2DMid") or "trot_roll_mimic" not in cfg.rewards:
        return []
    t = cfg.rewards["trot_roll_mimic"]
    p = dict(t.params)
    ip = dict(p.get("inner_params") or {})
    inn = dict(ip.get("inner_params") or {})
    if not (str(ip.get("inner", "")).endswith("fast_faded") and "keep" in ip) and "s_max" not in inn:
        return ["XT_V13_STRIDE: trot_roll_mimic structure not recognised, NOT applied"]
    ip["keep"] = _f("XT_V13_MIMIC_KEEP", "1.0")
    inn["s_max"] = _f("XT_V13_SMAX", "0.30")
    if "XT_V13_MIMIC_V0" in os.environ:    # where the fade starts / ends (was 5.0 / 5.8; the 0.30 stroke saturates at 4.17 m/s)
        ip["v0"] = _f("XT_V13_MIMIC_V0", "5.0")
        ip["v1"] = _f("XT_V13_MIMIC_V1", "5.8")
    ip["inner_params"] = inn
    p["inner_params"] = ip
    t.params = p
    if "XT_V13_MIMIC_W" in os.environ:     # 0 = train WITHOUT the stride reference (reference-free arm)
        t.weight = _f("XT_V13_MIMIC_W", "2.0")
    return [f"stride reference: keep {ip['keep']:g}, fade {ip.get('v0')}-{ip.get('v1')}, stroke s_max {inn['s_max']:g}, weight {t.weight:g}"]


def _apply_v13_cap(cfg, stage: str, play: bool) -> list[str]:
    """XT_V13_CAP=1 (v13 round B), from P2DMid: the speed cap follows what the robot actually tracks, no faster. Round A showed the
    cap reaching 5.8-6.0 in 700 iterations while the at-cap error was still 29-37 % (promote_rel_err 0.25, 20 iterations between
    steps, demotion off): the speed band (symmetric, -4) and under_speed (-12) then charge a shortfall the policy cannot close, and
    the stride was lost (F and T1 at iteration 400). Parameters of plan_a.speed_by_tracking, no new code path:
      XT_V13_CAP_PROMOTE   0.10   promote only while the at-cap relative error is below this (was 0.25)
      XT_V13_CAP_GAP       40     iterations between cap changes (was 20)
      XT_V13_CAP_STEP      0.1    m/s per promotion
      XT_V13_CAP_DEMOTE    0.35   demote when the error stays above this ... (was off: 99)
      XT_V13_CAP_DEMOTE_N  3      ... for this many consecutive windows
      XT_V13_CAP_GATE      pooled | straight   (straight = at-cap band of straight-line commands only)
      XT_V13_CAP_START     start (and demotion floor) cap; P2C's real final cap is 5.0, P2DMid's default 4.7 trains below it.
                           The pooled at-cap error floor is ~17 % at P2C (10 kg and weak-DR envs cannot reach the cap), so a
                           pooled promote threshold under ~0.20 never fires; use the straight gate or a threshold above the floor"""
    if play or not _at(stage, "P2DMid") or "speed_levels" not in cfg.curriculum:
        return []
    p = {**cfg.curriculum["speed_levels"].params,
         "promote_rel_err": _f("XT_V13_CAP_PROMOTE", "0.10"),
         "min_iters_between": int(_f("XT_V13_CAP_GAP", "40")),
         "step": _f("XT_V13_CAP_STEP", "0.1"),
         "demote_rel_err": _f("XT_V13_CAP_DEMOTE", "0.35"),
         "demote_windows": int(_f("XT_V13_CAP_DEMOTE_N", "3")),
         "gate": os.environ.get("XT_V13_CAP_GATE", "pooled")}
    if "XT_V13_CAP_START" in os.environ:   # P2C ended at cap 5.0-5.1 (x_max 5.0, at-cap error floor ~17 %); P2DMid starts at 4.7
        p["x_start"] = _f("XT_V13_CAP_START", "5.0")
    if "XT_V15_CAP_MAX" in os.environ:   # v15 final: stop the climb at the bench's dash command (default x_max 6.5)
        p["x_max"] = _f("XT_V15_CAP_MAX", "6.5")
    cfg.curriculum["speed_levels"].params = p
    return [f"cap governor: promote < {p['promote_rel_err']:g} err, {p['min_iters_between']} it apart, step {p['step']:g}, "
            f"demote > {p['demote_rel_err']:g} x{p['demote_windows']}, gate {p['gate']}"]


def _apply_v12_track(cfg, stage: str, play: bool) -> list[str]:
    """XT_V12_TRACK=1 (user 2026-11-29: "velocity tracking is very important"), from P2DMid. The v12 P2C picks cruise 5-9 %
    under the command at 2.5-5 m/s (bench: 2.5 -> 2.37, 3.33 -> 3.03, 4.17 -> 3.97, 5.0 -> 4.57) with the wheels at 82 % of
    no-load, unsaturated: the reward lets it. under_speed (-12, linear, flat ground, after the 2 s grace) only acted above
    4.8 m/s, the forward exp kernel was +-0.8 m/s wide from 3.2 m/s up, and the cap curriculum promoted at 25 % error.
      XT_V12_US_FROM   1.0   under_speed from this command up (was 4.8); its flat-ground gate, grace and turn relief unchanged
      XT_V12_TRK_STD   0.4   track_lin_vel_x std_max (was 0.8): std = clip(0.25 |cmd|, 0.1, 0.4)
      XT_V12_GATE      0.15  speed_levels promote_rel_err (was 0.25 at P2DMid): the cap rises only while the robot keeps up"""
    if play or not _at(stage, "P2DMid"):
        return []
    R, log = cfg.rewards, []
    if "under_speed" in R:
        p = dict(R["under_speed"].params)
        if "inner_params" in p:
            p["inner_params"] = {**p["inner_params"], "v_from": _f("XT_V12_US_FROM", "1.0")}
        else:
            p["v_from"] = _f("XT_V12_US_FROM", "1.0")
        R["under_speed"].params = p
        log.append(f"under_speed from {_f('XT_V12_US_FROM', '1.0'):g} m/s")
    if "track_lin_vel_x" in R:
        R["track_lin_vel_x"].params = {**R["track_lin_vel_x"].params, "std_max": _f("XT_V12_TRK_STD", "0.4")}
        log.append(f"track_lin_vel_x std_max {_f('XT_V12_TRK_STD', '0.4'):g}")
    if "speed_levels" in cfg.curriculum:
        g = _f("XT_V12_GATE", "0.15")
        cfg.curriculum["speed_levels"].params = {**cfg.curriculum["speed_levels"].params, "promote_rel_err": g}
        log.append(f"speed gate {g:g}")
    if _on("XT_V12_FLATGATE", "0"):
        # the cap's error pooled every env: ~23 % on stepped ground at P2DMid (unreachable at 5.7 m/s inside the torque
        # limit) and samples from 2.5 s after a command change (ACS launches take 3-4.5 s to 90 % of 5 m/s) kept it at
        # ~0.35 and froze the cap at 5.5-5.9 in every v12 / v11 chain. Score flat ground only, steady from 5 s.
        tw = cfg.commands["twist"]
        tw.band_flat_sensor = "terrain_scan"
        tw.transient_steps = int(_f("XT_V12_GATE_STEADY", "250"))
        log.append(f"speed gate on flat ground, steady from {tw.transient_steps} steps")
    return log


def add_balance_critic(cfg) -> list[str]:
    """XT_BAL_CRITIC=1 (user 2026-11-29): S. Barnwal's implicit SWAQ-123 (branch sarwesh,
    docs/STABILITY_EXPERIMENTS_COMPILATION.md 2, 3.2): 8 centroidal balance signals (ZMP 2, DCM 3, CMP 2, support 1).
    XT_BAL_MODE=swaq (default): appended at the TAIL of the "recon" group -> (a) the SWAQ decoder (training only, sized from
    recon: 64 -> 128 -> 128 -> 123) must predict them next step, so the actor's history encoder is trained to carry balance
    state (L_rec = mean over the 123 normalised dims, rec_coef unchanged); (b) the critic, which reads ("critic", "recon"),
    sees them. Estimator slices [0:3] [67:103] [111:115] untouched. The deployed actor is unchanged (1200 in, 16 out; the
    decoder is stripped at export). XT_BAL_MODE=critic: own group "critic_bal" appended last in the critic only.
    Needs the wheel contact sensor's torque + contact position (netforce reduce: world-frame wrench, as the term assumes)."""
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from xterra_loco.mjlab.tasks.velocity.mdp.balance_points import balance_points
    if "critic" not in cfg.observations:
        return []
    for sensor in cfg.scene.sensors:
        if sensor.name == "wheels_ground_contact":
            sensor.fields = tuple(dict.fromkeys((*sensor.fields, "torque", "pos")))
    if os.environ.get("XT_BAL_MODE", "swaq") == "critic":
        cfg.observations["critic_bal"] = ObservationGroupCfg(
            terms={"balance_points": ObservationTermCfg(func=balance_points)}, concatenate_terms=True,
            enable_corruption=False)
        return ["balance signals: critic only (8-D)"]
    assert "recon" in cfg.observations, "XT_BAL_MODE=swaq needs the recon group"
    cfg.observations["recon"].terms["balance_points"] = ObservationTermCfg(func=balance_points)   # last = tail
    return ["SWAQ-123: balance signals at the recon tail (decoder target + critic)"]


# limit terms that stay on (with the v10 ramp) through the IRRL imitation phase, which otherwise scales every non-mimic term
# by 1e-6 (plan_a.reward_phase_schedule): chain E and every v9 chain trained v3 / Stride imitation with the limits off
V10_LIMIT_TERMS = ("barrier_speed", "barrier_torque", "joint_stop_barrier", "stop_entry", "barrier_thermal",
                   "target_beyond_range", "joint_pos_soft_limit", "over_no_load", "front_thigh_limit")


def _apply_v10(cfg, stage: str, play: bool) -> list[str]:
    """v10 (docs/V10_FINAL_PLAN.md 3; mdp/v10.py). Needs XT_V91=1 (the leg barriers are created in _apply_v91).
      XT_V10_SUB      1     barrier_speed / barrier_torque read the worst physics substep (mdp/v10.py)
      XT_V10_STOP_W   -0.5  joint_stop_barrier on the substep minimum margin (free > 0.10 rad, 1 /s at 0.02, e-fold 0.03, cap 3)
      XT_V10_ENTRY_W  -25   one-off cost per hard-stop entry (x dt 0.02 = 0.5 per entry; exempt floor 30 /s = 0.6 per step)
      XT_V10_THIGH_W  -1.0  front thigh past 1.1 rad (1 /s at 1.25) while rolling (faded off 3 -> 4 m/s)
      XT_V10_RIDE_W   -3    ride profile: floor 0.42 m rolling (actual |vx| <= 3) -> 0.34 m at >= 4.5 m/s, 0.34 in the
                            1 s after a command change; inside the clip (posture)
      XT_V10_KEEP     1     limit terms kept through the imitation phase, ramped XT_V10_RAMP0 (0.25) -> 1 over
                            XT_V10_RAMP_IT (600) iterations in a stage that has reward_phases and starts from scratch (v3)
      XT_V10_STEP     1     v5 step_progress (+XT_V10_STEP_PW 3) / step_deficit (XT_V10_STEP_DW -2, steady-gated 2 s) on
                            stepped ground from P2B: slowing on blocks / curbs is paid, stalling is not (inside the clip)"""
    from xterra_loco.mjlab.tasks.velocity.mdp import v10
    R, log = cfg.rewards, []
    if play:
        return log
    assert os.environ.get("XT_V91", "0") == "1", "XT_V10 needs XT_V91=1 (launch with V10=1, which sets V92=1)"
    if _on("XT_V10_SUB"):
        for k, fn in (("barrier_speed", v10.barrier_speed_sub), ("barrier_torque", v10.barrier_torque_sub)):
            assert k in R, f"v10: {k} missing (XT_V91_MOTOR off?)"
            R[k].func = fn
        log.append("substep limits")
    sw = _f("XT_V10_STOP_W", "-0.5")
    if sw != 0.0:
        R["joint_stop_barrier"] = RewardTermCfg(func=v10.joint_stop_barrier_sub, weight=sw, params={
            "m0": _f("XT_V10_STOP_M0", "0.10"), "m_lim": _f("XT_V10_STOP_MLIM", "0.02"),
            "w": _f("XT_V10_STOP_WIDTH", "0.03"), "cap": _f("XT_V10_STOP_CAP", "3")})
    ew = _f("XT_V10_ENTRY_W", "-25")
    if ew != 0.0:
        R["stop_entry"] = RewardTermCfg(func=v10.stop_entry, weight=ew, params={})
    # front thigh posture limit WHILE ROLLING (paired with hip_zero's fade: full <= 3 m/s, off >= 4 m/s). Probe 2026-11-28: the
    # dash stride uses the front thigh past 1.1 rad on 91 % of A1's 6.5 m/s steps, so an ungated limit would tax the dash gait;
    # free below 1.1, 1 /s at 1.25 (same-side wheel contacts: front thigh median 1.28, docs/V8_PLAN.md 16)
    tw_ = _f("XT_V10_THIGH_W", "-1.0")
    if tw_ != 0.0:
        R["front_thigh_limit"] = RewardTermCfg(func=v5.speed_faded, weight=tw_, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v10:front_thigh_limit",
            "inner_params": {"q0": _f("XT_V10_THIGH_Q0", "1.1"), "q_lim": _f("XT_V10_THIGH_LIM", "1.25"), "w": 0.05,
                             "cap": 5.0},
            "command_name": "twist", "v_full": 3.0, "v_zero": 4.0,
            "asset_cfg": SceneEntityCfg("robot", joint_names=v10.FRONT_THIGHS)})
    log.append(f"stop barrier {sw:g}, stop entry {ew:g}, front thigh {tw_:g}")
    # ride-height profile (user 2026-11-28): nominal stance while rolling, lower with speed only when striding (mdp/v10.py)
    rw = _f("XT_V10_RIDE_W", "-3.0")
    if rw != 0.0:
        R["ride_profile"] = RewardTermCfg(func=v10.ride_profile, weight=rw, params={
            "h_roll": _f("XT_V10_RIDE_HROLL", "0.42"), "h_dash": _f("XT_V10_RIDE_HDASH", "0.34"), "v0": 3.0, "v1": 4.5,
            "scale": 0.03, "launch_s": 1.0, "command_name": "twist",
            "axle_cfg": SceneEntityCfg("robot", site_names=v5._AXLES)})
        log.append(f"ride profile {_f('XT_V10_RIDE_HROLL', '0.42'):g} rolling -> {_f('XT_V10_RIDE_HDASH', '0.34'):g} striding ({rw:g})")
    if _on("XT_V10_KEEP") and "reward_phases" in cfg.curriculum:
        p = dict(cfg.curriculum["reward_phases"].params)
        keep = tuple(k for k in V10_LIMIT_TERMS if k in R)
        p["keep_terms"] = tuple(dict.fromkeys(tuple(p.get("keep_terms", ())) + keep))
        if stage == "v3":
            r0, n = _f("XT_V10_RAMP0", "0.25"), int(_f("XT_V10_RAMP_IT", "600"))
            ramp = dict(p.get("ramp_terms") or {})
            for k in keep:
                ramp.setdefault(k, (r0, 1.0, 0, n))
            p["ramp_terms"] = ramp
            log.append(f"limits kept through imitation, ramp {r0:g}->1 over {n} it")
        else:
            log.append("limits kept through imitation")
        cfg.curriculum["reward_phases"].params = p
    if _on("XT_V10_STEP") and _at(stage, "P2B"):
        vs15 = _f("XT_V15_STEP_V", "3.0")   # v15 (PLAN_V15 section 8): stepped-ground target; the curriculum copy stays 3.0
        R["step_progress"] = RewardTermCfg(func=v5.step_progress, weight=_f("XT_V10_STEP_PW", "3.0"),
                                           params={"command_name": "twist", "v_step": vs15})
        R["step_deficit"] = RewardTermCfg(func=v5.step_deficit, weight=_f("XT_V10_STEP_DW", "-2.0"),
                                          params={"command_name": "twist", "v_step": vs15})
        _wrap_gate(R["step_deficit"], v4.steady_gated, {"command_name": "twist", "grace_s": 2.0})
        log.append(f"stepped-ground progress (target {vs15:g} m/s)")
    # speed-cap demotion off (D2-D5 lost the cap through demotion once limits were priced; the cap only rises)
    if _on("XT_V10_NODEMOTE") and "speed_levels" in cfg.curriculum:
        import inspect
        sl = cfg.curriculum["speed_levels"]
        if "demote_rel_err" in inspect.signature(sl.func).parameters:
            sl.params = {**sl.params, "demote_rel_err": 99.0}
            log.append("speed-cap demotion off")
    return log


def _apply_v91(cfg, stage: str, play: bool) -> list[str]:
    """v9.1 (docs/V9_PLAN.md 17): fixes for what A1 (v9.0 P2C) showed. All terms exist in v4-v6; clip-exempt set and
    floor come from scripts/v3/hw_chain_scratch.sh (V91=1).
      motors   legs: v4 exponential barriers (v5's leg set) replace v3's over_no_load / infeasible_torque, wheels keep
               v3's over_no_load. A1 at a 6.5 m/s dash: rear calves 107 % of no-load, 31 % of the run on the torque-speed
               bound (over_no_load -0.01 and infeasible_torque -0.02 cost ~0.1 /s, half of it clipped away).
      height   v6 ride_height_floor from P2B: 0.40 m rolling / turning / launching (first 2 s after a command change,
               v7), easing to XT_V91_HDASH (0.36 = A1's dash height, so the dash stance and its contact risk stay) over
               3.5-4 m/s. A1: in-place turns bob 6-9 cm to 0.344 m, the 7 m/s launch dips to 0.34 m, base_height's
               quadratic charges a 9 cm crouch ~0.08 /s.
      hips     v5 hip_zero x v6 speed fade (full <= 3 m/s, off >= 4): A1's rears splay 0.13 rad outward at 1-2 m/s
               (0.22 at mu 0.4). Chain E's stance_width keeps the fronts out at speed (wheel clearance)."""
    R, log = cfg.rewards, []
    if _on("XT_V91_MOTOR"):
        R.pop("infeasible_torque", None)
        if "over_no_load" in R:
            R["over_no_load"].params = {**R["over_no_load"].params, "include_legs": False}
        if not play:
            R["barrier_speed"] = RewardTermCfg(func=v4.barrier_speed, weight=_f("XT_V91_BSPD_W", "-1.0"),
                                               params={"r0": _f("XT_V91_BSPD_R0", "0.95"),
                                                       "r_lim": _f("XT_V91_BSPD_RLIM", "1.0"),
                                                       "w": _f("XT_V91_BSPD_WIDTH", "0.03"), "cap": 10.0})
            sw_ = _f("XT_V91_STOP_W", "0")   # v9.3: exponential hard-stop barrier (v5.joint_stop_barrier)
            if sw_ != 0.0:
                R["joint_stop_barrier"] = RewardTermCfg(func=v5.joint_stop_barrier, weight=sw_, params={
                    "m0": _f("XT_V91_STOP_M0", "0.15"), "m_lim": _f("XT_V91_STOP_MLIM", "0.05"),
                    "w": _f("XT_V91_STOP_WIDTH", "0.02"), "cap": _f("XT_V91_STOP_CAP", "10")})
            ss_ = _f("XT_V93_SUSTAIN_W", "0")   # v9.3: sustained over-speed (v5.barrier_speed_sustained)
            if ss_ != 0.0:
                R["barrier_speed_sustained"] = RewardTermCfg(func=v5.barrier_speed_sustained, weight=ss_, params={
                    "r0": 0.95, "tau": 1.0, "x_ref": 0.02, "w": 0.01, "cap": 5.0})
            R["barrier_torque"] = RewardTermCfg(func=v4.barrier_torque, weight=_f("XT_V91_BTQ_W", "-0.5"),
                                                params={"r0": _f("XT_V91_BTQ_R0", "0.90"), "r_lim": _f("XT_V91_BTQ_RLIM", "1.0"),
                                                        "w": _f("XT_V91_BTQ_WIDTH", "0.05"), "cap": 5.0})
        log.append(f"leg barriers (speed {_f('XT_V91_BSPD_R0', '0.95'):g}-{_f('XT_V91_BSPD_RLIM', '1.0'):g}, torque "
                   f"{_f('XT_V91_BTQ_R0', '0.90'):g}-{_f('XT_V91_BTQ_RLIM', '1.0'):g} w {_f('XT_V91_BTQ_W', '-0.5'):g}"
                   + (f", stops {_f('XT_V91_STOP_W', '0'):g})" if _f("XT_V91_STOP_W", "0") else ")"))
    db = _f("XT_V92_YAW_DEADBAND", "0")
    if db > 0.0 and "yaw_undershoot" in R and R["yaw_undershoot"].func is v4.yaw_ratio_band:
        R["yaw_undershoot"].params = {**R["yaw_undershoot"].params, "deadband_wz": db, "deadband_vx": 0.3}
        log.append(f"in-place yaw deadband {db:g} rad/s")
    # v15 (docs/PLAN_V15.md section 8): same-side wheel clearance under load, and the stepped-ground speed target
    cw15 = _f("XT_V15_CLEAR_W", "0")   # self_clearance weight override (recipe default -600); 0 = unchanged
    if cw15 != 0.0 and "self_clearance" in R:
        R["self_clearance"].weight = cw15
        log.append(f"v15 self_clearance weight {cw15:g}")
    # v15 wheel TARGET penalty onset (hw.target_beyond_range wheel_soft, default 40 rad/s). The action clip is already 45; the
    # penalty at 40 on the target keeps the loaded wheel near 33.6 rad/s achieved (PD kd 0.5), i.e. 2.9 m/s rolling vs
    # xTerra's measured 40 rad/s / 3.44 m/s. The achieved-speed term (wheel_overspeed_contact, 40 rad/s) is NOT changed.
    ws15 = _f("XT_V15_WHEEL_SOFT", "0")
    if ws15 > 0.0 and "target_beyond_range" in R:
        R["target_beyond_range"].params = {**R["target_beyond_range"].params, "wheel_soft": ws15}
        log.append(f"v15 wheel target penalty from {ws15:g} rad/s")
    ys = _f("XT_V92_YAWSTILL_W", "0")   # v5.yaw_still_slow (drift / launch yaw kick); add to the exempt list when used
    if ys != 0.0 and not play:
        R["yaw_still_slow"] = RewardTermCfg(func=v5.yaw_still_slow, weight=ys, params={
            "command_name": "twist", "tau": 1.0, "tol": 0.012, "cmd_tol": 0.01, "cap": 0.5})
        log.append(f"yaw_still_slow {ys:g}")
    hw_ = _f("XT_V91_RIDE_W", "-3.0")
    if hw_ != 0.0 and _at(stage, "P2B") and not play:
        R["ride_height_floor"] = RewardTermCfg(func=v5.ride_height_floor, weight=hw_, params={
            "command_name": "twist", "h_min": 0.40, "h_dash": _f("XT_V91_HDASH", "0.36"), "v0": 3.5, "v1": 4.0,
            "scale": 0.03, "launch_s": 2.0, "axle_cfg": SceneEntityCfg("robot", site_names=v5._AXLES)})
        log.append(f"ride floor 0.40 / {_f('XT_V91_HDASH', '0.36'):g} ({hw_:g})")
    hz = _f("XT_V91_HIP_W", "-2.0")
    if hz != 0.0 and not play:
        R["hip_zero"] = RewardTermCfg(func=v5.speed_faded, weight=hz, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v5:hip_zero",
            "inner_params": {"command_name": "twist", "lin_k": 0.5}, "command_name": "twist", "v_full": 3.0,
            "v_zero": 4.0})
        log.append(f"hip_zero <= 3 m/s ({hz:g})")
    # steady-state speed terms (v4 _steady / _gate): outside the clip they must not charge the launch or rough ground.
    # Baseline v9base_A1 (P2DMid, terrain floor ramping to 7): forward_speed_band -1.2 -> -14 /s by it 600-850 while
    # terrain rose 1.4 -> 5.2; a 6.5 m/s launch alone costs ~645 per step-unit (v4.steady_gated docstring).
    # v6 R4 band (v5.speed_band_v6): symmetric from 0.3 m/s, free zone 0.05 (was 0.15), linear pull 0.5 beyond 2 % at every
    # speed. A1 / C runs undershoot 4-5 % everywhere: at 5 m/s a 5 % shortfall cost ~0.13 /s (band) vs 1-3 /s of smoothness /
    # motor terms; v6 R4 makes it ~0.9 /s. Stays INSIDE the clip; the grace / smooth gates below wrap it (v9.1 lesson).
    if _on("XT_V93_BAND6", "0") and "forward_speed_band" in R and not play:
        R["forward_speed_band"].func = v5.speed_band_v6
        R["forward_speed_band"].params = {"command_name": "twist"}
        log.append("band v6 (0.05 free, linear 2 %)")
    if _on("XT_V91_BAND") and not play:
        g = _f("XT_V91_GRACE_S", "2.0")
        for k in ("forward_speed_band", "under_speed"):
            if k in R:
                _wrap_gate(R[k], v4.steady_gated, {"command_name": "twist", "grace_s": g})
        if "forward_speed_band" in R:   # under_speed keeps its own 3 cm flat gate
            _wrap_gate(R["forward_speed_band"], v4.smooth_gated, {"keep": "smooth"})
        log.append(f"speed band smooth-ground + {g:g} s grace")
    # stride fade of the smoothness terms (chain E keep 0.3: action rate / smoothness at 30 % once the reference stride is
    # full, ~4.2 m/s). A1's slew is a cruise / stride property (dtau ~90 below 3 m/s, 13k at 6.5), exactly where the fade bites.
    keep = os.environ.get("XT_V91_STRIDE_KEEP", "")
    if keep and not play:
        for k in ("action_rate", "smoothness"):
            ip = R[k].params.get("inner_params", {}) if k in R else {}
            if "keep" in ip:   # mean_action_wrapped(stride_gated(...)): keep sits in the stride_gated params
                R[k].params = {**R[k].params, "inner_params": {**ip, "keep": float(keep)}}
        log.append(f"smoothness stride keep {keep}")
    log.append("clip exempt " + os.environ.get("XT_HW_POS_EXEMPT_FLOOR", "-"))
    return log


def _apply_v17(cfg, stage: str, play: bool) -> list[str]:
    """Opt-in v17 speed-push + motor-cleanliness hooks (all default off; zero impact on v16)."""
    if not _at(stage, "P2DMid"):
        return []
    from xterra_loco.mjlab.tasks.velocity.mdp import v4 as _v4
    R, log = cfg.rewards, []
    hus_w = _f("XT_V17_HIGH_US_W", "0")
    if hus_w != 0.0 and not play:
        vf = _f("XT_V17_HIGH_US_FROM", "5.3")
        R["under_speed_dash"] = RewardTermCfg(
            func=_v4.steady_gated,
            weight=hus_w,
            params={
                "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:under_speed_smooth",
                "inner_params": {"command_name": "twist", "v_from": vf},
                "command_name": "twist",
                "grace_s": 2.0,
            },
        )
        log.append(f"v17 under_speed_dash {hus_w:g} (smooth, v_from {vf:g})")
    if "stance_width" in R and any(k in os.environ for k in ("XT_V17_STANCE_W", "XT_V17_STANCE_FMIN", "XT_V17_STANCE_RMIN")):
        sw = R["stance_width"]
        if os.environ.get("XT_V17_STANCE_W"):
            sw.weight = _f("XT_V17_STANCE_W", "-0.1")
        p = dict(sw.params)
        if os.environ.get("XT_V17_STANCE_FMIN"):
            p["front_min"] = _f("XT_V17_STANCE_FMIN", "0.05")
        if os.environ.get("XT_V17_STANCE_RMIN"):
            p["rear_min"] = _f("XT_V17_STANCE_RMIN", "-0.03")
        sw.params = p
        log.append(f"v17 stance_width {sw.weight:g} (f={p.get('front_min', 0.05):g}, r={p.get('rear_min', -0.03):g})")
    if not play and "twist" in cfg.commands:
        tw = cfg.commands["twist"]
        if os.environ.get("XT_V17_SPRINT_RES"):
            tw.rel_flat_sprint_reserve = _f("XT_V17_SPRINT_RES", "0")
            log.append(f"v17 sprint_reserve {tw.rel_flat_sprint_reserve:g}")
        if os.environ.get("XT_V17_ATCAP_STR"):
            tw.atcap_straight_frac = _f("XT_V17_ATCAP_STR", "0")
            log.append(f"v17 atcap_straight {tw.atcap_straight_frac:g}")
        if os.environ.get("XT_V17_ATCAP_YAW_MAX"):
            tw.atcap_yaw_max = _f("XT_V17_ATCAP_YAW_MAX", "0.35")
            tw.atcap_yaw_logu = True
            log.append(f"v17 atcap_yaw_max {tw.atcap_yaw_max:g} (logu)")
    return log


def _wrap_gate(term: RewardTermCfg, func, extra: dict) -> None:
    """v4_env_cfg._gate / _steady: inner term called through a v4 gate; scene-entity params stay top level."""
    p = dict(term.params)
    ents = {k: p.pop(k) for k in list(p) if isinstance(p[k], SceneEntityCfg)}
    term.params = {"inner": f"{term.func.__module__}:{term.func.__name__}", "inner_params": p, **extra, **ents}
    term.func = func


def _apply_v18(cfg, stage: str, play: bool) -> list[str]:
    """v18 motor-headroom fine-tune hooks (user 2026-12-02 06:00: "all motor params under 0.9, nothing exerted over 90 % (soft
    penalties), torque headroom, never riding the limit"; take out all falls and self-collisions). All default off.
      XT_V18_WTQ_W      0    wheel torque-request barrier weight (v4.barrier_torque_wheel; r0 XT_V18_WTQ_R0 0.80, limit
                             XT_V18_WTQ_RLIM 0.90 of the torque the wheel can give at its speed: linear 14 / 45 law or corner law)
      XT_V18_ROUGH_CAP  0    soft forward-speed ceiling (m/s) off smooth ground (v14.over_speed_rough, weight XT_V18_ROUGH_CAP_W -4):
                             every v16 fall is a pitch-over at 4.5-5 m/s on blocks / curbs, every self-collision too
      XT_V18_LAG        0    share of envs whose actions reach the motors one control step late (v5 lag patch; bench delay 0-20 ms,
                             3 of the 6 recurring harsh-robot self-collision seeds draw 14-20 ms)
      XT_V18_RW         -    "term:weight,term:xmult" reward weight overrides (e.g. action_rate:x2, smoothness:-0.2)
      XT_V18_RAMP       0    share of the terrain grid given to v14_terrain.RampFaceTerrainCfg (planar 4-face pyramid, spawn MID-FACE,
                             XT_V18_RAMP_DEG max slope 24, from 8 deg), taken from flat / blocks; shrinks the reset xy jitter to
                             +-0.1 m (spawn on an incline). The live grid has no slope at all (user 09:20: no rolling at cmd 0)
      XT_V18_TRENCH     0    share given to v14_terrain.TrenchTerrainCfg (trenches + pits, depth to XT_V18_TRENCH_DEPTH 0.18 m)
      XT_V18_WOB_PITCH_W 0   mdp/v14.cruise_wobble pitch-rate^2 weight (cruise only); XT_V18_WOB_ACC_W: forward-accel^2 beyond 0.5 m/s2; exempt both
      XT_V18_CREEP_W    0    mdp/v14.stand_creep weight (|v_xy world| + 0.02 |wheel speed| while cmd ~0); exempt it
    Put wheel_torque_barrier and over_speed_rough in XT_V92_EXEMPT_EXTRA (outside the positive-only clip)."""
    if not _at(stage, "P2DMid") or play:
        return []
    from xterra_loco.mjlab.tasks.velocity.mdp import v14 as _v14
    R, log = cfg.rewards, []
    ww = _f("XT_V18_WTQ_W", "0")
    if ww != 0.0:
        R["wheel_torque_barrier"] = RewardTermCfg(func=v4.barrier_torque_wheel, weight=ww, params={
            "r0": _f("XT_V18_WTQ_R0", "0.80"), "r_lim": _f("XT_V18_WTQ_RLIM", "0.90"), "w": _f("XT_V18_WTQ_WIDTH", "0.05"),
            "cap": _f("XT_V18_WTQ_CAP", "5.0")})   # v18 20:55: width 0.05 / cap 5 saturates at r ~1.03 (no gradient above): use WIDTH 0.5 CAP 20
        log.append(f"v18 wheel torque barrier {ww:g} ({_f('XT_V18_WTQ_R0', '0.80'):g}-{_f('XT_V18_WTQ_RLIM', '0.90'):g}, width {_f('XT_V18_WTQ_WIDTH', '0.05'):g}, cap {_f('XT_V18_WTQ_CAP', '5.0'):g})")
    rc = _f("XT_V18_ROUGH_CAP", "0")
    if rc > 0.0:
        R["over_speed_rough"] = RewardTermCfg(func=_v14.over_speed_rough, weight=_f("XT_V18_ROUGH_CAP_W", "-4"),
                                              params={"v_cap": rc})
        log.append(f"v18 over_speed_rough {_f('XT_V18_ROUGH_CAP_W', '-4'):g} above {rc:g} m/s off smooth ground")
    lg = _f("XT_V18_LAG", "0")
    if lg > 0.0:
        from mjlab.managers.event_manager import EventTermCfg as _ETM
        cfg.events["v18_lag"] = _ETM(mode="reset", func=v5.action_lag_reset, params={"share": lg})
        log.append(f"v18 one-step action lag in {lg:g} of envs")
    ramp, trench = _f("XT_V18_RAMP", "0"), _f("XT_V18_TRENCH", "0")
    rring = _f("XT_V18_RAMPRING", "0")   # v18 Z (2026-12-03): crater-ring tiles (v14_terrain.RampRingTerrainCfg), ramp ENTRY at speed
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if (ramp > 0 or trench > 0 or rring > 0) and gen is not None:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.v14_terrain import RampFaceTerrainCfg, TrenchTerrainCfg
        st = dict(gen.sub_terrains)
        need = ramp + trench + rring
        donors = [k for k in ("flat", "blocks") if k in st]
        tot = sum(st[k].proportion for k in donors)
        if not donors or tot < need + 0.05:   # another task's grid (all tasks build at import): leave it alone
            log.append(f"v18 terrain skipped (donors {donors} {tot:.2f} < {need:.2f} + 0.05)")
            donors = []
        import copy as _copy
        for k in donors:
            st[k] = _copy.deepcopy(st[k])
            st[k].proportion -= need * st[k].proportion / tot
        if ramp > 0 and donors:
            st["ramp"] = RampFaceTerrainCfg(proportion=ramp, deg_range=(8.0, _f("XT_V18_RAMP_DEG", "24")))
            ev = cfg.events.get("reset_base")
            if ev is not None and "pose_range" in ev.params:
                pr = dict(ev.params["pose_range"])
                pr["x"], pr["y"] = (-0.1, 0.1), (-0.1, 0.1)
                ev.params = {**ev.params, "pose_range": pr}
        if trench > 0 and donors:
            st["trench"] = TrenchTerrainCfg(proportion=trench, depth_range=(0.04, _f("XT_V18_TRENCH_DEPTH", "0.18")))
        if rring > 0 and donors:
            from xterra_loco.mjlab.tasks.velocity.config.dhav1w.v14_terrain import RampRingTerrainCfg
            st["rampring"] = RampRingTerrainCfg(proportion=rring, deg_range=(8.0, _f("XT_V18_RAMP_DEG", "24")))
        hx = _f("XT_V18_HARD_X", "1")   # v18 21:05 (user: retrain for falls): scale blocks / curbs shares by hx, renormalise
        if hx != 1.0 and donors and all(k in st for k in ("blocks", "curbs_down", "curbs_up")):
            import copy as _c2
            for k in ("blocks", "curbs_down", "curbs_up"):
                if k in st:
                    st[k] = _c2.deepcopy(st[k]); st[k].proportion *= hx
            tot2 = sum(v.proportion for v in st.values())
            for k in st:
                st[k] = _c2.deepcopy(st[k]); st[k].proportion /= tot2
            log.append(f"v18 hard terrain x{hx:g}: blocks {st['blocks'].proportion:.3f} curbs {st['curbs_down'].proportion:.3f}/{st['curbs_up'].proportion:.3f}")
        gen.sub_terrains = st
        log.append("v18 terrain " + ", ".join(f"{k} {v.proportion:.3f}" for k, v in st.items()))
    # v18 Z5 (user 2026-12-03 01:30: "motor model invariant - should not fall or self collide if I switch to a higher or lower
    # motor model"; "friction could be anything"): widen the motor DR (hw_reset strength / no-load speed) and the wheel friction
    # range (reset + 2-5 s interval events). XT_V18_HW_STR "lo,hi" (default 0.80,1.05), XT_V18_HW_SPD "lo,hi" (0.95,1.03),
    # XT_V18_FRIC "lo,hi" (0.2,1.3). Training only.
    if not play and "hw_reset" in cfg.events:
        for ev_, key_ in (("XT_V18_HW_STR", "strength"), ("XT_V18_HW_SPD", "speed_spread")):
            v_ = os.environ.get(ev_, "").strip()
            if v_:
                lo_, hi_ = (float(x) for x in v_.split(","))
                cfg.events["hw_reset"].params = {**cfg.events["hw_reset"].params, key_: (lo_, hi_)}
                log.append(f"v18 hw_reset {key_} {lo_:g}-{hi_:g}")
    fr_ = os.environ.get("XT_V18_FRIC", "").strip()
    if fr_ and not play:
        lo_, hi_ = (float(x) for x in fr_.split(","))
        for k_ in ("foot_friction", "foot_friction_interval"):
            if k_ in cfg.events:
                cfg.events[k_].params = {**cfg.events[k_].params, "ranges": (lo_, hi_)}
                log.append(f"v18 {k_} mu {lo_:g}-{hi_:g}")
    cw = _f("XT_V18_CREEP_W", "0")
    if cw != 0.0:
        R["stand_creep"] = RewardTermCfg(func=_v14.stand_creep, weight=cw, params={"command_name": "twist"})
        log.append(f"v18 stand_creep {cw:g} (|v_xy| + 0.02 |wheel| at cmd ~0)")
    sw = _f("XT_V18_SMOOTH_W", "0")   # v18 Z: bounded positive sprint-smoothness bonus (mdp/v14.cruise_smooth); positive weight
    if sw != 0.0:
        R["cruise_smooth"] = RewardTermCfg(func=_v14.cruise_smooth, weight=sw, params={
            "command_name": "twist", "v_min": _f("XT_V18_SMOOTH_VMIN", "3.0"), "sigma_pitch": _f("XT_V18_SMOOTH_SP", "0.6"),
            "sigma_acc": _f("XT_V18_SMOOTH_SA", "2.0")})
        log.append(f"v18 cruise_smooth +{sw:g} (sprint >= {_f('XT_V18_SMOOTH_VMIN', '3.0'):g} m/s on target, bounded bonus)")
    yl = _f("XT_V19_YAWLIFT_W", "0")   # v19 habits: wheels off the ground during an in-place yaw (mdp/v14.inplace_yaw_lift)
    if yl != 0.0:
        R["inplace_yaw_lift"] = RewardTermCfg(func=_v14.inplace_yaw_lift, weight=yl, params={
            "command_name": "twist", "wz_min": _f("XT_V19_YAWLIFT_WZ", "0.2")})
        log.append(f"v19 inplace_yaw_lift {yl:g} (wheels airborne in an in-place yaw)")
    ll = _f("XT_V19_LAUNCHLIFT_W", "0")   # v19 v2: wheels off the ground while launching below XT_V19_LAUNCH_V (mdp/v14.launch_lift)
    if ll != 0.0:
        R["launch_lift"] = RewardTermCfg(func=_v14.launch_lift, weight=ll, params={
            "command_name": "twist", "v_max": _f("XT_V19_LAUNCH_V", "2.0")})
        log.append(f"v19 launch_lift {ll:g} (wheels airborne while launching, v < {_f('XT_V19_LAUNCH_V', '2.0'):g})")
    hzf = _f("XT_V19_HIPZ_W", "0")   # v19 v2: all four hips to zero on smooth ground going straight, at EVERY speed (hip_zero fades out
    # 3 -> 4 m/s and lin_k 0.5 did not hold P3's rear hips: 0.16 rad / rear track +115 mm at 1 m/s, front 0.11 in the dash)
    if hzf != 0.0 and not play:
        R["hip_zero_flat"] = RewardTermCfg(func=v4.smooth_gated, weight=hzf, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v5:hip_zero", "keep": "smooth",
            "inner_params": {"command_name": "twist", "lin_k": _f("XT_V19_HIPZ_LIN", "1.0"), "tol": 0.03, "wz_max": 0.05}})
        log.append(f"v19 hip_zero_flat {hzf:g} (all hips, smooth ground, |wz| < 0.05, every speed)")
    spw = _f("XT_V19_SPLAY_W", "0")   # v19 v3: symmetric hip splay only (mdp/v14.hip_splay), smooth ground, moving; exempt it
    if spw != 0.0 and not play:
        R["hip_splay"] = RewardTermCfg(func=v4.smooth_gated, weight=spw, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:hip_splay", "keep": "smooth",
            "inner_params": {"command_name": "twist", "lin_k": _f("XT_V19_SPLAY_LIN", "1.0")}})
        log.append(f"v19 hip_splay {spw:g} (symmetric splay only, smooth ground, |cmd vx| >= 0.3)")
    ymw = _f("XT_V19_YAWMOV_W", "0")  # v19 v3: yaw band while moving only (mdp/v14.yaw_band_moving); exempt it
    if ymw != 0.0:
        R["yaw_band_moving"] = RewardTermCfg(func=_v14.yaw_band_moving, weight=ymw, params={
            "command_name": "twist", "lo": _f("XT_V19_YAWMOV_LO", "0.95"), "hi": _f("XT_V19_YAWMOV_HI", "1.05")})
        log.append(f"v19 yaw_band_moving {ymw:g} (|cmd vx| >= 1, lo {_f('XT_V19_YAWMOV_LO', '0.95'):g}, hi {_f('XT_V19_YAWMOV_HI', '1.05'):g})")
    ipw = _f("XT_V19_INPOSE_W", "0")  # v19 v3: rolling pose during in-place yaw (mdp/v14.inplace_pose), smooth ground; exempt it
    if ipw != 0.0 and not play:
        R["inplace_pose"] = RewardTermCfg(func=v4.smooth_gated, weight=ipw, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:inplace_pose", "keep": "smooth", "inner_params": {"command_name": "twist"}})
        log.append(f"v19 inplace_pose {ipw:g} (legs near the rolling pose in an in-place yaw, smooth ground)")
    plw = _f("XT_V19_PITCH_W", "0")   # v19 v3: body pitch beyond 1 deg while rolling, FLAT only (spread 3 cm); exempt it
    if plw != 0.0 and not play:
        R["pitch_level"] = RewardTermCfg(func=v4.smooth_gated, weight=plw, params={
            "inner": "xterra_loco.mjlab.tasks.velocity.mdp.v14:pitch_level", "keep": "smooth", "spread_max": 0.03,
            "inner_params": {"command_name": "twist", "tol_deg": _f("XT_V19_PITCH_TOL", "1.0")}})
        log.append(f"v19 pitch_level {plw:g} (|pitch| > {_f('XT_V19_PITCH_TOL', '1.0'):g} deg while rolling, flat)")
    if os.environ.get("XT_V19_LIFT_SMOOTH", "0") == "1":   # both lift terms on smooth ground only (obstacles may need a step)
        for k in ("inplace_yaw_lift", "launch_lift"):
            if k in R and not play:
                _wrap_gate(R[k], v4.smooth_gated, {"keep": "smooth"})
        log.append("v19 lift terms smooth-ground only")
    for nm, kd, ev in (("cruise_pitch_rate", "pitch", "XT_V18_WOB_PITCH_W"), ("cruise_fwd_acc", "acc", "XT_V18_WOB_ACC_W")):
        ww_ = _f(ev, "0")
        if ww_ != 0.0:
            R[nm] = RewardTermCfg(func=_v14.cruise_wobble, weight=ww_, params={"command_name": "twist", "kind": kd})
            log.append(f"v18 {nm} {ww_:g} (cruise only)")
    for kv in [x for x in os.environ.get("XT_V18_RW", "").split(",") if x.strip()]:
        k, v = kv.split(":")
        if k.strip() in R:
            v = v.strip()
            R[k.strip()].weight = R[k.strip()].weight * float(v[1:]) if v.startswith("x") else float(v)
            log.append(f"v18 {k.strip()} weight {R[k.strip()].weight:g}")
        else:
            log.append(f"v18 {k.strip()} MISSING")
    return log


def _apply_r(cfg, stage: str, play: bool) -> list[str]:
    """Stage R (user 2026-12-03, docs/V19_HABITS.md §8): wheel speed cap DR (mdp/hw.py XT_R_WCAP, read at import) + the
    stage-R terms of mdp/r_stage.py. All default off. Put strafe_leak / launch_dwell / stand_creep in XT_V92_EXEMPT_EXTRA.
      XT_R_WCAP         -    "gov,sp,nl" capped shares (hw.py); also adds obs group "rcap" (not a network input) for PlanAPPO
      XT_R_DASH_UNCAPPED 0   1: under_speed_dash only in uncapped envs (r_stage.uncapped_only)
      XT_R_STRAFE_W     0    r_stage.strafe_leak weight (|v_x| while strafing)
      XT_R_LAUNCH_W     0    r_stage.launch_dwell weight (a_ref XT_R_LAUNCH_AREF 2.0)
      XT_R_CREEP_SLOPE  0    stand_creep x this on slopes (r_stage.stand_creep_slope; needs XT_V18_CREEP_W)"""
    if not _at(stage, "P2DMid") or play:
        return []
    from xterra_loco.mjlab.tasks.velocity.mdp import r_stage as _r
    R, log = cfg.rewards, []
    if os.environ.get("XT_R_WCAP", "").strip():
        from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
        cfg.observations["rcap"] = ObservationGroupCfg(terms={"capped": ObservationTermCfg(func=_hw.wheel_capped)},
                                                       concatenate_terms=True, enable_corruption=False)
        log.append(f"R wheel cap {os.environ['XT_R_WCAP']} range {os.environ.get('XT_R_WCAP_RANGE', '32.5,35.5')} "
                   f"start {os.environ.get('XT_R_WCAP_START', '42')} ramp {os.environ.get('XT_R_WCAP_RAMP_IT', '200')} it, "
                   f"hw wheel boost {os.environ.get('XT_R_HWW_BOOST', '-')}; obs group rcap")
    if _on("XT_R_DASH_UNCAPPED", "0") and "under_speed_dash" in R:
        t = R["under_speed_dash"]
        R["under_speed_dash"] = RewardTermCfg(func=_r.uncapped_only, weight=t.weight, params={
            "wrapped": f"{t.func.__module__}:{t.func.__name__}", "wrapped_params": dict(t.params)})
        log.append("R under_speed_dash uncapped envs only")
    sw = _f("XT_R_STRAFE_W", "0")
    if sw != 0.0:
        R["strafe_leak"] = RewardTermCfg(func=_r.strafe_leak, weight=sw, params={"command_name": "twist"})
        log.append(f"R strafe_leak {sw:g}")
    lw = _f("XT_R_LAUNCH_W", "0")
    if lw != 0.0:
        R["launch_dwell"] = RewardTermCfg(func=_r.launch_dwell, weight=lw, params={
            "command_name": "twist", "a_ref": _f("XT_R_LAUNCH_AREF", "2.0")})
        log.append(f"R launch_dwell {lw:g} (a_ref {_f('XT_R_LAUNCH_AREF', '2.0'):g})")
    cx = _f("XT_R_CREEP_SLOPE", "0")
    if cx > 0.0 and "stand_creep" in R:
        R["stand_creep"].func = _r.stand_creep_slope
        R["stand_creep"].params = {**R["stand_creep"].params, "x_slope": cx}
        log.append(f"R stand_creep x{cx:g} on slopes")
    pe = os.environ.get("XT_R_PAY_EXT", "").strip()   # "xy,zmax": payload whole-COM box past the bench's (0.07, -0.03..0.14)
    bi = cfg.events.get("base_inertia") if hasattr(cfg, "events") else None
    if pe and bi is not None and "robot_com_z" in bi.params:
        xy, zmax = (float(x) for x in pe.split(","))
        bi.params = {**bi.params, "robot_com_xy": xy, "robot_com_z": (bi.params["robot_com_z"][0], zmax)}
        log.append(f"R payload COM box xy +-{xy:g}, z to {zmax:g}")
    return log
