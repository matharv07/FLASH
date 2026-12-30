"""Turn one rollout's trace.csv + metrics.json into a flat, comparable record.

Definitions (also printed in the report):
  fell        sim2sim analytics fall (|roll| or |pitch| > 1 rad held 0.2 s) OR the same test on the
              full-length trace (analytics skips the --analyze-settle window; the trace does not)
  stalled     no fall, a forward command > 0.5 m/s, and < 1 m of progress over the last 5 s
  peak_v      max forward body velocity [m/s];  best1_v  best 1 s moving average
  t100        time the base first passes x = 100 m (None = did not finish)
  cruise_v    mean forward speed between x = 20 m and x = 100 m (or the end of the run)
  t_to_90     first time forward speed reaches 90 % of the command
  cot         mechanical cost of transport  sum|tau*qdot| dt / (m g distance)
  leg_ar / wheel_ar   action rate  mean_t ||a_t - a_{t-1}||^2  over leg / wheel dims
  leg_as      leg action smoothness  mean_t ||a_t - 2 a_{t-1} + a_{t-2}||^2
  dtau_p99    leg torque slew, 99th pct |dtau/dt| [N m/s], mean over the 12 leg joints
  tau_hi      leg high-frequency (> control Nyquist band) torque RMS [N m], mean over legs
  *_ratio     steady-state achieved / commanded (after the settle window)
  yaw_drift_deg  heading change over the run (open-loop runs: drift with zero yaw command)
  joint_hits     arrivals of any leg joint at (within 0.01 rad of, or past) either end of its range
  joint_hard_hits  arrivals faster than 3 rad/s;  joint_past  a leg joint went more than 0.01 rad past an end
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FALL_RAD = 1.0
PAST_RAD = 0.01             # a leg joint more than this beyond a range end has gone past the limit
HARD_HIT_RAD_S = 3.0        # arriving at a limit faster than this is a hard hit
FALL_HOLD_S = 0.2


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def _trace(path: Path) -> dict | None:
    try:
        a = np.genfromtxt(path, delimiter=",", names=True)
    except (OSError, ValueError):
        return None
    if a.size < 3:
        return None
    return {n: np.asarray(a[n], dtype=float) for n in a.dtype.names}


def _trace_fall(tr: dict) -> float | None:
    t = tr["t"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    tip = (np.abs(np.radians(tr["pitch_deg"])) > FALL_RAD)
    if "roll_deg" in tr:
        tip |= np.abs(np.radians(tr["roll_deg"])) > FALL_RAD
    win = max(1, int(round(FALL_HOLD_S / dt)))
    if not tip.any():
        return None
    idx = np.flatnonzero(np.convolve(tip.astype(float), np.ones(win), "valid") >= win)
    return float(t[idx[0]]) if idx.size else None


def extract(spec, d: Path, rc: int, wall_s: float) -> dict:
    vx_c, vy_c, wz_c = spec.cmd
    rec = {"rid": spec.rid, "stage": spec.stage, "scene": spec.scene, "cmd_vx": vx_c, "cmd_vy": vy_c,
           "cmd_wz": wz_c, "pose": list(spec.pose) if spec.pose else None, "duration": spec.duration,
           "autopilot": spec.autopilot, "seed": spec.seed, "tags": spec.tags, "rc": rc,
           "wall_s": round(wall_s, 1), "video": "video.mp4" if (d / "video.mp4").exists() else None}
    tr = _trace(d / "trace.csv")
    try:
        m = json.loads((d / "metrics.json").read_text())
    except (OSError, ValueError):
        m = None
    if tr is None or m is None:
        rec["status"] = "timeout" if rc == -9 else "crashed"
        try:
            rec["error"] = (d / "log.txt").read_text()[-1500:]
        except OSError:
            rec["error"] = ""
        rec["fell"] = None
        return rec
    rec["status"] = "ok" if rc == 0 else "crashed"

    # ------------------------------------------------------------ trace
    t, x, v = tr["t"], tr["base_x"], tr["vfwd_body"]
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(1.0 / dt)))
    rec["peak_v"] = float(v.max())
    rec["best1_v"] = float(np.convolve(v, np.ones(w) / w, "valid").max()) if len(v) >= w else float(v.mean())
    rec["mean_v"] = float(v.mean())
    rec["x_end"] = float(x[-1])
    hit = np.flatnonzero(x >= 100.0)
    rec["t100"] = float(t[hit[0]]) if hit.size else None
    seg = (x >= 20.0) & ((x <= 100.0) if hit.size else True)
    rec["cruise_v"] = float(v[seg].mean()) if seg.any() else None
    if vx_c > 0.1:
        k = np.flatnonzero(v >= 0.9 * vx_c)
        rec["t_to_90"] = float(t[k[0]]) if k.size else None
    if "base_y" in tr:
        rec["max_abs_y"] = float(np.abs(tr["base_y"]).max())
        rec["roll_max_deg"] = float(np.abs(tr["roll_deg"]).max())
        yaw = np.degrees(np.unwrap(np.radians(tr["yaw_deg"])))
        rec["yaw_drift_deg"] = float(yaw[-1] - yaw[0])          # open-loop heading change over the run
        rec["y_end"] = float(tr["base_y"][-1])
    rec["pitch_max_deg"] = float(np.abs(tr["pitch_deg"]).max())

    ss = t >= spec.settle
    if ss.sum() > 5:
        rec["vx_ss"] = float(v[ss].mean())
        if "vlat_body" in tr:
            rec["vy_ss"] = float(tr["vlat_body"][ss].mean())
            rec["wz_ss"] = float(tr["wz_body"][ss].mean())
        for k_, c in (("vx", vx_c), ("vy", vy_c), ("wz", wz_c)):
            if abs(c) > 1e-6 and f"{k_}_ss" in rec:
                rec[f"{k_}_ratio"] = rec[f"{k_}_ss"] / c
        rec["vx_err_rms"] = float(np.sqrt(np.mean((v[ss] - vx_c) ** 2)))
        if "wz_body" in tr:
            rec["wz_err_rms"] = float(np.sqrt(np.mean((tr["wz_body"][ss] - wz_c) ** 2)))

    # --------------------------------------------------------- analytics
    st = m.get("stability", {})
    fall_tr = _trace_fall(tr)
    rec["fell"] = bool(st.get("fell")) or fall_tr is not None
    fa = [a for a in (st.get("fell_at_s"), fall_tr) if a is not None]
    rec["fell_at_s"] = min(fa) if fa else None
    # Outdoor worlds end ~115 m: a fall after the 100 m mark is the robot leaving the terrain, not a
    # failure of the dash -- not counted (kept as fell_after_100m for the record).
    if rec["fell"] and spec.scene.startswith("world_") and rec.get("t100") is not None \
            and rec["fell_at_s"] is not None and rec["fell_at_s"] > rec["t100"]:
        rec["fell"], rec["fell_after_100m"] = False, True
    rec["base_z_min"] = _f(st.get("base_z_min"))
    rec["base_z_end"] = _f(st.get("base_z_end"))
    last = t >= t[-1] - 5.0
    rec["stalled"] = bool(not rec["fell"] and vx_c > 0.5 and (x[last].max() - x[last].min()) < 1.0
                          and t[-1] > 6.0)
    # same rule: in a world, stopping after 100 m is the robot reaching the terrain edge, not stuck
    if rec["stalled"] and spec.scene.startswith("world_") and rec.get("t100") is not None:
        rec["stalled"] = False
    cot = m.get("cost_of_transport") or {}
    rec["cot"] = _f(cot.get("mech_cot"))
    rec["distance_m"] = _f(cot.get("distance_m"))
    tot = m.get("totals") or {}
    rec["mech_power_mean_W"] = _f(tot.get("mech_power_mean_W"))
    rec["mech_power_peak_W"] = _f(tot.get("mech_power_peak_W"))
    a = m.get("actions") or {}
    rec["leg_ar"] = _f(a.get("leg_action_rate"))
    rec["wheel_ar"] = _f(a.get("wheel_action_rate"))
    rec["leg_as"] = _f(a.get("leg_action_smoothness"))
    pj = m.get("per_joint") or {}
    legs = {n: j for n, j in pj.items() if not n.endswith("_wheel_joint")}
    wheels = {n: j for n, j in pj.items() if n.endswith("_wheel_joint")}

    def agg(js, key, fn):
        vals = [j[key] for j in js.values() if j.get(key) is not None]
        return float(fn(vals)) if vals else None

    rec["dtau_p99"] = agg(legs, "dtau_dt_p99", np.mean)
    rec["dtau_p99_max"] = agg(legs, "dtau_dt_p99", np.max)
    rec["tau_hi"] = agg(legs, "tau_high_rms", np.mean)
    rec["leg_sat_frac_max"] = agg(legs, "saturated_frac", np.max)
    rec["wheel_sat_frac_max"] = agg(wheels, "saturated_frac", np.max)
    rec["leg_speed_frac_max"] = agg(legs, "dq_peak_frac_of_no_load", np.max)
    rec["wheel_speed_frac_max"] = agg(wheels, "dq_peak_frac_of_no_load", np.max)
    # motor-limit use per joint type, worst of its joints (absent when metrics.json predates the analysis)
    if pj and all("lim" in j for j in pj.values()):
        for jt in ("hip", "thigh", "calf", "wheel"):
            js = {n: j for n, j in pj.items() if n.endswith(f"_{jt}_joint")}
            if not js:
                continue
            rec[f"lim_{jt}_tau_peak"] = agg(js, "tau_peak", np.max)
            rec[f"lim_{jt}_tau_avail"] = float(max(j["lim"]["tau_peak_of_avail"] for j in js.values()))
            rec[f"lim_{jt}_dq_peak"] = agg(js, "dq_peak_frac_of_no_load", np.max)
            for k in ("dq_ge95", "dq_ge100", "req_ge95", "req_ge100"):
                v = [j["lim"][k] for j in js.values() if j["lim"][k] is not None]
                rec[f"lim_{jt}_{k}"] = float(max(v)) if v else None
    rec["q_dev_mean"] = agg(legs, "q_dev_from_default_mean", np.mean)
    rec["q_dev_max"] = agg(legs, "q_dev_from_default_mean", lambda v: np.max(np.abs(v)))
    qd = {n: j["q_dev_from_default_mean"] for n, j in legs.items() if j.get("q_dev_from_default_mean") is not None}
    rec["q_dev_worst_joint"] = max(qd, key=qd.get) if qd else None
    # joint limits (absent when metrics.json was written before the arrivals were recorded)
    if legs and all("stop_hits" in j for j in legs.values()):
        for suffix, js in [("", legs)] + [(f"_{g}", {n: j for n, j in legs.items() if n.endswith(f"_{g}_joint")})
                                          for g in ("calf", "thigh", "hip")]:
            rec[f"joint_hits{suffix}"] = int(sum(j["stop_hits"] for j in js.values()))
            rec[f"joint_hard_hits{suffix}"] = int(sum(v > HARD_HIT_RAD_S for j in js.values() for v in j["stop_speeds"]))
            rec[f"joint_hit_speed_max{suffix}"] = float(max(j["stop_speed_max"] for j in js.values()))
            rec[f"joint_past_rad{suffix}"] = float(max(j["past_stop_rad"] for j in js.values()))
            rec[f"joint_past{suffix}"] = bool(rec[f"joint_past_rad{suffix}"] > PAST_RAD)
    sc = m.get("self_collision") or {}
    rec["selfcol_frac"] = _f(sc.get("steps_frac"))
    rec["selfcol_force_N"] = _f(sc.get("max_force_N"))
    rec["selfcol_pairs"] = sorted((sc.get("pairs") or {}).keys())
    # scored: any robot-robot contact from the start of the run until it fell / ended
    rec["selfcol_steps"] = sc.get("prefall_steps")
    rec["selfcol_first_t"] = _f(sc.get("prefall_first_t"))
    rec["selfcol"] = bool(sc.get("prefall_steps") or 0) if "prefall_steps" in sc else bool(rec["selfcol_frac"])
    if "prefall_max_force_N" in sc:
        rec["selfcol_force_N"] = _f(sc.get("prefall_max_force_N"))
    rec["selfcol_ctx"] = None
    if rec["selfcol"] and rec["selfcol_first_t"] is not None:
        # what the robot was doing at the first contact (feeds the report's collision analysis)
        tt, vv = tr["t"], tr["vfwd_body"]
        i = int(min(np.searchsorted(tt, rec["selfcol_first_t"]), len(tt) - 1))
        a, b = max(i - 5, 0), min(i + 1, len(tt) - 1)
        g = lambda k: float(tr[k][i]) if k in tr else None  # noqa: E731
        rec["selfcol_ctx"] = {
            "x": g("base_x"), "speed": g("vfwd_body"), "yaw_rate": g("wz_body"), "pitch_deg": g("pitch_deg"),
            "roll_deg": g("roll_deg"), "cmd_wz": g("cmd_wz"), "cmd_vx": g("cmd_vx"),
            "accel": float((vv[b] - vv[a]) / max(tt[b] - tt[a], 1e-3)),
            "roll_max_0p5s": float(np.max(np.abs(tr["roll_deg"][max(i - 25, 0):i + 1]))) if "roll_deg" in tr else None,
        }
    pt = m.get("pose_tracking")
    if pt and spec.pose is not None:
        for i, k_ in enumerate(("height", "pitch", "roll")):
            c = spec.pose[i]
            mean = pt.get(f"{k_}_err_mean")
            if mean is not None:
                rec[f"{k_}_ach"] = c + float(mean)
                rec[f"{k_}_err_rms"] = _f(pt.get(f"{k_}_err_rms"))
                if abs(c) > 1e-6:
                    rec[f"{k_}_ratio"] = (c + float(mean)) / c
    return rec
