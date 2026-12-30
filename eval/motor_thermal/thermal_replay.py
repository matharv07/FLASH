"""Replay the v5 thermal model on a recorded 16-joint DHAV-Hy rollout.

Run from the repository root with python -m scripts.v5.thermal_replay.
Replay uses recorded torque throughout, so estimated derating cannot change the gait.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as robot
from xterra_loco.mjlab.assets.dhav1w import motor_model
from xterra_loco.mjlab.tasks.velocity.mdp import hw


JOINTS = tuple(f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf", "wheel"))
WHEELS = np.array([joint.endswith("_wheel") for joint in JOINTS])
CALVES = np.array([joint.endswith("_calf") for joint in JOINTS])
PARAMS = hw.DERATE_V5


@dataclass(frozen=True)
class Case:
    name: str = "warm_nominal"
    start_fraction: float = 0.5
    kcu_scale: float = 1.0
    capacity_leg: float = 425.0
    capacity_wheel: float = 450.0
    resistance: float = 2.0
    airflow: float = PARAMS["c_v"]
    current_onset: float = float(np.mean(PARAMS["fast_on"]))


def cases() -> list[Case]:
    base = Case()
    return [
        base,
        replace(base, name="cool_start", start_fraction=0.07),
        replace(base, name="hot_start", start_fraction=0.85),
        replace(base, name="kcu_low", kcu_scale=0.75),
        replace(base, name="kcu_high", kcu_scale=1.25),
        replace(base, name="capacity_low", capacity_leg=PARAMS["C_leg"][0], capacity_wheel=PARAMS["C_wheel"][0]),
        replace(base, name="capacity_high", capacity_leg=PARAMS["C_leg"][1], capacity_wheel=PARAMS["C_wheel"][1]),
        replace(base, name="resistance_low", resistance=PARAMS["R"][0]),
        replace(base, name="resistance_high", resistance=PARAMS["R"][1]),
        replace(base, name="no_airflow", airflow=0.0),
        replace(base, name="current_onset_low", current_onset=PARAMS["fast_on"][0]),
        replace(base, name="current_onset_high", current_onset=PARAMS["fast_on"][1]),
    ]


def hot_dash_cases() -> list[Case]:
    base = Case(name="hot_nominal", start_fraction=0.85)
    return [
        base,
        replace(base, name="no_airflow", airflow=0.0),
        replace(base, name="higher_copper_loss", kcu_scale=1.25),
        replace(base, name="lower_leg_capacity", capacity_leg=325.0),
        replace(base, name="weaker_heat_rejection", resistance=3.0),
    ]


def replay(case: Case, t: np.ndarray, tau: np.ndarray, dq: np.ndarray, speed: np.ndarray,
           peak: np.ndarray | None = None) -> list[dict]:
    ambient, knee = (float(np.mean(PARAMS[key])) for key in ("t_amb", "t_knee"))
    floor = float(np.mean(PARAMS["floor"]))
    capacity = np.where(WHEELS, case.capacity_wheel, case.capacity_leg)
    kt = np.where(WHEELS, hw._joint_kt(robot.WHEEL_NO_LOAD_SPEED),
                  hw._joint_kt(motor_model.HW_LEG_NOLOAD, motor_model.HW_V_REF) * np.where(CALVES, 2.0, 1.0))
    winding_resistance = np.where(WHEELS, hw.R_PP_WHEEL, hw.R_PP_LEG) / 2.0
    kcu = case.kcu_scale * 1.5 * winding_resistance / kt ** 2
    if peak is None:
        peak = np.where(WHEELS, robot.EFFORT_WHEEL,
                        motor_model.HW_LEG_PEAK * np.where(CALVES, 2.0, 1.0))

    start = ambient + case.start_fraction * (knee - ambient)
    temp = np.full(len(JOINTS), start)
    max_temp = temp.copy()
    copper_j = np.zeros_like(temp)
    torque_sq_s = np.zeros_like(temp)
    fast_torque_sq = np.zeros_like(temp)
    latch = np.zeros(len(JOINTS), dtype=bool)
    min_fast_factor = np.ones_like(temp)
    min_thermal_factor = np.ones_like(temp)
    for dt, torque, joint_speed, body_speed in zip(np.diff(t), tau[:-1], dq[:-1], speed[:-1]):
        torque_sq = torque ** 2
        copper_w = kcu * torque_sq * (1.0 + PARAMS["alpha"] * (temp - 25.0))
        friction_w = robot.WHEEL_JOINT_FRICTIONLOSS * np.abs(joint_speed)
        cooling_w = (temp - ambient) * (1.0 + case.airflow * body_speed) / case.resistance
        temp += dt * (copper_w + friction_w - cooling_w) / capacity
        max_temp = np.maximum(max_temp, temp)
        copper_j += dt * copper_w
        torque_sq_s += dt * torque_sq

        blend = min(1.0, dt / PARAMS["fast_tau_s"])
        fast_torque_sq += blend * (torque_sq - fast_torque_sq)
        excess = np.sqrt(fast_torque_sq) / peak - (case.current_onset - PARAMS["release"] * latch)
        latch = excess > 0.0
        fast = np.clip(1.0 - (1.0 - floor) * excess / PARAMS["fast_ramp"], floor, 1.0)
        thermal = 1.0 - (1.0 - floor) * np.clip((temp - knee) / PARAMS["knee_k"], 0.0, 1.0)
        min_fast_factor = np.minimum(min_fast_factor, fast)
        min_thermal_factor = np.minimum(min_thermal_factor, thermal)

    duration = float(t[-1] - t[0])
    return [
        dict(case=case.name, joint=joint, duration_s=duration, start_c=start, end_c=temp[i], peak_c=max_temp[i],
             rise_c=temp[i] - start, headroom_c=knee - max_temp[i], copper_j=copper_j[i],
             rms_torque_nm=np.sqrt(torque_sq_s[i] / duration), min_thermal_factor=min_thermal_factor[i],
             min_current_factor=min_fast_factor[i])
        for i, joint in enumerate(JOINTS)
    ]


def replay_trace(path: Path, study_cases: list[Case]) -> list[dict]:
    with np.load(path) as trace:
        required = ("t", "tau_app", "dq", "body_speed")
        missing = set(required) - set(trace.files)
        if missing:
            raise ValueError(f"Trace is missing {', '.join(sorted(missing))}. Record a fresh joint trace with sim2sim.")
        t, tau, dq, speed = (np.asarray(trace[key], dtype=float) for key in required)
        peak = np.asarray(trace["thermal_peak"], dtype=float) if "thermal_peak" in trace else None
    if (t.ndim != 1 or t.size < 2 or speed.shape != t.shape or tau.shape != (t.size, len(JOINTS))
            or dq.shape != tau.shape or not all(np.isfinite(x).all() for x in (t, tau, dq, speed))
            or np.any(np.diff(t) <= 0) or np.any(speed < 0)):
        raise ValueError("Expected increasing timestamps and finite torque, joint speed, and body speed for each sample.")
    if peak is not None and (peak.shape != (len(JOINTS),) or not np.isfinite(peak).all() or np.any(peak <= 0)):
        raise ValueError("Expected one positive peak torque per joint.")
    return [row for case in study_cases for row in replay(case, t, tau, dq, speed, peak)]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="NPZ from sim2sim --joint-trace-out, including body_speed")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV")
    parser.add_argument("--hot-dash-study", action="store_true", help="Use the five fixed-hot-start study cases")
    args = parser.parse_args()
    study_cases = hot_dash_cases() if args.hot_dash_study else cases()
    try:
        rows = replay_trace(args.trace, study_cases)
    except ValueError as exc:
        parser.error(str(exc))

    for case in study_cases:
        result = [row for row in rows if row["case"] == case.name]
        hottest = max(result, key=lambda row: row["peak_c"])
        current = min(result, key=lambda row: row["min_current_factor"])
        print(f"{case.name:20} peak {hottest['peak_c']:5.1f} C ({hottest['joint']})  "
              f"min thermal {min(row['min_thermal_factor'] for row in result):.3f}  "
              f"min current {current['min_current_factor']:.3f} ({current['joint']})")
    write_csv(args.out, rows)
    print(f"Per-joint results written to {args.out}")


if __name__ == "__main__":
    main()
