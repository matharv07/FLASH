#!/usr/bin/env python3
"""Top speed and jitter of exported policies, measured the same way for each (competition sim2sim, flat ground).

    python scripts/lipsnet/measure_speed_jitter.py before_lipsnet=submission after_lipsnet=lipsnet_submission/model_2600

Runs (autopilot keeps the heading, like Vishesh's peak battery and the benchmark dash):
  dash6   100 m from standing at a 6.0 m/s command, 24 s
  run5    steady 5.0 m/s command, 16 s
  run4    steady 4.0 m/s command, 16 s

TOP SPEED (dash6): 100 m time, peak speed (0.5 s moving average of forward body speed), cruise speed (mean
over 8 s .. end).
JITTER, on the steady part (t >= 6 s; dash6: t >= 8 s), lower = smoother:
  act_rate_leg / act_rate_wheel   mean ||a_t - a_t-1||^2 over the 12 leg / 4 wheel raw actions
  act_d2_leg  / act_d2_wheel      mean ||a_t - 2 a_t-1 + a_t-2||^2 (zig-zag; a steady stride gives little)
  tgt_rate_leg [rad/step], tgt_rate_wheel [rad/s per step]   RMS change of the motor targets (physical units)
  tau_rate_leg / tau_rate_wheel [N m/s]   RMS rate of the PD torque estimate (policy rate; motor envelope ignored)
  hf_leg_dq     share of leg joint-velocity power above 8 Hz (the ~3 Hz stride is below)
  hf_gyro       RMS of base roll/pitch rate above 8 Hz [rad/s] (body vibration)
EFFICIENCY (evaluator's own --analyze, physics-substep torques): mech_cot = sum over joints of |tau * qdot|
integrated over the run / (robot weight * distance) -- lower = more efficient; mech_power_W = mean of that power.
GAIT: thigh_freq [Hz] (dominant 0.5-8 Hz) and thigh_p2p [rad] (5-95 % range) -- is the speed from a stride?
Output (default analysis/lipsnet/speed_jitter, git-ignored): <out>/<policy>/<run>/{trace.csv,replay.csv,log.txt},
<out>/results.json, <out>/results.md. Run from the repo root; the flat scene is written next to the robot XML if missing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
SIM = REPO / "scripts/sim2sim_mujoco_dhav1w.py"
SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
FLAT_SCENE_XML = """<mujoco model="dhav1w_flat">
  <include file="dhav1w.xml"/>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" rgba="0.2 0.3 0.4 1" contype="1" conaffinity="1"/>
  </worldbody>
</mujoco>
"""


def ensure_scene() -> None:
    """Flat ground + the robot XML (unchanged). Generated scenes are git-ignored, so write it when missing."""
    if not SCENE.exists():
        SCENE.write_text(FLAT_SCENE_XML)
RUNS = {"dash6": (6.0, 24.0, 8.0), "run5": (5.0, 16.0, 6.0), "run4": (4.0, 16.0, 6.0)}  # cmd, duration, steady from
DT = 0.02
LEG = [i for i in range(16) if i % 4 != 3]
WHEEL = [3, 7, 11, 15]
THIGH = [1, 5, 9, 13]


def simulate(name, folder, run, out, python):
    cmd, dur, _ = RUNS[run]
    d = out / name / run
    d.mkdir(parents=True, exist_ok=True)
    args = [python, "-u", str(SIM), "--model", str(SCENE), "--policy", str(folder / "final.pt"),
            "--deploy-cfg", str(folder / "deploy.yaml"), "--cmd-vel", str(cmd), "0", "0",
            "--duration", str(dur), "--autopilot", "--trace-out", str(d / "trace.csv"),
            "--replay-out", str(d / "replay.csv"), "--no-track-cam",
            "--analyze", "--analyze-dir", str(d / "analysis"), "--no-csv", "--plot-format", "none"]
    with open(d / "log.txt", "w") as f:
        rc = subprocess.call(args, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                             env={**__import__("os").environ, "PYTHONPATH": str(REPO)})
    return name, run, rc


def hf_share(x, cutoff=8.0):
    x = x - x.mean(axis=0)
    p = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(x.shape[0], DT)
    return float(p[f > cutoff].sum() / max(p[f > 0.2].sum(), 1e-12))


def hf_rms(x, cutoff=8.0):
    spec = np.fft.rfft(x - x.mean(axis=0), axis=0)
    spec[np.fft.rfftfreq(x.shape[0], DT) <= cutoff] = 0
    return float(np.sqrt(np.mean(np.fft.irfft(spec, n=x.shape[0], axis=0) ** 2)))


def dominant_freq(x):
    x = x - x.mean(axis=0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(axis=1)
    f = np.fft.rfftfreq(x.shape[0], DT)
    band = (f >= 0.5) & (f <= 8.0)
    return float(f[band][np.argmax(p[band])])


def analyse(folder, d, run):
    _, _, t0 = RUNS[run]
    dep = yaml.safe_load(open(folder / "deploy.yaml"))
    kp, kd = np.array(dep["stiffness"]), np.array(dep["damping"])
    eff = np.array(dep["effort_limit"])
    tr = np.genfromtxt(d / "trace.csv", delimiter=",", names=True)
    rp = np.genfromtxt(d / "replay.csv", delimiter=",", names=True)
    t, x, v = tr["t"], tr["base_x"], tr["vfwd_body"]
    out = {}
    v_avg = np.convolve(v, np.ones(25) / 25, mode="same")
    out["peak_mps"] = float(v_avg[12:-12].max())
    steady = t >= t0
    out["cruise_mps"] = float(v[steady].mean())
    if run == "dash6":
        x0 = x[0]
        cross = np.nonzero(x - x0 >= 100.0)[0]
        out["t100_s"] = float(t[cross[0]]) if cross.size else None
        out["dist_m"] = float(x[-1] - x0)
    out["fell"] = bool(tr["base_z"].min() < 0.2)
    col = lambda p, idx: np.stack([rp[f"{p}_{i}"] for i in idx], axis=1)
    n = min(len(rp), len(tr))
    s = np.nonzero(steady[:n])[0]
    a, tgt, q, dq = col("act", range(16))[s], col("tgt", range(16))[s], col("q", range(16))[s], col("dq", range(16))[s]
    da, d2a = np.diff(a, axis=0), np.diff(a, n=2, axis=0)
    out["act_rate_leg"] = float((da[:, LEG] ** 2).sum(1).mean())
    out["act_rate_wheel"] = float((da[:, WHEEL] ** 2).sum(1).mean())
    out["act_d2_leg"] = float((d2a[:, LEG] ** 2).sum(1).mean())
    out["act_d2_wheel"] = float((d2a[:, WHEEL] ** 2).sum(1).mean())
    dt_ = np.diff(tgt, axis=0)
    out["tgt_rate_leg"] = float(np.sqrt((dt_[:, LEG] ** 2).mean()))
    out["tgt_rate_wheel"] = float(np.sqrt((dt_[:, WHEEL] ** 2).mean()))
    tau = np.where(kp > 0, kp * (tgt - q) - kd * dq, kd * (tgt - dq))
    tau = np.clip(tau, -eff, eff)
    dtau = np.diff(tau, axis=0) / DT
    out["tau_rate_leg"] = float(np.sqrt((dtau[:, LEG] ** 2).mean()))
    out["tau_rate_wheel"] = float(np.sqrt((dtau[:, WHEEL] ** 2).mean()))
    out["hf_leg_dq"] = hf_share(dq[:, LEG])
    gyro = np.stack([rp["gyro_x"], rp["gyro_y"]], axis=1)[s]
    out["hf_gyro"] = hf_rms(gyro)
    out["thigh_freq_hz"] = dominant_freq(q[:, [i for i in THIGH]])
    p2p = np.percentile(q[:, THIGH], 95, axis=0) - np.percentile(q[:, THIGH], 5, axis=0)
    out["thigh_p2p_rad"] = float(p2p.mean())
    out["wheel_speed_rads"] = float(np.abs(dq[:, WHEEL]).mean())
    metrics = d / "analysis" / "metrics.json"
    if metrics.exists():
        m = json.loads(metrics.read_text())
        cot = m.get("cost_of_transport") or {}
        out["mech_cot"] = cot.get("mech_cot")
        dist, e = cot.get("distance_m"), cot.get("mech_energy_J")
        out["mech_power_W"] = e / (dist / max(out["cruise_mps"], 1e-3)) if e and dist else None
        out["energy_per_m_J"] = e / dist if e and dist else None
    return out


ROWS = [  # key, label, format
    ("t100_s", "100 m time [s]", "{:.2f}"), ("peak_mps", "peak speed [m/s]", "{:.2f}"),
    ("cruise_mps", "cruise speed [m/s]", "{:.2f}"), ("fell", "fell", "{}"),
    ("act_rate_leg", "action rate, legs", "{:.3f}"), ("act_rate_wheel", "action rate, wheels", "{:.3f}"),
    ("act_d2_leg", "action 2nd diff, legs", "{:.3f}"), ("act_d2_wheel", "action 2nd diff, wheels", "{:.3f}"),
    ("tgt_rate_leg", "leg target change [rad/step]", "{:.4f}"),
    ("tgt_rate_wheel", "wheel target change [rad/s/step]", "{:.3f}"),
    ("tau_rate_leg", "leg torque rate [Nm/s]", "{:.0f}"), ("tau_rate_wheel", "wheel torque rate [Nm/s]", "{:.0f}"),
    ("hf_leg_dq", "leg joint-vel power >8 Hz [share]", "{:.3f}"), ("hf_gyro", "body vibration >8 Hz [rad/s]", "{:.3f}"),
    ("thigh_freq_hz", "stride frequency [Hz]", "{:.2f}"), ("thigh_p2p_rad", "thigh swing p2p [rad]", "{:.3f}"),
    ("wheel_speed_rads", "wheel speed [rad/s]", "{:.1f}"),
    ("mech_cot", "cost of transport (mech) [-]", "{:.3f}"), ("energy_per_m_J", "energy per metre [J/m]", "{:.0f}"),
]


def table(results, names, run):
    lines = [f"### {run} (command {RUNS[run][0]} m/s)", "", "| metric | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for key, label, fmt in ROWS:
        vals = [results[n][run].get(key) for n in names]
        if all(v is None for v in vals):
            continue
        lines.append(f"| {label} | " + " | ".join("—" if v is None else fmt.format(v) for v in vals) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", help="name=folder (folder has final.pt + deploy.yaml)")
    ap.add_argument("--out", default=str(REPO / "analysis/lipsnet/speed_jitter"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    pols = dict(p.split("=", 1) for p in a.policies)
    pols = {k: Path(v).resolve() for k, v in pols.items()}
    out = Path(a.out)
    ensure_scene()
    if not a.analyse_only:
        jobs = [(n, f, r) for n, f in pols.items() for r in RUNS]
        with ThreadPoolExecutor(a.workers) as ex:
            for name, run, rc in ex.map(lambda j: simulate(j[0], j[1], j[2], out, a.python), jobs):
                print(f"{name:14s} {run:6s} {'ok' if rc == 0 else f'FAILED rc={rc} (see log.txt)'}", flush=True)
    results = {n: {r: analyse(f, out / n / r, r) for r in RUNS} for n, f in pols.items()}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    md = "".join(table(results, list(pols), r) + "\n" for r in RUNS)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
