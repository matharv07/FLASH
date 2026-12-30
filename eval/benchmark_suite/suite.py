"""Benchmark suite: every run the benchmark performs, derived from the submission's envelope.

Nothing here is tuned to one policy. The top-speed command is ``deploy.yaml``
``twist_command.lin_vel_x[1]``; lateral / yaw / pose sweeps span that file's ranges.

Stages (``STAGES`` order):
  stand        zero command: does the policy hold the standing pose it is handed on the day?
  top_speed    100 m flat dash with the autopilot at the max command (and margin commands)
  obstacles    every terrain corridor + push / payload at the max command, with video
  tracking     open-loop command sweeps on flat: forward, lateral, yaw-in-place, base pose
  control      yaw (pilot-size and large) and lateral commands in place and WHILE running fast
  monte_carlo  N seeded rollouts per family inside the operating envelope (push timing /
               direction / force, 10 kg payload COM, wheel friction, sensor noise, terrain seed)
  sim2real     one-factor perturbations of the robot model / actuators / sensing + a combined case
  limits       two 100 m flat dashes at fixed commands 6.0 and 6.5 m/s: per-joint torque / speed use against the motor limits
               (kept out of every verdict and count, like the command-suite clips)
  command_suite  ALWAYS the same 21 short clips with video (forward -1..8, lateral, yaw, two turns), joined into
               command_suite.mp4: what the policy does for every basic command (skipped only by --no-video)
  beyond_spec  stairs (outside the README envelope; informational)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from terrain_worlds import WORLDS as TERRAIN_WORLDS

STAGES = ("stand", "top_speed", "obstacles", "tracking", "control", "monte_carlo", "sim2real", "limits", "command_suite",
          "beyond_spec")
LIMITS_CMDS = (6.0, 6.5)       # fixed-command dashes for the motor-limit analysis (independent of deploy.yaml's top command)

PROFILES = {
    # stages, MC seeds, depth knobs
    "quick":    dict(stages=("stand", "top_speed", "obstacles", "tracking", "control", "monte_carlo", "sim2real",
                             "limits", "command_suite"),
                     seeds=5, depth=0, readme="none"),
    "standard": dict(stages=STAGES[:-1], seeds=20, depth=1, readme="default"),   # everything but beyond_spec
    "full":     dict(stages=STAGES, seeds=50, depth=2, readme="terrain"),
}

PUSH_N = 250.0          # README: lateral push 250 N for 0.1 s
PAYLOAD_KG = 10.0       # README: payload >= 10 kg on top
COM_XY, COM_Z = 0.07, 0.14


@dataclass
class RunSpec:
    rid: str                       # unique, filesystem-safe
    stage: str
    scene: str                     # scenes.py key
    cmd: tuple[float, float, float]
    duration: float
    autopilot: bool = False
    pose: tuple[float, float, float] | None = None
    seed: int | None = None
    video: bool = False
    settle: float = 0.0            # seconds discarded from the steady-state metrics
    extra: list[str] = field(default_factory=list)
    tags: dict = field(default_factory=dict)

    def key(self) -> str:
        """Content hash: a run is reused on resume only if nothing about it changed."""
        d = asdict(self)
        d.pop("video")
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def _r(v: float) -> float:
    return float(round(v, 2))


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace("+", "p").replace("-", "m").replace(".", "")


def dash_duration(v: float) -> float:
    return float(max(20.0, math.ceil(100.0 / max(v, 0.5) + 8.0)))


def terrain_duration(v: float) -> float:
    return float(max(30.0, math.ceil(100.0 / max(0.75 * v, 0.5) + 8.0)))


def world_duration(v: float) -> float:
    """Outdoor worlds are slow (mud ~2.5 m/s at a 6 m/s command): room to reach 100 m."""
    return float(max(45.0, math.ceil(100.0 / max(0.4 * v, 0.5) + 8.0)))


# The command-suite clips: the same runs as scripts/record_command_suite.py of the rudraksh branch (flat checker floor,
# wheel mu 0.4, static camera az 135 / el -10 / 2 m, HUD overlay). Fixed on purpose: every report shows the same clips.
CS_VX = tuple(range(-1, 9))
CS_LATERAL = (-0.5, 0.5)
CS_YAW = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
CS_TURNS = ((5.0, 1.5), (6.0, -1.5))     # forward vx, yaw commanded from CS_STEP_T on
CS_MOVE_S, CS_STAND_S, CS_STEP_T, CS_MU = 10.0, 3.0, 5.0, 0.4


def command_suite_specs() -> list[RunSpec]:
    cmds = [((float(x), 0.0, 0.0), None, f"forward {x:+d} m/s") for x in CS_VX]
    cmds += [((0.0, y, 0.0), None, f"lateral {y:+g} m/s") for y in CS_LATERAL]
    cmds += [((0.0, 0.0, y), None, f"yaw {y:+g} rad/s") for y in CS_YAW]
    cmds += [((x, 0.0, 0.0), (x, 0.0, y), f"forward {x:g} m/s, yaw {y:+g} rad/s from t={CS_STEP_T:g} s") for x, y in CS_TURNS]
    out = []
    for i, (cmd, step, label) in enumerate(cmds, 1):
        still = cmd == (0.0, 0.0, 0.0) and step is None
        extra = ["--wheel-mu", f"{CS_MU:g}", "--video-overlay", "--video-clip", f"{i}/{len(cmds)}", "--cam-mode", "static",
                 "--cam-azimuth", "135", "--cam-elevation", "-10", "--cam-distance", "2"]
        if step is not None:
            extra += ["--cmd-step-t", f"{CS_STEP_T:g}", "--cmd-step-vel", *[f"{c:g}" for c in step]]
        out.append(RunSpec(f"cs_{i:02d}", "command_suite", "cmdsuite", cmd, CS_STAND_S if still else CS_MOVE_S,
                           video=True, seed=0, extra=extra, tags={"label": label, "clip": i}))
    return out


def build(sub, profile: str, stages=None, seeds: int | None = None, video: bool = True) -> list[RunSpec]:
    prof = PROFILES[profile]
    stages = tuple(stages or prof["stages"])
    seeds = int(seeds if seeds is not None else prof["seeds"])
    depth = prof["depth"]
    V, vy_m, wz_m = sub.vx_max, sub.vy_max, sub.wz_max
    runs: list[RunSpec] = []

    # ---------------------------------------------------------------- stand
    if "stand" in stages:
        runs.append(RunSpec("stand_zero", "stand", "flat", (0.0, 0.0, 0.0), 10.0, settle=5.0,
                            pose=(0.0, 0.0, 0.0) if sub.pose else None,
                            tags={"label": "zero command, nominal pose"}))

    # ------------------------------------------------------------ top speed
    if "top_speed" in stages:
        fracs = (1.0,) if depth == 0 else (1.0, 0.9, 0.8)
        for f in fracs:
            v = _r(V * f)
            runs.append(RunSpec(f"dash_flat_v{_fmt(v)}", "top_speed", "flat", (v, 0.0, 0.0), dash_duration(v),
                                autopilot=True, video=video and f == 1.0, seed=0,
                                tags={"label": f"100 m flat dash @ {v:g} m/s", "frac": f, "dash": True}))

    # --------------------------------------------------------------- limits
    if "limits" in stages:
        for v in LIMITS_CMDS:
            runs.append(RunSpec(f"limits_flat_c{_fmt(v)}", "limits", "flat", (v, 0.0, 0.0), dash_duration(v),
                                autopilot=True, seed=0,
                                tags={"label": f"motor-limit dash @ {v:g} m/s", "frac": None, "dash": True, "limits": True}))

    # ------------------------------------------------------------ obstacles
    if "obstacles" in stages:
        terr = (["blocks10", "curbs", "course", "hills08", "longhills08"]
                + ([] if depth == 0 else ["blocks12", "domes10", "field", "field_rough", "hills15", "longhills15"]))
        terr += list(TERRAIN_WORLDS)
        for s in terr:
            duration = world_duration(V) if s in TERRAIN_WORLDS else terrain_duration(V)
            runs.append(RunSpec(f"obst_{s}", "obstacles", s, (V, 0.0, 0.0), duration, autopilot=True,
                                video=video, seed=0,
                                tags={"label": TERRAIN_WORLDS[s][2] if s in TERRAIN_WORLDS else s, "dash": True}))
        t_push = _r(min(10.0, 0.5 * 100.0 / V + 2.0))
        pay = ["--payload-kg", f"{PAYLOAD_KG:g}", "--payload-whole-com-shift", "0", "0", f"{COM_Z:g}"]
        specials = [
            ("push250_left", "flat", ["--push-force-n", f"{PUSH_N:g}", "--push-start-s", f"{t_push:g}",
                                      "--push-dur-s", "0.1", "--push-dir", "0", "1", "0"],
             f"{PUSH_N:g} N x 0.1 s lateral push at t={t_push:g} s"),
            ("payload10_comz", "flat", pay, f"{PAYLOAD_KG:g} kg payload, whole-robot COM +{COM_Z * 100:g} cm z"),
            ("payload10_blocks10", "blocks10", pay, f"{PAYLOAD_KG:g} kg payload (+{COM_Z * 100:g} cm z) on 10 cm blocks"),
        ]
        if depth >= 1:
            specials += [
                ("push250_right", "flat", ["--push-force-n", f"{PUSH_N:g}", "--push-start-s", f"{t_push:g}",
                                           "--push-dur-s", "0.1", "--push-dir", "0", "-1", "0"],
                 f"{PUSH_N:g} N x 0.1 s push to the right at t={t_push:g} s"),
                ("payload10_comxy", "flat", ["--payload-kg", f"{PAYLOAD_KG:g}", "--payload-whole-com-shift",
                                             f"{COM_XY:g}", f"{COM_XY:g}", f"{COM_Z:g}"],
                 f"{PAYLOAD_KG:g} kg payload, COM +{COM_XY * 100:g}/+{COM_XY * 100:g}/+{COM_Z * 100:g} cm"),
                ("payload10_loose", "flat", ["--payload-kg", f"{PAYLOAD_KG:g}", "--payload-loose", "0.03", "0.02"],
                 f"{PAYLOAD_KG:g} kg payload that can slide +-3 cm / bounce +-2 cm"),
            ]
        # full outdoor worlds (scripts/_worlds.py): what the robot sees is what the wheels feel
        specials += [
            ("world_grass", "world_grass", [], "Grassland: uneven turf, 6-15 cm grass, dirt patches"),
            ("world_desert", "world_desert", [], "Desert: dunes, ripples, loose sand, gravel patches with stones"),
            ("world_mud", "world_mud", [], "Mud: ruts, puddles, wet-to-crusted mud"),
        ] + ([] if depth == 0 else [
            ("world_grass_wet", "world_grass", ["--surface-mu-scale", "0.6"], "Grassland after rain (grip x0.6)"),
        ])
        for rid, s, extra, label in specials:
            dur = dash_duration(V) if s == "flat" else (world_duration(V) if s.startswith("world_") else
                                                         terrain_duration(V))
            runs.append(RunSpec(f"obst_{rid}", "obstacles", s, (V, 0.0, 0.0), dur, autopilot=True, video=video,
                                seed=0, extra=list(extra), tags={"label": label, "dash": True}))

    # -------------------------------------------------------- command suite
    if "command_suite" in stages and video:
        runs += command_suite_specs()

    # ------------------------------------------------------------- tracking
    if "tracking" in stages:
        lo, hi = sub.vx
        fwd = sorted({_r(v) for v in [lo, lo / 2] + list(np.linspace(0.0, hi, 7)[1:])} - {0.0})
        for v in fwd:
            runs.append(RunSpec(f"trk_vx{_fmt(v)}", "tracking", "flat", (v, 0.0, 0.0), 10.0, settle=4.0,
                                tags={"axis": "vx", "cmd": v}))
        vys = sorted({_r(sub.vy[0]), _r(sub.vy[0] / 2), _r(sub.vy[1] / 2), _r(sub.vy[1])} - {0.0})
        for v in vys:
            runs.append(RunSpec(f"trk_vy{_fmt(v)}", "tracking", "flat", (0.0, v, 0.0), 8.0, settle=3.0,
                                tags={"axis": "vy", "cmd": v}))
        fr = (0.5, 1.0) if depth == 0 else (0.25, 0.5, 1.0)
        wzs = sorted({_r(s * f * wz_m) for f in fr for s in (-1, 1)})
        for w in wzs:
            runs.append(RunSpec(f"trk_wz{_fmt(w)}", "tracking", "flat", (0.0, 0.0, w), 8.0, settle=3.0,
                                tags={"axis": "wz", "cmd": w}))
        if sub.pose:
            for i, k in enumerate(("height", "pitch", "roll")):
                if k not in sub.pose:
                    continue
                a, b = sub.pose[k]
                for v in sorted({_r(a), _r(a / 2), _r(b / 2), _r(b)} - {0.0}):
                    p = [0.0, 0.0, 0.0]
                    p[i] = v
                    runs.append(RunSpec(f"trk_{k}{_fmt(v)}", "tracking", "flat", (0.0, 0.0, 0.0), 8.0,
                                        settle=4.0, pose=tuple(p), tags={"axis": k, "cmd": v}))

    # -------------------------------------------------------------- control
    if "control" in stages:
        # 0.0 = turning / side-stepping in place, so one map covers standing still up to top speed
        fracs = (0.0, 1.0) if depth == 0 else ((0.0, 0.5, 0.75, 1.0) if depth == 1 else (0.0, 0.33, 0.5, 0.75, 1.0))
        small = (0.2,) if depth == 0 else (0.1, 0.2, 0.3)
        large = (wz_m,) if depth == 0 else (0.5 * wz_m, wz_m)
        wzs = sorted({_r(s * w) for w in small + large if w <= wz_m + 1e-9 for s in (-1, 1)})
        for f in fracs:
            v = _r(V * f)
            for w in wzs:
                runs.append(RunSpec(f"ctl_vx{_fmt(v)}_wz{_fmt(w)}", "control", "flat", (v, 0.0, w), 10.0,
                                    settle=4.0, video=video and f == 1.0 and w in (_r(0.2), _r(wz_m)),
                                    tags={"kind": "yaw", "frac": f, "cmd_vx": v, "cmd_wz": w,
                                          "pilot": abs(w) <= 0.3 + 1e-9}))
            for vy in (_r(-0.5 * vy_m), _r(0.5 * vy_m)):
                runs.append(RunSpec(f"ctl_vx{_fmt(v)}_vy{_fmt(vy)}", "control", "flat", (v, vy, 0.0), 10.0,
                                    settle=4.0, tags={"kind": "lat", "frac": f, "cmd_vx": v, "cmd_vy": vy}))

    # ---------------------------------------------------------- monte carlo
    if "monte_carlo" in stages and seeds > 0:
        fams = ["flat_spec", "blocks_spec"] + ([] if depth == 0 else ["curbs_spec", "slippery_mu"]) \
            + ([] if depth < 1 else ["outdoor_spec", "harsh_robot_spec"]) + ([] if depth < 2 else ["field_rough_spec", "course_spec"])
        for fam in fams:
            for s in range(seeds):
                runs.append(_mc_run(fam, s, V))

    # ------------------------------------------------------------- sim2real
    if "sim2real" in stages:
        perts = [
            ("nominal", []),
            ("mass_x0.9", ["--mass-scale", "0.9"]), ("mass_x1.1", ["--mass-scale", "1.1"]),
            ("inertia_x0.8", ["--inertia-scale", "0.8"]), ("inertia_x1.2", ["--inertia-scale", "1.2"]),
            ("motor_x0.9", ["--motor-strength-scale", "0.9"]), ("motor_x0.8", ["--motor-strength-scale", "0.8"]),
            ("omega_x0.9", ["--motor-speed-scale", "0.9"]), ("omega_x1.1", ["--motor-speed-scale", "1.1"]),
            ("kp_x0.8", ["--kp-scale", "0.8"]), ("kp_x1.2", ["--kp-scale", "1.2"]),
            ("kd_x0.8", ["--kd-scale", "0.8"]), ("kd_x1.2", ["--kd-scale", "1.2"]),
            ("delay_5ms", ["--sensor-delay-ms", "5"]), ("delay_10ms", ["--sensor-delay-ms", "10"]),
            ("delay_20ms", ["--sensor-delay-ms", "20"]),
            ("sensor_noise", ["--sensor-noise"]),
            ("overrun_25pct", ["--policy-overrun-prob", "0.25", "--policy-overrun-extra-ms", "5"]),
            ("mu_0.3", ["--wheel-mu", "0.3"]), ("mu_0.5", ["--wheel-mu", "0.5"]), ("mu_1.2", ["--wheel-mu", "1.2"]),
            ("harsh_actuators", ["--kp-scale", "0.8", "--kd-scale", "1.2", "--motor-strength-scale", "0.85",
                                 "--sensor-delay-ms", "15", "--policy-overrun-prob", "0.2",
                                 "--policy-overrun-extra-ms", "5"]),
            ("degraded_combo", ["--motor-strength-scale", "0.9", "--mass-scale", "1.1", "--sensor-delay-ms", "10",
                                "--sensor-noise", "--policy-overrun-prob", "0.1", "--wheel-mu", "0.6"]),
        ]
        if depth == 0:
            keep = {"nominal", "mass_x1.1", "motor_x0.9", "omega_x0.9", "delay_10ms", "sensor_noise", "mu_0.5", "harsh_actuators", "degraded_combo"}
            perts = [p for p in perts if p[0] in keep]
        scn = ["flat"] + ([] if depth == 0 else ["blocks10"]) + ([] if depth < 2 else ["curbs"])
        for s in scn:
            for name, extra in perts:
                dur = dash_duration(V) if s == "flat" else terrain_duration(V)
                runs.append(RunSpec(f"s2r_{s}_{name}", "sim2real", s, (V, 0.0, 0.0), dur, autopilot=True, seed=0,
                                    extra=list(extra), tags={"perturb": name, "scene": s, "dash": True}))

    # ---------------------------------------------------------- beyond spec
    if "beyond_spec" in stages:
        for h in ("05", "08"):
            for v in (1.0, V):
                runs.append(RunSpec(f"bey_stairs_h{h}_v{_fmt(v)}", "beyond_spec", f"stairs_h{h}", (_r(v), 0.0, 0.0),
                                    30.0, autopilot=True, video=video, seed=0,
                                    tags={"label": f"continuous stairs {int(h)} cm @ {v:g} m/s", "dash": True}))
    return runs


def _mc_run(fam: str, s: int, V: float) -> RunSpec:
    """One Monte-Carlo sample inside the README operating envelope. Every random draw is
    a pure function of (family, seed), so any sample can be replayed exactly."""
    rng = np.random.default_rng(int(hashlib.sha1(f"{fam}:{s}".encode()).hexdigest()[:8], 16))
    scene = {"flat_spec": "flat", "slippery_mu": "flat", "blocks_spec": f"blocks10_s{s}",
             "curbs_spec": "curbs", "field_rough_spec": "field_rough", "course_spec": "course",
             "outdoor_spec": f"world_{('grass', 'desert', 'mud')[s % 3]}_s{s}",
             "harsh_robot_spec": (f"blocks10_s{s}", "curbs", "course")[s % 3]}[fam]
    dur = dash_duration(V) if scene == "flat" else (world_duration(V) if scene.startswith("world_")
                                                     else terrain_duration(V))
    ang = rng.uniform(0, 2 * np.pi)
    force = rng.uniform(150.0, PUSH_N)
    t_push = rng.uniform(3.0, min(15.0, dur - 3.0))
    extra = ["--push-force-n", f"{force:.1f}", "--push-start-s", f"{t_push:.2f}", "--push-dur-s", "0.1",
             "--push-dir", f"{np.cos(ang):.4f}", f"{np.sin(ang):.4f}", "0"]
    params = {"push_N": round(force, 1), "push_deg": round(float(np.degrees(ang)), 1), "push_t": round(t_push, 2)}
    if rng.uniform() < 0.8:
        com = (rng.uniform(-COM_XY, COM_XY), rng.uniform(-COM_XY, COM_XY), rng.uniform(0.0, COM_Z))
        extra += ["--payload-kg", f"{PAYLOAD_KG:g}", "--payload-whole-com-shift"] + [f"{c:.4f}" for c in com]
        params["payload_com_cm"] = [round(100 * c, 1) for c in com]
    else:
        params["payload_com_cm"] = None
    if fam == "outdoor_spec":   # a fresh world per seed (terrain, stones, puddles) + a wet / dry day
        ms = rng.uniform(0.6, 1.1)
        extra += ["--surface-mu-scale", f"{ms:.3f}"]
        params["world"], params["grip_x"] = scene, round(float(ms), 2)
        params["mu"] = f"surface map x{ms:.2f}"
    elif fam == "slippery_mu":
        extra += ["--wheel-mu-random", "0.2", "1.3", "--mu-seed", str(s)]
        params["mu"] = "random 0.2-1.3, re-drawn per wheel"
    else:
        mus = rng.uniform(0.5, 1.2, size=4)
        extra += ["--wheel-mu"] + [f"{m:.3f}" for m in mus]
        params["mu"] = [round(float(m), 2) for m in mus]
    if fam == "harsh_robot_spec":   # several actuator / sensing errors at once, on rough ground
        kp, kd, ms = rng.uniform(0.75, 1.25), rng.uniform(0.75, 1.25), rng.uniform(0.8, 1.0)
        dl, mass, ov = rng.uniform(0.0, 20.0), rng.uniform(0.9, 1.1), rng.uniform(0.0, 0.2)
        om = np.random.default_rng(int(hashlib.sha1(f"{fam}:{s}:omega".encode()).hexdigest()[:8], 16)).uniform(0.9, 1.1)
        extra += ["--kp-scale", f"{kp:.3f}", "--kd-scale", f"{kd:.3f}", "--motor-strength-scale", f"{ms:.3f}",
                  "--sensor-delay-ms", f"{dl:.1f}", "--mass-scale", f"{mass:.3f}",
                  "--policy-overrun-prob", f"{ov:.3f}", "--policy-overrun-extra-ms", "5",
                  "--motor-speed-scale", f"{om:.3f}"]
        params.update(kp_x=round(kp, 2), kd_x=round(kd, 2), motor_x=round(ms, 2), delay_ms=round(dl, 1),
                      mass_x=round(mass, 2), overrun=round(ov, 2), omega_x=round(om, 2))
    yaw = rng.uniform(-0.1, 0.1)
    extra += ["--spawn-yaw", f"{yaw:.4f}", "--sensor-noise"]
    params["spawn_yaw_rad"] = round(float(yaw), 3)
    return RunSpec(f"mc_{fam}_s{s:03d}", "monte_carlo", scene, (V, 0.0, 0.0), dur, autopilot=True, seed=s,
                   extra=extra, tags={"family": fam, "seed": s, "params": params, "dash": True})
