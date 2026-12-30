"""Plain-language definitions used by the report (and mirrored in benchmark/README.md).

One place for: what every stage tests, what every table column means, what every
perturbation physically changes, and how every verdict is decided.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- columns
# key -> (header shown in tables, meaning, which direction is better)
COLUMNS = {
    "scenario":      ("Scenario", "What was run: terrain / disturbance and the command.", ""),
    "result":        ("Result", "finished = crossed 100 m without falling. FELL @ t = the body tipped past 57° "
                      "(roll or pitch) for 0.2 s at time t. STALLED = still upright but moved < 1 m in the last "
                      "5 s. did not reach 100 m = upright and moving but too slow to get there in the time given.",
                      "finished"),
    "peak":          ("Peak speed [m/s]", "Highest forward speed of the body at any instant.", "higher"),
    "best1":         ("Best 1 s [m/s]", "Highest forward speed averaged over any 1-second window (ignores "
                      "momentary spikes).", "higher"),
    "cruise":        ("Cruise [m/s]", "Average forward speed between the 20 m and 100 m marks, i.e. after "
                      "the acceleration phase.", "higher"),
    "t100":          ("100 m time [s]", "Time from the standing start until the body crosses the 100 m line "
                      "(includes acceleration). – = never got there.", "lower"),
    "t90":           ("Time to 90 % [s]", "Time from the standing start until forward speed first reaches 90 % "
                      "of the command (acceleration).", "lower"),
    "cot":           ("CoT", "Mechanical cost of transport = mechanical energy the motors delivered ÷ "
                      "(robot weight × distance). Dimensionless; 0.66 means the motors spent 0.66 J per newton of "
                      "weight per metre. Measures efficiency.", "lower"),
    "leg_ar":        ("Leg jitter (action rate)", "How much the policy's 12 leg commands change from one 20 ms "
                      "control step to the next: mean of the squared step-to-step change, summed over legs. "
                      "This is what the network outputs; high = twitchy commands.", "lower"),
    "wheel_ar":      ("Wheel jitter (action rate)", "Same as leg jitter, for the 4 wheel commands.", "lower"),
    "leg_as":        ("Leg action roughness", "Mean squared second difference of the leg commands "
                      "(a_t − 2a_{t−1} + a_{t−2}): how abruptly the commands change direction.", "lower"),
    "dtau":          ("Leg torque slew p99 [N·m/s]", "How fast the leg motor torque changes, 99th percentile over "
                      "the run, averaged over the 12 leg joints. This is what the motors and gearboxes actually "
                      "feel — the hardware-relevant jitter number (an action filter can lower 'action rate' "
                      "without lowering this).", "lower"),
    "tau_hi":        ("Leg torque 3–25 Hz [N·m]", "RMS of leg torque in the 3–25 Hz band, averaged over the legs: "
                      "the stride rhythm's harmonics plus vibration. Lower = less shaking.", "lower"),
    "max_y":         ("Max sideways [m]", "Largest distance the body strayed from the straight 100 m line, even "
                      "with the pilot steering it back. Large after a push = slow push recovery.", "lower"),
    "wheel_sat":     ("Wheel at torque limit", "Share of the run the most-loaded wheel motor spent pinned on its "
                      "torque–speed limit. Near 100 % = no headroom left for disturbances.", "lower"),
    "selfcol":       ("Self-collision", "Share of control steps (after the first seconds) in which two parts of the robot touched each "
                      "other (e.g. wheel on wheel). Scored as a failure criterion by the organisers.", "0 %"),
    "video":         ("Video", "▶ = a video of this run is in the Videos section and in runs/<id>/video.mp4.", ""),
    # tracking
    "axis":          ("Command", "Which command was swept: forward speed, sideways speed, turn rate in place, "
                      "body height (offset from normal standing height), body pitch, body roll.", ""),
    "cmd":           ("Commanded", "The value sent to the policy (m/s, rad/s, m or rad).", ""),
    "achieved":      ("Achieved", "Average measured value once settled (the first 3–4 s are discarded).", ""),
    "ratio":         ("% of command", "Achieved ÷ commanded. 100 % = perfect; 50 % = does half of what was "
                      "asked; 200 % = does twice as much.", "≈100 %"),
    "rms":           ("RMS error", "Root-mean-square difference between command and measurement after settling "
                      "(includes oscillation around the mean).", "lower"),
    "drift":         ("Heading drift [°]", "How much the robot's heading changed over the run while being told "
                      "to go straight with NO pilot correcting it (the policy is blind, so it cannot know its "
                      "heading; the pilot has to fix this on the day).", "≈0"),
    # control at speed
    "cmd_vx":        ("Forward cmd [m/s]", "Forward speed commanded during the turn / strafe.", ""),
    "turn":          ("Turn / strafe cmd", "Turn-rate (wz, rad/s; + = left) or sideways-speed (vy, m/s; + = "
                      "left) command sent together with the forward command. (pilot) = |wz| ≤ 0.3 rad/s, the "
                      "size of heading correction a remote pilot makes during the dash.", ""),
    "vx_ach":        ("Forward achieved [m/s]", "Average forward speed while turning / strafing.", "higher"),
    "vx_kept":       ("Forward speed kept", "Forward achieved ÷ forward commanded. Shows how much speed the "
                      "policy gives up to turn.", "≈100 %"),
    "lat_acc":       ("Sideways accel asked [m/s²]", "|forward speed × turn rate| = the centripetal acceleration "
                      "the command requires. Rubber on grass grips roughly 5–9 m/s²; beyond that slowing down is "
                      "physically necessary, below it the speed loss is the policy's choice.", ""),
    # monte carlo
    "family":        ("Family", "Which randomised scenario family (see the family table).", ""),
    "falls":         ("Falls", "Number of seeds that fell / number of seeds run.", "0"),
    "fall_rate":     ("Fall rate", "Falls ÷ seeds.", "0 %"),
    "ci":            ("95 % range", "Wilson 95 % confidence interval for the true fall rate. With 0/20 falls "
                      "the true rate could still be up to 16 %; more seeds narrow this.", "low"),
    "stalls":        ("Stalls", "Seeds that stayed upright but stopped making progress.", "0"),
    "t100_dist":     ("100 m time: median [10th–90th pct]", "Spread of 100 m times over the seeds that finished.",
                      "lower"),
    # sim2real
    "perturb":       ("Change applied", "What was altered on the simulated robot (see the perturbation table).", ""),
    "d_t100":        ("Δ 100 m vs normal", "Change in 100 m time compared with the unchanged robot on the same "
                      "terrain. +5 % = 5 % slower.", "≈0"),
    "roll_max":      ("Max roll [°]", "Largest sideways body tilt during the run (fall threshold 57°).", "lower"),
    "pitch_max":     ("Max pitch [°]", "Largest nose-up/down body tilt during the run (fall threshold 57°).",
                      "lower"),
}

# --------------------------------------------------------------------------- perturbations
# id -> (plain label, what was changed in the simulation, why it matters on the real robot)
PERTURBATIONS = {
    "nominal":        ("Unchanged robot", "Nothing — the reference every other row is compared with.", ""),
    "mass_x0.9":      ("Robot 10 % lighter", "Every robot link's mass × 0.9.", "The organisers warn masses will "
                       "be re-characterised; real parts never match CAD exactly."),
    "mass_x1.1":      ("Robot 10 % heavier", "Every robot link's mass × 1.1 (≈ +2.3 kg).", "Extra cabling, "
                       "battery, mounts; also a mis-measured model."),
    "inertia_x0.8":   ("Inertia −20 %", "Every link's rotational inertia × 0.8.", "Inertias are estimated, not "
                       "measured; errors change how fast legs swing and the body rotates."),
    "inertia_x1.2":   ("Inertia +20 %", "Every link's rotational inertia × 1.2.", "As above."),
    "motor_x0.9":     ("Motors 10 % weaker", "Every motor's whole torque–speed curve (stall torque and "
                       "continuous limit) × 0.9.", "Real motors vary unit to unit, heat up, and sag with battery "
                       "voltage. The policy already runs on the motor limit at top speed."),
    "motor_x0.8":     ("Motors 20 % weaker", "Torque–speed curve × 0.8.", "A hot motor or a low battery."),
    "kp_x0.8":        ("Joint stiffness −20 %", "Every PD position gain (kp) × 0.8.", "The real motor drivers' "
                       "gains are not exactly the simulated ones; softer joints sag and lag."),
    "kp_x1.2":        ("Joint stiffness +20 %", "Every PD position gain (kp) × 1.2.", "Stiffer joints react "
                       "faster but transmit more shock."),
    "kd_x0.8":        ("Joint damping −20 %", "Every PD damping gain (kd) × 0.8.", "Less damping = more "
                       "oscillation."),
    "kd_x1.2":        ("Joint damping +20 %", "Every PD damping gain (kd) × 1.2.", "More damping = slower "
                       "response; wheels also use kd as their speed-tracking gain."),
    "delay_5ms":      ("Sensor delay 5 ms", "The policy sees joint angles, joint speeds and IMU readings 5 ms "
                       "late.", "Bus / driver latency on real hardware."),
    "delay_10ms":     ("Sensor delay 10 ms", "Readings 10 ms late (half a control step).", "As above, worse."),
    "delay_20ms":     ("Sensor delay 20 ms", "Readings a full 20 ms control step late.", "A slow bus or a "
                       "missed IMU packet."),
    "sensor_noise":   ("Sensor noise", "Random noise on every reading: joint angle ±0.01 rad, joint speed "
                       "±0.5 rad/s, gyro σ 0.02 rad/s, gravity direction σ 0.015.", "Real encoders and IMUs "
                       "are noisy."),
    "overrun_25pct":  ("Computer overruns", "In 25 % of control steps the new command arrives 5 ms late (the "
                       "old command is held meanwhile).", "The onboard computer occasionally misses its "
                       "20 ms deadline."),
    "mu_0.3":         ("Very slippery (μ 0.3)", "Wheel–ground friction coefficient 0.3 on all wheels.",
                       "Wet grass / dust. The README says surface friction cannot be assumed."),
    "mu_0.5":         ("Slippery (μ 0.5)", "Friction 0.5 on all wheels.", "Damp or loose ground."),
    "mu_1.2":         ("High grip (μ 1.2)", "Friction 1.2 on all wheels.", "Rubber on dry rough ground."),
    "omega_x0.9": ("Motors 10 % slower (omega cap)", "Every motor's no-load speed x0.9: it tops out 10 % slower "
                   "(e.g. lower battery voltage).", "Battery sag or a different motor driver."),
    "omega_x1.1": ("Motors 10 % faster (omega cap)", "Every motor's no-load speed x1.1.", "A fresh battery or a "
                   "different driver."),
    "harsh_actuators": ("Harsh actuators", "At once: leg stiffness x0.8, damping x1.2, motors 15 % weaker, "
                        "sensors 15 ms late, 20 % computer overruns.", "Different motor drivers / tuning than the "
                        "simulator assumes."),
    "degraded_combo": ("Everything a bit worse", "At once: motors 10 % weaker, robot 10 % heavier, sensors "
                       "10 ms late, sensor noise, 10 % computer overruns, friction μ 0.6.", "A realistic bad day: "
                       "small errors stack."),
}

# --------------------------------------------------------------------------- Monte-Carlo families
MC_FAMILIES = {
    "flat_spec":        ("Flat ground", "flat field"),
    "blocks_spec":      ("10 cm blocks", "a NEW random 4–10 cm sharp-block field for every seed"),
    "curbs_spec":       ("Curb ladder", "full-width curbs 4–6–8–10–12 cm, repeated"),
    "slippery_mu":      ("Slippery, changing grip", "flat; each wheel's friction re-drawn between 0.2 and 1.3 "
                         "every few seconds (patches of mud / dry ground)"),
    "field_rough_spec": ("Worn football pitch", "undulating field with 3–5 cm ruts and clumps"),
    "outdoor_spec":     ("Outdoor worlds", "a freshly generated grassland / desert world per seed "
                         "(terrain, stones), surface grip scaled x0.6–1.1 (wet / dry day)"),
    "outdoor_mud":      ("Mud worlds (stress, not scored)", "a freshly generated mud world per seed (ruts, "
                         "puddles, wet-to-crusted mud), grip x0.6–1.1; beyond the spec, shown but not counted"),
    "harsh_robot_spec": ("Harsh robot", "blocks / curbs / mixed course with several robot errors drawn at once: "
                         "PD gains x0.75–1.25, motors x0.8–1.0, motor speed cap x0.9–1.1, sensor delay 0–20 ms, "
                         "mass x0.9–1.1, late policy steps 0–20 %"),
    "course_spec":      ("Mixed course", "domes → blocks → curbs, repeated"),
}
MC_DRAW = ("Every seed is one run at the top-speed command with the pilot steering, and draws at random: "
           "a 150–250 N shove lasting 0.1 s, in any horizontal direction, at a random moment between 3 s and "
           "15 s; with 80 % probability a 10 kg payload placed so the whole robot's centre of mass moves by up "
           "to ±7 cm forward/back and sideways and 0–14 cm up (the README's payload spec); each wheel's friction "
           "between 0.5 and 1.2; sensor noise; and a starting heading off by up to ±6°. The draws are a fixed "
           "function of the seed, so any run can be replayed exactly.")

# --------------------------------------------------------------------------- stages
# id -> (title, what it tests, how it is run, how to read it)
STAGES = {
    "verdict": ("Verdict",
                "One line per area. PASS = no problem found; WARN = works but has a weakness worth fixing; "
                "FAIL = a fall, a crash or a broken contract — something that would cost a run on the day; "
                "INFO = outside the official operating envelope, for information.", "", ""),
    "top_speed": ("Top speed — 100 m dash on flat",
                  "How fast the robot covers 100 m from a standing start, how quickly it accelerates, how "
                  "efficiently and how smoothly it runs.",
                  "Flat ground, the top-speed command from deploy.yaml (lin_vel_x max), a simulated pilot "
                  "(autopilot) that only steers to keep the robot on the line — exactly like the real dash. "
                  "Repeated at 90 % and 80 % of the top command to show what leaving a safety margin costs.",
                  "The chart shows forward speed over time; the dashed line is the command. The table's "
                  "100 m time is the number the dash is scored on."),
    "obstacles": ("Obstacles, pushes and payload at top speed",
                  "Whether the policy survives everything in the README's operating envelope — sharp obstacles "
                  "up to 10–12 cm, uneven ground, a 250 N shove, a 10 kg payload — while running flat out.",
                  "Each scenario is a 110 m corridor (3 m flat start, then the terrain) driven at the top-speed "
                  "command with the pilot steering. One fixed run each, with video.",
                  "One small chart per scenario: forward speed over time. Dips are obstacle hits; a red ✖ marks "
                  "a fall. The table's 100 m time is the time over that terrain."),
    "tracking": ("Does it do what it is told? (command tracking, flat)",
                 "Whether each command produces the motion asked for, across the whole range in deploy.yaml — "
                 "not just at the policy's favourite operating point.",
                 "Flat ground, NO pilot: one fixed command per run for 8–10 s; the first 3–4 s (acceleration) are "
                 "discarded and the rest averaged. Commands: forward speeds from the slowest reverse to the top "
                 "speed, sideways speeds, turning on the spot, and the body-pose commands (height, pitch, roll).",
                 "Each panel plots achieved (vertical) against commanded (horizontal); points on the dashed "
                 "diagonal are perfect, points below it under-deliver."),
    "control": ("Steering and strafing — in place and while running fast",
                "Yaw control at speed is scored. This shows how accurately the robot turns and side-steps, from "
                "standing still up to top speed, and how much forward speed it sacrifices to do so.",
                "Flat ground, no pilot: a forward command of 0 (turning / side-stepping in place), 50 %, 75 % and "
                "100 % of top speed, combined with a turn-rate command (small ±0.1–0.3 rad/s pilot-style "
                "corrections up to the full range) or a sideways command (±half the range). 10 s each, first 4 s "
                "discarded.",
                "Left heat-map: turn rate achieved ÷ commanded (grey ≈ exact, blue = turns less than asked, "
                "red = turns more). Right heat-map: share of the forward command kept while turning (n/a in "
                "place, where nothing is commanded forward). Rows = turn command, columns = forward command; "
                "the first column is turning on the spot."),
    "joint_limits": ("Joint limits",
                     "Whether the policy runs the leg joints into the ends of their ranges (the model's joint limits). In the "
                     "simulator a limit is soft; on the real robot it is a hard mechanical stop, and hitting it can damage "
                     "the actuator.",
                     "Every scored run of the other sections; no extra rollouts. Counted over runs that did not fall (a falling "
                     "robot bends its joints anywhere). Wheels have no range and are not counted.",
                     "A hit is a joint arriving within 0.01 rad of an end, or past it, after having been clear of it. A hard "
                     "hit arrives faster than 3 rad/s. 'Past a limit' means more than 0.01 rad beyond the end."),
    "monte_carlo": ("Robustness: many randomised runs",
                    "How LIKELY the policy is to fall. One lucky run proves little and the real run allows "
                    "no falls, so the same scenario is repeated many times with random disturbances inside "
                    "the official operating envelope and the falls are counted.",
                    MC_DRAW,
                    "Left: fall rate per family with its 95 % range (the true rate is very likely inside "
                    "the whisker). Right: 100 m time of every seed that finished (dots) and the median (bar). "
                    "Failed seeds are listed below with what they drew, and replayed on video."),
    "sim2real": ("Robustness to the real robot being different (sim-to-real)",
                 "The real robot will not match the simulation exactly: masses, motor strength, controller "
                 "gains, sensor delay and noise, computer timing and ground friction all differ. This changes "
                 "ONE of those things at a time (plus one combined 'bad day') and checks whether the policy "
                 "still runs, and how much slower it gets.",
                 "Each row of the perturbation table below is one run of the 100 m dash at the top-speed "
                 "command with the pilot steering, on flat ground and on 10 cm blocks, with exactly that one "
                 "change applied.",
                 "Each bar is the change in 100 m time compared with the unchanged robot on the same terrain "
                 "(right = slower, left = faster). A red ✖ means that change made the robot fall. Small bars "
                 "everywhere = a policy that does not depend on the simulation being exact. Caution: on the blocks "
                 "terrain a single run's time also varies by several percent purely by chance (which blocks the "
                 "wheels happen to hit — compare the spread of the randomised blocks runs), so only falls and "
                 "large changes are meaningful there; on flat ground small differences are real."),
    "beyond_spec": ("Beyond the operating envelope (informational)",
                    "Situations the README does not require — continuous staircases — to show where the "
                    "policy's limits are.", "Ascending stairs of 5 cm and 8 cm rise (20 cm tread), at 1 m/s and at "
                    "the top-speed command, with the pilot steering.", "Same columns as the obstacle table."),
    "collisions": ("Self-collision analysis",
                   "Whether, where, when and how hard two parts of the robot touch each other (wheel on wheel, "
                   "thigh on trunk, calf on hip ...). On the real robot a leg-on-leg contact can damage it and "
                   "most teams' runs were lost to it, so this section is part of every report.",
                   "Every rollout of every stage records all robot-on-robot contacts from the first instant "
                   "up to the fall (or the end of the run); the first-contact state comes from the 50 Hz trace. "
                   "Mud-world stress runs are listed separately and not counted.",
                   "0 contacts is the goal. If contacts only appear on rough terrain, the policy learned its "
                   "leg motions without ever being hurt by touching itself there; if they appear in pure "
                   "turning, it is a gait problem. Short touches under 10 ms with small force are brushes; "
                   "hundreds of newtons are real impacts."),
    "readme": ("The organisers' own sanity check",
               "The exact script the organisers run to decide a submission is eligible "
               "(scripts/eval_hs_dhav1w.sh, unmodified).",
               "41 fixed commands on flat: forward −2…3 m/s, sideways, turning, and body-pose sweeps; "
               "8 s each. In the full profile also a terrain pass (bumps and stairs at ≤ 2 m/s).",
               "Any fall in the flat battery means the organisers may refuse to score the submission."),
}

VERDICT_RULES = [
    ("Contract", "FAIL if final.pt is not TorchScript, rejects the deploy.yaml input width, does not output 16 "
     "numbers, or is non-deterministic / stateful. WARN if one control step takes > 5 ms on one CPU core."),
    ("Standing pose", "WARN if, standing at zero command, any leg joint sits > 0.10 rad (≈6°) from the default "
     "pose or the body is > 3 cm off the nominal height. The robot is handed over in the default pose and "
     "starts the dash from it."),
    ("Top speed", "FAIL on a fall; WARN if the robot does not reach 100 m."),
    ("Obstacles", "FAIL if any scenario falls; WARN if any stalls."),
    ("Command tracking", "WARN if any command lands outside 80–120 % of what was asked; FAIL on a fall."),
    ("Steering at speed", "WARN if pilot-size turns (≤ 0.3 rad/s) at top speed land outside 70–130 %, or "
     "if they cost more than 20 % of forward speed; FAIL on a fall."),
    ("Self-collision", "FAIL if two parts of the robot touch in any scored run (from the start of the run up to "
     "the fall). Mud stress runs are not counted. The analysis section shows where, when and how hard."),
    ("Joint limits", "FAIL if a leg joint goes more than 0.01 rad past an end of its range, or arrives at one faster than "
     "3 rad/s, in any run that did not fall; WARN if a joint only touches an end gently."),
    ("Monte-Carlo", "FAIL on any fall (one fall zeroes a real run)."),
    ("Sim-to-real", "WARN if any single change or the combined case makes the robot fall or stall; FAIL if "
     "the unchanged robot falls."),
    ("Organisers' check", "FAIL on a fall in their flat battery; WARN on a fall in their optional terrain pass."),
]


def scenario_label(rid: str, fallback: str) -> str:
    """Human label for an obstacle-stage run id."""
    return {
        "obst_blocks10": "Sharp blocks 4–10 cm", "obst_blocks12": "Sharp blocks 4–12 cm",
        "obst_curbs": "Curb ladder 4–12 cm (up and down)", "obst_domes10": "Rounded bumps up to 10 cm",
        "obst_field": "Football field (gentle undulation)", "obst_field_rough": "Worn pitch (3–5 cm ruts)",
        "obst_course": "Mixed course: bumps → blocks → curbs",
        "obst_hills08": "Hills 8° (up and down)", "obst_hills15": "Hills 15° (up and down)",
        "obst_longhills08": "Long hill 8° (30 m ramps)", "obst_longhills15": "Long hill 15° (30 m ramps)",
        "obst_world_grass": "Grassland world", "obst_world_desert": "Desert world", "obst_world_mud": "Mud world (stress, not scored)",
        "obst_world_grass_wet": "Grassland after rain",
    }.get(rid, fallback)


def describe_draw(params: dict | None) -> str:
    """Monte-Carlo draw -> one readable sentence."""
    if not params:
        return ""
    ang = params.get("push_deg", 0.0) % 360
    dirs = ["forward", "forward-left", "left", "back-left", "backward", "back-right", "right", "forward-right"]
    d = dirs[int(((ang + 22.5) % 360) // 45)]
    s = f"{params.get('push_N', 0):.0f} N shove toward {d} at {params.get('push_t', 0):.1f} s"
    com = params.get("payload_com_cm")
    if com:
        s += (f"; 10 kg payload, centre of mass shifted {com[0]:+.1f} cm forward, {com[1]:+.1f} cm left, "
              f"{com[2]:+.1f} cm up")
    else:
        s += "; no payload"
    mu = params.get("mu")
    if isinstance(mu, list):
        s += f"; wheel friction {min(mu):.2f}–{max(mu):.2f}"
    elif mu:
        s += f"; wheel friction {mu}"
    return s
