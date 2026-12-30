"""Model loading for the sim2sim eval drivers.

Shared by scripts/sim2sim_mujoco.py (legged dhav1) and
scripts/sim2sim_mujoco_dhav1w.py (wheeled dhav1w) so the two stay in step.
"""

from __future__ import annotations

import math

import mujoco

PAYLOAD_BODY = "eval_payload"
# Roughly a 20 x 16 x 10 cm crate. Only the mass and its height matter to the
# dynamics: the geom never collides with anything.
PAYLOAD_HALF_SIZE = (0.10, 0.08, 0.05)


def payload_pos_for_whole_com_shift(path: str, payload_kg: float, shift_xyz) -> list[float]:
    """Base-frame payload position that moves the WHOLE-robot COM by ``shift_xyz``.

    The spec's "COM +-7 cm in x/y, +14 cm in z" read as a whole-robot shift (as the
    training DR ``pseudo_inertia_whole_com`` does). With robot mass M and robot COM c
    (base frame, 'stand' keyframe), a point mass m at p gives a shift m (p - c)/(M + m),
    so p = c + shift (M + m)/m. For DHAV-1W (M = 22.9 kg, c = (-0.033, 0, -0.083)) and
    10 kg, +7 cm needs the payload 23 cm off-centre and +14 cm z needs 46 cm above c.
    """
    import numpy as np
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    b = m.body("base").id
    rot = d.xmat[b].reshape(3, 3)
    c = rot.T @ (d.subtree_com[b] - d.xpos[b])
    big_m = float(m.body_subtreemass[b])
    return [float(v) for v in c + np.asarray(shift_xyz, dtype=float) * (big_m + payload_kg) / payload_kg]


def load_model(path: str, payload_kg: float = 0.0,
               payload_com_z: float = 0.10, payload_com_xy=(0.0, 0.0),
               payload_whole_com_shift=None, payload_loose=None,
               payload_loose_k=(1500.0, 6000.0), payload_loose_zeta=0.15) -> mujoco.MjModel:
    """Compile ``path``, optionally carrying a payload rigidly on the base.

    The payload is a rigid CHILD BODY of ``base``, not a free body held by a
    weld constraint -- which is what the legacy scene_*_payload.xml files do.
    A free body adds 7 qpos / 6 qvel to the model and shifts the joint indices
    the policy's observation contract is built on; a child body leaves nq, nv
    and nu untouched and puts the mass exactly where it was asked for.

    ``payload_com_z`` is measured in the base body frame, so +0.10 m is 10 cm
    above the base origin -- matching the training-time payload band, whose
    COM offset t3 runs to +0.10 m (PAYLOAD_T3_RANGE in dhav1w/env_cfgs.py).
    """
    if not payload_kg:
        return mujoco.MjModel.from_xml_path(path)
    if payload_whole_com_shift is not None:
        pos = payload_pos_for_whole_com_shift(path, float(payload_kg), payload_whole_com_shift)
    else:
        pos = [float(payload_com_xy[0]), float(payload_com_xy[1]), float(payload_com_z)]
    print(f"[payload] {payload_kg:g} kg at base-frame ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}) m"
          + (f" -> whole-robot COM shift {tuple(payload_whole_com_shift)}" if payload_whole_com_shift is not None else ""))
    spec = mujoco.MjSpec.from_file(path)
    base = spec.body("base")
    if base is None:
        raise RuntimeError(f"{path}: no body named 'base' to mount a payload on")
    body = base.add_body(name=PAYLOAD_BODY, pos=pos)
    if payload_loose is not None:
        # NON-RIGID load: three slide joints (base-frame x, y, z) with spring-damper
        # and hard end stops, so it lags, swings and bangs. The z spring is
        # pre-loaded (springref = m g / k) so the load rests at its mount, not on the
        # bottom stop. Joints are looked up by name everywhere, so the extra DOFs (they
        # come after the legs in qpos) do not touch the policy's joint indexing.
        max_xy, max_z = float(payload_loose[0]), float(payload_loose[1])
        k_xy, k_z = float(payload_loose_k[0]), float(payload_loose_k[1])
        for ax, axis, rng, k in (("x", [1, 0, 0], max_xy, k_xy), ("y", [0, 1, 0], max_xy, k_xy),
                                 ("z", [0, 0, 1], max_z, k_z)):
            c = 2.0 * float(payload_loose_zeta) * math.sqrt(max(k, 1e-9) * float(payload_kg))
            jnt = body.add_joint(name=f"{PAYLOAD_BODY}_slide_{ax}", type=mujoco.mjtJoint.mjJNT_SLIDE,
                                 axis=axis, range=[-rng, rng], stiffness=k, damping=c)
            jnt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            if ax == "z" and k > 0:
                jnt.springref = float(payload_kg) * 9.81 / k
        print(f"[payload] LOOSE: travel +-{max_xy:.3f} m xy / +-{max_z:.3f} m z, k_xy={k_xy:g} k_z={k_z:g} N/m, "
              f"zeta={payload_loose_zeta:g}")
    geom = body.add_geom(name=f"{PAYLOAD_BODY}_geom",
                         type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=list(PAYLOAD_HALF_SIZE),
                         contype=0, conaffinity=0,
                         rgba=[0.9, 0.4, 0.1, 1.0])
    geom.mass = float(payload_kg)
    if payload_loose is not None:
        for key in spec.keys:  # keyframes must cover the 3 new slide DOFs
            if len(key.qpos):
                key.qpos = list(key.qpos) + [0.0, 0.0, 0.0]
            if len(key.qvel):
                key.qvel = list(key.qvel) + [0.0, 0.0, 0.0]
    return spec.compile()


def set_spawn_yaw(model: mujoco.MjModel, data: mujoco.MjData,
                  yaw_rad: float, joint_name: str = "floating_base") -> None:
    """Rotate the base about world z by ``yaw_rad`` at spawn.

    Needed by the descent rows: a scenario that walks DOWN a staircase spawns
    on the top landing facing -x, which is a spawn attribute, not a command.
    """
    if not yaw_rad:
        return
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise RuntimeError(f"no free joint named {joint_name!r}")
    adr = model.jnt_qposadr[jid]
    half = 0.5 * float(yaw_rad)
    data.qpos[adr + 3] = math.cos(half)
    data.qpos[adr + 4] = 0.0
    data.qpos[adr + 5] = 0.0
    data.qpos[adr + 6] = math.sin(half)


def add_scene_args(parser) -> None:
    """Register the payload / spawn-yaw flags on a driver's ArgumentParser."""
    parser.add_argument("--payload-kg", type=float, default=0.0,
                        help="Rigidly mount this much extra mass (kg) on the "
                             "base before compiling. 0 disables.")
    parser.add_argument("--payload-com-z", type=float, default=0.10,
                        help="Payload centre-of-mass height above the base "
                             "origin (m), in the base frame. Default 0.10 m, "
                             "the top of the training payload band.")
    parser.add_argument("--payload-com-xy", type=float, nargs=2, default=[0.0, 0.0],
                        metavar=("X", "Y"),
                        help="Payload position x, y in the base frame (m); z is --payload-com-z.")
    parser.add_argument("--payload-whole-com-shift", type=float, nargs=3, default=None,
                        metavar=("DX", "DY", "DZ"),
                        help="Place the payload so the WHOLE-robot COM moves by (DX, DY, DZ) m "
                             "(base frame, stand pose). Spec corners: +-0.07 x/y, +0.14 z. "
                             "Overrides --payload-com-xy/--payload-com-z.")
    parser.add_argument("--payload-loose", type=float, nargs=2, default=None, metavar=("MAX_XY", "MAX_Z"),
                        help="Make the payload NON-RIGID: it slides +-MAX_XY (x and y) and +-MAX_Z (m) "
                             "relative to its mount on spring-dampers with end stops.")
    parser.add_argument("--payload-loose-k", type=float, nargs=2, default=[1500.0, 6000.0],
                        metavar=("K_XY", "K_Z"), help="Loose-payload spring stiffness (N/m).")
    parser.add_argument("--payload-loose-zeta", type=float, default=0.15,
                        help="Loose-payload damping ratio (c = 2 zeta sqrt(k m)).")
    parser.add_argument("--sim-timestep", type=float, default=None,
                        help="Override the scene's solver timestep (s). The "
                             "wheeled MJCF runs at 5e-4 (2 kHz); the control "
                             "decimation is re-derived from this, so the "
                             "policy still runs at its own rate. Changes "
                             "contact-solver fidelity - measure before using.")
    parser.add_argument("--scenario-json", type=str, default=None,
                        help="JSON blob of this rollout's terrain context "
                             "(family, riser_m, height_m, "
                             "attitude_ref_pitch_abs_rad, zero_cmd, ...). "
                             "Recorded into metrics.json under meta.scenario "
                             "and used by the per-scenario metrics in "
                             "the per-scenario metrics to know what terrain they "
                             "are grading.")
    parser.add_argument("--spawn-surface-z", type=float, default=0.0,
                        help="Height of the terrain SURFACE at the spawn point "
                             "(m). The base spawns this far above the policy's "
                             "own training stance height (deploy.yaml's "
                             "init_pos_z), so a row can be placed on a stair "
                             "tread or mid-ramp without hard-coding a base "
                             "height per policy. Ignored if --spawn-z is given, "
                             "which is absolute.")
    parser.add_argument("--spawn-yaw", type=float, default=0.0,
                        help="Base spawn yaw (rad) about world z. Use pi to "
                             "spawn facing -x, e.g. at the top of a staircase "
                             "for a descent row.")
