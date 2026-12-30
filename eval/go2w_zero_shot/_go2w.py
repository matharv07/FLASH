"""Unitree Go2-W position/velocity control and published motor limits."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np

if TYPE_CHECKING:
    import mujoco

ASSETS = Path(__file__).resolve().parents[1] / "xterra_loco/mjlab/assets/go2w"
URDF = ASSETS / "go2w_description/urdf/go2w_description.urdf"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf", "wheel"))
# Unitree RL Lab's Go2-W initial state and controller gains.
GO2W_STAND = np.tile([0.0, 0.8, -1.5, 0.0], 4)
GO2W_KP = np.tile([25.0, 25.0, 25.0, 0.0], 4)
GO2W_KD = 0.5


class Go2wMotors:
    def __init__(self, model: mujoco.MjModel):
        joint_ids = np.array([model.joint(name).id for name in JOINTS])
        self.qpos_ids = model.jnt_qposadr[joint_ids]
        self.dof_ids = model.jnt_dofadr[joint_ids]
        self.actuator_ids = np.array([
            model.actuator(name.removesuffix("_joint")).id for name in JOINTS
        ])
        if not np.array_equal(model.actuator_trnid[self.actuator_ids, 0], joint_ids):
            raise ValueError("Go2-W motors must address the corresponding policy joints")

        urdf_joints = {joint.attrib["name"]: joint for joint in ET.parse(URDF).findall("joint")}
        names = [name.replace("_wheel_joint", "_foot_joint") for name in JOINTS]
        limits = [urdf_joints[name].find("limit").attrib for name in names]
        urdf_axes = [np.fromstring(urdf_joints[name].find("axis").get("xyz"), sep=" ") for name in names]
        if not np.allclose(model.jnt_axis[joint_ids], urdf_axes):
            raise ValueError("Go2-W URDF and MJCF joint axes disagree")
        self.speed = np.array([float(limit["velocity"]) for limit in limits])
        self.v_nl = self.speed  # benchmark normalization uses the URDF velocity limit
        self.names = list(JOINTS)
        self.active = np.zeros(len(JOINTS), dtype=bool)  # no fitted DC curve
        urdf_effort = np.array([float(limit["effort"]) for limit in limits])
        ctrl_lo, ctrl_hi = model.actuator_ctrlrange[self.actuator_ids].T
        self.torque_lo = np.maximum(ctrl_lo, -urdf_effort)
        self.torque_hi = np.minimum(ctrl_hi, urdf_effort)
        self.effort = self.torque_hi.copy()

        self.position_control = np.ones(len(JOINTS), dtype=bool)
        self.position_control[3::4] = False
        if not np.array_equal(model.jnt_limited[joint_ids].astype(bool), self.position_control):
            raise ValueError("Go2-W requires 12 limited leg joints and four continuous wheels")
        self.target_lo = -self.speed.copy()
        self.target_hi = self.speed.copy()
        for i in np.flatnonzero(self.position_control):
            self.target_lo[i] = max(model.jnt_range[joint_ids[i], 0], float(limits[i]["lower"]))
            self.target_hi[i] = min(model.jnt_range[joint_ids[i], 1], float(limits[i]["upper"]))

    def clip(self, torque, dq):
        # Suppress drive torque at the URDF speed limit while allowing braking.
        lo = np.where(dq <= -self.speed, 0.0, self.torque_lo)
        hi = np.where(dq >= self.speed, 0.0, self.torque_hi)
        return np.clip(torque, lo, hi), lo, hi

    def scale_strength(self, factor):
        self.torque_lo *= factor
        self.torque_hi *= factor
        self.effort *= factor

    def scale_speed(self, factor):
        self.speed *= factor

    def apply(self, data: mujoco.MjData, target: np.ndarray) -> np.ndarray:
        q = data.qpos[self.qpos_ids]
        dq = data.qvel[self.dof_ids]
        position_error = np.where(self.position_control, target - q, 0.0)
        desired_vel = np.where(self.position_control, 0.0, target)
        torque = GO2W_KP * position_error + GO2W_KD * (desired_vel - dq)
        torque, _, _ = self.clip(torque, dq)
        data.ctrl[self.actuator_ids] = torque
        return torque


def wheel_geom_groups(model):
    """Both upstream wheel meshes participate in contacts and surface friction."""
    groups = []
    for leg in LEGS:
        body = model.body(f"{leg}_wheel_link")
        start = int(body.geomadr[0])
        groups.append(np.arange(start, start + int(body.geomnum[0])))
    return groups


def benchmark_xml():
    """Expose the benchmark's body, contact and site names on the stock MJCF."""
    model = ET.parse(ASSETS / "mujoco/go2w.xml").getroot()
    base = model.find("worldbody/body[@name='base_link']")
    base.set("name", "base")
    base.find("freejoint").set("name", "floating_base")
    for body in base.iter("body"):
        name = body.attrib["name"]
        for index, geom in enumerate(body.findall("geom")):
            if geom.get("class") == "foot":
                geom.set("name", f"{name[:2]}_wheel_collision")
            elif geom.get("class") == "collision":
                prefix = "trunk" if body is base else name
                geom.set("name", f"{prefix}_collision_{index}")
        if name.endswith("_wheel_link"):
            ET.SubElement(body, "site", name=name[:2], size="0.001", rgba="0 0 0 0")
    return ET.tostring(model, encoding="unicode") + "\n"
