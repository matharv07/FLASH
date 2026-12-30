"""Isaac Lab articulation matching the DHAV-1W MuJoCo robot description.

Generate the USD with ``scripts/isaaclab/import_dhav1w.py`` first. The robot
description in mjlab/assets/dhav1w/ has a separate xTerra license.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

LEGS = ("FL", "FR", "RL", "RR")
JOINT_ORDER = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf", "wheel"))
USD_PATH = Path(__file__).resolve().parent / "generated" / "dhav1w.usd"

DHAV1W_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos={
            ".*_hip_joint": 0.0,
            "FL_thigh_joint": 0.65,
            "FR_thigh_joint": 0.65,
            "RL_thigh_joint": 0.87,
            "RR_thigh_joint": 0.87,
            "FL_calf_joint": -1.44,
            "FR_calf_joint": -1.44,
            "RL_calf_joint": -1.37528,
            "RR_calf_joint": -1.37528,
            ".*_wheel_joint": 0.0,
        },
    ),
    actuators={
        "hips_thighs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=19.0315,
            stiffness=40.0,
            damping=1.0,
            armature=0.013841,
        ),
        "calves": ImplicitActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit_sim=80.0,
            velocity_limit_sim=9.51575,
            stiffness=40.0,
            damping=1.0,
            armature=0.013841,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit_sim=14.0,
            velocity_limit_sim=45.0,
            stiffness=0.0,
            damping=0.5,
            armature=0.01,
            viscous_friction=0.03388889,
        ),
    },
)
