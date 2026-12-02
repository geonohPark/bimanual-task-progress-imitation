"""ROBOTIS OMX-F arm, as used for both arms of the dual setup.

OMX is not one of Isaac Lab's bundled robots. The USD in data/omx_f/ was converted from the
ROBOTIS URDF for the BME thesis, with the two gripper finger links scaled 1.4x
(omx_f_link67_scale14.usd). It is a single self-contained layer, so copying that one file is
enough.

Settings match the configuration the BME-thesis demos and policies were produced with
(IsaacLab51 omx_dual/dual_arm_first_task.py): joint drive gains come from the USD itself
(actuator gains left as None), 32/1 solver iterations, no self-collision, black visual material.
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# Finger collision shape. The fingers curve inward, and the original USD collides them as convex
# hulls, which fill that curve in: up to 1.25 cm of phantom finger at mid-length. Cube grasps use
# the fingertips (where hull and mesh coincide) and look tight; the cup is held mid-finger and
# showed a visible ~1 cm gap. "decomp" uses a copy whose two finger meshes collide by convex
# decomposition instead (built by scripts/tools/make_finger_decomp_usd.py).
FINGER_COLLISION = os.environ.get("OMX_FINGER_COLLISION", "hull")
_USD_NAME = {"hull": "omx_f_link67_scale14.usd", "decomp": "omx_f_link67_scale14_fingerdecomp.usd"}[FINGER_COLLISION]
OMX_USD_PATH = str(Path(__file__).resolve().parent / "data" / "omx_f" / _USD_NAME)

# Joint limits (rad) from the ROBOTIS spec sheet. The USD exposes no joint6.
OMX_JOINT_CLIP = {
    "joint1": (-4.712389, 6.283185),
    "joint2": (-2.094395, 1.570796),
    "joint3": (-2.094395, 1.570796),
    "joint4": (-1.745329, 1.745329),
    "joint5": (-4.712389, 4.712389),
    "gripper_joint_1": (0.0, 1.745329),
    "gripper_joint_2": (-1.745329, 0.0),
}

# A real OMX snapshot mapped to sim joint angles; grippers start shut.
OMX_INIT_JOINT_POS = {
    "joint1": 1.5738642883704612,
    "joint2": -1.7410681942504096,
    "joint3": 1.6613011932799422,
    "joint4": 1.221048707156763,
    "joint5": -0.04448544284889033,
    "gripper_joint_1": 0.0,
    "gripper_joint_2": 0.0,
}

OMX_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=OMX_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.005, 0.005, 0.005), roughness=0.62),
        visual_material_path="black_robot_material",
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(OMX_INIT_JOINT_POS)),
    actuators={
        # None -> use the stiffness/damping/limits authored in the USD.
        "arm_joints": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-5]"],
            effort_limit_sim=None, velocity_limit_sim=None, stiffness=None, damping=None,
        ),
        "gripper_joints": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint_[12]"],
            effort_limit_sim=None, velocity_limit_sim=None, stiffness=None, damping=None,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
