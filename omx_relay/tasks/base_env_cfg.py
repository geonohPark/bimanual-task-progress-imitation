"""Dual-OMX long-horizon cup task.

    [1] left arm picks the cube from its spawn zone         [2] places it on the platform
    [3] right arm picks the cube off the platform           [4] drops it into the cup beside it
    [5] right arm grasps the cup level-handed, at mid-body  [6] carries it to the target pad
    success = the cup stands upright on the pad with the cube inside

Self-contained: robot (omx_relay.assets.omx), cup (omx_relay.assets.cup) and every scene, action,
observation, event and termination term are defined here, so the project needs only Isaac Lab
itself. The physical setup -- robot bases, joint gains, solver settings, friction, table and cube
-- reproduces the BME-thesis handover scene the scripted grasps were tuned in.

Layout values can be overridden for sweeps with OMX_CUP_XY / OMX_TARGET_XY / OMX_PLATFORM_H.

Randomization level OMX_RAND (default 1) sets how far each reset scatters the cube, the cup with
its coaster, the target pad and the arms' starting joints; see RAND_LEVELS. Level 0 is the fixed
layout the scripted demo was first tuned in (only the cube moves, +-2 cm).

A top camera for image policies is added with add_camera(cfg).
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift import mdp

from ..assets.cup import make_cup
from ..assets.omx import OMX_CFG, OMX_JOINT_CLIP
from . import mdp as cup_mdp


def _xy_env(name: str, default: tuple[float, float]) -> tuple[float, float]:
    v = os.environ.get(name)
    return tuple(float(x) for x in v.split(",")) if v else default


# =========================== layout (world frame, metres) ===================================
TABLE_TOP_Z = -0.07255
TABLE_THICKNESS = 0.025

LEFT_BASE_POS = (-0.089346, 0.30000000447034836, -0.06959827387137413)
# Layout studies / the cup relay task move the left base along x (OMX_LEFT_BASE_X).
if os.environ.get("OMX_LEFT_BASE_X"):
    LEFT_BASE_POS = (float(os.environ["OMX_LEFT_BASE_X"]), LEFT_BASE_POS[1], LEFT_BASE_POS[2])
LEFT_BASE_ROT = (0.7071067811865476, 0.0, 0.0, 0.7071067811865475)       # yaw +90 deg
RIGHT_BASE_POS = (-0.639346, 0.30000000447034836, -0.0648997224475224)
RIGHT_BASE_ROT = (0.7071067811865476, 0.0, 0.0, -0.7071067811865475)     # yaw -90 deg

# Cube: the BME handover cube, spawning where only the left arm can reach.
CUBE_SIZE = (0.028350547484969537, 0.030950719487814925, 0.02835054748496947)
CUBE_HALF_H = CUBE_SIZE[1] / 2.0
CUBE_SPAWN_XY = (-0.08935, 0.47820)
CUBE_SPAWN_Z = -0.05707
CUBE_ROT = (0.9975640502218399, 6.087400707002439e-7, 8.705388588171408e-6, 0.06975647374146787)

# Reset scatter per level (half-ranges, m / rad). Every value at level 2 is inside what the
# scripted demonstrator still completes reliably (sweep, 2026-10-11); "release" is how far the
# left arm spreads its placements over the platform (applied by the demonstrator, not the env).
RAND_LEVELS = {
    0: dict(cube=0.02, cup=0.0, pad=0.0, joint=0.0, release=0.0),
    1: dict(cube=0.03, cup=0.015, pad=0.03, joint=0.05, release=0.015),
    2: dict(cube=0.04, cup=0.025, pad=0.05, joint=0.10, release=0.025),
}
RAND_LEVEL = int(os.environ.get("OMX_RAND") or "1")
RAND = RAND_LEVELS[RAND_LEVEL]
CUBE_SPAWN_HALF_RANGE = float(os.environ.get("OMX_CUBE_SPAWN_HALF_M") or RAND["cube"])

# Platform: the BME handover platform footprint. The left arm releases the cube on it.
PLATFORM_HEIGHT = float(os.environ.get("OMX_PLATFORM_H") or "0.03")
PLATFORM_SIZE_XY = (0.145, 0.185)
PLATFORM_CENTER_XY = (-0.3643, 0.325)          # spans x -0.437 .. -0.292, y 0.2325 .. 0.4175
PLATFORM_TOP_Z = TABLE_TOP_Z + PLATFORM_HEIGHT
RELEASE_XY = (-0.3643, 0.325)

# Cup on its own coaster beside the platform, toward the right arm. Off the right arm's path to
# the cube, and where the level-hand grasp reaches to ~0.6 cm (layout sweep, 2026-10-10).
CUP_RADIUS = 0.028
CUP_HEIGHT = 0.085                             # paper-cup proportions; mid-body clears the hand
# The three-cube task needs room for three cubes. A taller cup (11.5 cm) failed: the cubes wedged
# diagonally in the 5 cm bore and the hand hit the high rim. It uses a wider cup instead: a 6.4 cm
# bore takes two cubes side by side and the third on top (6.2 cm), and the opening is easier to hit.
# The cubes still land in one column (3 x 3.1 = 9.3 cm), so the wide cup is also 2 cm taller.
if os.environ.get("OMX_TASK") == "cup3":
    CUP_RADIUS = 0.035
    CUP_HEIGHT = 0.105
# Tried and rejected (2026-10-10): 3.0 cm radius (near side reaches the wrist housing, the hand
# knocks the cup over) and 4-5 mm walls (inner opening too tight, cube-in-cup fell to 4/8).
CUP_WALL = 0.003
CUP_SEGMENTS = 16
CUP_FLOOR = 0.004
CUP_MASS = 0.03
CUP_COM_Z = 0.010                              # weighted base
CUP_XY = _xy_env("OMX_CUP_XY", (-0.500, 0.440))
COASTER_SIZE = 0.08
COASTER_HEIGHT = PLATFORM_HEIGHT
CUP_BASE_Z = TABLE_TOP_Z + COASTER_HEIGHT

# Target pad on the table, on the right arm's side, clear of both pedestals.
TARGET_XY = _xy_env("OMX_TARGET_XY", (-0.660, 0.520))
CUP3 = os.environ.get("OMX_TASK") == "cup3"
if CUP3:
    # three cubes make the cup heavy (60 g) and top-heavy: a weighted base keeps it upright, and
    # the pad moves 4 cm in from the table edge so the wider cup cannot overhang it
    CUP_MASS = 0.08
    TARGET_XY = _xy_env("OMX_TARGET_XY", (-0.620, 0.520))
TARGET_RADIUS = 0.040                          # success tolerance == drawn pad radius

_FRICTION = dict(friction_combine_mode="multiply", restitution_combine_mode="multiply", restitution=0.0)


def _pedestal(prim: str, xy, size_xy, height) -> RigidObjectCfg:
    # Kinematic rather than a bare static collider: it still never moves, but a ContactSensor's
    # per-object filter can report robot contact against it.
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], TABLE_TOP_Z + height * 0.5)),
        spawn=sim_utils.CuboidCfg(
            size=(size_xy[0], size_xy[1], height),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.6, dynamic_friction=1.2, **_FRICTION),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.80, 0.74), roughness=0.65),
        ),
    )


# ================================== scene ===================================================
@configclass
class BaseSceneCfg(InteractiveSceneCfg):
    robot_left: ArticulationCfg = OMX_CFG.replace(
        prim_path="{ENV_REGEX_NS}/RobotLeft",
        init_state=OMX_CFG.init_state.replace(pos=LEFT_BASE_POS, rot=LEFT_BASE_ROT),
    )
    robot_right: ArticulationCfg = OMX_CFG.replace(
        prim_path="{ENV_REGEX_NS}/RobotRight",
        init_state=OMX_CFG.init_state.replace(pos=RIGHT_BASE_POS, rot=RIGHT_BASE_ROT),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.364346, 0.480, TABLE_TOP_Z - TABLE_THICKNESS * 0.5)),
        spawn=sim_utils.CuboidCfg(
            size=(0.70, 0.50, TABLE_THICKNESS),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.8, dynamic_friction=1.4, **_FRICTION),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.45, 0.16), roughness=0.78),
        ),
    )
    platform = _pedestal("HandoverPlatform", PLATFORM_CENTER_XY, PLATFORM_SIZE_XY, PLATFORM_HEIGHT)
    cup_coaster = _pedestal("CupCoaster", CUP_XY, (COASTER_SIZE, COASTER_SIZE), COASTER_HEIGHT)

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(CUBE_SPAWN_XY[0], CUBE_SPAWN_XY[1], CUBE_SPAWN_Z), rot=CUBE_ROT),
        spawn=sim_utils.CuboidCfg(
            size=CUBE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0, max_linear_velocity=1000.0, max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.8, dynamic_friction=1.4, **_FRICTION),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.85, 0.1)),
        ),
    )
    cup = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cup",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(CUP_XY[0], CUP_XY[1], CUP_BASE_Z + 0.001)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=make_cup(CUP_RADIUS, CUP_HEIGHT, CUP_WALL, CUP_FLOOR, CUP_SEGMENTS, com_z=CUP_COM_Z),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUP_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.35, 0.30), roughness=0.6),
        ),
    )
    # Visual only (no collider): marks where the cup has to go. A kinematic rigid body rather than
    # a plain asset so each env's reset can move it; success is scored against where it is.
    target_pad = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetPad",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TARGET_XY[0], TARGET_XY[1], TABLE_TOP_Z + 0.0006)),
        spawn=sim_utils.CylinderCfg(
            radius=TARGET_RADIUS, height=0.001, axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.85, 0.20), roughness=0.5),
        ),
    )

    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.01374785005836007, 0.30765039474886624, -0.18)),
        spawn=GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


# ================================== MDP =====================================================
@configclass
class ActionsCfg:
    """14-D: per arm, 5 joint targets + 2 finger targets (offsets from default, scale 0.25)."""
    left_arm_action = mdp.JointPositionActionCfg(
        asset_name="robot_left", joint_names=["joint[1-5]", "gripper_joint_[12]"],
        scale=0.25, clip=dict(OMX_JOINT_CLIP), use_default_offset=True)
    right_arm_action = mdp.JointPositionActionCfg(
        asset_name="robot_right", joint_names=["joint[1-5]", "gripper_joint_[12]"],
        scale=0.25, clip=dict(OMX_JOINT_CLIP), use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        left_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_left")})
        right_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_right")})
        left_joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot_left")})
        right_joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot_right")})
        cube_pos_left_root = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"robot_cfg": SceneEntityCfg("robot_left"), "object_cfg": SceneEntityCfg("cube")})
        cube_pos_right_root = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"robot_cfg": SceneEntityCfg("robot_right"), "object_cfg": SceneEntityCfg("cube")})
        cup_pos_right_root = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"robot_cfg": SceneEntityCfg("robot_right"), "object_cfg": SceneEntityCfg("cup")})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_cube_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-CUBE_SPAWN_HALF_RANGE, CUBE_SPAWN_HALF_RANGE),
                           "y": (-CUBE_SPAWN_HALF_RANGE, CUBE_SPAWN_HALF_RANGE), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube"),
        },
    )
    reset_cup_position = EventTerm(
        func=cup_mdp.reset_cup_with_coaster,
        mode="reset",
        params={"half_range": RAND["cup"], "cup_name": "cup", "coaster_name": "cup_coaster"},
    )
    reset_pad_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-RAND["pad"], RAND["pad"]), "y": (-RAND["pad"], RAND["pad"]), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("target_pad"),
        },
    )
    reset_left_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-RAND["joint"], RAND["joint"]), "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot_left", joint_names=["joint[1-5]"])},
    )
    reset_right_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-RAND["joint"], RAND["joint"]), "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot_right", joint_names=["joint[1-5]"])},
    )


@configclass
class RewardsCfg:
    """Imitation learning only -- no rewards."""


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropped = DoneTerm(func=cup_mdp.objects_below,
                              params={"minimum_height": -0.12, "object_names": ("cube", "cup")})
    success = DoneTerm(
        func=cup_mdp.cup_upright_on_target_with_cube,
        params={"cup_name": "cup", "cube_name": "cube", "pad_name": "target_pad", "radius": TARGET_RADIUS,
                "max_tilt_cos": math.cos(math.radians(10.0)), "table_top_z": TABLE_TOP_Z,
                "cup_inner_radius": CUP_RADIUS - CUP_WALL, "cup_height": CUP_HEIGHT},
    )


@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    scene: BaseSceneCfg = BaseSceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2                    # 100 Hz physics, 50 Hz control
        self.episode_length_s = 60.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625
        # Global contact friction high enough for the gripper to hold objects.
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2,
                                                                   **_FRICTION)
        self.viewer.eye = (-0.36, -0.20, 0.42)
        self.viewer.lookat = (-0.36, 0.42, -0.06)


# Top camera for image policies: looks down on the whole work area from in front of the table,
# steep enough to see into the cup. Small frames (ACT's ResNet18 sees a 5x3 feature map).
CAMERA_EYE = (-0.37, 0.12, 0.47)
CAMERA_TARGET = (-0.37, 0.43, -0.07)
CAMERA_SIZE = (160, 96)                         # width, height


def _look_at_world(eye, target):
    """(w, x, y, z) for Isaac Lab's "world" camera convention (+X forward, +Z up)."""
    f = [t - e for t, e in zip(target, eye)]
    n = math.sqrt(sum(v * v for v in f))
    f = [v / n for v in f]
    y = [-f[1], f[0], 0.0]                      # up x forward
    n = math.sqrt(sum(v * v for v in y))
    y = [v / n for v in y]
    z = [f[1] * y[2] - f[2] * y[1], f[2] * y[0] - f[0] * y[2], f[0] * y[1] - f[1] * y[0]]
    m = [[f[0], y[0], z[0]], [f[1], y[1], z[1]], [f[2], y[2], z[2]]]
    w = math.sqrt(max(0.0, 1.0 + m[0][0] + m[1][1] + m[2][2])) / 2.0
    return (w, (m[2][1] - m[1][2]) / (4 * w), (m[0][2] - m[2][0]) / (4 * w), (m[1][0] - m[0][1]) / (4 * w))


def add_camera(cfg: ManagerBasedRLEnvCfg, size: tuple[int, int] = CAMERA_SIZE) -> None:
    """Add the top camera as scene.camera (needs the app launched with --enable_cameras)."""
    cfg.scene.camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/TopCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=CAMERA_EYE, rot=_look_at_world(CAMERA_EYE, CAMERA_TARGET),
                                        convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.955, clipping_range=(0.05, 3.0)),
        width=size[0], height=size[1],
    )


# Presentation camera for videos (not seen by any policy): from the front corner of the table,
# the view used in the GUI screenshots.
VIDEO_EYE = (-0.60, 1.12, 0.48)
VIDEO_TARGET = (-0.35, 0.40, -0.07)


def add_video_camera(cfg: ManagerBasedRLEnvCfg, size: tuple[int, int] = (480, 300),
                     eye=VIDEO_EYE, target=VIDEO_TARGET) -> None:
    cfg.scene.video_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/VideoCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=eye, rot=_look_at_world(eye, target), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 5.0)),
        width=size[0], height=size[1],
    )


@configclass
class BaseEnvCfg_PLAY(BaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
