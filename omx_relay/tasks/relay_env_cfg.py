"""Cube relay: a task whose scenes repeat with different required actions.

    [1] left arm:  cube from the left spot   -> platform
    [2] right arm: cube from the platform    -> right spot
    [3] right arm: cube from the right spot  -> platform
    [4] left arm:  cube from the platform    -> left spot
    success = the cube is back on the left spot after visiting the right spot

"Cube on the platform, both hands empty" occurs after [1] and after [3]; the next arm and the
next direction differ. A controller that only sees the current frame cannot tell which, which is
what the study measures (how much each way of supplying task progress costs and helps).

Same robots, table, platform, cube, physics and camera as the cup task (base_env_cfg),
whose cube grasps are tuned for exactly these bases; the cup, coaster and pad are removed. The
right spot mirrors the left one about the midline between the two bases.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift import mdp

from . import base_env_cfg as C

LEFT_SPOT = C.CUBE_SPAWN_XY                                       # (-0.0894, 0.4782)
_MID_X = 0.5 * (C.LEFT_BASE_POS[0] + C.RIGHT_BASE_POS[0])
RIGHT_SPOT = (2 * _MID_X - LEFT_SPOT[0], LEFT_SPOT[1])           # (-0.6393, 0.4782)
SPOT_RADIUS = 0.035      # drawn circle radius = success / arrival tolerance (cube centre inside the circle)
SPOT_HALF = 0.06         # a cube resting this close to a spot (outside the circle) is a near miss, not lost
START_HALF_RANGE = 0.015


def _marker(prim, xy, color):
    # visual only: shows the two floor spots
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], C.TABLE_TOP_Z + 0.0006)),
        spawn=sim_utils.CylinderCfg(
            radius=SPOT_RADIUS, height=0.001, axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5)))


@configclass
class RelaySceneCfg(C.BaseSceneCfg):
    cup = None
    cup_coaster = None
    target_pad = None
    left_spot = _marker("LeftSpot", LEFT_SPOT, (0.55, 0.75, 0.95))
    right_spot = _marker("RightSpot", RIGHT_SPOT, (0.95, 0.65, 0.55))


@configclass
class RelayObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        left_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_left")})
        right_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_right")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RelayEventCfg(C.EventCfg):
    def __post_init__(self):
        self.reset_cup_position = None
        self.reset_pad_position = None
        self.reset_cube_position.params["pose_range"].update(
            {"x": (-START_HALF_RANGE, START_HALF_RANGE), "y": (-START_HALF_RANGE, START_HALF_RANGE)})


@configclass
class RelayEnvCfg(C.BaseEnvCfg):
    scene: RelaySceneCfg = RelaySceneCfg(num_envs=16, env_spacing=2.5)
    observations: RelayObservationsCfg = RelayObservationsCfg()
    events: RelayEventCfg = RelayEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 120.0
        self.terminations.success = None
        self.terminations.object_dropped = None
