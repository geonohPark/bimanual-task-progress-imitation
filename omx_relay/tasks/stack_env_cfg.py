"""Alternating stack: three cubes, the arms take turns (left, right, left, right, left, right).

Three marks on the platform, 10 cm apart on the midline between the two bases: M1 (front), the
tower T (centre), M2 (back). Piles are at most two cubes high (a third level was beyond what the
5-DOF arms place and take off reliably: the wrist twisted and swept the tower).

    start:  heights (M1, T, M2) = (1, 0, 2)
    [1] left : M1 -> T            (0, 1, 2)   <- repeated: B
    [2] right: M2 top -> T        (0, 2, 1)   <- repeated: A
    [3] left : M2 -> M1           (1, 2, 0)      turning point
    [4] right: M1 -> M2           (0, 2, 1)   <- repeated: A
    [5] left : T top -> M2 top    (0, 1, 2)   <- repeated: B
    [6] right: T -> M1            (1, 0, 2)   = the start layout

The cubes look the same, so after [2] and [4] (and after [1] and [5]) the scene is identical; the
next arm is the same in both cases, what it must take differs (from M2 vs from the tower). The cue
is what the other arm just did.

Layout notes (2026-11-03): with the relay's bases (55 cm apart) slots at y = 0.46, 0.38 and 0.195
were at the edge of the left arm's reach (it closed on air or pushed the cube), and 7 cm spacing
let the right arm knock the tower over. This task moves both bases 2.5 cm toward the midline
(50 cm apart), which puts every mark 25-27 cm from both bases, the distance the relay's grasps are
tuned for. (5 cm, 45 cm apart, brought the tower within 22.5 cm of the right base, where its grasps
flung the cube off the table.)
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift import mdp

from ..assets.omx import OMX_CFG
from . import base_env_cfg as C
from . import relay_env_cfg as R

BASE_INSET = 0.025                                   # each base moved this far toward the midline
LEFT_BASE_POS = (C.LEFT_BASE_POS[0] - BASE_INSET, C.LEFT_BASE_POS[1], C.LEFT_BASE_POS[2])
RIGHT_BASE_POS = (C.RIGHT_BASE_POS[0] + BASE_INSET, C.RIGHT_BASE_POS[1], C.RIGHT_BASE_POS[2])

MID_X = C.PLATFORM_CENTER_XY[0]                      # midline between the two bases
TOWER_XY = (MID_X, 0.300)
SLOTS_XY = {"M1": (MID_X, 0.200), "M2": (MID_X, 0.400)}            # 10 cm from the tower
PILES = ("M1", "T", "M2")                            # order of the heights in the scene state
PILE_XY = {"M1": SLOTS_XY["M1"], "T": TOWER_XY, "M2": SLOTS_XY["M2"]}
STACK_PLATFORM_SIZE = (0.145, 0.280)
STACK_PLATFORM_CENTER = (MID_X, 0.300)               # spans y 0.160 .. 0.440
PILE_TOL = 0.030                                     # level 1 within this of its mark
STACK_TOL = 0.015                                    # a level within this (xy) of the level below
START_HALF_RANGE = 0.004
CUBE_NAMES = ("cube", "cube_1", "cube_2")
CUBE_Z0 = C.PLATFORM_TOP_Z + C.CUBE_HALF_H           # cube centre resting on the platform


def level_z(k: int) -> float:
    """Cube centre height at tower level k (1-based)."""
    return CUBE_Z0 + (k - 1) * C.CUBE_SIZE[1]


def _cube(i: int, pile: str, level: int):
    base = C.BaseSceneCfg(num_envs=1, env_spacing=1.0).cube
    xy = PILE_XY[pile]
    return base.replace(prim_path="{ENV_REGEX_NS}/Cube" + ("" if i == 0 else str(i)),
                        init_state=base.init_state.replace(pos=(xy[0], xy[1], level_z(level) + 0.001), rot=(1.0, 0, 0, 0)))


def _marker(prim, xy, radius, color):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], C.PLATFORM_TOP_Z + 0.0006)),
        spawn=sim_utils.CylinderCfg(
            radius=radius, height=0.001, axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5)))


@configclass
class StackSceneCfg(C.BaseSceneCfg):
    robot_left = OMX_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotLeft",
                                 init_state=OMX_CFG.init_state.replace(pos=LEFT_BASE_POS, rot=C.LEFT_BASE_ROT))
    robot_right = OMX_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotRight",
                                  init_state=OMX_CFG.init_state.replace(pos=RIGHT_BASE_POS, rot=C.RIGHT_BASE_ROT))
    cup = None
    cup_coaster = None
    target_pad = None
    platform = C._pedestal("HandoverPlatform", STACK_PLATFORM_CENTER, STACK_PLATFORM_SIZE, C.PLATFORM_HEIGHT)
    cube = _cube(0, "M1", 1)
    cube_1 = _cube(1, "M2", 1)
    cube_2 = _cube(2, "M2", 2)
    tower_mark = _marker("TowerMark", TOWER_XY, 0.022, (0.95, 0.65, 0.55))
    m1_mark = _marker("SlotM1", SLOTS_XY["M1"], 0.020, (0.55, 0.75, 0.95))
    m2_mark = _marker("SlotM2", SLOTS_XY["M2"], 0.020, (0.55, 0.75, 0.95))


@configclass
class StackEventCfg(C.EventCfg):
    def __post_init__(self):
        self.reset_cup_position = None
        self.reset_pad_position = None
        for name, attr in zip(CUBE_NAMES, ("reset_cube_position", "reset_cube1_position", "reset_cube2_position")):
            setattr(self, attr, EventTerm(
                func=mdp.reset_root_state_uniform, mode="reset",
                params={"pose_range": {"x": (-START_HALF_RANGE, START_HALF_RANGE),
                                       "y": (-START_HALF_RANGE, START_HALF_RANGE), "z": (0.0, 0.0)},
                        "velocity_range": {}, "asset_cfg": SceneEntityCfg(name)}))


@configclass
class StackEnvCfg(R.RelayEnvCfg):
    scene: StackSceneCfg = StackSceneCfg(num_envs=16, env_spacing=2.5)
    events: StackEventCfg = StackEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 180.0
