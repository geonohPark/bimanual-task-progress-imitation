"""Longer variant of the cup task: three cubes, one after another, then the cup.

    for each cube k = 1..3:  [A] left arm takes cube k to the platform   [B] right arm drops it in the cup
    then                     [C] right arm carries the cup, three cubes inside, to the pad
    success = the cup stands upright on the pad with all three cubes inside

Everything else (robots, platform, cup, pad, physics, camera) is the single-cube task's
(base_env_cfg), so the two tasks differ only in the number of cubes. The three cubes start
in fixed slots in front of the left arm, each scattered by +-CUBE3_HALF_RANGE.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift import mdp

from . import base_env_cfg as C

# Cube slots in front of the left arm, ~10 cm apart so the open gripper and the arm clear the
# neighbours (6.7 cm knocked them off the table), in picking order (nearest the platform first).
# (Moving the slots 1.5-2 cm inward put the middle cube in the arm's path: 81% -> 69%. The table
# is widened instead, see Cup3SceneCfg.)
CUBE3_SLOTS = ((-0.200, 0.450), (-0.120, 0.515), (-0.040, 0.450), (-0.120, 0.405))
# Number of cubes (OMX_NCUBES, default 3). Policies are trained with 3; 2 and 4 test whether a
# controller generalizes to a task length it never saw. A 4th cube uses the slot in front of the
# left base (the others keep their places, so the 2- and 3-cube scenes are subsets of the 4-cube one).
import os as _os
N_CUBES = int(_os.environ.get("OMX_NCUBES") or "3")
CUBE3_HALF_RANGE = 0.010
CUBE3_NAMES = ("cube", "cube_1", "cube_2", "cube_3")[:N_CUBES]
# The 4th cube reuses a trained colour (yellow): a new colour (blue) made the 4-cube test also a
# test of an unseen object appearance, and the zone detector did not count the blue cube at all.
CUBE3_COLORS = ((0.95, 0.85, 0.10), (0.95, 0.55, 0.10), (0.85, 0.20, 0.55), (0.95, 0.85, 0.10))
# left arm's pick zone (cubes resting here are stage A's job)
ZONE3_CENTER = (-0.120, 0.480)
ZONE3_HALF = (0.12, 0.10)


def _cube(i: int):
    import isaaclab.sim as sim_utils
    base = C.BaseSceneCfg(num_envs=1, env_spacing=1.0).cube
    return base.replace(
        prim_path="{ENV_REGEX_NS}/Cube" + ("" if i == 0 else str(i)),
        init_state=base.init_state.replace(pos=(CUBE3_SLOTS[i][0], CUBE3_SLOTS[i][1], C.CUBE_SPAWN_Z)),
        spawn=base.spawn.replace(visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=CUBE3_COLORS[i])),
    )


def _table():
    # 6 cm wider on the left arm's side: the outer cube slot is 2.6 cm from the original edge and a
    # cube slipping from the gripper there bounced off the table
    base = C.BaseSceneCfg(num_envs=1, env_spacing=1.0).table
    pos = base.init_state.pos
    return base.replace(init_state=base.init_state.replace(pos=(pos[0] + 0.03, pos[1], pos[2])),
                        spawn=base.spawn.replace(size=(0.76, 0.50, C.TABLE_THICKNESS)))


@configclass
class Cup1SceneCfg(C.BaseSceneCfg):
    """One cube, at one of the three slots (chosen per reset): the short task whose skills are
    composed into the three-cube task."""
    table = _table()
    cube = _cube(0)


@configclass
class Cup2SceneCfg(C.BaseSceneCfg):
    table = _table()
    cube = _cube(0)
    cube_1 = _cube(1)


@configclass
class Cup3SceneCfg(Cup2SceneCfg):
    cube_2 = _cube(2)


@configclass
class Cup4SceneCfg(Cup3SceneCfg):
    cube_3 = _cube(3)


_SCENE = {1: Cup1SceneCfg, 2: Cup2SceneCfg, 3: Cup3SceneCfg, 4: Cup4SceneCfg}[N_CUBES]


def reset_cube_random_slot(env, env_ids, half_range: float, asset_name: str = "cube"):
    """Put the single cube at a random one of the three slots, +- half_range."""
    import torch
    cube = env.scene[asset_name]
    slots = torch.tensor(CUBE3_SLOTS[:3], device=env.device)
    k = torch.randint(0, 3, (len(env_ids),), device=env.device)
    pose = cube.data.default_root_state[env_ids, :7].clone()
    pose[:, :2] = slots[k] + (torch.rand((len(env_ids), 2), device=env.device) * 2 - 1) * half_range
    pose[:, :3] += env.scene.env_origins[env_ids]
    cube.write_root_pose_to_sim(pose, env_ids=env_ids)
    cube.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


@configclass
class Cup3EventCfg(C.EventCfg):
    def __post_init__(self):
        if N_CUBES == 1:
            self.reset_cube_position = EventTerm(func=reset_cube_random_slot, mode="reset",
                                                 params={"half_range": CUBE3_HALF_RANGE})
            return
        for name, attr in zip(CUBE3_NAMES, ("reset_cube_position", "reset_cube1_position", "reset_cube2_position",
                                            "reset_cube3_position")):
            setattr(self, attr, EventTerm(
                func=mdp.reset_root_state_uniform, mode="reset",
                params={"pose_range": {"x": (-CUBE3_HALF_RANGE, CUBE3_HALF_RANGE),
                                       "y": (-CUBE3_HALF_RANGE, CUBE3_HALF_RANGE), "z": (0.0, 0.0)},
                        "velocity_range": {}, "asset_cfg": SceneEntityCfg(name)}))


@configclass
class Cup3EnvCfg(C.BaseEnvCfg):
    scene: Cup3SceneCfg = _SCENE(num_envs=16, env_spacing=2.5)
    events: Cup3EventCfg = Cup3EventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 150.0
        self.terminations.success = None      # scored by the caller (Progress3)
