"""Env construction and observation read-out shared by demo collection and policy evaluation."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import os

from . import CUP3_TASK_ID, RELAY_TASK_ID, STACK_TASK_ID, TASK_ID
from . import base_env_cfg as C


def task_name() -> str:
    """"cup" (one cube) or "cup3" (three cubes), from OMX_TASK; scripts set it from --task."""
    return os.environ.get("OMX_TASK", "cup")

SETTLE_STEPS = 20


def make_env(num_envs: int, camera: bool = False, video: bool = False, video_eye=None, video_target=None,
             video_size=(480, 300)):
    tid = {"cup3": CUP3_TASK_ID, "relay": RELAY_TASK_ID, "stack": STACK_TASK_ID}.get(task_name(), TASK_ID)
    cfg = parse_env_cfg(tid, num_envs=num_envs)
    # Episodes are ended and scored by the caller; the env must never auto-reset under it.
    cfg.terminations.success = None
    cfg.terminations.time_out = None
    cfg.terminations.object_dropped = None
    if camera:
        C.add_camera(cfg)
    if video:
        C.add_video_camera(cfg, size=video_size, eye=video_eye or C.VIDEO_EYE, target=video_target or C.VIDEO_TARGET)
    return gym.make(tid, cfg=cfg).unwrapped


def _joint_ids(env):
    return {s: env.action_manager.get_term(f"{s}_arm_action")._joint_ids for s in ("left", "right")}


def hold_action(env) -> torch.Tensor:
    """The action that keeps every joint where it is (arms) with the grippers shut."""
    a = torch.zeros((env.num_envs, 14), device=env.device)
    for i, s in enumerate(("left", "right")):
        r = env.scene[f"robot_{s}"]
        ids = _joint_ids(env)[s]
        q = r.data.joint_pos[:, ids] - r.data.default_joint_pos[:, ids]
        a[:, i * 7: i * 7 + 5] = q[:, :5] / 0.25
    return a


def object_state(prog) -> torch.Tensor:
    """cube xyz (x number of cubes), cup xyz, cup quat, pad xy -- env frame."""
    cubes = [prog.cube_pos(i) for i in range(prog.n_cubes)] if hasattr(prog, "n_cubes") else [prog.cube_pos()]
    if getattr(prog, "cup", None) is None:                 # relay task: no cup; cube + progress memory
        return torch.cat(cubes + [prog.memory.float().unsqueeze(1)], 1)
    return torch.cat(cubes + [prog.cup_pos(), prog.cup.data.root_quat_w, prog.pad_xy()], 1)


def read_obs(env, prog, reset: bool = False, camera: bool = False) -> dict:
    """Observation dict of numpy arrays for all envs. With reset=True, reset and settle first
    (holding the randomized start joints, which a zero action would undo)."""
    if reset:
        env.reset()
        hold = hold_action(env)
        for _ in range(SETTLE_STEPS):
            env.step(hold)
    ids = _joint_ids(env)
    qpos = torch.cat([env.scene[f"robot_{s}"].data.joint_pos[:, ids[s]] for s in ("left", "right")], 1)
    state = object_state(prog)
    out = {"qpos": qpos.cpu().numpy().astype(np.float32), "state": state.cpu().numpy().astype(np.float32)}
    if camera:
        out["image"] = env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy().astype(np.uint8)
    return out


def read_obs_torch(env, prog, camera: bool = False) -> dict:
    """Same as read_obs but stays on the GPU (for policy rollouts)."""
    ids = _joint_ids(env)
    out = {"qpos": torch.cat([env.scene[f"robot_{s}"].data.joint_pos[:, ids[s]] for s in ("left", "right")], 1),
           "state": object_state(prog)}
    if camera:
        out["image"] = env.scene["camera"].data.output["rgb"][..., :3]
    return out
