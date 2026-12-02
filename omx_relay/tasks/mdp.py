"""Task-specific termination terms for the cup task."""

from __future__ import annotations

import torch


def objects_below(env, minimum_height: float, object_names: tuple[str, ...]) -> torch.Tensor:
    """True once any listed object has fallen below `minimum_height` (off the table)."""
    return torch.stack([env.scene[n].data.root_pos_w[:, 2] < minimum_height for n in object_names], 0).any(0)


def reset_cup_with_coaster(env, env_ids: torch.Tensor, half_range: float, cup_name: str, coaster_name: str):
    """Shift the cup and its coaster together by one uniform xy offset per env."""
    cup, coaster = env.scene[cup_name], env.scene[coaster_name]
    off = (torch.rand((len(env_ids), 2), device=env.device) * 2.0 - 1.0) * half_range
    for asset in (cup, coaster):
        pose = asset.data.default_root_state[env_ids, :7].clone()
        pose[:, :3] += env.scene.env_origins[env_ids]
        pose[:, :2] += off
        asset.write_root_pose_to_sim(pose, env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


def cup_upright_on_target_with_cube(env, cup_name: str, cube_name: str, pad_name: str,
                                    radius: float, max_tilt_cos: float, table_top_z: float,
                                    cup_inner_radius: float, cup_height: float) -> torch.Tensor:
    """Cup standing upright on the target pad, on the table, with the cube inside it."""
    cup = env.scene[cup_name]
    cube = env.scene[cube_name]
    cup_pos = cup.data.root_pos_w[:, :3]
    on_pad = torch.norm(cup_pos[:, :2] - env.scene[pad_name].data.root_pos_w[:, :2], dim=1) < radius
    on_table = cup_pos[:, 2] - env.scene.env_origins[:, 2] < table_top_z + 0.01
    # cup z-axis . world z = 1 - 2(x^2 + y^2) for quaternion (w, x, y, z)
    q = cup.data.root_quat_w
    upright = (1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)) > max_tilt_cos
    rel = cube.data.root_pos_w[:, :3] - cup.data.root_pos_w[:, :3]
    inside = (torch.norm(rel[:, :2], dim=1) < cup_inner_radius) & (rel[:, 2] > 0.0) & (rel[:, 2] < cup_height)
    return on_pad & on_table & upright & inside
