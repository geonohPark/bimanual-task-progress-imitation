"""Failure injection for the recovery experiment (E3).

Once per episode the cube is taken away and put back in the left arm's spawn zone, as if it had
been dropped or knocked off. Triggers are read from the scene, not from any controller's
internal state, so a scripted demonstrator, a monolithic policy and a stage manager all meet the
same perturbation:

    P1  the right arm has started to move toward the cube on the platform  -> cube snatched
    P2  the left arm is carrying the cube                                   -> cube knocked out
    P3  the left arm has just lifted the cube                               -> its grip slips open
        for a moment and the cube drops back onto the table (a failed grasp, not a teleport)

After it the task can only be finished by doing stage A again.
"""

from __future__ import annotations

import numpy as np
import torch

from . import base_env_cfg as C
from .progress import Progress

KINDS = ("P1", "P2")


class CubeSnatcher:
    def __init__(self, env, prog: Progress, rng: np.random.Generator, kinds=KINDS):
        self.env, self.prog = env, prog
        n = env.num_envs
        self.kind = rng.choice(kinds, size=n)
        # delay (steps) after the trigger condition first holds
        self.delay = np.where(self.kind == "P1", rng.integers(0, 60, size=n),
                              np.where(self.kind == "P2", rng.integers(0, 40, size=n), rng.integers(0, 10, size=n)))
        self.slip_until = np.full(n, -1)
        self.count = np.zeros(n, dtype=int)
        self.fired_at = np.full(n, -1)
        self.hand0 = prog.hand_pos("right").clone()
        self.rng = rng

    def step(self, t: int, active: np.ndarray | None = None) -> None:
        p = self.prog
        p1 = (torch.norm(p.hand_pos("right") - self.hand0, dim=1) > 0.03) & p.cube_on_platform()
        p2 = p.cube_held("left")
        p3 = p2 & (p.cube_pos()[:, 2] > C.TABLE_TOP_Z + C.CUBE_HALF_H + 0.03)
        k = torch.as_tensor(self.kind == "P1", device=p1.device)
        cond = torch.where(k, p1, torch.where(torch.as_tensor(self.kind == "P2", device=p1.device), p2, p3)).cpu().numpy()
        armed = self.fired_at < 0
        if active is not None:
            armed &= active
        self.count = np.where(cond & armed, self.count + 1, self.count)
        fire = np.nonzero(armed & cond & (self.count > self.delay))[0]
        slip = fire[self.kind[fire] == "P3"]
        self.slip_until[slip] = t + 15
        self.fired_at[slip] = t
        fire = fire[self.kind[fire] != "P3"]
        if len(fire) == 0:
            return
        ids = torch.as_tensor(fire, device=self.env.device)
        half = C.CUBE_SPAWN_HALF_RANGE
        off = torch.as_tensor(self.rng.uniform(-half, half, size=(len(fire), 2)), device=self.env.device,
                              dtype=torch.float32)
        cube = p.cube
        pose = cube.data.default_root_state[ids, :7].clone()
        pose[:, :3] += self.env.scene.env_origins[ids]
        pose[:, :2] += off
        cube.write_root_pose_to_sim(pose, env_ids=ids)
        cube.write_root_velocity_to_sim(torch.zeros((len(fire), 6), device=self.env.device), env_ids=ids)
        self.fired_at[fire] = t

    def override(self, act: torch.Tensor, t: int) -> None:
        """P3: hold the left gripper open while the slip lasts (call before env.step)."""
        for e in np.flatnonzero(self.slip_until >= t):
            act[e, 5], act[e, 6] = 2.8, -2.8


class GripSlip:
    """The one failure used for the three-cube study: right after a hand lifts a cube, its grip
    slips open for a moment and the cube drops back where it was picked from (the left arm's zone
    or the platform). Nothing is teleported; the cube falls under physics.

    Per episode one lift is chosen at random: which arm (left or right) and which cube (1st, 2nd
    or 3rd), so the slip can strike early or late in the long task.
    """

    def __init__(self, env, prog, rng: np.random.Generator, arms=("left", "right")):
        self.env, self.prog = env, prog
        n = env.num_envs
        ncub = getattr(prog, "n_cubes", 1)
        self.arm = rng.choice(arms, size=n)
        self.cube = rng.integers(0, ncub, size=n)
        self.kind = np.array([f"slip_{a}{c + 1}" for a, c in zip(self.arm, self.cube)])
        self.delay = rng.integers(0, 6, size=n)
        self.count = np.zeros(n, dtype=int)
        self.fired_at = np.full(n, -1)
        self.slip_until = np.full(n, -1)

    def _cond(self):
        p = self.prog
        ncub = getattr(p, "n_cubes", 1)
        out = torch.zeros((self.env.num_envs,), dtype=torch.bool, device=self.env.device)
        for arm in ("left", "right"):
            support = C.TABLE_TOP_Z if arm == "left" else C.PLATFORM_TOP_Z
            for i in range(ncub):
                held = p._held(i, arm) if ncub > 1 else p.cube_held(arm)
                z = p.cube_pos(i)[:, 2] if ncub > 1 else p.cube_pos()[:, 2]
                lifted = z > support + C.CUBE_HALF_H + 0.025
                pick = torch.as_tensor((self.arm == arm) & (self.cube == i), device=out.device)
                out |= pick & held & lifted
        return out.cpu().numpy()

    def step(self, t: int, active: np.ndarray | None = None) -> None:
        armed = self.fired_at < 0
        if active is not None:
            armed &= active
        cond = self._cond()
        self.count = np.where(cond & armed, self.count + 1, self.count)
        fire = np.nonzero(armed & cond & (self.count > self.delay))[0]
        self.slip_until[fire] = t + 15
        self.fired_at[fire] = t

    def override(self, act: torch.Tensor, t: int) -> None:
        for e in np.flatnonzero(self.slip_until >= t):
            j = 5 if self.arm[e] == "left" else 12
            act[e, j], act[e, j + 1] = 2.8, -2.8
