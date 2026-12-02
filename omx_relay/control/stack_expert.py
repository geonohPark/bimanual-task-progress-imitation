"""Scripted demonstrator for the alternating stack (stack_env_cfg), one instance per env.

Same primitive as the relay expert (pick, lift, check the grip, carry, place by the cube, open,
lift, home) and the same progress-driven retries; only the stages differ. Every pick takes the
top cube of a pile and every place goes on top of a pile (M1, tower T, M2):

    [1] left : M1 -> T      [2] right: M2 -> T      [3] left : M2 -> M1
    [4] right: M1 -> M2     [5] left : T -> M2      [6] right: T -> M1

Placing aims at the actual top cube of the target pile (privileged, demonstrator only), so the
levels line up even when a lower one landed off-centre.
"""

from __future__ import annotations

import torch

from ..tasks import stack_env_cfg as S
from . import ik as oik
from .relay_expert import RelayExpert

STAGES = (("left", "M1", "T"), ("right", "M2", "T"), ("left", "M2", "M1"),
          ("right", "M1", "M2"), ("left", "T", "M2"), ("right", "T", "M1"))


class StackExpert(RelayExpert):
    def _cubes_env(self):
        return torch.stack([c.data.root_pos_w[self.e, :3] for c in self.prog.cubes]) - self.origin   # (3, 3)

    def _pile(self, name, exclude=None):
        """Indices of the cubes in a pile (resting within 4 cm of its mark, any level), lowest first."""
        P = self._cubes_env()
        t = torch.tensor(S.PILE_XY[name], device=self.device)
        idx = [i for i in range(len(P)) if i != exclude and float(torch.norm(P[i, :2] - t)) < 0.04
               and float(P[i, 2]) > S.CUBE_Z0 - 0.01 and float(P[i, 2]) < S.level_z(3) + 0.02]
        return sorted(idx, key=lambda i: float(P[i, 2]))

    def pick_cube(self, src: str):
        pile = self._pile(src)
        self.tcube = pile[-1] if pile else 0

    def dest(self, dst: str):
        pile = self._pile(dst, exclude=self.tcube)
        P = self._cubes_env()
        xy = P[pile[-1], :2] if pile else torch.tensor(S.PILE_XY[dst], device=self.device)
        return self.w((float(xy[0]), float(xy[1])), S.level_z(len(pile) + 1))

    def transfer(self, k: int):
        arm, src, dst = STAGES[k]
        self.substage = k + 1
        self.use_ik(arm)
        self.pick_cube(src)
        cube0 = self.cube_w()
        # a stacked cube is taken 6 mm above its centre: aimed at the centre, the finger tips
        # reached the cube below and the tower fell (once the physics blew up)
        up = 0.006 if float(cube0[2] - self.origin[2]) > S.level_z(1) + 0.01 else 0.0
        # approach, carry and leave 13-16 cm above the platform: at 9-10 cm the hand crossing the
        # middle of the platform swept the top cube off a two-cube tower
        yield from self.move(arm, self.cube_grasp(arm, cube0, 0.13), oik.GRIPPER_OPEN, speed=3.0, tol=0.045)
        yield from self.move(arm, self.cube_grasp(arm, self.cube_w(), up), oik.GRIPPER_OPEN, tol=0.01)
        yield from self.grip_to(arm, oik.GRIPPER_SHUT)
        yield from self.move(arm, self.lifted(self.here(arm), 0.13), speed=3.0, tol=0.045)
        yield from self.hold(10)
        if not self.holding(arm):
            return                                        # slipped: run() retries the stage
        onto = bool(self._pile(dst, exclude=self.tcube))           # placing on another cube
        dest = self.dest(dst)
        yield from self.move(arm, self.cube_grasp(arm, dest, 0.13), speed=3.0, tol=0.045)
        q = self.servo[arm].quat.clone()

        def steer(dz):
            def goal():
                tgt = dest.clone()
                tgt[2] += dz
                return self.servo[arm].pos + (tgt - self.cube_w()), q
            return goal

        yield from self.move(arm, steer(0.06), speed=1.5, tol=0.004, max_steps=200)
        if onto:
            # onto another cube: line up 2 cm above, then come down slowly to 4 mm and settle
            yield from self.move(arm, steer(0.02), speed=1.0, tol=0.002, max_steps=200)
            yield from self.move(arm, steer(0.004), speed=0.5, tol=0.002, max_steps=200)
            yield from self.hold(8)
        else:
            yield from self.move(arm, steer(0.008), speed=1.0, tol=0.003, max_steps=150)
        yield from self.grip_to(arm, oik.GRIPPER_OPEN)
        yield from self.move(arm, self.lifted(self.here(arm), 0.16), speed=3.0, tol=0.05)
        yield from self.home(arm, grip=oik.GRIPPER_SHUT)
