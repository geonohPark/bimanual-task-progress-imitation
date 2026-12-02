"""Scripted demonstrator for the cube relay (relay_env_cfg), one instance per env.

Reuses BaseExpert's machinery (generator stepping, pose servo, IK, cube grasp, homing) and its
progress-driven top level: run() asks the progress tracker which stage the scene needs and runs
it; a stage that ends without advancing progress is retried after homing. Every stage is the same
primitive -- pick the cube where it is, put it down at a destination, return home:

    stage 0  left  : left spot -> platform        stage 2  right : right spot -> platform
    stage 1  right : platform  -> right spot      stage 3  left  : platform   -> left spot
"""

from __future__ import annotations

import numpy as np

from ..tasks import base_env_cfg as C
from ..tasks import relay_env_cfg as R
from ..tasks import progress as P
from . import ik as oik
from .expert import Abort, BaseExpert

# (arm, destination xy, destination surface z, substage label)
STAGES = (("left", C.RELEASE_XY, C.PLATFORM_TOP_Z, 1),
          ("right", R.RIGHT_SPOT, C.TABLE_TOP_Z, 2),
          ("right", C.RELEASE_XY, C.PLATFORM_TOP_Z, 3),
          ("left", R.LEFT_SPOT, C.TABLE_TOP_Z, 4))
PLACE_JITTER = 0.015


class RelayExpert(BaseExpert):
    def pick_target(self, where: str) -> None:
        self.tcube = 0

    def holding(self, arm) -> bool:
        return bool(self.prog.cube_held(arm)[self.e])

    def transfer(self, k: int):
        arm, dest_xy, dest_z, label = STAGES[k]
        self.substage = label
        self.use_ik(arm)
        cube0 = self.cube_w()
        yield from self.move(arm, self.cube_grasp(arm, cube0, 0.09), oik.GRIPPER_OPEN, speed=3.0, tol=0.045)
        yield from self.move(arm, self.cube_grasp(arm, self.cube_w()), oik.GRIPPER_OPEN, tol=0.01)
        yield from self.grip_to(arm, oik.GRIPPER_SHUT)
        yield from self.move(arm, self.lifted(self.here(arm), 0.10), speed=3.0, tol=0.045)
        yield from self.hold(10)
        if not self.holding(arm):
            return                                        # slipped: run() retries the stage
        jit = self.rng.uniform(-1.0, 1.0, size=2) * PLACE_JITTER
        dest = self.w((dest_xy[0] + jit[0], dest_xy[1] + jit[1]), dest_z + C.CUBE_HALF_H)
        yield from self.move(arm, self.cube_grasp(arm, dest, 0.11), speed=3.0, tol=0.045)
        # Place by the cube, not the hand: the cube never sits in the gripper exactly where the
        # grasp model assumes (the right arm put it 3-6 cm off the platform target, out of the
        # left arm's reach), so steer until the cube itself is over / at the destination.
        q = self.servo[arm].quat.clone()

        def steer(dz):
            def goal():
                tgt = dest.clone()
                tgt[2] += dz
                return self.servo[arm].pos + (tgt - self.cube_w()), q
            return goal

        yield from self.move(arm, steer(0.06), speed=1.5, tol=0.004, max_steps=200)
        # Stop 8 mm above the surface and let it drop: steering to 4 mm kept pushing a cube that
        # was already touching the platform, the fingers were forced open and PhysX reported a
        # negative finger angle (seen in a recorded demo).
        yield from self.move(arm, steer(0.008), speed=1.0, tol=0.003, max_steps=150)
        yield from self.grip_to(arm, oik.GRIPPER_OPEN)
        yield from self.move(arm, self.lifted(self.here(arm), 0.14), speed=3.0, tol=0.05)
        yield from self.home(arm, grip=oik.GRIPPER_SHUT)

    def run(self):
        tries = {}
        need_home = False
        while True:
            for _ in range(80):
                if self.p != P.PROG_TRANSIT:
                    break
                yield from self.step()
            pv = self.p
            if pv < 0 or pv >= self.prog.done_progress:
                self.result = "done" if pv >= self.prog.done_progress else "lost"
                break
            tries[pv] = tries.get(pv, 0) + 1
            if tries[pv] > 1:
                self.retries += 1
                need_home = True
            if tries[pv] > 1 + self.cfg.max_retries:
                self.result = "gave_up"
                break
            if need_home:
                self.substage = 0
                self.routine_stage = None
                for arm in ("right", "left"):
                    if not self.at_home(arm):
                        yield from self.home(arm, grip=oik.GRIPPER_SHUT)
                need_home = False
            self.routine_stage = pv
            try:
                yield from self.transfer(int(pv))
            except Abort:
                self.aborts += 1
                need_home = True
            self.routine_stage = None
            yield from self.hold(3)
        self.done = True
        while True:
            yield from self.step()
