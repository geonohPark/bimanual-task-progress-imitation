"""Scripted demonstrator for the cup task, one instance per env of a vectorized env.

The motions are the ones tuned in scripts/demo_cup_task.py (single env, 29/30). Here each env's
script is a Python generator: every call to step() computes that env's 14-D action from the
current state and yields, the driver stacks the actions of all envs into one env.step(), and the
generator resumes with the new state. This runs any number of envs in lockstep without turning
the closed-loop script into a vectorized state machine.

The stage to run is never fixed in advance. run() asks Progress.classify() what the scene needs
(A, B or C) and runs that routine; if the scene falls back to an earlier stage mid-routine (the
cube was knocked away), the routine is abandoned, the arms return home in joint space, and the
needed stage starts over. Nominal episodes go A -> B -> C exactly as the original script.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

import isaaclab.utils.math as PoseUtils

from ..tasks import base_env_cfg as C
from ..tasks import progress as P
from . import ik as oik

FINGER_MID_Y = -0.00165          # link5-frame offset of the midline between the finger pivots
HOME_RATE = 0.10                 # joint homing, action units per step at the fastest point (1.25 rad/s)


class Abort(Exception):
    """The scene no longer matches the running routine."""


@dataclass
class ExpertCfg:
    grasp_h: float = C.CUP_HEIGHT / 2.0
    grasp_depth: float = 0.057 + C.CUP_RADIUS   # link5 to cup axis: 8.5 cm for the 2.8 cm cup
    open: float = 4.0
    release_open: float = 2.5
    cup_squeeze: float = 1.2 if C.CUP_RADIUS > 0.03 else 0.8    # the 3-cube cup is heavier
    carry_speed: float = 1.0 if C.CUP_RADIUS > 0.03 else 1.5
    ori_weight: float = 0.3
    release_half: float = C.RAND["release"]
    max_retries: int = 3
    drop_clearance: float = 0.03      # cube bottom above the rim when let go


class BaseExpert:
    def __init__(self, env, e: int, ik7: dict, ik5, prog: P.Progress, cfg: ExpertCfg, rng: np.random.Generator):
        self.env, self.e, self.ik7, self.ik5, self.prog, self.cfg, self.rng = env, e, ik7, ik5, prog, cfg, rng
        self.device = env.device
        self.origin = env.scene.env_origins[e, :3]
        self.root_r = ik7["right"].robot.data.root_pos_w[e, :3].clone()
        self.up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self.grip_jid = {s: int(ik7[s].robot.find_joints("gripper_joint_1")[0][0]) for s in oik.ARMS}
        self.action = torch.zeros(14, device=self.device)
        self.cls = P.TRANSIT          # set by the driver every step
        self.p = P.PROG_TRANSIT       # progress index, set by the driver every step
        self.tcube = 0                # index of the cube the running stage works on
        self.substage = 1
        self.steps = 0
        self.done = False
        self.result = None            # "done" | "lost" | "gave_up"
        self.retries = 0
        self.aborts = 0
        self.routine_stage = None
        self._back = 0
        # per-arm command state
        self.servo = {s: oik.PoseServo(*ik7[s].eef_pose_w(e)) for s in oik.ARMS}
        self.jcmd = {s: self._joint_action(s) for s in oik.ARMS}   # None = IK mode
        self.right_link5 = False
        g0 = {s: float(ik7[s].robot.data.joint_pos[e, self.grip_jid[s]]) / oik.ACTION_SCALE for s in oik.ARMS}
        self.grip, self.grip_tgt = dict(g0), dict(g0)
        self.rate = {s: oik.GRIPPER_RATE for s in oik.ARMS}
        self.gen = self.run()

    # ---- low level -------------------------------------------------------------------------
    def _joint_action(self, arm):
        ik = self.ik7[arm]
        q = ik.robot.data.joint_pos[self.e, ik.joint_ids]
        return (q - ik.robot.data.default_joint_pos[self.e, ik.joint_ids]) / oik.ACTION_SCALE

    def active_ik(self, arm):
        return self.ik5 if (arm == "right" and self.right_link5) else self.ik7[arm]

    def use_ik(self, arm, link5=False):
        if self.jcmd[arm] is None and (arm == "left" or self.right_link5 == link5):
            return
        self.jcmd[arm] = None
        if arm == "right":
            self.right_link5 = link5
        self.servo[arm].reset(*self.active_ik(arm).eef_pose_w(self.e))

    def step(self, arm=None, p=None, q=None, speed=1.0):
        if arm is not None and p is not None:
            self.servo[arm].advance(p, q, speed=speed)
        a = torch.zeros(14, device=self.device)
        for i, side in enumerate(oik.ARMS):
            if self.jcmd[side] is not None:
                a[i * 7: i * 7 + 5] = self.jcmd[side]
            else:
                sv = self.servo[side]
                wgt = self.cfg.ori_weight if self.active_ik(side) is self.ik5 else 0.03
                a[i * 7: i * 7 + 5] = self.active_ik(side).action(sv.pos, sv.quat, self.e, wgt)
            g = self.grip[side]
            a[i * 7 + 5], a[i * 7 + 6] = g, -g
            self.grip[side] += float(np.clip(self.grip_tgt[side] - g, -self.rate[side], self.rate[side]))
        self.action = a
        self.steps += 1
        yield
        # Abandon the routine when the scene has fallen back to an earlier stage and stays there.
        if self.routine_stage is not None and self.p >= 0 and self.p < self.routine_stage:
            self._back += 1
            if self._back >= 5:
                self._back = 0
                raise Abort
        else:
            self._back = 0

    def eef(self, arm):
        return self.active_ik(arm).eef_pose_w(self.e)[0]

    def here(self, arm):
        sv = self.servo[arm]
        return sv.pos.clone(), sv.quat.clone()

    def move(self, arm, goal, grip=None, speed=1.0, tol=0.003, max_steps=500, rate=oik.GRIPPER_RATE):
        """goal = (pos, quat) or a callable returning one (closed loop). Ends when reached or stalled."""
        if grip is not None:
            self.grip_tgt[arm], self.rate[arm] = grip, rate
        trail = []
        for _ in range(max_steps):
            p, q = goal() if callable(goal) else goal
            yield from self.step(arm, p, q, speed)
            eef = self.eef(arm)
            sv = self.servo[arm]
            gripped = abs(self.grip[arm] - self.grip_tgt[arm]) < 1e-3
            if sv.reached(p, tol) and float(torch.norm(eef - sv.pos)) < max(tol, 0.004) and gripped:
                return
            trail.append(eef.clone())
            if (len(trail) > 15 and gripped and sv.reached(p, max(tol, 0.01))
                    and float(torch.norm(trail[-1] - trail[-16])) < 0.0008):
                return

    def hold(self, n):
        for _ in range(n):
            yield from self.step()

    def grip_to(self, arm, g, rate=oik.GRIPPER_RATE, extra=4):
        self.grip_tgt[arm], self.rate[arm] = g, rate
        for _ in range(int(math.ceil(abs(g - self.grip[arm]) / rate)) + extra):
            yield from self.step()

    def close_on_contact(self, arm, rate=0.06, blocked=0.06):
        """Close until the fingers are stopped by the object, then squeeze only slightly further
        (fully shut drives the fingers through the 3 mm cup wall)."""
        rob, jid = self.ik7[arm].robot, self.grip_jid[arm]
        self.rate[arm] = rate
        g = self.grip[arm]
        while g > oik.GRIPPER_SHUT:
            g = max(oik.GRIPPER_SHUT, g - rate)
            self.grip_tgt[arm] = g
            yield from self.step()
            if float(rob.data.joint_pos[self.e, jid]) - self.grip[arm] * oik.ACTION_SCALE > blocked:
                break
        actual = float(rob.data.joint_pos[self.e, jid])
        self.grip_tgt[arm] = max(oik.GRIPPER_SHUT, actual / oik.ACTION_SCALE - self.cfg.cup_squeeze)
        for _ in range(int(math.ceil(abs(self.grip_tgt[arm] - self.grip[arm]) / rate)) + 6):
            yield from self.step()

    def home(self, arm, grip=None, max_steps=250):
        """Return the arm to its nominal start pose in joint space (action 0), eased in and out."""
        start = self._joint_action(arm)
        self.jcmd[arm] = start.clone()
        if grip is not None:
            self.grip_tgt[arm], self.rate[arm] = grip, oik.GRIPPER_RATE
        n = max(1, int(math.ceil(float(start.abs().max()) / HOME_RATE * math.pi / 2)))
        for k in range(1, min(n, max_steps) + 1):
            self.jcmd[arm] = start * (1.0 + math.cos(math.pi * k / n)) / 2.0
            yield from self.step()
        self.jcmd[arm] = torch.zeros(5, device=self.device)
        for _ in range(60):
            if float(self._joint_action(arm).abs().max()) * oik.ACTION_SCALE < 0.03 \
                    and abs(self.grip[arm] - self.grip_tgt[arm]) < 1e-3:
                break
            yield from self.step()

    def at_home(self, arm, tol=0.06):
        return float(self._joint_action(arm).abs().max()) * oik.ACTION_SCALE < tol

    # ---- geometry --------------------------------------------------------------------------
    def w(self, xy, z):
        return torch.tensor([self.origin[0] + xy[0], self.origin[1] + xy[1], self.origin[2] + z], device=self.device)

    def cube_w(self):
        cubes = getattr(self.prog, "cubes", [self.prog.cube])
        return cubes[self.tcube].data.root_pos_w[self.e, :3].clone()

    def holding(self, arm) -> bool:
        """Is the target cube actually in this hand (a grip can slip right after a lift)?"""
        if hasattr(self.prog, "cubes"):
            return bool(self.prog._held(self.tcube, arm)[self.e])
        return bool(self.prog.cube_held(arm)[self.e])

    def pick_target(self, where: str) -> None:
        """Choose the cube the next stage works on: the first one still in the left zone (A) or
        the one on the platform (B). One-cube task: always cube 0."""
        if not hasattr(self.prog, "cubes"):
            self.tcube = 0
            return
        test = self.prog._in_zone if where == "zone" else self.prog._on_platform
        for i in range(self.prog.n_cubes):
            if bool(test(i)[self.e]) and not bool(self.prog._in_cup(i)[self.e]):
                self.tcube = i
                return

    def cup_w(self):
        return self.prog.cup.data.root_pos_w[self.e, :3].clone()

    def cube_grasp(self, arm, point, dz=0.0):
        pt = point.clone()
        pt[2] += dz
        return oik.grasp_pose(self.ik7[arm], arm, pt, self.e, self.device)

    def cup_grasp(self, cup_floor_w, dz=0.0):
        """link5 pose holding the cup's axis between the fingers at grasp_h, hand level with z up,
        finger axis along the right arm's vertical plane through the cup."""
        aim = cup_floor_w.clone()
        aim[2] += self.cfg.grasp_h
        x = aim - self.root_r
        x[2] = 0.0
        x = x / torch.norm(x)
        y = torch.linalg.cross(self.up, x)
        quat = PoseUtils.quat_from_matrix(torch.stack([x, y, self.up], dim=1).view(1, 3, 3))[0]
        pos = aim - x * self.cfg.grasp_depth - y * FINGER_MID_Y
        pos[2] += dz
        return pos, quat

    def level(self, p):
        """(p, quat): hand level, finger axis in the arm's own vertical plane through p (the only
        orientation a 5-DOF arm can reach there)."""
        x = p - self.root_r
        x[2] = 0.0
        x = x / torch.norm(x)
        y = torch.linalg.cross(self.up, x)
        return p, PoseUtils.quat_from_matrix(torch.stack([x, y, self.up], dim=1).view(1, 3, 3))[0]

    @staticmethod
    def lifted(pose, dz):
        p = pose[0].clone()
        p[2] += dz
        return p, pose[1]

    # ---- stages ----------------------------------------------------------------------------
    def stage_a(self):
        """[1] left picks the cube, [2] sets it on the platform and returns home."""
        self.substage = 1
        self.pick_target("zone")
        self.use_ik("left")
        cube0 = self.cube_w()
        yield from self.move("left", self.cube_grasp("left", cube0, 0.09), oik.GRIPPER_OPEN, speed=3.0, tol=0.045)
        yield from self.move("left", self.cube_grasp("left", self.cube_w()), oik.GRIPPER_OPEN, tol=0.01)
        yield from self.grip_to("left", oik.GRIPPER_SHUT)
        yield from self.move("left", self.lifted(self.here("left"), 0.10), speed=3.0, tol=0.045)
        yield from self.hold(10)
        if not self.holding("left"):
            # The grip slipped: carrying an empty hand to the platform only wastes time, and the
            # cube is back on the table. End the stage; run() retries it (after homing).
            return
        self.substage = 2
        jit = self.rng.uniform(-1.0, 1.0, size=2) * self.cfg.release_half
        release = self.w((C.RELEASE_XY[0] + jit[0], C.RELEASE_XY[1] + jit[1]), C.PLATFORM_TOP_Z + C.CUBE_HALF_H)
        yield from self.move("left", self.cube_grasp("left", release, 0.11), speed=3.0, tol=0.045)
        yield from self.move("left", self.cube_grasp("left", release, 0.003), tol=0.01)
        yield from self.grip_to("left", oik.GRIPPER_OPEN)
        # lift well clear before the joint-space return: with more cubes waiting in the zone a
        # low sweep knocks them off the table
        yield from self.move("left", self.lifted(self.here("left"), 0.14), speed=3.0, tol=0.05)
        yield from self.home("left", grip=oik.GRIPPER_SHUT)

    def stage_b(self):
        """[3] right picks the cube off the platform, [4] drops it into the cup."""
        self.substage = 3
        self.pick_target("platform")
        self.use_ik("right")
        yield from self.move("right", self.cube_grasp("right", self.cube_w(), 0.09), oik.GRIPPER_OPEN, speed=3.0, tol=0.045)
        yield from self.move("right", self.cube_grasp("right", self.cube_w()), oik.GRIPPER_OPEN, tol=0.01)
        yield from self.grip_to("right", oik.GRIPPER_SHUT)
        yield from self.move("right", self.lifted(self.here("right"), 0.08), speed=2.0, tol=0.03)
        yield from self.hold(10)
        if not self.holding("right"):
            # Slipped back onto the platform. Steering an empty hand "until the cube is over the
            # cup" drove it down into the cup and shoved the cup aside; stop and retry instead.
            return
        self.substage = 4
        drop = self.cup_w()
        drop[2] += C.CUP_HEIGHT + C.CUBE_HALF_H + self.cfg.drop_clearance
        # Arrive from above: a straight line from the lift point dips the fingers onto the rim and,
        # with the cup this close to the right base, the hand then shoves the cup while it steers.
        yield from self.move("right", self.cube_grasp("right", drop, 0.03), speed=2.0, tol=0.02)
        yield from self.move("right", self.cube_grasp("right", drop), speed=1.0, tol=0.01)
        drop_q = self.servo["right"].quat.clone()

        def over_cup():   # steer on the cube itself until it hangs over the cup's centre
            p = self.servo["right"].pos.clone()
            p += drop - self.cube_w()
            return p, drop_q

        yield from self.move("right", over_cup, speed=1.0, tol=0.003, max_steps=250)
        yield from self.grip_to("right", oik.GRIPPER_OPEN)
        yield from self.move("right", self.lifted(self.here("right"), 0.04), speed=2.0, tol=0.02)

    def stage_c(self):
        """[5] right grasps the cup level-handed at mid-body, [6] carries it to the pad."""
        self.substage = 5
        self.use_ik("right", link5=True)
        cfg = self.cfg
        cupf = self.cup_w()
        above = C.CUP_HEIGHT - cfg.grasp_h + 0.03
        yield from self.move("right", self.cup_grasp(cupf, dz=above), cfg.open, speed=2.0, tol=0.01)
        yield from self.move("right", self.cup_grasp(cupf), cfg.open, tol=0.003)
        yield from self.close_on_contact("right")
        p = self.servo["right"].pos.clone()
        p[2] += 0.04
        yield from self.move("right", self.level(p), tol=0.005)
        self.substage = 6
        carry_z = float(self.servo["right"].pos[2])
        target = self.prog.pad.data.root_pos_w[self.e, :3].clone()
        target[2] = self.origin[2] + C.TABLE_TOP_Z

        def carry():
            p = self.servo["right"].pos.clone()
            p[:2] += target[:2] - self.cup_w()[:2]
            p[2] = carry_z
            return self.level(p)

        yield from self.move("right", carry, speed=self.cfg.carry_speed, tol=0.004)
        q = self.prog.cup.data.root_quat_w[self.e]
        hang = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * float(q[1] ** 2 + q[2] ** 2))))
        gap = float(self.cup_w()[2] - target[2]) - C.CUP_RADIUS * math.sin(hang)
        p = self.servo["right"].pos.clone()
        p[2] -= gap + 0.002
        yield from self.move("right", self.level(p), tol=0.003)
        yield from self.grip_to("right", cfg.release_open, rate=0.03)
        yield from self.grip_to("right", cfg.open, rate=0.04)
        p = self.servo["right"].pos.clone()
        p[2] += C.CUP_HEIGHT - cfg.grasp_h + 0.04
        yield from self.move("right", self.level(p), speed=1.5, tol=0.01)
        x = p - self.root_r
        x[2] = 0.0
        p = p - x / torch.norm(x) * 0.05
        yield from self.move("right", self.level(p), speed=2.0, tol=0.02)

    # ---- top level -------------------------------------------------------------------------
    def run(self):
        """Run whatever stage the scene needs, judged by the progress index: a stage that ends
        without raising it is retried (after homing), a scene that falls below the value the
        running stage started from aborts it."""
        routines = (self.stage_a, self.stage_b, self.stage_c)
        tries = {}
        need_home = False
        while True:
            for _ in range(80):                      # wait out objects in motion
                if self.p != P.PROG_TRANSIT:
                    break
                yield from self.step()
            pv = self.p
            if pv < 0 or pv >= self.prog.done_progress:
                self.result = "done" if pv >= self.prog.done_progress else "lost"
                break
            c = self.prog.stage_of(pv)
            tries[pv] = tries.get(pv, 0) + 1
            if tries[pv] > 1:
                self.retries += 1
                need_home = True
            if tries[pv] > 1 + self.cfg.max_retries:
                self.result = "gave_up"
                break
            if need_home and c in (P.STAGE_A, P.STAGE_B):
                self.substage = 0
                self.routine_stage = None
                for arm in ("right", "left"):
                    if not self.at_home(arm):
                        yield from self.home(arm, grip=oik.GRIPPER_SHUT)
                need_home = False
            self.routine_stage = pv
            try:
                yield from routines[c]()
            except Abort:
                self.aborts += 1
                need_home = True
            self.routine_stage = None
            yield from self.hold(3)
        self.done = True
        while True:
            yield from self.step()
