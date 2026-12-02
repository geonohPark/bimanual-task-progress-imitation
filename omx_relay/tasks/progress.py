"""Where the task stands, read from object state (vectorized over envs).

The stage split used throughout the project is defined here. Stages end at changes of
*possession* -- the moment an object is let go of or picked up -- because those are the points
where the scene itself says what has been achieved, independent of how the arm moved:

    A = [1]-[2]  left arm takes the cube from its spawn to the platform (and returns home)
    B = [3]-[4]  right arm takes the cube off the platform and drops it into the cup
    C = [5]-[6]  right arm carries the cup, cube inside, to the pad

classify() maps the scene to the stage that has to run next. The same mapping drives the scripted
demonstrator's retries and the learned stage manager, so "which stage now" never depends on
which controller is in charge. Simulator state stands in for a perception module here.
"""

from __future__ import annotations

import torch

from ..control.ik import GRASP_OFFSET
from . import base_env_cfg as C

STAGE_A, STAGE_B, STAGE_C, DONE, LOST, TRANSIT = 0, 1, 2, 3, 4, -1
STAGE_NAMES = ("A", "B", "C")
# Fine-grained label of each step in a demonstration ([1]..[6]); 0 = scripted homing.
SUBSTAGE_TO_STAGE = {1: STAGE_A, 2: STAGE_A, 3: STAGE_B, 4: STAGE_B, 5: STAGE_C, 6: STAGE_C}

# Left arm's pick zone on the table: the spawn area with margin. A cube resting here is the left
# arm's job; resting anywhere else on the table no arm is trained to recover.
LEFT_ZONE_HALF = 0.07


def _quat_apply(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


class Progress:
    def __init__(self, env):
        self.env = env
        s = env.scene
        self.cube, self.cup, self.pad = s["cube"], s["cup"], s["target_pad"]
        self.robots = {"left": s["robot_left"], "right": s["robot_right"]}
        self.link7 = {k: int(r.find_bodies("link7")[0][0]) for k, r in self.robots.items()}
        self.link5 = {k: int(r.find_bodies("link5")[0][0]) for k, r in self.robots.items()}
        self.grip_jid = {k: int(r.find_joints("gripper_joint_1")[0][0]) for k, r in self.robots.items()}
        self.offset = {k: torch.tensor(v, device=env.device) for k, v in GRASP_OFFSET.items()}
        self.origin = s.env_origins[:, :3]

    # ---- raw quantities (env frame) --------------------------------------------------------
    def cube_pos(self):
        return self.cube.data.root_pos_w[:, :3] - self.origin

    def cup_pos(self):
        return self.cup.data.root_pos_w[:, :3] - self.origin

    def pad_xy(self):
        return self.pad.data.root_pos_w[:, :2] - self.origin[:, :2]

    def grasp_point(self, arm):
        r = self.robots[arm]
        return (r.data.body_pos_w[:, self.link7[arm]] + _quat_apply(r.data.body_quat_w[:, self.link7[arm]],
                                                                    self.offset[arm].expand(self.origin.shape[0], 3))
                - self.origin)

    def hand_pos(self, arm):
        return self.robots[arm].data.body_pos_w[:, self.link5[arm]] - self.origin

    def gripper_opening(self, arm):
        """gripper_joint_1 angle (rad); 0 = shut, ~0.7 = wide open."""
        return self.robots[arm].data.joint_pos[:, self.grip_jid[arm]]

    def cup_tilt_cos(self):
        q = self.cup.data.root_quat_w
        return 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)

    # ---- predicates ------------------------------------------------------------------------
    def cube_still(self):
        return torch.norm(self.cube.data.root_lin_vel_w, dim=1) < 0.02

    def cube_on_platform(self):
        c = self.cube_pos()
        half = torch.tensor(C.PLATFORM_SIZE_XY, device=c.device) / 2
        ctr = torch.tensor(C.PLATFORM_CENTER_XY, device=c.device)
        return ((c[:, :2] - ctr).abs() < half).all(1) & ((c[:, 2] - (C.PLATFORM_TOP_Z + C.CUBE_HALF_H)).abs() < 0.01)

    def cube_on_table(self):
        return (self.cube_pos()[:, 2] - (C.TABLE_TOP_Z + C.CUBE_HALF_H)).abs() < 0.012

    def cube_in_left_zone(self):
        c = self.cube_pos()
        ctr = torch.tensor(C.CUBE_SPAWN_XY, device=c.device)
        return self.cube_on_table() & ((c[:, :2] - ctr).abs() < LEFT_ZONE_HALF).all(1)

    def cube_held(self, arm):
        c = self.cube_pos()
        near = torch.norm(c - self.grasp_point(arm), dim=1) < 0.05   # held: ~3.4 cm (offset is measured wide open)
        lifted = c[:, 2] > C.TABLE_TOP_Z + C.CUBE_HALF_H + 0.015
        return near & lifted & (self.gripper_opening(arm) < 0.45)

    def cube_in_cup(self):
        rel = self.cube_pos() - self.cup_pos()
        return ((torch.norm(rel[:, :2], dim=1) < C.CUP_RADIUS - C.CUP_WALL)
                & (rel[:, 2] > 0.0) & (rel[:, 2] < C.CUP_HEIGHT))

    def cup_upright(self, deg: float = 10.0):
        import math
        return self.cup_tilt_cos() > math.cos(math.radians(deg))

    def cup_on_pad(self):
        on_pad = torch.norm(self.cup_pos()[:, :2] - self.pad_xy(), dim=1) < C.TARGET_RADIUS
        return on_pad & (self.cup_pos()[:, 2] < C.TABLE_TOP_Z + 0.01) & self.cup_upright()

    def success(self):
        return self.cup_on_pad() & self.cube_in_cup()

    def classify(self) -> torch.Tensor:
        """Per env: the stage to run next (STAGE_A/B/C), DONE, LOST, or TRANSIT (object moving
        between hands/surfaces; keep whatever is running)."""
        n = self.origin.shape[0]
        out = torch.full((n,), TRANSIT, dtype=torch.long, device=self.env.device)
        still = self.cube_still()
        cup_down = ~self.cup_upright(30.0) & (self.cup_pos()[:, 2] < C.CUP_BASE_Z + 0.03)
        # order matters: later assignments win
        out[self.cube_on_table() & still] = LOST                       # resting where no arm recovers it
        out[self.cube_in_left_zone() & still] = STAGE_A
        out[self.cube_held("left")] = STAGE_A
        out[self.cube_on_platform() & still] = STAGE_B
        out[self.cube_held("right")] = STAGE_B
        out[self.cube_in_cup()] = STAGE_C
        out[cup_down] = LOST
        out[self.success()] = DONE
        return out


# ---- progress index (shared by the one- and three-cube tasks) ------------------------------
# One number per env that only grows while the task goes well. The supervisor and the scripted
# demonstrator compare it with the value a stage started from: higher = the stage achieved its
# goal, lower = the scene fell back. -1 = something is moving (wait), -2 = lost.
PROG_TRANSIT, PROG_LOST = -1, -2


def _progress_from_classify(c: torch.Tensor) -> torch.Tensor:
    return torch.where((c >= 0) & (c <= 3), c, torch.where(c == LOST, torch.full_like(c, PROG_LOST),
                                                            torch.full_like(c, PROG_TRANSIT)))


def _p1_progress(self):
    """One cube: A=0, B=1, C=2, done=3."""
    return _progress_from_classify(self.classify())


def _p1_stage_of(self, p: int) -> int:
    return min(int(p), 2)


Progress.progress = _p1_progress
Progress.stage_of = _p1_stage_of
Progress.done_progress = 3
Progress.n_cubes = 1


class Progress3(Progress):
    """N cubes (2-4; the study trains with 3): progress = 2 per cube in the cup, +1 while a cube
    waits for (or is in) the right hand; 2N = all in, carry the cup (C); 2N+1 = done.
    stage_of: even < 2N -> A, odd -> B."""

    def __init__(self, env):
        super().__init__(env)
        from . import cup3_env_cfg as C3
        self.cubes = [env.scene[n] for n in C3.CUBE3_NAMES]
        self.n_cubes = len(self.cubes)
        self.done_progress = 2 * self.n_cubes + 1
        self.cube = self.cubes[0]
        self.zone_c = torch.tensor(C3.ZONE3_CENTER, device=env.device)
        self.zone_h = torch.tensor(C3.ZONE3_HALF, device=env.device)

    def stage_of(self, p: int) -> int:
        p = int(p)
        return STAGE_C if p >= 2 * self.n_cubes else p % 2

    # per-cube quantities ----------------------------------------------------------------------
    def cube_pos(self, i: int = 0):
        return self.cubes[i].data.root_pos_w[:, :3] - self.origin

    def _still(self, i):
        return torch.norm(self.cubes[i].data.root_lin_vel_w, dim=1) < 0.02

    def _on_platform(self, i):
        c = self.cube_pos(i)
        half = torch.tensor(C.PLATFORM_SIZE_XY, device=c.device) / 2
        ctr = torch.tensor(C.PLATFORM_CENTER_XY, device=c.device)
        return ((c[:, :2] - ctr).abs() < half).all(1) & ((c[:, 2] - (C.PLATFORM_TOP_Z + C.CUBE_HALF_H)).abs() < 0.01)

    def _on_table(self, i):
        return (self.cube_pos(i)[:, 2] - (C.TABLE_TOP_Z + C.CUBE_HALF_H)).abs() < 0.012

    def _in_zone(self, i):
        c = self.cube_pos(i)
        return self._on_table(i) & ((c[:, :2] - self.zone_c).abs() < self.zone_h).all(1)

    def _held(self, i, arm):
        c = self.cube_pos(i)
        near = torch.norm(c - self.grasp_point(arm), dim=1) < 0.05
        lifted = c[:, 2] > C.TABLE_TOP_Z + C.CUBE_HALF_H + 0.015
        return near & lifted & (self.gripper_opening(arm) < 0.45)

    def _in_cup(self, i):
        rel = self.cube_pos(i) - self.cup_pos()
        return ((torch.norm(rel[:, :2], dim=1) < C.CUP_RADIUS - C.CUP_WALL)
                & (rel[:, 2] > 0.0) & (rel[:, 2] < C.CUP_HEIGHT + 0.01))

    def n_in_cup(self):
        return sum(self._in_cup(i).long() for i in range(self.n_cubes))

    def _all(self, f):
        out = f(0)
        for i in range(1, self.n_cubes):
            out = out & f(i)
        return out

    def _any(self, f):
        out = f(0)
        for i in range(1, self.n_cubes):
            out = out | f(i)
        return out

    # aggregate versions of the one-cube queries (used by the evaluator and the perturbations)
    def cube_still(self):
        return self._all(self._still)

    def cube_held(self, arm):
        return self._any(lambda i: self._held(i, arm))

    def cube_on_platform(self):
        return self._any(self._on_platform)

    def cube_in_cup(self):
        return self.n_in_cup() == self.n_cubes

    def cube_in_left_zone(self):
        return self._any(self._in_zone)

    def success(self):
        return self.cup_on_pad() & (self.n_in_cup() == self.n_cubes)

    def progress(self):
        n = self.origin.shape[0]
        dev = self.env.device
        n_in = self.n_in_cup()
        waiting_b = torch.zeros(n, dtype=torch.bool, device=dev)
        loose = torch.zeros(n, dtype=torch.bool, device=dev)       # a cube moving, not in a hand
        lost = torch.zeros(n, dtype=torch.bool, device=dev)
        N = self.n_cubes
        for i in range(N):
            inc = self._in_cup(i)
            held_r, held_l = self._held(i, "right"), self._held(i, "left")
            on_plat = self._on_platform(i) & self._still(i)
            waiting_b |= (on_plat | held_r) & ~inc
            resting = self._on_table(i) | self._on_platform(i)
            loose |= ~inc & ~held_l & ~held_r & (~resting | ~self._still(i))
            lost |= ~inc & self._on_table(i) & self._still(i) & ~self._in_zone(i)
        p = 2 * n_in + waiting_b.long()
        p = torch.where(n_in == N, torch.full_like(p, 2 * N), p)
        p = torch.where(self.success(), torch.full_like(p, 2 * N + 1), p)
        cup_down = ~self.cup_upright(30.0) & (self.cup_pos()[:, 2] < C.CUP_BASE_Z + 0.03)
        p = torch.where(loose & (n_in < N), torch.full_like(p, PROG_TRANSIT), p)
        p = torch.where(lost | cup_down, torch.full_like(p, PROG_LOST), p)
        return p

    def classify(self):
        p = self.progress()
        out = torch.full_like(p, TRANSIT)
        out[p == PROG_LOST] = LOST
        ok = p >= 0
        st = torch.where(p >= 2 * self.n_cubes, torch.full_like(p, STAGE_C), p % 2)
        out[ok] = st[ok]
        out[p == 2 * self.n_cubes + 1] = DONE
        return out


def make_progress(env):
    """Progress tracker matching the env (three cubes if the scene has cube_2)."""
    import os
    return Progress3(env) if (os.environ.get("OMX_TASK") == "cup3" or "cube_1" in env.scene.keys()) else Progress(env)


class RelayProgress:
    """Cube relay (relay_env_cfg): progress needs memory, because the scene after [1] and after
    [3] is the same (cube on the platform) and the final scene equals the first. The cube's route
    is tracked: left spot -> platform (1) -> right spot (2) -> platform (3) -> left spot (4 = done).
    Ground truth for labels and scoring only; no policy sees it."""

    done_progress = 4
    n_cubes = 1
    cup = None

    def __init__(self, env):
        from . import relay_env_cfg as R
        self.env = env
        s = env.scene
        self.cube = s["cube"]
        self.robots = {"left": s["robot_left"], "right": s["robot_right"]}
        self.link7 = {k: int(r.find_bodies("link7")[0][0]) for k, r in self.robots.items()}
        self.link5 = {k: int(r.find_bodies("link5")[0][0]) for k, r in self.robots.items()}
        self.grip_jid = {k: int(r.find_joints("gripper_joint_1")[0][0]) for k, r in self.robots.items()}
        self.offset = {k: torch.tensor(v, device=env.device) for k, v in GRASP_OFFSET.items()}
        self.origin = s.env_origins[:, :3]
        self.spots = {"left": torch.tensor(R.LEFT_SPOT, device=env.device),
                      "right": torch.tensor(R.RIGHT_SPOT, device=env.device)}
        self.spot_half = R.SPOT_HALF
        self.spot_radius = R.SPOT_RADIUS
        self.memory = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, ids=None):
        if ids is None:
            self.memory.zero_()
        else:
            self.memory[ids] = 0

    def stage_of(self, p: int) -> int:
        return min(int(p), 3)

    # quantities (env frame) -------------------------------------------------------------------
    def cube_pos(self, i: int = 0):
        return self.cube.data.root_pos_w[:, :3] - self.origin

    def grasp_point(self, arm):
        r = self.robots[arm]
        q = r.data.body_quat_w[:, self.link7[arm]]
        return r.data.body_pos_w[:, self.link7[arm]] + _quat_apply(q, self.offset[arm].expand(self.origin.shape[0], 3)) \
            - self.origin

    def hand_pos(self, arm):
        return self.robots[arm].data.body_pos_w[:, self.link5[arm]] - self.origin

    def gripper_opening(self, arm):
        return self.robots[arm].data.joint_pos[:, self.grip_jid[arm]]

    def cube_still(self):
        return torch.norm(self.cube.data.root_lin_vel_w, dim=1) < 0.02

    def cube_on_table(self):
        return (self.cube_pos()[:, 2] - (C.TABLE_TOP_Z + C.CUBE_HALF_H)).abs() < 0.012

    def cube_on_platform(self):
        c = self.cube_pos()
        half = torch.tensor(C.PLATFORM_SIZE_XY, device=c.device) / 2
        ctr = torch.tensor(C.PLATFORM_CENTER_XY, device=c.device)
        return ((c[:, :2] - ctr).abs() < half).all(1) & ((c[:, 2] - (C.PLATFORM_TOP_Z + C.CUBE_HALF_H)).abs() < 0.01)

    def at_spot(self, side):
        """Cube resting on the table with its centre inside the drawn circle."""
        c = self.cube_pos()
        return self.cube_on_table() & (torch.norm(c[:, :2] - self.spots[side], dim=1) < self.spot_radius)

    def near_spot(self, side):
        c = self.cube_pos()
        return self.cube_on_table() & ((c[:, :2] - self.spots[side]).abs() < self.spot_half).all(1)

    def cube_held(self, arm):
        c = self.cube_pos()
        near = torch.norm(c - self.grasp_point(arm), dim=1) < 0.05
        lifted = c[:, 2] > C.TABLE_TOP_Z + C.CUBE_HALF_H + 0.015
        return near & lifted & (self.gripper_opening(arm) < 0.45)

    # progress -------------------------------------------------------------------------------
    def progress(self):
        still = self.cube_still()
        held = self.cube_held("left") | self.cube_held("right")
        at_l, at_r, on_h = self.at_spot("left") & still, self.at_spot("right") & still, self.cube_on_platform() & still
        m = self.memory
        m = torch.where((m == 0) & on_h, torch.ones_like(m), m)
        m = torch.where((m == 1) & at_r, torch.full_like(m, 2), m)
        m = torch.where((m == 2) & on_h, torch.full_like(m, 3), m)
        m = torch.where((m == 3) & at_l, torch.full_like(m, 4), m)
        self.memory = m
        resting = (self.cube_on_table() | self.cube_on_platform()) & still
        near = self.near_spot("left") | self.near_spot("right")
        lost = (resting & ~near & ~on_h) | (self.cube_pos()[:, 2] < C.TABLE_TOP_Z - 0.03)
        out = torch.where(~resting & ~held, torch.full_like(m, PROG_TRANSIT), m)
        return torch.where(lost, torch.full_like(m, PROG_LOST), out)

    def success(self):
        return (self.memory == 4) & self.at_spot("left") & self.cube_still()

    def classify(self):
        p = self.progress()
        return torch.where(p == PROG_LOST, torch.full_like(p, LOST), torch.full_like(p, TRANSIT))


class StackProgress(RelayProgress):
    """Alternating stack (stack_env_cfg): the scene state is the height of the three piles
    (M1, tower, M2). Progress memory advances along the fixed route of states when the scene comes
    to rest in the next one; the route passes the same states twice (after [1] and [5], after [2]
    and [4]), so only the memory tells the two passes apart.

    progress(): memory 0..6 at rest, PROG_TRANSIT while a cube moves or is held, PROG_LOST when a
    cube rests off the route (table, far from every mark, or crooked on a pile)."""

    ROUTE = ((1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 2, 0), (0, 2, 1), (0, 1, 2), (1, 0, 2))
    done_progress = 6

    def __init__(self, env):
        from . import stack_env_cfg as S
        super().__init__(env)
        self.S = S
        self.cubes = [env.scene[nm] for nm in S.CUBE_NAMES]
        self.n_cubes = len(self.cubes)
        self.cube = self.cubes[0]
        dev = env.device
        self.marks = torch.tensor([S.PILE_XY[k] for k in S.PILES], device=dev)          # (3, 2)
        self.route = torch.tensor(self.ROUTE, device=dev)                                # (7, 3)
        self.state = torch.zeros(env.num_envs, 3, dtype=torch.long, device=dev)

    def stage_of(self, p: int) -> int:
        return min(int(p), 5)

    def cube_pos(self, i: int = 0):
        return self.cubes[i].data.root_pos_w[:, :3] - self.origin

    def _all_pos(self):
        return torch.stack([self.cube_pos(i) for i in range(self.n_cubes)], 1)           # (n, 3, 3)

    def _still_all(self):
        v = torch.stack([torch.norm(c.data.root_lin_vel_w, dim=1) for c in self.cubes], 1)
        return (v < 0.02).all(1)

    def _held(self, i, arm):
        c = self.cube_pos(i)
        near = torch.norm(c - self.grasp_point(arm), dim=1) < 0.05
        lifted = c[:, 2] > C.TABLE_TOP_Z + C.CUBE_HALF_H + 0.015
        return near & lifted & (self.gripper_opening(arm) < 0.45)

    def cube_held(self, arm):
        return torch.stack([self._held(i, arm) for i in range(self.n_cubes)], 0).any(0)

    def scene_state(self):
        """(n, 3) pile heights (M1, T, M2); (n,) every cube in a pile; (n,) a cube resting off the
        route; (n,) some cube in a hand."""
        S = self.S
        P = self._all_pos()
        n = P.shape[0]
        ar = torch.arange(n, device=P.device)
        on_plat = (P[..., 2] - S.CUBE_Z0).abs() < 0.01                                   # (n, 3)
        placed = torch.zeros(n, self.n_cubes, dtype=torch.bool, device=P.device)
        heights = []
        for m in range(3):
            h = torch.zeros(n, dtype=torch.long, device=P.device)
            below = self.marks[m].expand(n, 2).clone()
            for k in range(1, 4):
                if k == 1:
                    ok = on_plat & (torch.norm(P[..., :2] - self.marks[m], dim=-1) < S.PILE_TOL)
                else:
                    ok = ((P[..., 2] - S.level_z(k)).abs() < 0.01) & \
                         (torch.norm(P[..., :2] - below[:, None], dim=-1) < S.STACK_TOL)
                ok = ok & ~placed & (h == k - 1)[:, None]
                has = ok.any(1)
                idx = ok.float().argmax(1)
                below = torch.where(has[:, None], P[ar, idx, :2], below)
                placed = placed | (ok & (torch.arange(self.n_cubes, device=P.device)[None] == idx[:, None]) & has[:, None])
                h = torch.where(has, h + 1, h)
            heights.append(h)
        state = torch.stack(heights, 1)
        held_c = torch.stack([self._held(i, a) for i in range(self.n_cubes) for a in ("left", "right")], 1) \
            .view(n, self.n_cubes, 2).any(-1)
        d_mark = torch.norm(P[:, :, None, :2] - self.marks[None, None], dim=-1).min(-1).values
        near_mark = (d_mark < 0.04) & (P[..., 2] > S.CUBE_Z0 - 0.01) & (P[..., 2] < S.level_z(3) + 0.02)
        stray = ~placed & ~held_c & ~near_mark
        fallen = (P[..., 2] < C.TABLE_TOP_Z - 0.03).any(1)
        lost = (stray.any(1) & self._still_all()) | fallen
        return state, placed.all(1), lost, held_c.any(1)

    def progress(self):
        state, allplaced, lost, held = self.scene_state()
        rest = self._still_all() & allplaced & ~held
        m = self.memory
        nxt = self.route[torch.clamp(m + 1, max=6)]
        adv = rest & (m < 6) & (state == nxt).all(1)
        self.memory = torch.where(adv, m + 1, m)
        self.state = state
        out = torch.where(rest, self.memory, torch.full_like(m, PROG_TRANSIT))
        return torch.where(lost, torch.full_like(m, PROG_LOST), out)

    def success(self):
        state, allplaced, lost, held = self.scene_state()
        return (self.memory == 6) & (state == self.route[6]).all(1) & allplaced & ~held & self._still_all()


def make_progress_any(env):
    import os
    if os.environ.get("OMX_TASK") == "stack":
        return StackProgress(env)
    if os.environ.get("OMX_TASK") == "relay":
        return RelayProgress(env)
    return make_progress(env)
