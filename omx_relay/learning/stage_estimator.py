"""Stage estimate from the gripper joints only (no camera, no simulator state).

A hand that holds a cube stops its fingers on it (~0.3 rad); closing on nothing goes to ~0 and
an open hand is ~0.7. A *release* is a finger that has rested in the holding band for a while and
then opens wide. The relay task's stages end with releases by the arms in a fixed order
(left, right, right, left), so the stage is the number of releases made by the arm whose turn it
is; a release by the other arm does not advance it. The cost is a few comparisons per step.

Used three ways, all with the same rule: to label the demonstrations for the stage-aware policies,
to run those policies online, and offline against the ground-truth route to measure its accuracy.
"""

from __future__ import annotations

import numpy as np
import torch

FINGER_IDX = {"left": 5, "right": 12}          # gripper_joint_1 of each arm in the 14-D qpos
HOLD_LO, HOLD_HI, OPEN = 0.18, 0.45, 0.62      # rad
EMPTY = 0.08                                   # a close this far is on nothing (disarms; grasps dip to ~0.17)
MIN_HOLD = 15                                  # steps in the holding band before an opening counts
OPEN_STEPS = 3                                 # ... and the finger must stay wide open this long
# (right after a grasp the fingers bounce open to ~0.56 rad for a few steps; a real release opens
#  to ~0.70 and stays -- a single 0.55 threshold counted the bounce as a release)
# A grasp only counts if the finger came DOWN into the holding band from wide open ("armed"):
# a learned policy opens a shut gripper slowly (temporal ensembling), and the finger rising from
# 0 to 0.7 rad spent >15 steps in the band, which the first version counted as a hold + release.
RELAY_ORDER = ("left", "right", "right", "left")
STACK_ORDER = ("left", "right", "left", "right", "left", "right")     # alternating stack (stack_env_cfg)
ORDERS = {"relay": RELAY_ORDER, "stack": STACK_ORDER}


class GripEventStage:
    def __init__(self, n_envs: int, device, order=RELAY_ORDER):
        self.order = order
        self.n_stages = len(order)
        self.stage = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.hold = {a: torch.zeros(n_envs, dtype=torch.long, device=device) for a in FINGER_IDX}
        self.open = {a: torch.zeros(n_envs, dtype=torch.long, device=device) for a in FINGER_IDX}
        self.armed = {a: torch.zeros(n_envs, dtype=torch.bool, device=device) for a in FINGER_IDX}

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.stage[ids] = 0
        for a in self.hold:
            self.hold[a][ids] = 0
            self.open[a][ids] = 0

    def update(self, qpos: torch.Tensor) -> torch.Tensor:
        """qpos (n, 14) this step -> stage (n,), 0..n_stages (n_stages = all done)."""
        for arm, j in FINGER_IDX.items():
            f = qpos[:, j]
            holding = (f > HOLD_LO) & (f < HOLD_HI)
            self.open[arm] = torch.where(f > OPEN, self.open[arm] + 1, torch.zeros_like(self.open[arm]))
            released = (self.hold[arm] >= MIN_HOLD) & (self.open[arm] >= OPEN_STEPS)
            turn = torch.tensor([self.order[min(int(s), self.n_stages - 1)] == arm for s in self.stage],
                                device=qpos.device) & (self.stage < self.n_stages)
            self.stage = torch.where(released & turn, self.stage + 1, self.stage)
            # count up while holding after closing from open; an empty close (finger < HOLD_LO) or a
            # release resets
            h = torch.where(holding & self.armed[arm], self.hold[arm] + 1, self.hold[arm])
            h = torch.where((f < HOLD_LO) | released, torch.zeros_like(h), h)
            self.hold[arm] = h
            self.armed[arm] = (self.armed[arm] | (f > OPEN)) & ~(f < EMPTY)
        return self.stage


def estimate_sequence(qpos: np.ndarray, order=RELAY_ORDER) -> np.ndarray:
    """Offline: stage estimate for every step of one recorded episode (T, 14) -> (T,)."""
    est = GripEventStage(1, "cpu", order)
    out = np.zeros(len(qpos), dtype=np.int64)
    for t in range(len(qpos)):
        out[t] = int(est.update(torch.as_tensor(qpos[t:t + 1], dtype=torch.float32))[0])
    return out
