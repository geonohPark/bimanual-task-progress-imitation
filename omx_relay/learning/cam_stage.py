"""Stage estimate from the top camera: where is the cube resting, and in what order has it been there.

A small CNN classifies each frame by the cube's location -- left spot, platform, right spot, or
elsewhere (in a hand / moving). Labels come from the recorded cube position, so no hand labelling;
at run time it sees only the image. The stage counter then follows the route
    left spot -> platform (1) -> right spot (2) -> platform (3) -> left spot (4)
advancing when the next location on the route has been seen for DEBOUNCE consecutive frames.
"Platform" appears twice on the route; the counter's memory tells the two apart, which a single
frame cannot.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..tasks import base_env_cfg as C
from ..tasks import relay_env_cfg as R

LEFT, PLATFORM, RIGHT, OTHER = 0, 1, 2, 3
ROUTE = (PLATFORM, RIGHT, PLATFORM, LEFT)          # location that completes stage k
DEBOUNCE = 8


def location_labels(cube_xyz: np.ndarray) -> np.ndarray:
    """(T, 3) cube position in the env frame -> (T,) location class."""
    c = cube_xyz
    on_table = np.abs(c[:, 2] - (C.TABLE_TOP_Z + C.CUBE_HALF_H)) < 0.012
    on_plat = (np.abs(c[:, 0] - C.PLATFORM_CENTER_XY[0]) < C.PLATFORM_SIZE_XY[0] / 2) \
        & (np.abs(c[:, 1] - C.PLATFORM_CENTER_XY[1]) < C.PLATFORM_SIZE_XY[1] / 2) \
        & (np.abs(c[:, 2] - (C.PLATFORM_TOP_Z + C.CUBE_HALF_H)) < 0.01)
    near = lambda s: on_table & (np.abs(c[:, :2] - np.array(s)).max(1) < R.SPOT_HALF)
    out = np.full(len(c), OTHER, dtype=np.int64)
    out[near(R.LEFT_SPOT)] = LEFT
    out[near(R.RIGHT_SPOT)] = RIGHT
    out[on_plat] = PLATFORM
    return out


class CubeLocNet(nn.Module):
    """~0.1 M parameters; input (B, 3, 96, 160) float in [0, 1]."""

    def __init__(self, n_cls=4, w=32):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, w), blk(w, w), blk(w, 2 * w), blk(2 * w, 2 * w), blk(2 * w, 2 * w))
        self.head = nn.Linear(2 * w * 3 * 5, n_cls)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


class CamStage:
    def __init__(self, ckpt: str, n_envs: int, device):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.net = CubeLocNet(**ck.get("cfg", {})).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.stage = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.run = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.route = torch.tensor(ROUTE, device=device)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.stage[ids] = 0
        self.run[ids] = 0

    @torch.no_grad()
    def update(self, image: torch.Tensor) -> torch.Tensor:
        """image (n, H, W, 3) uint8 for all envs -> stage (n,), 0..4."""
        loc = self.net(image.permute(0, 3, 1, 2).float() / 255.0).argmax(1)
        return self.update_loc(loc)

    def update_loc(self, loc: torch.Tensor) -> torch.Tensor:
        want = self.route[self.stage.clamp(max=3)]
        hit = (loc == want) & (self.stage < 4)
        self.run = torch.where(hit, self.run + 1, torch.zeros_like(self.run))
        adv = self.run >= DEBOUNCE
        self.stage = torch.where(adv, self.stage + 1, self.stage)
        self.run = torch.where(adv, torch.zeros_like(self.run), self.run)
        return self.stage
