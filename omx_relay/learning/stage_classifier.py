"""Image-based scene classifier for the stage supervisor (replaces simulator ground truth).

The supervisor needs two things from the scene: which sub-task it calls for next, and whether an
object is in a hand (a stage may only be timed out with empty hands). In simulation both can be
read off the object state (omx_relay.tasks.progress); a policy cannot, so comparing a monolithic
policy that sees only the camera with a supervisor that reads ground truth would be unfair. This
module learns the same two outputs from the camera image and the joint angles alone. Ground truth
is used only to make the training labels.

Labels are derived from the recorded object state and sub-stage label of each demo step with the
same rules as progress.classify(). Grasp state is not recorded, so "cube in the air" is assigned to
the stage that was running. Constants mirror base_env_cfg (kept literal so this module
loads without Isaac Sim).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops.misc import FrozenBatchNorm2d

CLASSES = ("A", "B", "C", "DONE", "TRANSIT")      # indices 0..2 match progress.STAGE_A/B/C
DONE_IDX, TRANSIT_IDX = 3, 4

TABLE_TOP_Z = -0.07255
CUBE_HALF_H = 0.0309507 / 2
PLATFORM_TOP_Z = TABLE_TOP_Z + 0.03
PLATFORM_CENTER = np.array([-0.3643, 0.325])
PLATFORM_HALF = np.array([0.145, 0.185]) / 2
CUBE_SPAWN_XY = np.array([-0.08935, 0.47820])
LEFT_ZONE_HALF = 0.07
CUP_INNER_R = (0.035 if __import__("os").environ.get("OMX_TASK") == "cup3" else 0.028) - 0.003
CUP_HEIGHT = 0.105 if __import__("os").environ.get("OMX_TASK") == "cup3" else 0.085
TARGET_RADIUS = 0.04


def scene_labels(state: np.ndarray, substage: np.ndarray):
    """state (T, 12): cube xyz, cup xyz, cup quat wxyz, pad xy. Returns (stage class, in_hand)."""
    cube, cup, q, pad = state[:, 0:3], state[:, 3:6], state[:, 6:10], state[:, 10:12]
    rel = cube - cup
    in_cup = (np.linalg.norm(rel[:, :2], axis=1) < CUP_INNER_R) & (rel[:, 2] > 0) & (rel[:, 2] < CUP_HEIGHT)
    upright = (1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)) > np.cos(np.radians(10))
    on_pad = (np.linalg.norm(cup[:, :2] - pad, axis=1) < TARGET_RADIUS) & (cup[:, 2] < TABLE_TOP_Z + 0.01) & upright
    on_plat = (np.abs(cube[:, :2] - PLATFORM_CENTER) < PLATFORM_HALF).all(1) & \
        (np.abs(cube[:, 2] - (PLATFORM_TOP_Z + CUBE_HALF_H)) < 0.01)
    on_table = np.abs(cube[:, 2] - (TABLE_TOP_Z + CUBE_HALF_H)) < 0.012
    in_zone = on_table & (np.abs(cube[:, :2] - CUBE_SPAWN_XY) < LEFT_ZONE_HALF).all(1)
    resting = on_plat | on_table | in_cup
    cup_lifted = cup[:, 2] > cup[0, 2] + 0.01

    y = np.full(len(state), TRANSIT_IDX)
    air = ~resting
    y[air & np.isin(substage, (1, 2))] = 0
    y[air & np.isin(substage, (3, 4))] = 1
    y[in_zone] = 0
    y[on_plat] = 1
    y[in_cup] = 2
    y[in_cup & on_pad] = DONE_IDX
    in_hand = air | cup_lifted
    return y, in_hand


def scene_labels3(state: np.ndarray, substage: np.ndarray):
    """Three cubes. state (T, 18): 3 x cube xyz, cup xyz, cup quat, pad xy. Returns (progress class
    0..7 or TRANSIT3, in_hand) with the rules of progress.Progress3 (grasp state from the label)."""
    cubes = [state[:, 3 * i:3 * i + 3] for i in range(3)]
    cup, q, pad = state[:, 9:12], state[:, 12:16], state[:, 16:18]
    upright = (1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)) > np.cos(np.radians(10))
    on_pad = (np.linalg.norm(cup[:, :2] - pad, axis=1) < TARGET_RADIUS) & (cup[:, 2] < TABLE_TOP_Z + 0.01) & upright
    n_in = np.zeros(len(state), dtype=int)
    wait_b = np.zeros(len(state), dtype=bool)
    loose = np.zeros(len(state), dtype=bool)
    air_any = np.zeros(len(state), dtype=bool)
    for c in cubes:
        rel = c - cup
        inc = (np.linalg.norm(rel[:, :2], axis=1) < CUP_INNER_R) & (rel[:, 2] > 0) & (rel[:, 2] < CUP_HEIGHT + 0.01)
        on_plat = (np.abs(c[:, :2] - PLATFORM_CENTER) < PLATFORM_HALF).all(1) & \
            (np.abs(c[:, 2] - (PLATFORM_TOP_Z + CUBE_HALF_H)) < 0.01)
        on_table = np.abs(c[:, 2] - (TABLE_TOP_Z + CUBE_HALF_H)) < 0.012
        air = ~inc & ~on_plat & ~on_table
        n_in += inc
        wait_b |= on_plat | (air & np.isin(substage, (3, 4)))
        loose |= air & ~np.isin(substage, (1, 2, 3, 4))
        air_any |= air
    p = 2 * n_in + wait_b
    p = np.where(n_in == 3, 6, p)
    p = np.where((n_in == 3) & on_pad, 7, p)
    p = np.where(loose & (n_in < 3), TRANSIT3, p)
    in_hand = air_any | (cup[:, 2] > cup[0, 2] + 0.01)
    return p, in_hand


CLASSES3 = ("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "TRANSIT")
TRANSIT3 = 8


class StageClassifier(nn.Module):
    def __init__(self, qpos_dim=14, pretrained=True, n_classes=len(CLASSES)):
        super().__init__()
        rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None, norm_layer=FrozenBatchNorm2d)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.q = nn.Sequential(nn.Linear(qpos_dim, 64), nn.ReLU())
        self.n_classes = n_classes
        self.head = nn.Sequential(nn.Linear(512 + 64, 256), nn.ReLU(), nn.Linear(256, n_classes + 1))
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("q_mean", torch.zeros(qpos_dim))
        self.register_buffer("q_std", torch.ones(qpos_dim))

    def forward(self, image_u8_nhwc, qpos):
        x = image_u8_nhwc.permute(0, 3, 1, 2).float() / 255.0
        f = self.backbone((x - self.img_mean) / self.img_std)
        out = self.head(torch.cat([f, self.q((qpos - self.q_mean) / self.q_std)], 1))
        return out[:, :self.n_classes], out[:, self.n_classes]      # class logits, in-hand logit


class LearnedScene:
    """Drop-in for the two Progress queries the supervisor makes, from camera + joints only."""

    def __init__(self, ckpt, device):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.n_classes = len(ck.get("classes", CLASSES))
        self.m = StageClassifier(pretrained=False, n_classes=self.n_classes).to(device).eval()
        self.m.load_state_dict(ck["model"])

    @torch.no_grad()
    def __call__(self, obs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, hand = self.m(obs["image"], obs["qpos"])
        cls = logits.float().argmax(1)
        # classes are progress values (one cube: A/B/C/DONE = 0..3; three cubes: 0..7), last = TRANSIT
        code = torch.where(cls == self.n_classes - 1, torch.full_like(cls, -1), cls)
        return code, torch.sigmoid(hand.float()) > 0.5


# ---- region-occupancy detector (task-length independent supervisor input) ----------------------
# A phase classifier trained on 3-cube demos learned "3 cubes in the cup = carry the cup" and sent
# the arm off with a 4th cube still waiting. The supervisor only needs to know whether a cube is
# waiting in the left arm's zone and whether one is on the platform; each is read from its own
# crop of the camera image, which never shows the cup, so neither can count cubes. Crops are the
# projections of the zone and the platform into the 160x96 policy camera (base_env_cfg
# CAMERA_*), with a few pixels of margin.
ZONE_CROP = (98, 20, 158, 60)          # x0, y0, x1, y1
PLATFORM_CROP = (60, 44, 102, 90)


def occupancy_labels(state: np.ndarray, substage: np.ndarray, n_cubes: int = 3):
    """(zone_occupied, platform_occupied, in_hand, usable) per step. Frames with a cube in the air
    are not used for the two region heads (a carried cube is in neither region)."""
    cup = state[:, 3 * n_cubes:3 * n_cubes + 3]
    zone = np.zeros(len(state), bool); plat = np.zeros(len(state), bool); air_any = np.zeros(len(state), bool)
    zc, zh = np.array([-0.120, 0.480]), np.array([0.12, 0.10])
    for i in range(n_cubes):
        c = state[:, 3 * i:3 * i + 3]
        rel = c - cup
        inc = (np.linalg.norm(rel[:, :2], axis=1) < CUP_INNER_R) & (rel[:, 2] > 0) & (rel[:, 2] < CUP_HEIGHT + 0.01)
        on_plat = (np.abs(c[:, :2] - PLATFORM_CENTER) < PLATFORM_HALF).all(1) & \
            (np.abs(c[:, 2] - (PLATFORM_TOP_Z + CUBE_HALF_H)) < 0.01)
        on_table = np.abs(c[:, 2] - (TABLE_TOP_Z + CUBE_HALF_H)) < 0.012
        zone |= ~inc & on_table & (np.abs(c[:, :2] - zc) < zh).all(1)
        plat |= on_plat
        air_any |= ~inc & ~on_plat & ~on_table
    in_hand = air_any | (cup[:, 2] > cup[0, 2] + 0.01)
    return zone, plat, in_hand, ~air_any


class _SmallCNN(nn.Module):
    def __init__(self, out=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                               nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Linear(64, out))

    def forward(self, x):
        return self.f(x)


class OccupancyNet(nn.Module):
    """Three heads on one ImageNet ResNet18: cube in the left zone (zone crop), cube on the platform
    (platform crop), object in a hand (whole image)."""

    def __init__(self, pretrained=True):
        super().__init__()
        rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None, norm_layer=FrozenBatchNorm2d)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.zone, self.plat, self.hand = nn.Linear(512, 1), nn.Linear(512, 1), nn.Linear(512, 1)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _crop(x, box, size):
        x0, y0, x1, y1 = box
        return F.interpolate(x[:, :, y0:y1, x0:x1], size=size, mode="bilinear", align_corners=False)

    def forward(self, image_u8_nhwc):
        x = (image_u8_nhwc.permute(0, 3, 1, 2).float() / 255.0 - self.img_mean) / self.img_std
        z = self.zone(self.backbone(self._crop(x, ZONE_CROP, (96, 144))))[:, 0]
        p = self.plat(self.backbone(self._crop(x, PLATFORM_CROP, (104, 96))))[:, 0]
        h = self.hand(self.backbone(x))[:, 0]
        return z, p, h


class LearnedOccupancy:
    """Supervisor input from the occupancy heads: phase A (a cube waits in the zone), B (one on the
    platform), C (none left outside the cup), or -1 while something is in a hand (hold)."""

    n_classes = 5          # makes the evaluator use its phase / cube-counting path

    def __init__(self, ckpt, device):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.m = OccupancyNet(pretrained=False).to(device).eval()
        self.m.load_state_dict(ck["model"])

    @torch.no_grad()
    def __call__(self, obs):
        z, p, h = self.m(obs["image"])
        zone, plat, hand = z > 0, p > 0, h > 0
        phase = torch.where(plat, torch.ones_like(z, dtype=torch.long),
                            torch.where(zone, torch.zeros_like(z, dtype=torch.long), torch.full_like(z, 2, dtype=torch.long)))
        phase = torch.where(hand, torch.full_like(phase, -1), phase)
        return phase, hand


# ---- position-free cube detector for the left zone ---------------------------------------------
# The zone head above learned the three trained cube slots: with only a cube at a new slot left it
# said "empty" 80% of the time. ZoneDetector is fully convolutional over the zone crop and is trained
# to mark the cells where a resting cube is, so it detects a cube by its look wherever it lies; the
# zone counts as occupied if any cell fires. Cube pixels come from projecting the recorded cube
# positions into the policy camera (same pinhole model as base_env_cfg.add_camera).
CAM_EYE = np.array([-0.37, 0.12, 0.47])
CAM_TARGET = np.array([-0.37, 0.43, -0.07])
CAM_F_PX = 160 * 15.0 / 20.955
ZONE_SCALE = 2                      # crop upsampled 2x -> stride-8 features give 4 px cells in the image


def project(p):
    """World xyz (env frame, ... x 3) -> policy-camera pixel (u, v) in the 160 x 96 image."""
    f = (CAM_TARGET - CAM_EYE) / np.linalg.norm(CAM_TARGET - CAM_EYE)
    r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r)
    up = np.cross(r, f)
    d = np.asarray(p) - CAM_EYE
    zc = d @ f
    return 80 + CAM_F_PX * (d @ r) / zc, 48 - CAM_F_PX * (d @ up) / zc


def zone_heatmap(state, n_cubes=3):
    """(T, H, W) cell targets over ZONE_CROP (4 px cells): 1 where a cube rests in the zone."""
    x0, y0, x1, y1 = ZONE_CROP
    H, W = (y1 - y0) // 4, (x1 - x0) // 4
    out = np.zeros((len(state), H, W), np.float32)
    cup = state[:, 3 * n_cubes:3 * n_cubes + 3]
    zc, zh = np.array([-0.120, 0.480]), np.array([0.12, 0.10])
    for i in range(n_cubes):
        c = state[:, 3 * i:3 * i + 3]
        rel = c - cup
        inc = (np.linalg.norm(rel[:, :2], axis=1) < CUP_INNER_R) & (rel[:, 2] > 0) & (rel[:, 2] < CUP_HEIGHT + 0.01)
        rest = ~inc & (np.abs(c[:, 2] - (TABLE_TOP_Z + CUBE_HALF_H)) < 0.012) & (np.abs(c[:, :2] - zc) < zh).all(1)
        u, v = project(c)
        cu, cv = (u - x0) / 4, (v - y0) / 4
        for t in np.flatnonzero(rest):
            j0, i0 = int(np.floor(cu[t])), int(np.floor(cv[t]))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ii, jj = i0 + di, j0 + dj
                    if 0 <= ii < H and 0 <= jj < W and (cu[t] - jj - 0.5) ** 2 + (cv[t] - ii - 0.5) ** 2 <= 1.2:
                        out[t, ii, jj] = 1.0
    return out


class ZoneDetector(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        rn = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None, norm_layer=FrozenBatchNorm2d)
        self.f = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1, rn.layer2)   # stride 8
        self.head = nn.Conv2d(128, 1, 1)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image_u8_nhwc):
        x0, y0, x1, y1 = ZONE_CROP
        x = (image_u8_nhwc.permute(0, 3, 1, 2).float() / 255.0 - self.img_mean) / self.img_std
        x = F.interpolate(x[:, :, y0:y1, x0:x1], scale_factor=ZONE_SCALE, mode="bilinear", align_corners=False)
        return self.head(self.f(x))[:, 0]                 # (N, H/4, W/4) cell logits


class LearnedOccupancyV2(LearnedOccupancy):
    """LearnedOccupancy with the zone answer from ZoneDetector (any cell above 0.5)."""

    def __init__(self, ckpt, device):
        super().__init__(ckpt, device)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.zd = ZoneDetector(pretrained=False).to(device).eval()
        self.zd.load_state_dict(ck["zone_detector"])

    @torch.no_grad()
    def __call__(self, obs):
        _, p, h = self.m(obs["image"])
        zone = self.zd(obs["image"]).flatten(1).amax(1) > 0
        plat, hand = p > 0, h > 0
        phase = torch.where(plat, torch.ones_like(p, dtype=torch.long),
                            torch.where(zone, torch.zeros_like(p, dtype=torch.long), torch.full_like(p, 2, dtype=torch.long)))
        phase = torch.where(hand, torch.full_like(phase, -1), phase)
        return phase, hand
