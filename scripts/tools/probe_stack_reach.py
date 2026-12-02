#!/usr/bin/env python3
"""Layout study for the alternating-stack task: where can BOTH arms put the gripper's closing point
on a cube, at the platform and at each tower level? For a grid of (x, y) points around the
platform midline and z = cube centre at levels 1-3, each arm drives link7 to the scripted cube grasp
pose; the remaining position error (cm) and orientation error (deg) are saved.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/tools/probe_stack_reach.py --headless
"""
import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=16)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--out", default="data/tmp/stack_reach.json")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
import os  # noqa: E402
os.environ["OMX_TASK"] = "relay"
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import omx_relay.control.ik as oik  # noqa: E402
from omx_relay.tasks import base_env_cfg as C  # noqa: E402
from omx_relay.tasks.rollout import hold_action, make_env  # noqa: E402

env = make_env(args.num_envs)
dev = env.device
n = args.num_envs
clip = env.cfg.actions.left_arm_action.clip
iks = {s: oik.ArmIK(env, f"robot_{s}", clip, dev) for s in oik.ARMS}
xs = [-0.394, -0.364, -0.334]
ys = np.round(np.arange(0.20, 0.501, 0.03), 3)
levels = [1, 2, 3]
targets = [(x, float(y), lv) for lv in levels for x in xs for y in ys]
res = []
for b in range(0, len(targets), n):
    chunk = targets[b:b + n]
    batch = chunk + [chunk[0]] * (n - len(chunk))
    env.reset()
    hold = hold_action(env)
    for _ in range(20):
        env.step(hold)
    servo = {s: [oik.PoseServo(*iks[s].eef_pose_w(e)) for e in range(n)] for s in oik.ARMS}
    goals = {}
    for s in oik.ARMS:
        goals[s] = []
        for e in range(n):
            x, y, lv = batch[e]
            o = env.scene.env_origins[e]
            z = C.PLATFORM_TOP_Z + C.CUBE_HALF_H + (lv - 1) * C.CUBE_SIZE[1]
            pt = torch.tensor([o[0] + x, o[1] + y, o[2] + z], device=dev)
            goals[s].append(oik.grasp_pose(iks[s], s, pt, e, dev))
    for _ in range(args.steps):
        a = hold_action(env)
        for i, s in enumerate(oik.ARMS):
            for e in range(n):
                sv = servo[s][e]
                sv.advance(*goals[s][e], speed=2.0)
                a[e, i * 7:i * 7 + 5] = iks[s].action(sv.pos, sv.quat, e, 0.3)
        env.step(a)
    for e in range(len(chunk)):
        rec = {"x": batch[e][0], "y": batch[e][1], "level": batch[e][2]}
        for s in oik.ARMS:
            p, q = iks[s].eef_pose_w(e)
            gp, gq = goals[s][e]
            ang = 2 * np.degrees(np.arccos(min(1.0, abs(float(torch.sum(q * gq))))))
            rec[s] = [round(float(torch.norm(p - gp)) * 100, 2), round(ang, 1)]
        res.append(rec)
    print(f"batch {b // n + 1}/{(len(targets) + n - 1) // n}", flush=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res))
for lv in levels:
    print(f"\nlevel {lv}: max(left, right) position error cm  (rows y, cols x {xs})")
    for y in ys:
        row = [next(r for r in res if r["x"] == x and r["y"] == float(y) and r["level"] == lv) for x in xs]
        print(f"  y={y:.2f}  " + "  ".join(f"{max(r['left'][0], r['right'][0]):5.2f}" for r in row))
env.close()
app.close()
