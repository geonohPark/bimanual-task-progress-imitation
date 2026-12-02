#!/usr/bin/env python3
"""Feasibility check for a weight-dependent task: does the cube's mass show in the joint readings?

The relay expert runs with a different cube mass per env. While the left arm carries the cube in
stage 1 (cube held and lifted), the joint positions are recorded; the script prints, per mass, the
mean joint offset from the 20 g envs and the spread within a mass, plus whether the grasp held.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/tools/probe_weight.py --headless
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--masses", type=float, nargs="+", default=[0.02] * 4 + [0.05] * 3 + [0.1] * 3 + [0.2] * 3 + [0.4] * 3)
ap.add_argument("--steps", type=int, default=1300)
ap.add_argument("--out", default="data/tmp/probe_weight.npz")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
os.environ["OMX_TASK"] = "relay"
os.environ.setdefault("OMX_RAND", "1")
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import omx_relay.control.ik as oik  # noqa: E402
from omx_relay.control.expert import ExpertCfg  # noqa: E402
from omx_relay.control.relay_expert import RelayExpert  # noqa: E402
from omx_relay.tasks.progress import make_progress_any  # noqa: E402
from omx_relay.tasks.rollout import make_env, read_obs  # noqa: E402

n = len(args.masses)
env = make_env(n)
dev = env.device
prog = make_progress_any(env)
cube = env.scene["cube"]


def set_masses():
    m = cube.root_physx_view.get_masses().clone()
    m[:, 0] = torch.tensor(args.masses)
    cube.root_physx_view.set_masses(m, torch.arange(n))


clip = env.cfg.actions.left_arm_action.clip
ik7 = {s: oik.ArmIK(env, f"robot_{s}", clip, dev) for s in oik.ARMS}
ik5 = oik.ArmIK(env, "robot_right", clip, dev)
ik5.body_id = int(ik5.robot.find_bodies("link5")[0][0])
torch.manual_seed(0)
read_obs(env, prog, reset=True)
set_masses()
prog.reset()
obs = read_obs(env, prog)
print("masses now", cube.root_physx_view.get_masses()[:, 0].tolist(), flush=True)
experts = [RelayExpert(env, e, ik7, ik5, prog, ExpertCfg(), np.random.default_rng([0, e])) for e in range(n)]
Q, HL, MEM, CZ = [], [], [], []
for t in range(args.steps):
    pr = prog.progress().cpu().numpy()
    cls = prog.classify().cpu().numpy()
    acts = []
    for e, ex in enumerate(experts):
        ex.cls, ex.p = int(cls[e]), int(pr[e])
        next(ex.gen)
        acts.append(ex.action)
    Q.append(obs["qpos"])
    HL.append(prog.cube_held("left").cpu().numpy())
    MEM.append(prog.memory.cpu().numpy())
    CZ.append(prog.cube_pos()[:, 2].cpu().numpy())
    env.step(torch.stack(acts))
    obs = read_obs(env, prog)
Q, HL, MEM, CZ = map(np.stack, (Q, HL, MEM, CZ))          # (T, n, ...)
np.savez(args.out, q=Q, held=HL, mem=MEM, cz=CZ, masses=np.array(args.masses))
masses = np.array(args.masses)
# per env: mean left-arm joints (0..4) and finger (5) while held, after the first 30 held steps (lift settled)
feat, ok = [], []
for e in range(n):
    idx = np.flatnonzero(HL[:, e])
    ok.append(MEM[-1, e] >= 1)
    feat.append(Q[idx[30:], e, :6].mean(0) if len(idx) > 40 else np.full(6, np.nan))
feat = np.array(feat)
ref = np.nanmean(feat[masses == masses.min()], 0)
print("\nper env: mass, stage-1 done, held steps, left joint offset from lightest (rad, j1..j5, finger)")
for e in range(n):
    print(f"  {masses[e]:.2f} kg  done={bool(ok[e])}  held={int(HL[:, e].sum()):4d}  "
          + " ".join(f"{v:+.4f}" for v in feat[e] - ref))
for m in sorted(set(masses)):
    sel = masses == m
    print(f"mass {m:.2f}: mean offset {np.round(np.nanmean(feat[sel] - ref, 0), 4)}  spread {np.round(np.nanstd(feat[sel], 0), 4)}")
env.close()
app.close()
