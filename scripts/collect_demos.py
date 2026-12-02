#!/usr/bin/env python3
"""Generate demonstrations with the scripted expert, many envs at once, into one HDF5 file.

Each saved episode holds, per control step (50 Hz):
    obs/qpos    (T, 14)   joint positions, left then right, in action order (5 arm + 2 finger)
    obs/image   (T, H, W, 3) uint8   top camera (with --camera)
    actions     (T, 14)   the 14-D env action
    substage    (T,)      [1]..[6] of the task, 0 = scripted homing (recovery episodes only)
    state       (T, 12)   cube pos, cup pos, cup quat, pad xy (env frame) -- analysis only
Only clean episodes (success, no retries) are kept unless --perturb, where the expert's recovery
is the point and every successful episode is kept.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/collect_demos.py --headless --camera \\
        --num_demos 200 --out data/demos_r1.hdf5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_demos", type=int, default=16, help="Stop once this many episodes are saved.")
parser.add_argument("--max_batches", type=int, default=1000)
parser.add_argument("--rand", type=int, default=1, help="Randomization level (OMX_RAND).")
parser.add_argument("--camera", action="store_true")
parser.add_argument("--perturb", action="store_true", help="Inject one failure per episode (recovery demos).")
parser.add_argument("--perturb_kind", choices=["snatch", "slip"], default="snatch",
                    help="snatch = cube put back (P1/P2, one-cube study); slip = grip slips right after a lift.")
parser.add_argument("--task", choices=["cup", "cup3", "relay", "stack"], default="cup",
                    help="cup3 = three cubes, then the cup; relay = cube left -> right -> left; "
                         "stack = three cubes stacked and unstacked, arms alternating.")
parser.add_argument("--out", type=str, default="")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_steps", type=int, default=2200)
parser.add_argument("--save_all", action="store_true", help="Also save failed episodes (attrs say which).")
parser.add_argument("--keep_retry", action="store_true",
                    help="Also keep successful episodes in which the expert recovered (retry after a slip/miss).")
parser.add_argument("--log", type=str, default="", help="JSON-lines file for every episode's outcome.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.camera
os.environ["OMX_RAND"] = str(args.rand)
os.environ["OMX_TASK"] = args.task

simulation_app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

import omx_relay.control.ik as oik  # noqa: E402
import omx_relay.tasks as tasks  # noqa: E402
from omx_relay.control.expert import BaseExpert, ExpertCfg  # noqa: E402
from omx_relay.control.relay_expert import RelayExpert  # noqa: E402
from omx_relay.control.stack_expert import StackExpert  # noqa: E402
from omx_relay.tasks import base_env_cfg as C  # noqa: E402
from omx_relay.tasks.perturb import CubeSnatcher, GripSlip  # noqa: E402
from omx_relay.tasks.progress import make_progress_any as make_progress  # noqa: E402
from omx_relay.tasks.rollout import make_env, read_obs  # noqa: E402


def main():
    env = make_env(args.num_envs, camera=args.camera)
    device = env.device
    prog = make_progress(env)
    clip = env.cfg.actions.left_arm_action.clip
    ik7 = {s: oik.ArmIK(env, f"robot_{s}", clip, device) for s in oik.ARMS}
    ik5 = oik.ArmIK(env, "robot_right", clip, device)
    ik5.body_id = int(ik5.robot.find_bodies("link5")[0][0])

    out = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out = h5py.File(args.out, "a")
        grp = out.require_group("data")
        grp.attrs["rand_level"] = args.rand
        grp.attrs["env_args"] = json.dumps({"rand": C.RAND, "camera": args.camera,
                                            "camera_size": list(C.CAMERA_SIZE) if args.camera else None})
        saved = len(grp.keys())
    else:
        saved = 0
    logf = open(args.log, "a") if args.log else None
    tally = {}
    t_start = time.time()
    n = args.num_envs

    first = int(out["data"].attrs.get("next_batch", 0)) if out is not None else 0   # resume without repeating seeds
    for batch in range(first, first + args.max_batches):
        if saved >= args.num_demos:
            break
        bseed = args.seed * 100000 + batch
        torch.manual_seed(bseed)
        rng = np.random.default_rng(bseed)
        read0 = read_obs(env, prog, reset=True, camera=args.camera)
        if hasattr(prog, "reset"):
            prog.reset()                                  # relay: forget the previous episode's route
            read0 = read_obs(env, prog, camera=args.camera)
        Expert = {"relay": RelayExpert, "stack": StackExpert}.get(args.task, BaseExpert)
        experts = [Expert(env, e, ik7, ik5, prog, ExpertCfg(), np.random.default_rng([bseed, e])) for e in range(n)]
        snatch = None
        if args.perturb:
            snatch = GripSlip(env, prog, rng) if args.perturb_kind == "slip" else CubeSnatcher(env, prog, rng)
        buf = {k: [] for k in ("qpos", "image", "actions", "substage", "state")}
        end = np.full(n, -1)
        tb = time.time()
        obs = read0
        for t in range(args.max_steps):
            cls = prog.classify().cpu().numpy()
            pr = prog.progress().cpu().numpy()
            acts = []
            for e, ex in enumerate(experts):
                ex.cls = int(cls[e])
                ex.p = int(pr[e])
                next(ex.gen)
                acts.append(ex.action)
                if ex.done and end[e] < 0:
                    end[e] = t
            buf["qpos"].append(obs["qpos"])
            buf["state"].append(obs["state"])
            if args.camera:
                buf["image"].append(obs["image"])
            buf["actions"].append(torch.stack(acts).cpu().numpy())  # as commanded (before any slip override)
            buf["substage"].append(np.array([ex.substage for ex in experts], dtype=np.int8))
            if (end >= 0).all():
                break
            acts = torch.stack(acts)
            if snatch is not None and hasattr(snatch, "override"):
                snatch.override(acts, t)
            env.step(acts)
            if snatch is not None:
                snatch.step(t, active=end < 0)
            obs = read_obs(env, prog, camera=args.camera)
        steps = t + 1
        stacked = {k: np.stack(v, 1) for k, v in buf.items() if v}       # (n, T, ...)
        for e, ex in enumerate(experts):
            res = ex.result if ex.done else "timeout"
            fired = snatch is not None and snatch.fired_at[e] >= 0
            clean = res == "done" and ex.retries == 0 and ex.aborts == 0
            keep = (res == "done" and fired) if args.perturb else (res == "done" if args.keep_retry else clean)
            keep = keep or args.save_all
            key = res if res != "done" else ("clean" if clean else "done_retry")
            tally[key] = tally.get(key, 0) + 1
            T = int(end[e]) if end[e] >= 0 else steps
            rec = {"batch": batch, "env": e, "result": res, "retries": ex.retries, "aborts": ex.aborts,
                   "steps": T, "saved": bool(keep and out is not None and saved < args.num_demos),
                   "substage": ex.substage, "cls": int(cls[e]),
                   "end_state": [round(float(v), 3) for v in obs["state"][e]]}
            if snatch is not None:
                rec.update(perturb=str(snatch.kind[e]), fired_at=int(snatch.fired_at[e]))
            if logf:
                logf.write(json.dumps(rec) + "\n")
            if rec["saved"]:
                g = out["data"].create_group(f"demo_{saved}")
                g.create_dataset("obs/qpos", data=stacked["qpos"][e, :T])
                if args.camera:
                    img = stacked["image"][e, :T]
                    g.create_dataset("obs/image", data=img, chunks=(32,) + img.shape[1:], compression="gzip",
                                     compression_opts=4)
                g.create_dataset("actions", data=stacked["actions"][e, :T])
                g.create_dataset("substage", data=stacked["substage"][e, :T])
                g.create_dataset("state", data=stacked["state"][e, :T])
                g.attrs.update(num_samples=T, seed=bseed, env=e, retries=ex.retries, aborts=ex.aborts, result=res,
                               perturb=rec.get("perturb", ""), fired_at=rec.get("fired_at", -1))
                saved += 1
        if out is not None:
            out["data"].attrs["next_batch"] = batch + 1
            out.flush()
        if logf:
            logf.flush()
        lens = [int(end[e]) for e in range(n) if end[e] >= 0]
        print(f"[batch {batch}] {steps} steps in {time.time() - tb:.0f}s  "
              f"mean len {np.mean(lens) if lens else 0:.0f}  tally {tally}  saved {saved}/{args.num_demos}  "
              f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)

    if out is not None:
        out.close()
    print("FINAL", json.dumps(tally), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
