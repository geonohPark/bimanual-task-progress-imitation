#!/usr/bin/env python3
"""Evaluate ACT policies on the cube relay (left spot -> platform -> right spot -> platform -> left spot).

Modes
    --ckpt X                      one policy (monolithic, with or without history inputs)
    --ckpt X --stage_src est|gt   one policy that takes the stage as an input
    --stage_ckpts A B C D         one policy per stage, switched by the stage
--stage_src est = the grip-event estimator on the joints (what a deployed system has);
gt = the simulator's progress memory (upper bound). Episodes are seeded per batch, so every
method sees the same starts (paired comparison).

Per episode: success (cube back in the left circle after visiting the right one, at rest for
--hold steps), furthest stage, lost (cube dropped off the route), confusion (the wrong arm takes
the cube from the platform: the left arm after stage 1, or the right arm after stage 3), steps.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/eval_relay.py --headless --enable_cameras \\
        --ckpt runs/relay_mono/best.pt --tag mono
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

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="")
ap.add_argument("--task", default="relay", choices=["relay", "stack"])
ap.add_argument("--stage_ckpts", nargs="+", default=None, help="one checkpoint per stage (relay 4, stack 6)")
ap.add_argument("--stage_src", choices=["est", "gt"], default="est")
ap.add_argument("--tag", required=True)
ap.add_argument("--num_envs", type=int, default=16)
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--max_steps", type=int, default=5000)
ap.add_argument("--hold", type=int, default=25, help="steps the success condition must hold")
ap.add_argument("--seed", type=int, default=3000)
ap.add_argument("--out", default="results/relay.jsonl")
ap.add_argument("--ensemble_m", type=float, default=0.01, help="temporal ensembling weight decay (ACT: 0.01)")
ap.add_argument("--grip_snap", type=float, default=0.0, help="finger commands below this are sent fully shut")
ap.add_argument("--retry", action="store_true",
                help="Recovery from joints only: if both arms stand still for --stall_steps with empty hands "
                     "(any method), or a stage overruns its budget (stage-aware methods), home both arms and "
                     "restart the policy (fresh ensembler/history); at most --max_retries times.")
ap.add_argument("--stall_steps", type=int, default=80)
ap.add_argument("--no_budget", action="store_true", help="with --retry: stall detection only (as for a single policy)")
ap.add_argument("--max_retries", type=int, default=4)
ap.add_argument("--budgets", type=int, nargs="+", default=None,
                help="per-stage step budgets (about 2x the mean demo stage length; relay default 860 1360 1230 1810)")
ap.add_argument("--video_dir", default="", help="record every env of the first batch (one mp4 per episode)")
ap.add_argument("--video_size", type=int, nargs=2, default=(640, 400))
ap.add_argument("--frame_dir", default="", help="also save raw JPG stills (no overlay) of the first batch here")
ap.add_argument("--frame_every", type=int, default=10, help="steps between stills (10 = 0.2 s)")
ap.add_argument("--frame_envs", type=int, nargs="+", default=None, help="envs whose stills are saved (default: all)")
ap.add_argument("--label", default="", help="method name drawn on the video")
ap.add_argument("--trace", default="", help="npz: per-step memory / stages / fingers / cube of the first batch")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
os.environ["OMX_TASK"] = args.task
os.environ.setdefault("OMX_RAND", "1")
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from omx_relay.learning.policy import ACTPolicy  # noqa: E402
from omx_relay.learning.stage_estimator import FINGER_IDX, HOLD_HI, HOLD_LO, OPEN, ORDERS, GripEventStage  # noqa: E402
from omx_relay.tasks import base_env_cfg as C  # noqa: E402
from omx_relay.tasks.progress import PROG_LOST, make_progress_any  # noqa: E402
from omx_relay.tasks.rollout import hold_action, make_env, read_obs, read_obs_torch  # noqa: E402
import math  # noqa: E402

HOME_RATE = 0.10          # same easing as the scripted demonstrator's homing


class Homer:
    """Scripted joint-space return to the start pose, per env and arm (as in eval_policy.py)."""

    def __init__(self, env):
        n = env.num_envs
        self.active = np.zeros((n, 2), dtype=bool)
        self.start = torch.zeros((n, 2, 5), device=env.device)
        self.n = np.ones((n, 2), dtype=int)
        self.k = np.zeros((n, 2), dtype=int)
        self.robots = [env.scene["robot_left"], env.scene["robot_right"]]
        self.jids = [r.find_joints("joint[1-5]", preserve_order=True)[0] for r in self.robots]

    def joint_action(self, e, arm):
        r, j = self.robots[arm], self.jids[arm]
        return (r.data.joint_pos[e, j] - r.data.default_joint_pos[e, j]) / 0.25

    def at_home(self, e, arm, tol=0.06):
        return float(self.joint_action(e, arm).abs().max()) * 0.25 < tol

    def begin(self, e, arms=(0, 1)):
        for arm in arms:
            if not self.at_home(e, arm):
                self.active[e, arm] = True
                self.start[e, arm] = self.joint_action(e, arm)
                self.n[e, arm] = max(1, int(math.ceil(float(self.start[e, arm].abs().max()) / HOME_RATE * math.pi / 2)))
                self.k[e, arm] = 0

    def busy(self, e):
        return bool(self.active[e].any())

    def action(self, e, hold):
        a = hold.clone()                      # hold: current joints, grippers shut
        for arm in range(2):
            if not self.active[e, arm]:
                continue
            self.k[e, arm] += 1
            k, n = self.k[e, arm], self.n[e, arm]
            a[arm * 7: arm * 7 + 5] = self.start[e, arm] * (1.0 + math.cos(math.pi * min(k, n) / n)) / 2.0
            if k >= n and (self.at_home(e, arm, 0.03) or k > n + 60):
                self.active[e, arm] = False
        return a


def main():
    n = args.num_envs
    env = make_env(n, camera=True, video=bool(args.video_dir or args.frame_dir), video_size=tuple(args.video_size))
    dev = env.device
    prog = make_progress_any(env)
    per_stage = args.stage_ckpts is not None
    if per_stage:
        pols = [ACTPolicy(c, n, dev, ensemble_m=args.ensemble_m, grip_snap=args.grip_snap) for c in args.stage_ckpts]
    else:
        pols = [ACTPolicy(args.ckpt, n, dev, ensemble_m=args.ensemble_m, grip_snap=args.grip_snap)]
    needs_stage = per_stage or pols[0].stage_dim > 0
    order = ORDERS[args.task]
    NS = len(order)                               # number of stages (relay 4, stack 6)
    est = GripEventStage(n, dev, order)
    homer = Homer(env)
    budget = torch.tensor(args.budgets or ([860, 1360, 1230, 1810] if args.task == "relay" else [1500] * NS),
                          device=dev)
    eps, t_pol, n_pol = [], 0.0, 0
    batch = 0
    t0 = time.time()
    while len(eps) < args.episodes:
        bseed = args.seed * 1000 + batch
        torch.manual_seed(bseed)
        np.random.seed(bseed)
        read_obs(env, prog, reset=True)
        prog.reset()
        est.reset()
        all_ids = torch.arange(n, device=dev)
        for p in pols:
            p.reset(all_ids)
        prev_stage = torch.full((n,), -1, dtype=torch.long, device=dev)
        active = torch.ones(n, dtype=torch.bool, device=dev)
        succ_run = torch.zeros(n, dtype=torch.long, device=dev)
        prev_mem = torch.zeros(n, dtype=torch.long, device=dev)
        opened = {a: torch.zeros(n, dtype=torch.bool, device=dev) for a in FINGER_IDX}
        rec = [dict(success=False, lost=False, steps=args.max_steps, max_mem=0, confusion="",
                    confusion_step=-1, est_agree=0, est_n=0, retries=0, retry_why=[]) for _ in range(n)]
        homer.active[:] = False
        q_hist = []
        stage_t = torch.zeros(n, dtype=torch.long, device=dev)
        was_homing = np.zeros(n, dtype=bool)
        writers = {}
        if args.frame_dir:
            from PIL import Image
        if args.video_dir and batch == 0:
            import imageio
            from PIL import Image, ImageDraw, ImageFont
            Path(args.video_dir).mkdir(parents=True, exist_ok=True)
            font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 18)
            writers = {e: imageio.get_writer(str(Path(args.video_dir) / f"{args.tag}_env{e}.mp4"), fps=25, quality=8,
                                             macro_block_size=8) for e in range(n)}
        tr = {k: [] for k in ("mem", "est", "used", "fl", "fr", "cube", "held_l", "held_r", "active", "gp_r", "gp_l")}
        for t in range(args.max_steps):
            obs = read_obs_torch(env, prog, camera=True)
            pr = prog.progress()
            mem = prog.memory.clone()
            st_est = est.update(obs["qpos"])
            gt = mem.clamp(max=NS - 1)
            stage = (gt if args.stage_src == "gt" else st_est.clamp(max=NS - 1))
            # bookkeeping on what the scene is now
            succ_run = torch.where(prog.success(), succ_run + 1, torch.zeros_like(succ_run))
            # Confusion = the arm that just delivered the cube to the platform takes it again: after
            # the stage is complete (memory 1 or 3) that arm has opened its hand (let go), and later
            # holds the cube lifted >= 2 cm off the platform. The opening is required because memory
            # flips as soon as the cube rests on the platform, possibly while still in the hand.
            for a in opened:
                opened[a] = torch.where(mem != prev_mem, torch.zeros_like(opened[a]), opened[a])
                opened[a] |= obs["qpos"][:, FINGER_IDX[a]] > OPEN
            prev_mem = mem
            held_l_, held_r_ = prog.cube_held("left"), prog.cube_held("right")
            lifted = prog.cube_pos()[:, 2] > C.PLATFORM_TOP_Z + C.CUBE_HALF_H + 0.02
            conf_l = (mem == 1) & opened["left"] & prog.cube_held("left") & lifted
            conf_r = (mem == 3) & opened["right"] & prog.cube_held("right") & lifted
            if args.task == "stack":
                # stack: the scene comes to rest in the PREVIOUS state of the route (progress undone:
                # the tower top taken off while building, or a cube put back while taking it down)
                route = prog.route
                at_rest = prog._still_all() & ~(prog.cube_held("left") | prog.cube_held("right"))
                back = at_rest & (mem >= 1) & (prog.state == route[(mem - 1).clamp(min=0)]).all(1) \
                    & ~(prog.state == route[mem.clamp(max=6)]).all(1)
                conf_l = back & (mem % 2 == 0)                # the left arm moves at even memory
                conf_r = back & (mem % 2 == 1)
            lost = pr == PROG_LOST
            if args.trace and batch == 0:
                for k, v in (("mem", mem), ("est", st_est), ("used", stage), ("fl", obs["qpos"][:, 5]),
                             ("fr", obs["qpos"][:, 12]), ("cube", prog.cube_pos()), ("held_l", held_l_),
                             ("held_r", held_r_), ("active", active), ("gp_r", prog.grasp_point("right")),
                             ("gp_l", prog.grasp_point("left"))):
                    tr[k].append(v.detach().cpu().numpy().copy())
            a_np = active.cpu().numpy()
            if args.frame_dir and batch == 0 and t % args.frame_every == 0:
                frames = env.scene["video_camera"].data.output["rgb"][..., :3].cpu().numpy()
                for e in np.nonzero(a_np)[0]:
                    if args.frame_envs is None or e in args.frame_envs:
                        fd = Path(args.frame_dir) / f"env{e}"
                        fd.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(frames[e]).save(fd / f"t{t:05d}.jpg", quality=95)
            if writers and t % 2 == 0:                      # 50 Hz control -> 25 fps = real time
                frames = env.scene["video_camera"].data.output["rgb"][..., :3].cpu().numpy()
                for e in np.nonzero(a_np)[0]:
                    im = Image.fromarray(frames[e])
                    d = ImageDraw.Draw(im)
                    txt = f"{args.label}   {t / 50:5.1f}s   추정 단계 {min(int(st_est[e]) + 1, NS)}" \
                          + ("   (완료)" if int(st_est[e]) >= NS else "")
                    d.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
                    d.text((8, 3), txt, font=font, fill=(255, 255, 255))
                    writers[e].append_data(np.asarray(im))
            for e in np.nonzero(a_np)[0]:
                r = rec[e]
                r["max_mem"] = max(r["max_mem"], int(mem[e]))
                r["est_n"] += 1
                r["est_agree"] += int(st_est[e].clamp(max=NS) == mem[e])
                if not r["confusion"] and (conf_l[e] or conf_r[e]):
                    r["confusion"] = ("left_after_1" if conf_l[e] else "right_after_3") if args.task == "relay" \
                        else f"undo_at_{int(mem[e])}"
                    r["confusion_step"] = t
                if succ_run[e] >= args.hold:
                    r["success"], r["steps"] = True, t
                    active[e] = False
                elif lost[e]:
                    r["lost"], r["steps"] = True, t
                    active[e] = False
            if not active.any():
                break
            act = hold_action(env)
            stage_t = torch.where(stage != prev_stage, torch.zeros_like(stage_t), stage_t + 1)
            if args.retry:
                # all from the joints: arms still over the window, both hands empty (not in the holding band)
                q_hist.append(obs["qpos"].clone())
                if len(q_hist) > args.stall_steps:
                    q_hist.pop(0)
                still = ((q_hist[-1] - q_hist[0]).abs().amax(1) < 0.01) if len(q_hist) == args.stall_steps \
                    else torch.zeros(n, dtype=torch.bool, device=dev)
                fing = obs["qpos"][:, [FINGER_IDX["left"], FINGER_IDX["right"]]]
                empty = ~((fing > HOLD_LO) & (fing < HOLD_HI)).any(1)
                stall = still & empty & (stage_t > 400)          # policies idle ~300 steps at a stage start
                over = (stage_t > budget[stage]) & empty if (needs_stage and not args.no_budget) \
                    else torch.zeros_like(stall)
                fire = (stall | over).cpu().numpy()
                for e in np.nonzero(a_np)[0]:
                    busy = homer.busy(e)
                    if was_homing[e] and not busy:             # homing finished: restart the policy
                        ee = torch.tensor([e], device=dev)
                        for p in pols:
                            p.reset(ee)
                        stage_t[e] = 0
                    was_homing[e] = busy
                    if not busy and fire[e] and rec[e]["retries"] < args.max_retries:
                        rec[e]["retries"] += 1
                        rec[e]["retry_why"].append(("stall" if stall[e] else "budget", int(stage[e]), t))
                        homer.begin(e, (0, 1))
                        was_homing[e] = homer.busy(e)
                        if not was_homing[e]:                     # already home: restart right away
                            ee = torch.tensor([e], device=dev)
                            for p in pols:
                                p.reset(ee)
                        stage_t[e] = 0
                homing = torch.tensor([homer.busy(e) for e in range(n)], device=dev)
            else:
                homing = torch.zeros(n, dtype=torch.bool, device=dev)
            ids_all = torch.nonzero(active & ~homing).squeeze(1)
            torch.cuda.synchronize()
            tp = time.time()
            if per_stage:
                for k, p in enumerate(pols):
                    ids = ids_all[stage[ids_all] == k]
                    if len(ids) == 0:
                        continue
                    new = ids[prev_stage[ids] != k]
                    if len(new):
                        p.reset(new)                # fresh ensembler/history when a stage policy takes over
                    act[ids] = p(obs, ids)
            elif len(ids_all):
                act[ids_all] = pols[0](obs, ids_all, stage=stage[ids_all] if needs_stage else None)
            torch.cuda.synchronize()
            t_pol += time.time() - tp
            n_pol += 1
            for e in torch.nonzero(active & homing).squeeze(1).tolist():
                act[e] = homer.action(e, act[e])
            prev_stage = stage.clone()
            env.step(act)
        for e, w in writers.items():
            w.close()
            r = rec[e]
            out = "success" if r["success"] else ("lost" if r["lost"] else "timeout")
            if r["confusion"]:
                out += "_confusion"
            src = Path(args.video_dir) / f"{args.tag}_env{e}.mp4"
            src.rename(src.with_name(f"{args.tag}_env{e}_{out}.mp4"))
        if args.trace and batch == 0:
            np.savez_compressed(args.trace, **{k: np.stack(v, 1) for k, v in tr.items()})
        take = min(n, args.episodes - len(eps))
        eps.extend(rec[:take])
        k = sum(r["success"] for r in eps)
        print(f"[batch {batch}] {len(eps)}/{args.episodes} episodes  success {k}/{len(eps)}  "
              f"lost {sum(r['lost'] for r in eps)}  confusion {sum(bool(r['confusion']) for r in eps)}  "
              f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        batch += 1
    res = dict(tag=args.tag, ckpt=args.ckpt, stage_ckpts=args.stage_ckpts, stage_src=args.stage_src if needs_stage else "",
               episodes=len(eps), success=sum(r["success"] for r in eps) / len(eps),
               lost=sum(r["lost"] for r in eps) / len(eps),
               confusion=sum(bool(r["confusion"]) for r in eps) / len(eps),
               reached=[sum(r["max_mem"] >= m for r in eps) / len(eps) for m in range(1, NS + 1)],
               est_agree=sum(r["est_agree"] for r in eps) / max(1, sum(r["est_n"] for r in eps)),
               policy_ms_per_step=round(t_pol / max(1, n_pol) * 1000, 2), seed=args.seed,
               per_episode=[dict(s=int(r["success"]), l=int(r["lost"]), m=r["max_mem"], c=r["confusion"],
                                 t=r["steps"], r=r["retries"], rw=r["retry_why"]) for r in eps],
               retry=args.retry, mean_retries=sum(r["retries"] for r in eps) / len(eps))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "per_episode"}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
