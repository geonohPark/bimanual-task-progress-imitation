#!/usr/bin/env python3
"""Train one ACT policy: monolithic (--stage all) or for one stage (A / B / C).

    python scripts/train_act.py --data data/demos_r1.hdf5 --stage all --max_demos 200 --out runs/mono_200
    python scripts/train_act.py --data data/demos_r1.hdf5 --stage B --max_demos 200 --out runs/stageB_200

Runs in the Isaac Lab python env but does not start Isaac Sim.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx_relay.learning.act import ACT, act_loss  # noqa: E402
from omx_relay.learning import data as D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--stage", default="all", choices=["all", "A", "B", "C"] + [f"r{k}" for k in range(6)],
                help="r0..r5: one stage of the relay (4) or stack (6) task, cut by the grip-event stage estimator")
ap.add_argument("--task", default="relay", choices=["relay", "stack"], help="which progress task the --relay data is")
ap.add_argument("--relay", action="store_true", help="cube relay data (stage labels from the grip-event estimator)")
ap.add_argument("--stage_input", type=int, default=0, help="number of stages: feed the estimated stage as a one-hot")
ap.add_argument("--hist_q", type=int, nargs=2, default=[0, 1], metavar=("N", "STRIDE"),
                help="past joint readings: N of them, every STRIDE steps")
ap.add_argument("--hist_img", type=int, nargs=2, default=[1, 1], metavar=("FRAMES", "STRIDE"),
                help="current + FRAMES-1 past images, every STRIDE steps")
ap.add_argument("--max_demos", type=int, default=0)
ap.add_argument("--no_image", action="store_true", help="State mode: object state instead of the camera (debug).")
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lr_backbone", type=float, default=1e-5)
ap.add_argument("--chunk", type=int, default=100)
ap.add_argument("--kl", type=float, default=10.0)
ap.add_argument("--d_model", type=int, default=512)
ap.add_argument("--val_frac", type=float, default=0.05)
ap.add_argument("--val_skip", type=int, default=-1,
                help="Validate on separate demos of the first data file: demos [val_skip, val_skip+val_n). "
                     "Needed with only a handful of training demos, where none can be held out.")
ap.add_argument("--val_n", type=int, default=10)
ap.add_argument("--stage_stats", action="store_true",
                help="Normalize with statistics of this stage's frames only (old behaviour). Default: statistics "
                     "of the full episodes, shared by every policy. Stage-only statistics blow up the idle arm's "
                     "per-episode random start pose (std 0.03 rad in stage A) into an episode fingerprint the "
                     "policy can memorize instead of reading the image.")
ap.add_argument("--init", default="", help="start from this checkpoint's weights (same architecture)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
use_image = not args.no_image

t0 = time.time()
d = D.load(args.data, stage=args.stage, use_image=use_image, max_demos=args.max_demos, relay=args.relay,
           task=args.task)
if args.stage == "all" or args.stage_stats:
    stats = D.norm_stats(d)
else:
    stats = D.norm_stats(D.load(args.data, stage="all", use_image=False, max_demos=args.max_demos, verbose=False,
                                relay=args.relay, task=args.task))
if args.val_skip >= 0:
    train_frames = np.arange(len(d["qpos"]))
    dv = D.load([D._split_path(args.data[0])[0]], stage=args.stage, use_image=use_image, relay=args.relay, task=args.task,
                max_demos=args.val_n, skip_demos=args.val_skip, verbose=False)
    val_frames = np.arange(len(dv["qpos"]))
else:
    # split by segment: the last val_frac of segments are held out
    seg_ids = np.unique(d["seg_start"])
    n_val = max(1, int(round(len(seg_ids) * args.val_frac))) if len(seg_ids) > 10 else 0
    val_segs = set(seg_ids[-n_val:].tolist()) if n_val else set()
    is_val = np.isin(d["seg_start"], list(val_segs))
    train_frames, val_frames = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    dv = d
print(f"[train] load {time.time() - t0:.0f}s  train frames {len(train_frames)}  val frames {len(val_frames)}", flush=True)

extra = dict(n_stages=args.stage_input, hist_q=tuple(args.hist_q), hist_img=tuple(args.hist_img))
tr = D.ChunkSampler(d, stats, args.chunk, train_frames, dev, use_image=use_image, use_state=not use_image, **extra)
va = D.ChunkSampler(dv, stats, args.chunk, val_frames, dev, use_image=use_image, use_state=not use_image, **extra) \
    if len(val_frames) else None

cfg = dict(qpos_dim=14, action_dim=14, state_dim=0 if use_image else len(D.STATE_COLS), use_image=use_image,
           stage_dim=args.stage_input, hist_dim=14 * args.hist_q[0], n_frames=args.hist_img[0],
           chunk=args.chunk, d_model=args.d_model)
model = ACT(**cfg).to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["model"])
    print(f"[train] init from {args.init}", flush=True)
bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
opt = torch.optim.AdamW([{"params": rest, "lr": args.lr}, {"params": bb, "lr": args.lr_backbone}], weight_decay=1e-4)
warm = 500
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))) * 0.9 + 0.1))

meta = dict(cfg=cfg, args=vars(args), stats={k: v.tolist() for k, v in stats.items()},
            n_params=sum(p.numel() for p in model.parameters()),
            n_params_policy=sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("vae")),
            n_demos=d["n_demos"], n_segs=d["n_segs"], n_frames=int(len(d["qpos"])))
(out / "meta.json").write_text(json.dumps(meta, indent=1))


def run(batch, train=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, st = model(batch["qpos"], batch.get("image"), batch.get("state"), batch["actions"], batch["is_pad"],
                         stage=batch.get("stage"), hist=batch.get("hist"))
    return act_loss(pred.float(), batch["actions"], batch["is_pad"],
                    (st[0].float(), st[1].float()) if st else None, args.kl)


best = float("inf")
hist = []
t0 = time.time()
for step in range(1, args.steps + 1):
    model.train()
    loss, info = run(tr.batch(args.batch))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    sched.step()
    if step % 1000 == 0 or step == args.steps:
        rec = {"step": step, "train_l1": info["l1"], "kl": info.get("kl", 0.0),
               "ms_per_step": round((time.time() - t0) / step * 1000, 1),
               "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20)}
        if va is not None:
            model.eval()
            with torch.no_grad():
                torch.manual_seed(step)
                vl = [run(va.batch(args.batch, augment=False))[1]["l1"] for _ in range(8)]
            rec["val_l1"] = float(np.mean(vl))
        hist.append(rec)
        print(f"[train] {rec}  {(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
        ckpt = {"model": model.state_dict(), "meta": meta, "step": step}
        torch.save(ckpt, out / "last.pt")
        if rec.get("val_l1", -step) < best:
            best = rec.get("val_l1", -step)
            torch.save(ckpt, out / "best.pt")
(out / "history.json").write_text(json.dumps(hist, indent=1))
(out / "last.pt").unlink(missing_ok=True)       # only best.pt is used; last.pt is a crash fallback during training
print(f"[train] done in {(time.time() - t0) / 60:.1f} min", flush=True)
