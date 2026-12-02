#!/usr/bin/env python3
"""How much does each trained policy lean on the current image vs its memory?

On the held-out validation demos, the action-prediction error (masked L1 over the 2 s chunk, CVAE
latent = 0 as at run time) is measured three ways:
    normal            the inputs as recorded
    image swapped     the current image (and its past frame, if any) taken from another random frame
    memory swapped    the history input (past joints / past frame) taken from another random frame
"image reliance" = error increase when the image is swapped, relative to normal; likewise for memory.
A policy that copies its own recent motion instead of looking leans little on the image.

    python scripts/tools/analyze_memory.py --task stack --out results/memory_reliance_stack.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omx_relay.learning import data as D  # noqa: E402
from omx_relay.learning.act import ACT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="stack", choices=["relay", "stack"])
ap.add_argument("--runs", nargs="+", default=None)
ap.add_argument("--batches", type=int, default=40)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out", default="")
args = ap.parse_args()
dev = torch.device("cuda")
MEMS = ["none", "q1s_n10", "q2s_n10", "q3s_n10", "q4s_n10", "q8s_n10", "img1s", "img2s", "img3s", "img4s", "img8s"]
runs = args.runs or [f"d300_none_{m}" for m in MEMS]
path, skip = ("data/relay_demos.hdf5", 100) if args.task == "relay" else ("data/stack_demos.hdf5", 300)
dv = D.load([str(ROOT / path)], stage="all", use_image=True, relay=True, task=args.task, max_demos=10,
            skip_demos=skip, verbose=False)
frames = np.arange(len(dv["qpos"]))
res = {}
for run in runs:
    p = ROOT / f"runs/{args.task}/{run}/best.pt"
    if not p.exists():
        continue
    ck = torch.load(p, map_location=dev, weights_only=False)
    cfg, a = ck["meta"]["cfg"], ck["meta"]["args"]
    stats = {k: np.array(v, dtype=np.float32) for k, v in ck["meta"]["stats"].items()}
    m = ACT(**cfg, pretrained=False).to(dev).eval()
    m.load_state_dict(ck["model"])
    smp = D.ChunkSampler(dv, stats, cfg["chunk"], frames, dev, use_image=True, use_state=False,
                         n_stages=cfg.get("stage_dim", 0), hist_q=tuple(a.get("hist_q", (0, 1))),
                         hist_img=tuple(a.get("hist_img", (1, 1))))
    nf = cfg.get("n_frames", 1)
    errs = {"normal": [], "image_swapped": [], "memory_swapped": []}
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(args.batches):
            b = smp.batch(args.batch, augment=False)
            perm = torch.randperm(args.batch, device=dev)
            mask = (~b["is_pad"]).float()

            def l1(img, hist):
                pred, _ = m(b["qpos"], img, None, stage=b.get("stage"), hist=hist)
                e = (pred.float() - b["actions"]).abs().mean(-1)
                return float((e * mask).sum() / mask.sum())

            img, hist = b["image"], b.get("hist")
            errs["normal"].append(l1(img, hist))
            if nf > 1:   # swap only the current frame for the image test, only the past frame for the memory test
                im_cur = img.clone(); im_cur[:, 0] = img[perm, 0]
                im_mem = img.clone(); im_mem[:, 1:] = img[perm, 1:]
                errs["image_swapped"].append(l1(im_cur, hist))
                errs["memory_swapped"].append(l1(im_mem, hist))
            else:
                errs["image_swapped"].append(l1(img[perm], hist))
                errs["memory_swapped"].append(l1(img, hist[perm]) if hist is not None else float("nan"))
    r = {k: float(np.mean(v)) for k, v in errs.items()}
    r["image_reliance"] = r["image_swapped"] / r["normal"] - 1
    r["memory_reliance"] = r["memory_swapped"] / r["normal"] - 1 if not np.isnan(r["memory_swapped"]) else None
    res[run] = r
    print(f"{run:22s} normal {r['normal']:.4f}  image swapped {r['image_swapped']:.4f} (+{100 * r['image_reliance']:.0f}%)  "
          + (f"memory swapped {r['memory_swapped']:.4f} (+{100 * r['memory_reliance']:.0f}%)" if r["memory_reliance"] is not None else ""),
          flush=True)
    del m
    torch.cuda.empty_cache()
if args.out:
    Path(ROOT / args.out).write_text(json.dumps(res, indent=1))
