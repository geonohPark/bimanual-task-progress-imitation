#!/usr/bin/env python3
"""Cube relay study: success vs resources, one row per method.

Resources per method, from its checkpoints (a per-stage method sums its 4 policies):
    params (policy part, without the training-only CVAE encoder), training peak GPU memory,
    training ms/step and total GPU time, inference latency (one env, batch 1, measured here).
Success, lost, confusion from results/relay.jsonl (eval_relay.py). Paired McNemar p-values
against the plain single policy. Writes results/relay_summary.json and a success-vs-cost plot.

    python scripts/tools/summarize_relay.py --spec results/relay_methods.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omx_relay.learning.act import ACT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True, help="JSON list of {name, tag, runs: [run dirs], base?}")
ap.add_argument("--results", default="results/relay.jsonl")
ap.add_argument("--out", default="results/relay_summary.json")
ap.add_argument("--plot", default="results/relay_success_vs_cost.png")
args = ap.parse_args()
dev = "cuda"


@torch.no_grad()
def latency_ms(run, reps=200):
    ck = torch.load(Path(run) / "best.pt", map_location=dev, weights_only=False)
    cfg = ck["meta"]["cfg"]
    m = ACT(**cfg, pretrained=False).to(dev).eval()
    m.load_state_dict(ck["model"])
    q = torch.zeros(1, 14, device=dev)
    nf = cfg.get("n_frames", 1)
    img = torch.rand((1, nf, 3, 96, 160) if nf > 1 else (1, 3, 96, 160), device=dev)
    kw = {}
    if cfg.get("stage_dim"):
        kw["stage"] = torch.zeros(1, cfg["stage_dim"], device=dev)
    if cfg.get("hist_dim"):
        kw["hist"] = torch.zeros(1, cfg["hist_dim"], device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(20):
            m(q, img, None, **kw)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(reps):
            m(q, img, None, **kw)
        torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


def resources(runs):
    r = dict(params=0, train_gpu_mb=0, train_min=0.0, latency_ms=0.0, n_models=0)
    for run in runs:
        meta = json.loads((Path(run) / "meta.json").read_text())
        h = json.loads((Path(run) / "history.json").read_text())
        if not meta["args"].get("init"):          # a continued run is the same network, count it once
            r["params"] += meta["n_params_policy"]
            r["n_models"] += 1
        r["train_gpu_mb"] = max(r["train_gpu_mb"], h[-1]["peak_gpu_mb"])
        r["train_min"] += h[-1]["ms_per_step"] * h[-1]["step"] / 60000
        r["latency_ms"] = max(r["latency_ms"], latency_ms(run))     # one stage policy runs at a time
    r["train_min"] = round(r["train_min"], 1)
    r["latency_ms"] = round(r["latency_ms"], 2)
    return r


def mcnemar(a, b):
    """exact two-sided McNemar on paired 0/1 outcomes."""
    from math import comb
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


spec = json.loads(Path(args.spec).read_text())
evals = {}
for line in Path(args.results).read_text().splitlines():
    if line.strip():
        e = json.loads(line)
        evals[e["tag"]] = e                      # the latest run of a tag wins
base = next((s for s in spec if s.get("base")), spec[0])
base_ep = [x["s"] for x in evals[base["tag"]]["per_episode"]] if base["tag"] in evals else None
rows = []
for s in spec:
    row = dict(name=s["name"], tag=s["tag"], **resources(s["runs"]))
    e = evals.get(s["tag"])
    if e:
        ep = [x["s"] for x in e["per_episode"]]
        row.update(success=e["success"], ci95=wilson(sum(ep), len(ep)), lost=e["lost"], confusion=e["confusion"],
                   reached=e["reached"], episodes=e["episodes"],
                   p_vs_base=round(mcnemar(base_ep, ep), 4) if base_ep and s is not base else None)
    if e:
        # efficiency: success per training GPU-hour and per 100 M policy parameters
        row["succ_per_gpu_h"] = round(100 * row["success"] / (row["train_min"] / 60), 1)
        row["succ_per_100M"] = round(100 * row["success"] / (row["params"] / 1e8), 1)
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
# Pareto front: no other method is at least as good on success AND at least as cheap on every
# resource (params, training time, latency, training GPU memory), and strictly better on one.
# Resources within 15% of each other count as equal (latency and timing jitter by a few %).
RES_KEYS = ("params", "train_min", "latency_ms", "train_gpu_mb")
done = [r for r in rows if "success" in r]
le = lambda a, b: a <= 1.15 * b
lt = lambda a, b: a < b / 1.15
for r in done:
    r["pareto"] = not any(
        o is not r and o["success"] >= r["success"] and all(le(o[k], r[k]) for k in RES_KEYS)
        and (o["success"] > r["success"] or any(lt(o[k], r[k]) for k in RES_KEYS)) for o in done)
Path(args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
md = ["| method | success (95% CI) | p vs base | confusion | lost | models | params (M) | train (min) | "
      "train GPU (GB) | latency (ms) | success/GPU-h | success/100M | Pareto |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(done, key=lambda r: -r["success"]):
    md.append(f"| {r['name']} | {100 * r['success']:.0f}% ({100 * r['ci95'][0]:.0f}-{100 * r['ci95'][1]:.0f}) | "
              f"{r['p_vs_base'] if r['p_vs_base'] is not None else '-'} | {100 * r['confusion']:.0f}% | "
              f"{100 * r['lost']:.0f}% | {r['n_models']} | {r['params'] / 1e6:.0f} | {r['train_min']:.0f} | "
              f"{r['train_gpu_mb'] / 1024:.1f} | {r['latency_ms']:.1f} | {r['succ_per_gpu_h']} | "
              f"{r['succ_per_100M']} | {'*' if r['pareto'] else ''} |")
Path(args.out).with_suffix(".md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, key, lab in zip(axs, ("params", "train_min", "latency_ms"),
                        ("policy parameters (M)", "training GPU time (min)", "inference latency (ms, batch 1)")):
    for r in rows:
        if "success" not in r:
            continue
        x = r[key] / 1e6 if key == "params" else r[key]
        lo, hi = r["ci95"]
        ax.errorbar(x, r["success"] * 100, yerr=[[100 * (r["success"] - lo)], [100 * (hi - r["success"])]],
                    fmt="o", capsize=3)
        ax.annotate(r["name"] + (" *" if r.get("pareto") else ""), (x, r["success"] * 100),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel(lab)
    ax.set_ylabel("success (%)")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)
fig.suptitle("Cube relay: success vs resources")
fig.tight_layout()
fig.savefig(args.plot, dpi=150)
print("saved", args.out, args.plot)
