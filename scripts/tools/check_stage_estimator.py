#!/usr/bin/env python3
"""Accuracy of the grip-event stage estimator on recorded relay demos (no Isaac Sim, no GPU).

Ground truth is the cube's route (progress memory, last column of the recorded state): it advances
when the cube comes to rest at the next place. The estimator advances at the release, a little
earlier; the lag at each transition and the agreement over all steps are reported.

    python scripts/tools/check_stage_estimator.py data/relay_demos.hdf5 [--task=stack]
"""
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from omx_relay.learning.stage_estimator import ORDERS, estimate_sequence  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--task=")]
task = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--task=")), "relay")
order = ORDERS[task]
NS = len(order)
f = h5py.File(args[0] if args else "data/relay_demos.hdf5", "r")
agree, lags, final_ok, n = [], [], 0, 0
for k in sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1])):
    g = f["data"][k]
    gt = g["state"][:, -1].astype(int)
    est = estimate_sequence(g["obs/qpos"][:], order)
    agree.append(float((est == gt).mean()))
    for s in range(1, NS + 1):
        te = np.flatnonzero(est >= s)
        tg = np.flatnonzero(gt >= s)
        if len(te) and len(tg):
            lags.append(int(tg[0] - te[0]))
    final_ok += int(est[-1] == NS)
    n += 1
lags = np.array(lags)
print(f"demos {n} | step agreement {np.mean(agree):.4f} (min {np.min(agree):.4f}) | final stage = done in {final_ok}/{n}")
print(f"transition lag (truth - estimate, steps): median {np.median(lags):.0f}, 95% within "
      f"[{np.percentile(lags, 2.5):.0f}, {np.percentile(lags, 97.5):.0f}], transitions {len(lags)}/{NS * n}")
