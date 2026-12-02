#!/usr/bin/env python3
"""Figures for the cube relay summary report (CPU only; reads demos and results/relay.jsonl).

    HDF5_USE_FILE_LOCKING=FALSE python figures/relay_report/make_figures.py
"""
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
R = {}
for line in (ROOT / "results/relay.jsonl").read_text().splitlines():
    e = json.loads(line)
    R[e["tag"]] = e
succ = lambda t: 100 * R[t]["success"]

# 1. task scenes (demo 0); flipped left-right so the left arm is on the left
with h5py.File(ROOT / "data/relay_demos.hdf5", "r") as f:
    g = f["data/demo_0"]
    scenes = [(0, "시작"), (750, "① 끝난 뒤"), (1300, "② 끝난 뒤"), (2020, "③ 끝난 뒤"), (2640, "④ 완료")]
    imgs = [g["obs/image"][t][:, ::-1] for t, _ in scenes]
fig, axs = plt.subplots(1, 5, figsize=(12, 2.3))
for i, (a, im, (t, lab)) in enumerate(zip(axs, imgs, scenes)):
    a.imshow(im, interpolation="bilinear")
    a.set_xticks([]); a.set_yticks([])
    rep = i in (1, 3)
    for s in a.spines.values():
        s.set_visible(True); s.set_color("#d62728" if rep else "#999"); s.set_linewidth(3 if rep else 0.8)
    a.set_title(lab, fontsize=11, color="#d62728" if rep else "black", fontweight="bold" if rep else "normal")
fig.text(0.5, -0.04, "빨간 테두리: 똑같은 장면(큐브는 받침대, 두 손은 빔)인데 다음 행동이 다름 "
         "— ① 뒤에는 오른팔이 오른쪽으로, ③ 뒤에는 왼팔이 왼쪽으로", ha="center", fontsize=10, color="#d62728")
fig.tight_layout()
fig.savefig(OUT / "fig1_task.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# grid cells (results/relay_grid.csv, scripts/tools/make_relay_table.py)
import csv  # noqa: E402
G = list(csv.DictReader(open(ROOT / "results/relay_grid.csv", encoding="utf-8-sig")))
gv = lambda mem, st, k="success": float(next(r[k] for r in G if r["memory"] == mem and r["stage"] == st))
STC = [("없음", "#555", "o"), ("단계 입력", "#d62728", "^"), ("단계 분할", "#ff7f0e", "s")]

# 2. memory length vs success: joints / images, one line per stage information
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
for ax, (kind, secs) in zip(axs, (("관절", [1, 2, 3, 4, 8]), ("이미지", [1, 2, 3, 4]))):
    xs = [0] + secs
    for st, c, m in STC:
        ys = [gv("기억 없음", st)] + [gv(f"{kind} {t}초", st) for t in secs]
        ax.plot(xs, ys, marker=m, color=c, label=f"단계 정보: {st}", lw=2, ms=6)
    ax.set_xticks(xs); ax.set_xticklabels(["없음"] + [f"{t}초" for t in secs])
    ax.set_xlabel(f"과거 {kind} 기억 길이"); ax.set_title(f"{kind} 기억", fontsize=10)
    ax.grid(alpha=0.3); ax.set_ylim(-3, 100)
axs[0].set_ylabel("성공률 (%)")
axs[1].legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig2_memory.png", dpi=200)
plt.close(fig)

# 3. how far each method gets (stage reached)
meth = [("기본", "A300_retry"), ("단계 입력", "E300_est_stall"), ("단계 분할", "D300_est_stall"),
        ("관절 4초", "C300_q4s_n10"), ("단계 입력\n+ 관절 1초", "F300_stagein_q1s"), ("단계 입력\n+ 이미지 4초", "F300_stagein_img4s")]
cols = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
fig, ax = plt.subplots(figsize=(6.6, 3.3))
x = np.arange(len(meth))
for k in range(4):
    ax.bar(x + (k - 1.5) * 0.2, [100 * R[t]["reached"][k] for _, t in meth], 0.2, color=cols[k],
           label=f"{k + 1}단계 완료" + (" (=성공)" if k == 3 else ""))
ax.set_xticks(x); ax.set_xticklabels([m for m, _ in meth], fontsize=9)
ax.set_ylabel("에피소드 비율 (%)"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
ax.legend(fontsize=8, ncol=4, loc="upper center", frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig3_stages.png", dpi=200)
plt.close(fig)

# 4. success vs training cost: every grid cell, grouped by cost
GRP = [("one", "모델 1개\n관절 기억·단계 입력"), ("one_img", "모델 1개\n+ 이미지 기억"),
       ("split", "단계 분할 (모델 4개)\n+ 관절 기억"), ("split_img", "단계 분할 (모델 4개)\n+ 이미지 기억")]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
rng = np.random.default_rng(0)
for gi, (g, lab) in enumerate(GRP):
    rows = [r for r in G if r["group"] == g]
    for r in rows:
        c, m = next((c, m) for st, c, m in STC if st == r["stage"])
        ax.scatter(gi + rng.uniform(-0.18, 0.18), float(r["success"]), color=c, marker=m, s=38, edgecolor="k", lw=0.4, zorder=3)
    tmin = float(rows[0]["train_min"])
    ax.text(gi, -14, f"학습 {tmin:.0f}분", ha="center", fontsize=8.5, color="#333")
ax.set_xticks(range(len(GRP))); ax.set_xticklabels([l for _, l in GRP], fontsize=8.5)
ax.set_ylabel("성공률 (%)"); ax.set_ylim(-20, 100); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=0.3)
for st, c, m in STC:
    ax.scatter([], [], color=c, marker=m, edgecolor="k", lw=0.4, label=f"단계 정보: {st}")
ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(0.99, 0.18))
fig.tight_layout()
fig.savefig(OUT / "fig4_cost.png", dpi=200)
plt.close(fig)
print("figures written to", OUT)
