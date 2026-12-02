#!/usr/bin/env python3
"""Figures for the alternating-stack summary report (CPU only).

Reads results/stack.jsonl, results/stack_grid.csv, an example episode recorded with the oblique
camera (videos/sv_stagein_img3s_env0_success.mp4) and its per-step trace.

    python figures/stack_report/make_figures.py
"""
import csv
import json
from pathlib import Path

import imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
R = {}
for line in (ROOT / "results/stack.jsonl").read_text().splitlines():
    e = json.loads(line)
    R[e["tag"]] = e
G = list(csv.DictReader(open(ROOT / "results/stack_grid.csv", encoding="utf-8-sig")))
gv = lambda mem, st, k="success": float(next(r[k] for r in G if r["memory"] == mem and r["stage"] == st))
STC = [("없음", "#555", "o"), ("단계 입력", "#d62728", "^"), ("단계 분할", "#ff7f0e", "s")]

# 1. the seven resting states of one successful episode (oblique camera), cropped around the platform
tr = np.load(ROOT / "data/tmp/stack_vid_trace.npz")
mem, gl, gr, act = tr["mem"][0], tr["gp_l"][0], tr["gp_r"][0], tr["active"][0]
T = int(act.sum())
ts = [int(np.argmax(mem >= k)) for k in range(1, 7)]
ctr = np.array([-0.364, 0.30])
bounds = [0] + ts + [T]
pick = [0]
for k in range(1, 6):                       # frame with both hands farthest from the platform
    seg = np.arange(bounds[k] + 20, bounds[k + 1] - 2)
    d = np.minimum(np.linalg.norm(gl[seg, :2] - ctr, axis=1), np.linalg.norm(gr[seg, :2] - ctr, axis=1))
    pick.append(int(seg[np.argmax(d)]))
pick.append(T - 1)
rd = imageio.get_reader(OUT / "videos/sv_stagein_img3s_env0_success.mp4")
nf = rd.count_frames()


def crop(img, h=200, w=330):
    body = img[30:]
    white = (body > 215).all(-1)
    ys, xs = np.nonzero(white)
    cy, cx = int(np.median(ys)) + 30, int(np.median(xs))
    y0 = int(np.clip(cy - h * 0.55, 30, img.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, img.shape[1] - w))
    return img[y0:y0 + h, x0:x0 + w]


frames = [crop(rd.get_data(min(nf - 1, t // 2))) for t in pick]
labels = ["시작  (1·0·2)", "① 끝  (0·1·2)", "② 끝  (0·2·1)", "③ 끝  (1·2·0)", "④ 끝  (0·2·1)", "⑤ 끝  (0·1·2)",
          "⑥ 끝 = 완료  (1·0·2)"]
rep = {1: "#1f77b4", 5: "#1f77b4", 2: "#d62728", 4: "#d62728"}
fig, axs = plt.subplots(2, 4, figsize=(12, 4.6))
for i, a in enumerate(axs.flat):
    if i >= 7:
        a.axis("off")
        a.text(0.02, 0.62, "괄호: 높이 (M1 · 탑 · M2)", fontsize=10, transform=a.transAxes)
        a.text(0.02, 0.42, "빨강 ②=④, 파랑 ①=⑤: 같은 장면,", fontsize=10, transform=a.transAxes)
        a.text(0.02, 0.27, "다음에 같은 팔이 집을 대상이 다름", fontsize=10, transform=a.transAxes)
        continue
    a.imshow(frames[i])
    a.set_xticks([]); a.set_yticks([])
    c = rep.get(i)
    for s in a.spines.values():
        s.set_visible(True); s.set_color(c or "#999"); s.set_linewidth(3 if c else 0.8)
    a.set_title(labels[i], fontsize=10.5, color=c or "black", fontweight="bold" if c else "normal")
fig.tight_layout()
fig.savefig(OUT / "fig1_task.png", dpi=200, bbox_inches="tight")
plt.close(fig)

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

# 3. how far each method gets (six stages)
meth = [("기본", "S_none_none"), ("단계 입력", "S_stagein_none"), ("단계 분할", "S_split_none"),
        ("관절 4초", "S_none_q4s_n10"), ("단계 입력\n+ 이미지 3초", "S_stagein_img3s"), ("단계 분할\n+ 이미지 4초", "S_split_img4s")]
cols = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#08306b"]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
x = np.arange(len(meth))
for k in range(6):
    ax.bar(x + (k - 2.5) * 0.13, [100 * R[t]["reached"][k] for _, t in meth], 0.13, color=cols[k],
           label=f"{k + 1}" + (" (=성공)" if k == 5 else ""))
ax.set_xticks(x); ax.set_xticklabels([m for m, _ in meth], fontsize=9)
ax.set_ylabel("단계를 끝낸 비율 (%)"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
ax.legend(fontsize=8, ncol=6, loc="upper center", frameon=False, title="끝낸 단계", title_fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig3_stages.png", dpi=200)
plt.close(fig)

# 4. success vs training cost: every grid cell, grouped by cost
GRP = [("one", "모델 1개\n관절 기억·단계 입력"), ("one_img", "모델 1개\n+ 이미지 기억"),
       ("split", "단계 분할 (모델 6개)\n+ 관절 기억"), ("split_img", "단계 분할 (모델 6개)\n+ 이미지 기억")]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
rng = np.random.default_rng(0)
for gi, (g, lab) in enumerate(GRP):
    rows = [r for r in G if r["group"] == g]
    for r in rows:
        c, m = next((c, m) for st, c, m in STC if st == r["stage"])
        ax.scatter(gi + rng.uniform(-0.18, 0.18), float(r["success"]), color=c, marker=m, s=38, edgecolor="k", lw=0.4, zorder=3)
    ax.text(gi, -14, f"학습 {float(rows[0]['train_min']):.0f}분", ha="center", fontsize=8.5, color="#333")
ax.set_xticks(range(len(GRP))); ax.set_xticklabels([l for _, l in GRP], fontsize=8.5)
ax.set_ylabel("성공률 (%)"); ax.set_ylim(-20, 100); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=0.3)
for st, c, m in STC:
    ax.scatter([], [], color=c, marker=m, edgecolor="k", lw=0.4, label=f"단계 정보: {st}")
ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(0.99, 0.18))
fig.tight_layout()
fig.savefig(OUT / "fig4_cost.png", dpi=200)
plt.close(fig)
print("figures written to", OUT)
