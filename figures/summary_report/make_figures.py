#!/usr/bin/env python3
"""Figures for the whole-study summary (both tasks), from results/relay_grid.csv and results/stack_grid.csv.

    python figures/summary_report/make_figures.py
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
G = {t: list(csv.DictReader(open(ROOT / f"results/{t}_grid.csv", encoding="utf-8-sig"))) for t in ("relay", "stack")}
NAME = {"relay": "큐브 릴레이", "stack": "교대 쌓기"}
STC = [("없음", "#555", "o"), ("단계 입력", "#d62728", "^"), ("단계 분할", "#ff7f0e", "s")]
gv = lambda t, mem, st, k="success": float(next(r[k] for r in G[t] if r["memory"] == mem and r["stage"] == st))

# memory length curves: rows = task, cols = joint / image memory
fig, axs = plt.subplots(2, 2, figsize=(9.6, 5.6), sharey=True)
for i, t in enumerate(("relay", "stack")):
    for j, (kind, secs) in enumerate((("관절", [1, 2, 3, 4, 8]), ("이미지", [1, 2, 3, 4, 8]))):
        ax = axs[i, j]
        xs = [0] + secs
        for st, c, m in STC:
            ax.plot(xs, [gv(t, "기억 없음", st)] + [gv(t, f"{kind} {s}초", st) for s in secs], marker=m, color=c,
                    lw=2, ms=5.5, label=f"단계 정보: {st}")
        ax.set_xticks(xs); ax.set_xticklabels(["없음"] + [f"{s}초" for s in secs])
        ax.set_ylim(-3, 100); ax.grid(alpha=0.3)
        ax.set_title(f"{NAME[t]} · {kind} 기억", fontsize=10)
        if j == 0:
            ax.set_ylabel("성공률 (%)")
        if i == 1:
            ax.set_xlabel(f"과거 {kind} 기억 길이")
axs[0, 1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig_memory.png", dpi=200)
plt.close(fig)

# success vs cost, both tasks side by side
GRP = [("one", "모델 1개\n(관절·단계 입력)"), ("one_img", "모델 1개\n+ 이미지"), ("split", "단계 분할\n+ 관절"), ("split_img", "단계 분할\n+ 이미지")]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
rng = np.random.default_rng(0)
for ax, t in zip(axs, ("relay", "stack")):
    for gi, (g, lab) in enumerate(GRP):
        rows = [r for r in G[t] if r["group"] == g]
        for r in rows:
            c, m = next((c, m) for st, c, m in STC if st == r["stage"])
            ax.scatter(gi + rng.uniform(-0.18, 0.18), float(r["success"]), color=c, marker=m, s=30, edgecolor="k", lw=0.4, zorder=3)
        ax.text(gi, -15, f"{float(rows[0]['train_min']):.0f}분", ha="center", fontsize=8.5, color="#333")
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in GRP], fontsize=8)
    ax.set_ylim(-22, 100); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"{NAME[t]}  (아래 숫자: 학습 시간)", fontsize=10)
axs[0].set_ylabel("성공률 (%)")
for st, c, m in STC:
    axs[1].scatter([], [], color=c, marker=m, edgecolor="k", lw=0.4, label=f"단계 정보: {st}")
axs[1].legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.2))
fig.tight_layout()
fig.savefig(OUT / "fig_cost.png", dpi=200)
plt.close(fig)
print("written")

# why longer memory can hurt: (a) image reliance vs joint-memory length, with success; (b) control runs
import json  # noqa: E402
rel = {t: json.load(open(ROOT / f"results/memory_reliance_{t}.json")) for t in ("relay", "stack")}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.45]})
ax = axs[0]
secs = [1, 2, 3, 4, 8]
for t, c in (("relay", "#1f77b4"), ("stack", "#d62728")):
    ys = [100 * rel[t][f"d300_none_q{s}s_n10"]["image_reliance"] for s in secs]
    ax.plot(secs, ys, "o-", color=c, lw=2, label=f"{NAME[t]}: 화면 의존도")
ax.set_xticks(secs); ax.set_xticklabels([f"{s}초" for s in secs])
ax.set_xlabel("관절 기억 길이"); ax.set_ylabel("지금 화면을 바꿨을 때\n예측 오차 증가 (%)")
ax.grid(alpha=0.3); ax.set_ylim(0, 1100)
ax2 = ax.twinx()
for t, c in (("relay", "#1f77b4"), ("stack", "#d62728")):
    ax2.plot(secs, [gv(t, f"관절 {s}초", "없음") for s in secs], "s--", color=c, alpha=0.55, lw=1.5, label=f"{NAME[t]}: 성공률")
ax2.set_ylabel("성공률 (%, 점선)"); ax2.set_ylim(0, 100); ax2.spines["right"].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
ax.set_title("(가) 기억이 길수록 지금 화면을 덜 본다", fontsize=10)
ax = axs[1]
R = {}
for line in open(ROOT / "results/stack.jsonl"):
    e = json.loads(line)
    R[e["tag"]] = e["success"] * 100
bars = [("관절 4초\n10개\n0.4초 간격", R["S_none_q4s_n10"], "#1f77b4"), ("관절 8초\n10개\n0.8초 간격", R["S_none_q8s_n10"], "#9ecae1"),
        ("관절 8초\n20개\n0.4초 간격", R["S_none_q8s_n20"], "#9ecae1"), ("관절 8초\n40개\n0.2초 간격", R["S_none_q8s_n40"], "#6baed6"),
        ("이미지 4초\n4초 전\n1장", R["S_none_img4s"], "#a1d99b"), ("이미지 4초\n+ 2초 전\n1장", R["S_none_img4s_2f"], "#2ca02c"),
        ("이미지 8초\n8초 전\n1장", R["S_none_img8s"], "#a1d99b")]
x = np.arange(len(bars))
ax.bar(x, [b[1] for b in bars], color=[b[2] for b in bars], edgecolor="k", lw=0.4)
for xi, b in zip(x, bars):
    ax.text(xi, b[1] + 2, f"{b[1]:.0f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=8)
ax.set_ylim(0, 100); ax.set_ylabel("성공률 (%)"); ax.grid(axis="y", alpha=0.3)
ax.set_title("(나) 교대 쌓기 대조 실험: 길이 · 간격 · 최근 정보", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_memlen.png", dpi=200)
plt.close(fig)
print("memlen written")
