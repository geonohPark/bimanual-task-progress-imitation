#!/usr/bin/env python3
"""Charts, diagram and equations for the EE thesis poster, as 300-dpi JPG in figures/poster_ee/figs
(CPU only; reads results/{relay,stack}_grid.csv, results/*.jsonl, results/memory_reliance_*.json).

    python figures/poster_ee/make_figs.py
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("POSTER_FIG_DIR", Path(__file__).resolve().parent / "figs"))   # POSTER_FIG_DIR / POSTER_DPI: extra high-res export
DPI = int(os.environ.get("POSTER_DPI", 300))
OUT.mkdir(parents=True, exist_ok=True)
for f in ("Regular", "Bold", "Medium"):
    fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.fontset": "cm", "savefig.dpi": DPI,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
MAROON, BLUE, GRAY, ORANGE, GREEN = "#84182A", "#2F5D8A", "#6b6b6b", "#D9822B", "#2E8B57"
STC = [("없음", GRAY, "o"), ("단계 입력", MAROON, "^"), ("단계 분할", BLUE, "s")]
NAME = {"relay": "과제 1. 큐브 릴레이", "stack": "과제 2. 교대 쌓기"}
G = {t: list(csv.DictReader(open(ROOT / f"results/{t}_grid.csv", encoding="utf-8-sig"))) for t in ("relay", "stack")}
gv = lambda t, mem, st, k="success": float(next(r[k] for r in G[t] if r["memory"] == mem and r["stage"] == st))
MEMS = ["기억 없음"] + [f"관절 {s}초" for s in (1, 2, 3, 4, 8)] + [f"이미지 {s}초" for s in (1, 2, 3, 4, 8)]
ST = [s for s, _, _ in STC]


def save(fig, name):
    fig.savefig(OUT / f"{name}.jpg", pil_kwargs={"quality": 95})
    plt.close(fig)
    print("wrote", name)


# ---------- grids: success and efficiency, both tasks (heatmaps) ----------
cm = LinearSegmentedColormap.from_list("maroon", ["#ffffff", "#f3d3d8", "#c45a6b", MAROON])
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.08), gridspec_kw={"wspace": 0.08})
for i, (t, key, title, vmax) in enumerate((("relay", "success", "성공률 (%)", 100), ("relay", "efficiency", "효율", 200),
                                           ("stack", "success", "성공률 (%)", 100), ("stack", "efficiency", "효율", 200))):
    ax = axs[i]
    M = np.array([[gv(t, m, s, key) for s in ST] for m in MEMS])
    ax.imshow(M, cmap=cm, vmin=0, vmax=vmax, aspect="auto")
    best = M.max()
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            v = M[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.6,
                    color="white" if v > 0.62 * vmax else "black", fontweight="bold" if v == best else "normal")
            if v == best:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#f2b200", lw=2))
    ax.set_xticks(range(3)); ax.set_xticklabels(["없음", "단계\n입력", "단계\n분할"], fontsize=7.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MEMS)))
    ax.set_yticklabels(MEMS if i == 0 else [], fontsize=7.4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(0.5, color="white", lw=2); ax.axhline(5.5, color="white", lw=2)
    ax.set_title(title, fontsize=8.2, pad=26)
fig.text(0.31, 1.13, NAME["relay"], ha="center", fontsize=9.5, fontweight="bold")
fig.text(0.715, 1.13, NAME["stack"], ha="center", fontsize=9.5, fontweight="bold")
save(fig, "fig_grid")

# ---------- memory-length curves ----------
fig, axs = plt.subplots(1, 4, figsize=(7.4, 1.65), sharey=True, gridspec_kw={"wspace": 0.12})
for i, t in enumerate(("relay", "stack")):
    for j, kind in enumerate(("관절", "이미지")):
        ax = axs[2 * i + j]
        secs = [1, 2, 3, 4, 8]
        xs = np.arange(6)
        for st, c, m in STC:
            ax.plot(xs, [gv(t, "기억 없음", st)] + [gv(t, f"{kind} {s}초", st) for s in secs], marker=m, color=c,
                    lw=1.6, ms=4, label=st)
        ax.set_xticks(xs); ax.set_xticklabels(["0"] + [str(s) for s in secs], fontsize=7.5)
        ax.set_ylim(-3, 100); ax.grid(alpha=0.3)
        ax.set_title(f"{'과제 1' if t == 'relay' else '과제 2'} · {kind} 기억", fontsize=8.2)
        ax.set_xlabel("기억 길이 (초)", fontsize=7.5)
        if i + j == 0:
            ax.set_ylabel("성공률 (%)", fontsize=8)
axs[0].legend(fontsize=6.8, loc="lower right", title="단계 정보", title_fontsize=6.8, frameon=False)
save(fig, "fig_memory")

# ---------- success vs training cost ----------
GRP = [("one", "모델 1개"), ("one_img", "모델 1개\n+이미지"), ("split", "단계 분할"), ("split_img", "단계 분할\n+이미지")]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 1.42), sharey=True, gridspec_kw={"wspace": 0.06})
rng = np.random.default_rng(0)
for ax, t in zip(axs, ("relay", "stack")):
    for gi, (g, lab) in enumerate(GRP):
        rows = [r for r in G[t] if r["group"] == g]
        ax.axvspan(gi - 0.32, gi + 0.32, color="#f4f4f4", zorder=0)
        for r in rows:
            c, m = next((c, m) for st, c, m in STC if st == r["stage"])
            ax.scatter(gi + rng.uniform(-0.2, 0.2), float(r["success"]), color=c, marker=m, s=22, edgecolor="k",
                       lw=0.3, zorder=3)
        ax.text(gi, -17, f"학습 {float(rows[0]['train_min']):.0f}분", ha="center", fontsize=7.3, color="#333")
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in GRP], fontsize=7.3)
    ax.set_ylim(-24, 100); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", alpha=0.3)
    ax.set_title(NAME[t], fontsize=8.5)
axs[0].set_ylabel("성공률 (%)", fontsize=8)
for st, c, m in STC:
    axs[1].scatter([], [], color=c, marker=m, edgecolor="k", lw=0.3, label=st)
axs[1].legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="단계 정보", title_fontsize=6.8, frameon=False)
save(fig, "fig_cost")


# ---------- failure types ----------
def outcomes(path, tags):
    R = {json.loads(l)["tag"]: json.loads(l) for l in open(path)}
    rows = []
    for name, tag in tags:
        ep = R[tag]["per_episode"]
        n = len(ep)
        s = sum(x["s"] for x in ep)
        c = sum(1 for x in ep if not x["s"] and x["c"])
        lo = sum(1 for x in ep if not x["s"] and not x["c"] and x["l"])
        rows.append((name, 100 * s / n, 100 * c / n, 100 * lo / n, 100 * (n - s - c - lo) / n))
    return rows


R1 = outcomes(ROOT / "results/relay.jsonl", [("기본", "A300_retry"), ("단계\n입력", "E300_est_stall"), ("관절\n1초", "C300_q1s_retry"),
                                              ("단계 입력\n+관절 1초", "F300_stagein_q1s"), ("관절\n4초", "C300_q4s_n10")])
R2 = outcomes(ROOT / "results/stack.jsonl", [("기본", "S_none_none"), ("단계\n입력", "S_stagein_none"), ("관절\n1초", "S_none_q1s_n10"),
                                              ("단계 입력\n+관절 1초", "S_stagein_q1s_n10"), ("관절\n4초", "S_none_q4s_n10")])
fig, axs = plt.subplots(1, 2, figsize=(7.4, 1.65), sharey=True, gridspec_kw={"wspace": 0.05})
cols = [("성공", GREEN), ("혼동", MAROON), ("분실", ORANGE), ("시간 초과", "#a0a0a0")]
for ax, rows, title in zip(axs, (R1, R2), (NAME["relay"], NAME["stack"])):
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for k, (lab, c) in enumerate(cols):
        v = np.array([r[k + 1] for r in rows])
        ax.bar(x, v, 0.64, bottom=bottom, color=c, label=lab, edgecolor="white", lw=0.5)
        for xi, (vi, bi) in enumerate(zip(v, bottom)):
            if vi >= 8:
                ax.text(xi, bi + vi / 2, f"{vi:.0f}", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7)
    ax.set_title(title, fontsize=8.5); ax.set_ylim(0, 100)
axs[0].set_ylabel("에피소드 비율 (%)", fontsize=8)
axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
save(fig, "fig_failtype")

# ---------- why long memory hurts ----------
rel = {t: json.load(open(ROOT / f"results/memory_reliance_{t}.json")) for t in ("relay", "stack")}
RS = {json.loads(l)["tag"]: 100 * json.loads(l)["success"] for l in open(ROOT / "results/stack.jsonl")}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 1.75), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.5})
ax = axs[0]
secs = [0, 1, 2, 3, 4, 8]
for t, c in (("relay", BLUE), ("stack", MAROON)):
    ys = [100 * rel[t]["d300_none_none"]["image_reliance"]] + \
         [100 * rel[t][f"d300_none_q{s}s_n10"]["image_reliance"] for s in secs[1:]]
    ax.plot(range(6), ys, "o-", color=c, lw=1.8, ms=4, label=f"{'과제 1' if t == 'relay' else '과제 2'} 영상 의존도")
    for xi, y in zip(range(6), ys):
        if xi in (1, 5):
            ax.text(xi + (0.1 if xi == 1 else -0.25), y + (90 if t == "stack" else -170), f"{y:.1f}%", ha="center", fontsize=6.4, color=c)
ax.set_xticks(range(6)); ax.set_xticklabels(["없음", "1", "2", "3", "4", "8"], fontsize=7.5)
ax.set_xlabel("관절 기억 길이 (초)", fontsize=7.5); ax.set_ylabel("영상 교체 시 오차 증가율 (%)", fontsize=7.5)
ax.grid(alpha=0.3); ax.set_ylim(0, 1700); ax.tick_params(labelsize=7)
ax2 = ax.twinx()
for t, c in (("relay", BLUE), ("stack", MAROON)):
    ax2.plot(range(1, 6), [gv(t, f"관절 {s}초", "없음") for s in secs[1:]], "s--", color=c, alpha=0.5, lw=1.2, ms=3)
ax2.set_ylabel("성공률 (%, 점선)", fontsize=7.5); ax2.set_ylim(0, 100); ax2.tick_params(labelsize=7); ax2.spines["right"].set_visible(True)
ax.legend(fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
ax.set_title("(가) 관절 기억 길이에 따른 영상 의존도", fontsize=8.3)
ax = axs[1]
bars = [("관절 4초\n0.4s×10", RS["S_none_q4s_n10"], BLUE), ("관절 8초\n0.8s×10", RS["S_none_q8s_n10"], "#9db7d1"),
        ("관절 8초\n0.4s×20", RS["S_none_q8s_n20"], "#9db7d1"), ("관절 8초\n0.2s×40", RS["S_none_q8s_n40"], "#6189b0"),
        ("이미지\n4초 전", RS["S_none_img4s"], "#d9a3ac"), ("이미지 4초\n+2초 전", RS["S_none_img4s_2f"], MAROON),
        ("이미지\n8초 전", RS["S_none_img8s"], "#d9a3ac")]
x = np.arange(len(bars))
ax.bar(x, [b[1] for b in bars], color=[b[2] for b in bars], edgecolor="k", lw=0.3, width=0.7)
for xi, b in zip(x, bars):
    ax.text(xi, b[1] + 2, f"{b[1]:.0f}", ha="center", fontsize=7.2)
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=6)
ax.set_ylim(0, 100); ax.set_ylabel("성공률 (%)", fontsize=7.5); ax.grid(axis="y", alpha=0.3); ax.tick_params(axis="y", labelsize=7)
ax.set_title("(나) 과제 2 대조 실험: 기억 길이·간격·최근 영상", fontsize=8.3)
save(fig, "fig_memlen")


# ---------- method diagram (pictorial: real policy inputs and outputs of one demo) ----------
import h5py  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

with h5py.File(ROOT / "data/relay_demos.hdf5", "r") as f:
    d = f["data/demo_0"]
    T0, PAST = 780, 200                                 # stage 2 starts (other arm reaches), memory 4 s
    img_now, img_past = d["obs/image"][T0], d["obs/image"][T0 - PAST]
    qwin = d["obs/qpos"][T0 - PAST:T0 + 1]
    fut = [d["obs/image"][T0 + n] for n in (35, 65, 100)]
W, H = 7.4, 2.8
FS = 1.3                                             # poster: the figure is shown at ~0.9x, keep text readable
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")


def frame(ax, c, lw=1.4):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(c); sp.set_linewidth(lw)


def axes_in(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def lab(x, y, t, c="black", fs=7.6, bold=True, ha="center"):
    bg.text(x, y, t, ha=ha, va="center", fontsize=fs * FS, color=c, fontweight="bold" if bold else "normal")


def arr(a, b, c="#444", lw=1.3, ms=10):
    bg.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, shrinkA=0, shrinkB=0))


# --- current inputs ---
bg.add_patch(FancyBboxPatch((0.04, 0.05), 1.42, 2.68, boxstyle="round,pad=0,rounding_size=0.06", fc="#f7f7f7", ec="#bbb", lw=0.8))
lab(0.75, 2.6, "현재 입력", "#333", fs=8)
a = axes_in(0.14, 1.66, 1.22, 0.73); a.imshow(img_now, interpolation="bicubic"); frame(a, "#555")
lab(0.75, 1.55, "카메라 $I_t$", fs=7)
a = axes_in(0.14, 1.06, 1.22, 0.36)
a.bar(range(14), qwin[-1], color=[GRAY] * 7 + ["#9a9a9a"] * 7, width=0.75); a.axhline(0, color="#999", lw=0.5)
frame(a, "#555", 1.0)
lab(0.75, 0.95, "관절값 $q_t$ (14개)", fs=7)
for k in range(4):                                   # stage one-hot
    bg.add_patch(Rectangle((0.2 + 0.28 * k, 0.3), 0.24, 0.26, fc=MAROON if k == 1 else "white", ec=MAROON, lw=1.2))
    bg.text(0.32 + 0.28 * k, 0.43, "1" if k == 1 else "0", ha="center", va="center", fontsize=7 * FS,
            color="white" if k == 1 else MAROON, fontweight="bold")
lab(0.75, 0.7, "단계 정보 $s_t$", MAROON, fs=7)
lab(0.75, 0.15, "집게 파지·해제 계수", MAROON, fs=6, bold=False)

# --- past memory: one input, two kinds ---
bg.add_patch(FancyBboxPatch((1.58, 0.05), 1.62, 2.68, boxstyle="round,pad=0,rounding_size=0.06", fc="#f1f5fa", ec="#9db7d1", lw=0.8))
bg.add_patch(FancyBboxPatch((1.98, 2.46), 1.0, 0.24, boxstyle="round,pad=0,rounding_size=0.08", fc=BLUE, ec=BLUE))
lab(2.48, 2.58, "과거 기억 $h_t$", "white", fs=7.8)
bx = 1.74                                            # the fork: header -> two branches
bg.plot([1.98, bx, bx], [2.58, 2.58, 0.72], color=BLUE, lw=1.6, solid_capstyle="round")
for y in (1.88, 0.72):
    arr((bx, y), (1.92, y), BLUE, 1.6, 8)
a = axes_in(1.95, 1.58, 1.15, 0.62)
tt = np.arange(len(qwin)) / 50 - PAST / 50
JK = [int(k) for k in np.argsort(qwin.std(0))[::-1][:4]]   # the joints that moved most in the window
for k, c in zip(JK, ("#c0392b", "#e67e22", "#8e44ad", "#16a085")):
    a.plot(tt, qwin[:, k], color=c, lw=1.1)
a.set_xlim(tt[0], 0.05); a.set_facecolor("white")
frame(a, BLUE)
lab(2.52, 1.45, "① 관절 기억 (최근 N초)", BLUE, fs=6.5)
lab(2.52, 1.24, "또는", "#666", fs=6.8, bold=False)
a = axes_in(1.99, 0.43, 1.07, 0.64); a.imshow(img_past, interpolation="bicubic"); frame(a, BLUE)
lab(2.52, 0.3, "② 이미지 기억 (N초 전)", BLUE, fs=6.5)
lab(2.52, 0.13, "N = 1·2·3·4·8초", "#555", fs=6, bold=False)

# --- tokens ---
PX, PY0, PS, PG = 3.5, 1.62, 0.16, 0.03
TY = 0.78                                            # q/h/s/z row
AL = 0.3                                             # every connecting arrow: same length and head
lab(PX + 2.5 * (PS + PG), 2.58, "토큰", fs=7.8)
for r in range(3):
    for c in range(5):
        a = axes_in(PX + c * (PS + PG), PY0 + (2 - r) * (PS + PG), PS, PS)
        a.imshow(img_now[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32], interpolation="bicubic"); frame(a, "#777", 0.6)
lab(PX + 2.5 * (PS + PG), 1.45, "이미지 (ResNet18)", "#555", fs=6.2, bold=False)
for k, (c, t) in enumerate(((GRAY, "$q$"), (BLUE, "$h$"), (MAROON, "$s$"), ("#d4a017", "$z$"))):
    x = PX + k * 0.235                              # row ends where the image-token grid ends
    bg.add_patch(FancyBboxPatch((x, TY), 0.22, 0.26, boxstyle="round,pad=0,rounding_size=0.04", fc=c, ec=c))
    bg.text(x + 0.11, TY + 0.13, t, ha="center", va="center", fontsize=8 * FS, color="white")
lab(PX + 2.5 * (PS + PG), TY - 0.17, "관절 · 기억 · 단계", "#555", fs=6.2, bold=False)
lab(PX + 2.5 * (PS + PG), TY - 0.35, "+ 잠재변수 z (실행 시 0)", "#555", fs=6.2, bold=False)
arr((3.2, 1.95), (3.2 + AL, 1.95), lw=1.6, ms=13); arr((3.2, 0.91), (3.2 + AL, 0.91), lw=1.6, ms=13)
# --- ACT: encoder / decoder inside one block ---
TX, TW = 4.8, 1.3
bg.add_patch(FancyBboxPatch((TX, 0.1), TW, 2.62, boxstyle="round,pad=0,rounding_size=0.07", fc="#fbf3f5", ec=MAROON, lw=1.4))
bg.add_patch(FancyBboxPatch((TX, 2.4), TW, 0.32, boxstyle="round,pad=0,rounding_size=0.07", fc=MAROON, ec=MAROON))
bg.add_patch(Rectangle((TX, 2.4), TW, 0.12, fc=MAROON, ec=MAROON))
lab(TX + TW / 2, 2.56, "ACT 정책 (49M)", "white", fs=7.2)


def stack(x, y, w, h, n, fc, ec, title, sub):
    for k in range(n - 1, -1, -1):
        bg.add_patch(FancyBboxPatch((x + 0.024 * k, y + 0.024 * k), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fc if k == 0 else "white", ec=ec, lw=1.1 if k == 0 else 0.7))
    lab(x + w / 2, y + h * 0.64, title, ec, fs=7.2)
    lab(x + w / 2, y + h * 0.27, sub, "#555", fs=5.8, bold=False)


ex, ew = TX + 0.11, 0.96                             # stack (incl. offset layers) centred in the ACT block
stack(ex, 1.6, ew, 0.55, 4, "#e8eef6", BLUE, "인코더 ×4", "self-attention")
stack(ex, 0.68, ew, 0.55, 6, "#f3e2e6", MAROON, "디코더 ×6", "cross-attention")
arr((ex + ew / 2, 1.59), (ex + ew / 2, 1.38), "#555", 1.1, 8)          # ends above the stacked decoder layers
for k in range(7):                                        # decoder query tokens
    bg.add_patch(Rectangle((ex + 0.02 + 0.115 * k, 0.33), 0.09, 0.09, fc="white", ec=MAROON, lw=0.7))
bg.text(ex + 0.02 + 0.115 * 7 + 0.01, 0.375, "…", fontsize=6 * FS, va="center", color=MAROON)
lab(ex + ew / 2, 0.2, "쿼리 100개 → 100스텝", "#555", fs=5.8, bold=False)
arr((ex + ew / 2, 0.44), (ex + ew / 2, 0.66), "#555", 1.0, 7)
# all tokens go into the encoder together: bracket joining both token rows, then one arrow
# bracket: spans exactly the image-token grid top to the token-row bottom, same gap to both rows,
# one arrow out of its vertical middle
TOP, BOT = PY0 + 3 * (PS + PG) - PG, TY
BRX = TX - AL                                        # bracket -> ACT edge: same length as the output arrow
bg.plot([BRX - 0.03, BRX, BRX, BRX - 0.03], [TOP, TOP, BOT, BOT], color="#444", lw=1.3, solid_joinstyle="miter")
MID = (TOP + BOT) / 2
EY = 1.6 + 0.55 / 2                                  # encoder box centre
arr((BRX, EY), (TX, EY), lw=1.6, ms=13)                         # at encoder height, stops at the ACT block edge
DY = 0.68 + (0.55 + 5 * 0.024) / 2                   # centre of the stacked decoder
arr((TX + TW, DY), (TX + TW + AL, DY), lw=1.6, ms=13)
# --- output: what the predicted 2 s chunk does (the demo's next frames) ---
lab(6.82, 2.6, "동작 묶음 $\\hat a_{t:t+k}$", "#333", fs=7.2)
lab(6.82, 2.36, "향후 2초", "#555", fs=6.4, bold=False)
for k, (dt, im) in enumerate(zip(("+0.7초", "+1.3초", "+2.0초"), fut)):
    a = axes_in(6.42, 1.66 - 0.7 * k, 0.8, 0.48)
    a.imshow(im, interpolation="bicubic"); frame(a, "#666", 1.2)
    bg.text(7.25, 1.9 - 0.7 * k, dt, ha="left", va="center", fontsize=6.4 * FS, color="#555")
save(fig, "fig_method")

# ---------- equations ----------
EQS = {
    "eq1": r"$\hat{a}_{t:t+k} = \pi_\theta\left(I_t,\ q_t,\ h_t,\ s_t\right),\quad h_t = \{q_{t-j\Delta}\}_{j=1}^{10}\ \ \mathrm{or}\ \ I_{t-N}$",
    "eq2": r"$\eta = \dfrac{\mathrm{Success\ rate}\ (\%)}{\mathrm{Training\ GPU\ hours}},\qquad \rho = \dfrac{\mathcal{L}_{\mathrm{swap}}}{\mathcal{L}} - 1$",
}
for k, s in EQS.items():
    fig = plt.figure(figsize=(6, 0.55))
    fig.text(0.5, 0.5, s, ha="center", va="center", fontsize=15)
    save(fig, k)
