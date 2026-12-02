#!/usr/bin/env python3
"""Task and failure figures for the whole-study summary (CPU only; uses the recorded episodes in
figures/summary_report/videos and figures/stack_report/videos with their traces in data/tmp).

    python figures/summary_report/make_figures2.py
"""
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
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})


def crop(img, h=200, w=330):
    """A window around the white platform (the camera frame drifts slightly between episodes)."""
    body = img[30:]
    ys, xs = np.nonzero((body > 215).all(-1))
    cy, cx = int(np.median(ys)) + 30, int(np.median(xs))
    y0 = int(np.clip(cy - h * 0.55, 30, img.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, img.shape[1] - w))
    return img[y0:y0 + h, x0:x0 + w]


def crop_relay(img):
    """The relay's spots lie far apart on the table: keep the whole table in view."""
    return img[45:310, 10:630]


def rest_frames(trace, env, video, n_states, cut=crop):
    """One frame per resting state: the start, then for each stage the moment both hands are
    farthest from the platform before the next stage, and the last frame."""
    d = np.load(trace)
    mem, gl, gr, act = d["mem"][env], d["gp_l"][env], d["gp_r"][env], d["active"][env]
    T = int(act.sum())
    ts = [int(np.argmax(mem >= k)) for k in range(1, n_states)]
    bounds = [0] + ts + [T]
    ctr = np.array([-0.364, 0.30 if "stack" in str(trace) or "sv_" in str(video) else 0.325])
    pick = [0]
    for k in range(1, n_states - 1):
        seg = np.arange(bounds[k] + 20, bounds[k + 1] - 2)
        dd = np.minimum(np.linalg.norm(gl[seg, :2] - ctr, axis=1), np.linalg.norm(gr[seg, :2] - ctr, axis=1))
        pick.append(int(seg[np.argmax(dd)]))
    pick.append(T - 1)
    rd = imageio.get_reader(video)
    nf = rd.count_frames()
    return [cut(rd.get_data(min(nf - 1, t // 2))) for t in pick]


def strip(ax_row, frames, titles, notes, colors):
    for a, im, ti, no, c in zip(ax_row, frames, titles, notes, colors):
        a.imshow(im)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_color(c or "#999"); s.set_linewidth(3 if c else 0.8)
        a.set_title(ti, fontsize=9.5, color=c or "black", fontweight="bold" if c else "normal")
        a.set_xlabel(no, fontsize=8.3, labelpad=3)


# --- task 1: cube relay, successful episode (joint memory 4 s) ---
def still_frames(trace, env, video, n_states, cut):
    """One frame per resting state: after each transition, the first moment both hands are empty
    and nearly motionless (the arm that finished has gone home, the next one has not started)."""
    d = np.load(trace)
    mem, gl, gr, act = d["mem"][env], d["gp_l"][env], d["gp_r"][env], d["active"][env]
    hl, hr = d["held_l"][env], d["held_r"][env]
    T = int(act.sum())
    sp = np.r_[0, np.linalg.norm(np.diff(gl, axis=0), axis=1) + np.linalg.norm(np.diff(gr, axis=0), axis=1)]
    pick = [0]
    for k in range(1, n_states):
        t0 = int(np.argmax(mem >= k))
        seg = np.arange(t0 + 60, min(T, t0 + 700))
        ok = seg[(~hl[seg].astype(bool)) & (~hr[seg].astype(bool)) & (sp[seg] < 2e-4)]
        pick.append(int(ok[0]) if len(ok) else min(T - 1, t0 + 150))
    pick[-1] = T - 1
    rd = imageio.get_reader(video)
    nf = rd.count_frames()
    return [cut(rd.get_data(min(nf - 1, t // 2))) for t in pick]


fr = still_frames(ROOT / "data/tmp/rv_joint4s.npz", 0, OUT / "videos/rv_joint4s_env0_success.mp4", 5, crop_relay)
fig, axs = plt.subplots(1, 5, figsize=(13, 2.6))
strip(axs, fr,
      ["시작", "① 끝", "② 끝", "③ 끝", "④ 끝 = 성공"],
      ["큐브가 왼쪽 원(파랑)에 있음", "왼팔: 왼쪽 원 → 받침대", "오른팔: 받침대 → 오른쪽 원(주황)",
       "오른팔: 오른쪽 원 → 받침대", "왼팔: 받침대 → 왼쪽 원"],
      [None, "#d62728", None, "#d62728", None])
fig.tight_layout()
fig.savefig(OUT / "fig_task1.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- task 2: alternating stack, successful episode (stage input + image memory 3 s) ---
fr = rest_frames(ROOT / "data/tmp/stack_vid_trace.npz", 0, ROOT / "figures/stack_report/videos/sv_stagein_img3s_env0_success.mp4", 7)
fig, axs = plt.subplots(2, 4, figsize=(12.5, 5.6))
titles = ["시작  (1·0·2)", "① 끝  (0·1·2)", "② 끝  (0·2·1)", "③ 끝  (1·2·0)", "④ 끝  (0·2·1)", "⑤ 끝  (0·1·2)", "⑥ 끝 = 성공  (1·0·2)"]
notes = ["M1에 1개, M2에 2개 쌓여 있음", "왼팔: M1 → 탑 자리", "오른팔: M2 맨 위 → 탑 위 (2층)", "왼팔: M2 → M1",
         "오른팔: M1 → M2", "왼팔: 탑 맨 위 → M2 위", "오른팔: 탑 → M1 (시작 배치로 복귀)"]
colors = [None, "#1f77b4", "#d62728", None, "#d62728", "#1f77b4", None]
strip(list(axs.flat)[:7], fr, titles, notes, colors)
a = axs.flat[7]
a.axis("off")
for y, t in ((0.78, "괄호: 큐브 높이 (M1 · 탑 · M2)"), (0.58, "빨강 ② = ④, 파랑 ① = ⑤:"), (0.45, "장면은 같지만 다음에 같은 팔이"),
             (0.32, "집어야 할 대상이 다름"), (0.12, "(자리의 큐브 ↔ 탑의 큐브)")):
    a.text(0.02, y, t, fontsize=9.5, transform=a.transAxes)
fig.tight_layout()
fig.savefig(OUT / "fig_task2.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- failure examples: relay confusion (base policy) and stack drop (base policy) ---
rd = imageio.get_reader(OUT / "videos/rv_base_env0_timeout_confusion.mp4")
d = np.load(ROOT / "data/tmp/rv_base.npz")
t1 = int(np.argmax(d["mem"][0] >= 1))
relay_t = [t1 + 120, 868 - 40, 868 + 160, 868 + 520]
rel = [crop_relay(rd.get_data(t // 2)) for t in relay_t]
rd = imageio.get_reader(OUT / "videos/sv_base_env6_lost.mp4")
n = rd.count_frames()
stk = [crop(rd.get_data(max(0, n - k))) for k in (150, 90, 45, 1)]
fig, axs = plt.subplots(2, 4, figsize=(12.5, 5.6))
strip(axs[0], rel, ["(가) ① 끝: 큐브가 받침대에", "(나) 왼팔이 다시 받침대로", "(다) 왼팔이 큐브를 다시 집음", "(라) 왼쪽 원으로 되돌려 놓음"],
      ["다음 차례는 오른팔", "①이 끝났다는 걸 모름", "③ 뒤의 동작(④)을 실행", "같은 일을 반복하다 시간 초과"],
      [None, "#d62728", "#d62728", "#d62728"])
strip(axs[1], stk, ["(가) ① 끝: 탑 자리에 1개", "(나) 오른팔이 M2로 접근", "(다) 맨 위 큐브를 집다가 침", "(라) 큐브가 테이블로 떨어짐"],
      ["다음: 오른팔이 M2 맨 위를 탑으로", "손을 내리는 높이·위치가 어긋남", "손가락이 큐브 모서리를 건드림", "분실 → 실패"],
      [None, None, "#d62728", "#d62728"])
fig.text(0.005, 0.74, "과제 1\n큐브 릴레이\n(헷갈림)", fontsize=10, fontweight="bold", va="center")
fig.text(0.005, 0.27, "과제 2\n교대 쌓기\n(분실)", fontsize=10, fontweight="bold", va="center")
fig.tight_layout(rect=(0.07, 0, 1, 1))
fig.savefig(OUT / "fig_fail.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- how episodes end, per method (both tasks) ---
def outcomes(path, tags):
    R = {}
    for line in open(path):
        e = json.loads(line)
        R[e["tag"]] = e
    rows = []
    for name, tag in tags:
        ep = R[tag]["per_episode"]
        n = len(ep)
        s = sum(x["s"] for x in ep)
        c = sum(1 for x in ep if not x["s"] and x["c"])
        lo = sum(1 for x in ep if not x["s"] and not x["c"] and x["l"])
        rows.append((name, 100 * s / n, 100 * c / n, 100 * lo / n, 100 * (n - s - c - lo) / n))
    return rows


R1 = outcomes(ROOT / "results/relay.jsonl", [("기본", "A300_retry"), ("단계 입력", "E300_est_stall"), ("관절 1초", "C300_q1s_retry"),
                                              ("단계 입력\n+ 관절 1초", "F300_stagein_q1s"), ("관절 4초", "C300_q4s_n10")])
R2 = outcomes(ROOT / "results/stack.jsonl", [("기본", "S_none_none"), ("단계 입력", "S_stagein_none"), ("관절 1초", "S_none_q1s_n10"),
                                              ("단계 입력\n+ 관절 1초", "S_stagein_q1s_n10"), ("관절 4초", "S_none_q4s_n10")])
fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
cols = [("성공", "#2ca02c"), ("헷갈림 후 실패", "#d62728"), ("분실 (떨어뜨림·놓침)", "#ff7f0e"), ("시간 초과 (멈춤)", "#9e9e9e")]
for ax, rows, title in zip(axs, (R1, R2), ("과제 1. 큐브 릴레이", "과제 2. 교대 쌓기")):
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for k, (lab, c) in enumerate(cols):
        v = np.array([r[k + 1] for r in rows])
        ax.bar(x, v, 0.62, bottom=bottom, color=c, label=lab)
        for xi, (vi, bi) in enumerate(zip(v, bottom)):
            if vi >= 8:
                ax.text(xi, bi + vi / 2, f"{vi:.0f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_title(title, fontsize=10); ax.set_ylim(0, 100)
axs[0].set_ylabel("에피소드 비율 (%)")
axs[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_failtype.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("written")
