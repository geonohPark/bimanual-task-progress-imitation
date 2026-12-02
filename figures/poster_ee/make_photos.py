#!/usr/bin/env python3
"""Scene photos for the EE poster (task strips, failure examples) as JPG in figures/poster_ee/figs.

Uses the high-resolution stills (2560x1600) from scripts/tools/render_poster_stills.sh (data/tmp/poster_frames/<tag>/env<e>/t<step>.jpg
with traces data/tmp/<tag>.npz) when present; otherwise falls back to the 640x400 summary-report videos.
Each panel is also saved alone (figs/photos/*.jpg) at full resolution.

    python figures/poster_ee/make_photos.py
"""
import os
from pathlib import Path

import imageio
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("POSTER_FIG_DIR", Path(__file__).resolve().parent / "figs"))   # POSTER_FIG_DIR / POSTER_DPI: extra high-res export
DPI = int(os.environ.get("POSTER_DPI", 300))
PH = OUT / "photos"
PH.mkdir(parents=True, exist_ok=True)
for old in PH.glob("*.jpg"):      # panels are renumbered when a layout changes
    old.unlink()
FR = ROOT / "data/tmp/poster_frames"
for f in ("Regular", "Bold"):
    fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 8, "savefig.dpi": DPI, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.03})
MAROON, BLUE = "#84182A", "#2F5D8A"


class Source:
    """Frames of one recorded episode, by control step (50 Hz)."""

    def __init__(self, tag, env, video, trace):
        self.hr = FR / tag / f"env{env}"
        self.is_hr = self.hr.is_dir() and any(self.hr.iterdir())
        if self.is_hr:
            self.steps = np.array(sorted(int(p.stem[1:]) for p in self.hr.glob("t*.jpg")))
            w = Image.open(next(self.hr.glob("t*.jpg"))).width
            self.trace, self.scale = ROOT / f"data/tmp/{tag}.npz", w // 640   # crops are given for 640x400
        else:
            self.rd = imageio.get_reader(video)
            self.nf = self.rd.count_frames()
            self.trace, self.scale = trace, 1
        self.env = env if self.is_hr else int(str(video).split("_env")[1].split("_")[0])

    def get(self, t):
        if self.is_hr:
            s = self.steps[np.argmin(np.abs(self.steps - t))]
            return np.asarray(Image.open(self.hr / f"t{s:05d}.jpg").convert("RGB"))
        return self.rd.get_data(min(self.nf - 1, t // 2))

    def last(self):
        return int(self.steps[-1]) if self.is_hr else 2 * (self.nf - 1)


def crop_relay(img, k):
    return img[45 * k:310 * k, 10 * k:630 * k]


def crop_platform(img, k, h=175, w=310):
    h, w = h * k, w * k
    body = img[30 * k:]
    ys, xs = np.nonzero((body > 215).all(-1))
    cy, cx = int(np.median(ys)) + 30 * k, int(np.median(xs))
    y0 = int(np.clip(cy - h * 0.55, 30 * k, img.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, img.shape[1] - w))
    return img[y0:y0 + h, x0:x0 + w]


def still_picks(src, n_states):
    """Start, then after each transition the first moment both hands are empty and still, then the end."""
    d = np.load(src.trace)
    e = src.env
    mem, gl, gr, act = d["mem"][e], d["gp_l"][e], d["gp_r"][e], d["active"][e]
    hl, hr = d["held_l"][e], d["held_r"][e]
    T = int(act.sum())
    sp = np.r_[0, np.linalg.norm(np.diff(gl, axis=0), axis=1) + np.linalg.norm(np.diff(gr, axis=0), axis=1)]
    pick = [0]
    for k in range(1, n_states):
        t0 = int(np.argmax(mem >= k))
        seg = np.arange(t0 + 60, min(T, t0 + 700))
        ok = seg[(~hl[seg].astype(bool)) & (~hr[seg].astype(bool)) & (sp[seg] < 2e-4)]
        pick.append(int(ok[0]) if len(ok) else min(T - 1, t0 + 150))
    pick[-1] = min(T - 1, src.last())
    return pick


def rest_picks(src, n_states, ctr=(-0.364, 0.30)):
    """Start, then per stage the moment both hands are farthest from the platform, then the end."""
    d = np.load(src.trace)
    e = src.env
    mem, gl, gr, act = d["mem"][e], d["gp_l"][e], d["gp_r"][e], d["active"][e]
    T = int(act.sum())
    bounds = [0] + [int(np.argmax(mem >= k)) for k in range(1, n_states)] + [T]
    pick = [0]
    for k in range(1, n_states - 1):
        seg = np.arange(bounds[k] + 20, bounds[k + 1] - 2)
        dd = np.minimum(np.linalg.norm(gl[seg, :2] - ctr, axis=1), np.linalg.norm(gr[seg, :2] - ctr, axis=1))
        pick.append(int(seg[np.argmax(dd)]))
    pick.append(min(T - 1, src.last()))
    return pick


def strip(axs, frames, titles, colors, name):
    for i, (a, im, ti, c) in enumerate(zip(axs, frames, titles, colors)):
        Image.fromarray(im).save(PH / f"{name}_{i}.jpg", quality=95)
        a.imshow(im)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_color(c or "#999"); s.set_linewidth(2.4 if c else 0.6)
        a.set_title(ti, fontsize=7.2, color=c or "black", fontweight="bold" if c else "normal", pad=6)


SV = ROOT / "figures/summary_report/videos"
# task 1: relay success (joint memory 4 s)
src = Source("hp_relay_joint4s", 0, SV / "rv_joint4s_env0_success.mp4", ROOT / "data/tmp/rv_joint4s.npz")
fr = [crop_relay(src.get(t), src.scale) for t in still_picks(src, 5)]
fig, axs = plt.subplots(1, 5, figsize=(7.4, 1.25), gridspec_kw={"wspace": 0.04})
strip(axs, fr, ["(a) 시작", "(b) ① 왼팔→받침대", "(c) ② 오른팔→오른쪽 원", "(d) ③ 오른팔→받침대", "(e) ④ 왼팔→왼쪽 원"],
      [None, MAROON, None, MAROON, None], "task1")
fig.savefig(OUT / "fig_task1.jpg", pil_kwargs={"quality": 95})
plt.close(fig)

# task 2: alternating stack success (stage input + image memory 3 s)
src = Source("hp_stack_stagein_img3s", 0, ROOT / "figures/stack_report/videos/sv_stagein_img3s_env0_success.mp4",
             ROOT / "data/tmp/stack_vid_trace.npz")
fr = [crop_platform(src.get(t), src.scale) for t in rest_picks(src, 7)]
fig, axs = plt.subplots(2, 4, figsize=(7.4, 2.55), gridspec_kw={"wspace": 0.04, "hspace": 0.22})
a8 = axs.flat[7]
a8.axis("off")
for y, t, c in ((0.85, "숫자: 큐브 높이 (M1·탑·M2)", "black"), (0.62, "파랑 ① = ⑤, 빨강 ② = ④", "black"),
                (0.44, "같은 장면이지만 다음에", "black"), (0.28, "같은 팔이 집을 대상이 다름", "black"),
                (0.08, "(자리의 큐브 ↔ 탑의 큐브)", MAROON)):
    a8.text(0.04, y, t, fontsize=7.4, color=c, transform=a8.transAxes)
strip(list(axs.flat)[:7], fr, ["(a) 시작 1·0·2", "(b) ① 0·1·2", "(c) ② 0·2·1", "(d) ③ 1·2·0", "(e) ④ 0·2·1", "(f) ⑤ 0·1·2", "(g) ⑥ 1·0·2"],
      [None, BLUE, MAROON, None, MAROON, BLUE, None], "task2")
fig.savefig(OUT / "fig_task2.jpg", pil_kwargs={"quality": 95})
plt.close(fig)
# one-row version (A0 poster): same panels, height of a single strip
fig, axs = plt.subplots(1, 7, figsize=(7.4, 1.02), gridspec_kw={"wspace": 0.04})
strip(axs, fr, ["(a) 시작 1·0·2", "(b) ① 0·1·2", "(c) ② 0·2·1", "(d) ③ 1·2·0", "(e) ④ 0·2·1", "(f) ⑤ 0·1·2", "(g) ⑥ 1·0·2"],
      [None, BLUE, MAROON, None, MAROON, BLUE, None], "task2row")
fig.savefig(OUT / "fig_task2_row.jpg", pil_kwargs={"quality": 95})
plt.close(fig)

# failures: relay confusion (base, env0) and stack drop (base, env6)
src = Source("hp_relay_base", 0, SV / "rv_base_env0_timeout_confusion.mp4", ROOT / "data/tmp/rv_base.npz")
d = np.load(src.trace)
mem = d["mem"][src.env]
t1 = int(np.argmax(mem >= 1))
back = int(np.argmax((np.arange(len(mem)) > t1 + 200) & (np.load(src.trace)["held_l"][src.env].astype(bool))))
rel = [src.get(t)[45 * src.scale:310 * src.scale, 10 * src.scale:480 * src.scale] for t in (t1 + 120, back - 40, back + 160, back + 520)]   # same 1.77 aspect as the stack crops
src = Source("hp_stack_base", 6, SV / "sv_base_env6_lost.mp4", ROOT / "data/tmp/sv_base.npz")
L = src.last()
stk = [np.asarray(Image.fromarray(crop_platform(src.get(max(0, L - 2 * k)), src.scale)).resize(rel[0].shape[1::-1], Image.LANCZOS)) for k in (150, 90, 45, 1)]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 1.32), gridspec_kw={"wspace": 0.04})
strip(axs[:2], rel[1:3], ["(a) 과제 1: 왼팔의 재접근", "(b) 큐브 회수 (혼동)"], [None, None], "fail_relay")
strip(axs[2:], stk[2:], ["(c) 과제 2: 상단 큐브와 충돌", "(d) 큐브 낙하 (분실)"], [None, None], "fail_stack")
fig.savefig(OUT / "fig_fail.jpg", pil_kwargs={"quality": 95})
plt.close(fig)
print("photos written (source scale", src.scale, ")")
