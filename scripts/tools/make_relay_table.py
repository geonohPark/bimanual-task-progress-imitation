#!/usr/bin/env python3
"""Memory x stage-information grid as tables, for either task (relay: cube relay, stack: alternating stack).

Writes (<task> = relay or stack)
  results/<task>_grid.csv   one row per cell: memory, stage info, success, 95% CI, confusion, lost,
                           models, training minutes, efficiency, eval tag, runs
  results/<task>_grid.md    the two grids (success, efficiency) in Markdown
  results/<task>_all.csv    every evaluation in results/<task>.jsonl, flat

Efficiency = success (%) per training GPU-hour. Training time is the mean of the cost group the
cell belongs to (one network with joint/stage inputs, one network with an image history, the
per-stage networks (relay 4, stack 6) with joint / image history), so timing jitter between equal networks (27.4-28.5 min)
does not show up as an efficiency difference. The stage number itself costs nothing measurable
(estimator = a few comparisons per step; one linear layer of ~2k parameters).

    python scripts/tools/make_relay_table.py [--task stack]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="relay", choices=["relay", "stack"])
TASK = ap.parse_args().task
NS = {"relay": 4, "stack": 6}[TASK]
R = {}
for line in (ROOT / f"results/{TASK}.jsonl").read_text().splitlines():
    e = json.loads(line)
    R[e["tag"]] = e

MEM = [("none", "기억 없음"), ("q1s_n10", "관절 1초"), ("q2s_n10", "관절 2초"), ("q3s_n10", "관절 3초"),
       ("q4s", "관절 4초"), ("q8s_n10", "관절 8초"), ("img1s", "이미지 1초"), ("img2s", "이미지 2초"),
       ("img3s", "이미지 3초"), ("img4s", "이미지 4초"), ("img8s", "이미지 8초")]
STAGE = [("none", "없음"), ("stagein", "단계 입력"), ("split", "단계 분할")]
# all with stall-only recovery (single policies' --retry has no stage budget either)
TAG = {
    ("none", "none"): "A300_retry", ("none", "stagein"): "E300_est_stall", ("none", "split"): "D300_est_stall",
    ("q1s_n10", "none"): "C300_q1s_retry", ("q1s_n10", "stagein"): "F300_stagein_q1s", ("q1s_n10", "split"): "G300_split_q1s",
    ("q2s_n10", "none"): "C300_q2s_n10", ("q2s_n10", "stagein"): "F300_stagein_q2s", ("q2s_n10", "split"): "G300_split_q2s",
    ("q3s_n10", "none"): "C300_q3s_n10", ("q3s_n10", "stagein"): "F300_stagein_q3s", ("q3s_n10", "split"): "G300_split_q3s",
    ("q4s", "none"): "C300_q4s_n10", ("q4s", "stagein"): "F300_stagein_q4s_stall", ("q4s", "split"): "G300_split_q4s",
    ("q8s_n10", "none"): "C300_q8s_n10", ("q8s_n10", "stagein"): "F300_stagein_q8s", ("q8s_n10", "split"): "G300_split_q8s",
    ("img1s", "none"): "B300_img1s_retry", ("img1s", "stagein"): "F300_stagein_img1s_stall", ("img1s", "split"): "G300_split_img1s_stall",
    ("img2s", "none"): "B300_img2s", ("img2s", "stagein"): "F300_stagein_img2s", ("img2s", "split"): "G300_split_img2s",
    ("img3s", "none"): "B300_img3s_1f", ("img3s", "stagein"): "F300_stagein_img3s", ("img3s", "split"): "G300_split_img3s",
    ("img4s", "none"): "B300_img4s", ("img4s", "stagein"): "F300_stagein_img4s", ("img4s", "split"): "G300_split_img4s",
}
# the joint-4s cells use 10 readings (none) and 20 readings (stage input, stage split): same result
RUNMEM = {"q4s": {"none": "q4s_n10", "stagein": "q4s_n20", "split": "q4s_n20"}}
TAG.update({("img8s", st): f"R_{st}_img8s" for st, _ in STAGE})      # relay 8 s row, added 2026-11-12
if TASK == "stack":
    # stack: every cell is tagged S_<stage>_<memory> and the 4 s row uses 10 readings everywhere
    TAG = {(m, st): f"S_{st}_{'q4s_n10' if m == 'q4s' else m}" for m, _ in MEM for st, _ in STAGE}
    RUNMEM = {"q4s": {"none": "q4s_n10", "stagein": "q4s_n10", "split": "q4s_n10"}}


def runs_of(mem, st):
    m = RUNMEM.get(mem, {}).get(st, mem)
    if st == "split":
        return [f"runs/{TASK}/d300_split_r{k}_{m}" for k in range(NS)]
    return [f"runs/{TASK}/d300_{st}_{m}"]


def train_min(run):
    h = json.loads((ROOT / run / "history.json").read_text())[-1]
    return h["ms_per_step"] * h["step"] / 60000


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


cells, groups = [], {}
for mem, mlab in MEM:
    for st, slab in STAGE:
        e = R[TAG[(mem, st)]]
        runs = runs_of(mem, st)
        t = sum(train_min(r) for r in runs)
        grp = ("split" if st == "split" else "one") + ("_img" if mem.startswith("img") else "")
        groups.setdefault(grp, []).append(t)
        k = sum(x["s"] for x in e["per_episode"])
        lo, hi = wilson(k, e["episodes"])
        cells.append(dict(memory=mlab, stage=slab, success=round(100 * e["success"]), ci_lo=round(100 * lo),
                          ci_hi=round(100 * hi), confusion=round(100 * e["confusion"]), lost=round(100 * e["lost"]),
                          episodes=e["episodes"], models=len(runs), train_min_measured=round(t, 1), group=grp,
                          tag=TAG[(mem, st)], runs=" ".join(runs)))
gmean = {g: float(np.mean(v)) for g, v in groups.items()}
for c in cells:
    c["train_min"] = round(gmean[c["group"]], 1)
    c["efficiency"] = round(c["success"] / (c["train_min"] / 60))

cols = ["memory", "stage", "success", "ci_lo", "ci_hi", "confusion", "lost", "episodes", "models", "train_min",
        "efficiency", "train_min_measured", "group", "tag", "runs"]
with open(ROOT / f"results/{TASK}_grid.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(cells)


def grid(key, title, unit=""):
    lines = [f"### {title}", "", "| 기억 \\ 단계 정보 | " + " | ".join(s for _, s in STAGE) + " |",
             "|---|" + ":-:|" * len(STAGE)]
    for _, mlab in MEM:
        row = [next(c for c in cells if c["memory"] == mlab and c["stage"] == s) for _, s in STAGE]
        lines.append(f"| {mlab} | " + " | ".join(f"{c[key]}{unit}" for c in row) + " |")
    return lines


grp_lab = {"one": "모델 1개 (관절 기억 / 단계 입력)", "one_img": "모델 1개 + 이미지 기억",
           "split": f"단계 분할 (모델 {NS}개)", "split_img": f"단계 분할 + 이미지 기억 (모델 {NS}개)"}
TITLE = {"relay": "큐브 릴레이", "stack": "교대 쌓기"}[TASK]
md = [f"# {TITLE}: 기억 × 단계 정보", "",
      ("300 시연, 정책 네트워크마다 30k 스텝" if TASK == "relay" else
       "300 시연, 정책 1개 방법 45k 스텝 / 단계별 정책 30k 스텝 (데이터 반복 횟수를 릴레이와 맞춤)")
      + ", 100 에피소드, 멈춤 감지 재시도 (모든 칸 같은 조건).", ""]
md += grid("success", "성공률 (%)") + [""]
md += grid("efficiency", "효율 (학습 GPU 1시간당 성공률)") + [""]
md += ["학습 시간 (묶음 평균): " + ", ".join(f"{grp_lab[g]} {gmean[g]:.0f}분" for g in ("one", "one_img", "split", "split_img")),
       "", "단계 번호 입력의 추가 비용은 측정 오차 이하 (추정기는 매 스텝 비교 몇 번, 파라미터 약 2천 개)."]
(ROOT / f"results/{TASK}_grid.md").write_text("\n".join(md) + "\n", encoding="utf-8")

with open(ROOT / f"results/{TASK}_all.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["tag", "episodes", "seed", "success", "confusion", "lost", "reached_1", "reached_2", "reached_3",
                "reached_4", "stage_src", "retry", "ckpt", "stage_ckpts"])
    for t, e in R.items():
        w.writerow([t, e["episodes"], e.get("seed"), e["success"], e["confusion"], e["lost"], *e["reached"],
                    e.get("stage_src", ""), e.get("retry", ""), e.get("ckpt", ""), " ".join(e.get("stage_ckpts") or [])])
print("\n".join(md))
