#!/usr/bin/env bash
# Reproduce the cube relay study from scratch (the final memory x stage-information grid).
# One GPU job at a time; finished steps are skipped. About 3 days on one RTX-class GPU
# (collection ~1.5 h, 30 cells: 20 single-network cells ~50 min each, 10 stage-split cells ~2.3 h each).
#
#   setsid nohup bash scripts/reproduce_relay.sh > logs/reproduce_relay.log 2>&1 < /dev/null & disown
#
# The runs in runs/relay/ were made by the round scripts in archive/relay_pipeline/ (same commands,
# older names); this script is the cleaned-up equivalent.
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES HDF5_USE_FILE_LOCKING=FALSE
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
DATA="data/relay_demos.hdf5:100 data/relay_demos2.hdf5"           # 300 training demos
COMMON="--relay --steps 30000 --val_skip 100 --val_n 10"          # validation: demos 100-109 of file 1
EV="--retry --no_budget"                                           # stall-only recovery for every cell
RES=results/relay.jsonl
mkdir -p logs/relay runs/relay
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
fail() { say "FAILED $*"; exit 1; }

# 1. demonstrations (scripted expert, top camera 160x96)
[ -f data/relay_demos.hdf5 ] || $PY scripts/collect_demos.py --headless --camera --task relay --num_envs 16 \
  --num_demos 110 --max_steps 4200 --seed 51 --out data/relay_demos.hdf5 > logs/collect_relay_demos.log 2>&1
[ -f data/relay_demos2.hdf5 ] || $PY scripts/collect_demos.py --headless --camera --task relay --num_envs 16 \
  --num_demos 200 --max_steps 4200 --seed 52 --keep_retry --out data/relay_demos2.hdf5 > logs/collect_relay_demos2.log 2>&1
$PY scripts/tools/check_stage_estimator.py data/relay_demos.hdf5
$PY scripts/tools/check_stage_estimator.py data/relay_demos2.hdf5

train() { local name=$1; shift; local dir=runs/relay/$name log=logs/relay/train_$name.log
  if [ -f $dir/best.pt ] && grep -q "done in" $log 2>/dev/null; then say "train $name: done"; return; fi
  say "train $name: $*"; $PY scripts/train_act.py --data $DATA $COMMON "$@" --out $dir > $log 2>&1
  grep -q "done in" $log || fail "train $name"; }
evaluate() { local tag=$1; shift; local log=logs/relay/eval_$tag.log
  grep -q "\"tag\": \"$tag\"" $RES 2>/dev/null && { say "eval $tag: done"; return; }
  say "eval $tag"; $PY scripts/eval_relay.py --headless --tag $tag "$@" $EV > $log 2>&1
  grep -q "^RESULT" $log || fail "eval $tag"; }
r() { echo runs/relay/$1/best.pt; }

# 2. grid: memory (name, train_act args) x stage information
MEMS=("none|" "q1s_n10|--hist_q 10 5" "q2s_n10|--hist_q 10 10" "q3s_n10|--hist_q 10 15" "q4s_n20|--hist_q 20 10"
      "q8s_n10|--hist_q 10 40" "img1s|--hist_img 2 50" "img2s|--hist_img 2 100" "img3s|--hist_img 2 150"
      "img4s|--hist_img 2 200")
for m in "${MEMS[@]}"; do
  name=${m%%|*}; hargs=${m#*|}
  train d300_none_$name $hargs;                      evaluate grid_none_$name --ckpt $(r d300_none_$name)
  train d300_stagein_$name --stage_input 4 $hargs;   evaluate grid_stagein_$name --ckpt $(r d300_stagein_$name) --stage_src est
  for k in 0 1 2 3; do train d300_split_r${k}_$name --stage r$k $hargs; done
  evaluate grid_split_$name --stage_ckpts $(r d300_split_r0_$name) $(r d300_split_r1_$name) $(r d300_split_r2_$name) \
    $(r d300_split_r3_$name) --stage_src est
done
say "REPRODUCE_DONE (tables: python scripts/tools/make_relay_table.py; map the grid_* tags in its TAG table)"
