#!/usr/bin/env bash
# Image memory 8 s (one frame 8 s back) for both tasks, all three stage-information columns:
# completes the 8 s row of both grids. Same training/evaluation settings as the rest of each grid.
#
#   setsid nohup bash scripts/run_img8.sh > logs/img8.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES HDF5_USE_FILE_LOCKING=FALSE
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
H="--hist_img 2 400"
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
fail() { say "FAILED $*"; exit 1; }
train() {  # task, name, steps, args...
  local task=$1 name=$2 steps=$3; shift 3
  local dir=runs/$task/$name log=logs/$task/train_$name.log data common
  if [ $task = relay ]; then data="data/relay_demos.hdf5:100 data/relay_demos2.hdf5"; common="--relay --task relay --val_skip 100 --val_n 10"
  else data="data/stack_demos.hdf5:300"; common="--relay --task stack --val_skip 300 --val_n 10"; fi
  if [ -f $dir/best.pt ] && grep -q "done in" $log 2>/dev/null; then say "train $task/$name: already done"; return; fi
  say "train $task/$name"; timeout 10h $PY scripts/train_act.py --data $data $common --steps $steps "$@" --out $dir > $log 2>&1
  { [ -f $dir/best.pt ] && grep -q "done in" $log; } || fail "train $task/$name (see $log)"
  say "train $task/$name: $(grep 'done in' $log)"; }
evaluate() {  # task, tag, args...
  local task=$1 tag=$2; shift 2; local log=logs/$task/eval_$tag.log res=results/$task.jsonl ms
  [ $task = relay ] && ms=5000 || ms=8000
  grep -q "\"tag\": \"$tag\"" $res && { say "eval $tag: already done"; return; }
  say "eval $tag"; timeout 8h $PY scripts/eval_relay.py --headless --task $task --retry --no_budget --max_steps $ms \
    --tag $tag --out $res "$@" > $log 2>&1
  grep -q "^RESULT" $log || fail "eval $tag (see $log)"; say "eval $tag: $(grep '^RESULT' $log | cut -c1-260)"; }
r() { echo runs/$1/$2/best.pt; }
mkdir -p logs/relay logs/stack

train relay d300_none_img8s 30000 $H;                     evaluate relay R_none_img8s --ckpt $(r relay d300_none_img8s)
train stack d300_none_img8s 45000 $H;                     evaluate stack S_none_img8s --ckpt $(r stack d300_none_img8s)
train relay d300_stagein_img8s 30000 --stage_input 4 $H;  evaluate relay R_stagein_img8s --ckpt $(r relay d300_stagein_img8s) --stage_src est
train stack d300_stagein_img8s 45000 --stage_input 6 $H;  evaluate stack S_stagein_img8s --ckpt $(r stack d300_stagein_img8s) --stage_src est
for k in 0 1 2 3; do train relay d300_split_r${k}_img8s 30000 --stage r$k $H; done
evaluate relay R_split_img8s --stage_ckpts $(for k in 0 1 2 3; do r relay d300_split_r${k}_img8s; done) --stage_src est
for k in 0 1 2 3 4 5; do train stack d300_split_r${k}_img8s 30000 --stage r$k $H; done
evaluate stack S_split_img8s --stage_ckpts $(for k in 0 1 2 3 4 5; do r stack d300_split_r${k}_img8s; done) --stage_src est
say "IMG8_DONE"
