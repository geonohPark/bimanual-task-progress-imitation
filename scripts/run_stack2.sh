#!/usr/bin/env bash
# Second task (alternating stack), round 2: the rest of the memory x stage-information grid.
# Training length is matched to the relay study in passes over the data: one-network methods 45k
# steps (episodes are 1.6x longer than the relay's; ~2.3 passes as relay at 30k), per-stage
# policies 30k (~9 passes each, as relay). Evaluation as relay: 100 episodes, seed 3000, stall-only
# recovery. Most informative cells first; "FAILED <step>" stops; finished steps are skipped.
#
#   setsid nohup bash scripts/run_stack2.sh > logs/stack2.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES HDF5_USE_FILE_LOCKING=FALSE
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
DATA="data/stack_demos.hdf5:300"
COMMON="--relay --task stack --val_skip 300 --val_n 10"
EV="--task stack --retry --no_budget --max_steps 8000"
RES=results/stack.jsonl
mkdir -p logs/stack runs/stack
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
fail() { say "FAILED $*"; exit 1; }

train() { local name=$1 steps=$2; shift 2; local dir=runs/stack/$name log=logs/stack/train_$name.log
  if [ -f $dir/best.pt ] && grep -q "done in" $log 2>/dev/null; then say "train $name: already done"; return; fi
  say "train $name: $*"; timeout 10h $PY scripts/train_act.py --data $DATA $COMMON --steps $steps "$@" --out $dir > $log 2>&1
  { [ -f $dir/best.pt ] && grep -q "done in" $log; } || fail "train $name (see $log)"
  say "train $name: $(grep 'done in' $log) | $(grep '\[train\] {' $log | tail -1 | cut -c1-160)"; }
evaluate() { local tag=$1; shift; local log=logs/stack/eval_$tag.log
  grep -q "\"tag\": \"$tag\"" $RES 2>/dev/null && { say "eval $tag: already done"; return; }
  say "eval $tag"; timeout 8h $PY scripts/eval_relay.py --headless --tag $tag $EV --out $RES "$@" > $log 2>&1
  grep -q "^RESULT" $log || fail "eval $tag (see $log)"; say "eval $tag: $(grep '^RESULT' $log | cut -c1-300)"; }
r() { echo runs/stack/$1/best.pt; }
cell() {   # memory-name, history args...: the single-policy and stage-input cells of one memory row
  local m=$1; shift
  train d300_none_$m 45000 "$@";                 evaluate S_none_$m --ckpt $(r d300_none_$m)
  train d300_stagein_$m 45000 --stage_input 6 "$@"; evaluate S_stagein_$m --ckpt $(r d300_stagein_$m) --stage_src est
}
split() {  # memory-name, history args...: the six per-stage policies of one memory row
  local m=$1; shift
  for k in 0 1 2 3 4 5; do train d300_split_r${k}_$m 30000 --stage r$k "$@"; done
  evaluate S_split_$m --stage_ckpts $(r d300_split_r0_$m) $(r d300_split_r1_$m) $(r d300_split_r2_$m) \
    $(r d300_split_r3_$m) $(r d300_split_r4_$m) $(r d300_split_r5_$m) --stage_src est
}

# Round 2: fill the whole grid as for the relay (10 memory rows x 3 stage columns).
until tail -n 3 logs/stack.log | grep -qE "STACK_DONE|FAILED"; do sleep 120; done
tail -n 3 logs/stack.log | grep -q STACK_DONE || fail "round 1 did not finish"
say "round 2: filling the rest of the grid"
cell q3s_n10 --hist_q 10 15
cell img3s   --hist_img 2 150
split q1s_n10 --hist_q 10 5
split q2s_n10 --hist_q 10 10
split q3s_n10 --hist_q 10 15
split q8s_n10 --hist_q 10 40
split img1s   --hist_img 2 50
split img3s   --hist_img 2 150
split img4s   --hist_img 2 200
say "STACK2_DONE"
