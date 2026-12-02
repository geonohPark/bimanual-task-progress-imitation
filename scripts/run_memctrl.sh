#!/usr/bin/env bash
# Control runs for "why longer memory can hurt" (stack task, single policy): is it the length of the
# window or the coarser spacing of its readings? Runs after run_img8.sh.
#   q8s_n20 : 8 s, 20 readings (0.4 s apart, the spacing of q4s_n10)
#   q8s_n40 : 8 s, 40 readings (0.2 s apart, the spacing of q2s_n10)
#   img4s_2f: frames 2 s and 4 s back (the 4 s image memory plus a recent frame)
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES HDF5_USE_FILE_LOCKING=FALSE
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
fail() { say "FAILED $*"; exit 1; }
until tail -n 3 logs/img8.log | grep -qE "IMG8_DONE|FAILED"; do sleep 120; done
tail -n 3 logs/img8.log | grep -q IMG8_DONE || fail "img8 did not finish"
run() { local name=$1 tag=$2; shift 2; local dir=runs/stack/$name log=logs/stack/train_$name.log
  if ! { [ -f $dir/best.pt ] && grep -q "done in" $log 2>/dev/null; }; then
    say "train $name"; timeout 10h $PY scripts/train_act.py --data data/stack_demos.hdf5:300 --relay --task stack \
      --val_skip 300 --val_n 10 --steps 45000 "$@" --out $dir > $log 2>&1
    grep -q "done in" $log || fail "train $name"; fi
  grep -q "\"tag\": \"$tag\"" results/stack.jsonl && return
  say "eval $tag"; timeout 8h $PY scripts/eval_relay.py --headless --task stack --retry --no_budget --max_steps 8000 \
    --tag $tag --ckpt $dir/best.pt --out results/stack.jsonl > logs/stack/eval_$tag.log 2>&1
  grep -q "^RESULT" logs/stack/eval_$tag.log || fail "eval $tag"; say "eval $tag: $(grep '^RESULT' logs/stack/eval_$tag.log | cut -c1-200)"; }
run d300_none_q8s_n20 S_none_q8s_n20 --hist_q 20 20
run d300_none_q8s_n40 S_none_q8s_n40 --hist_q 40 10
run d300_none_img4s_2f S_none_img4s_2f --hist_img 3 100
say "MEMCTRL_DONE"
