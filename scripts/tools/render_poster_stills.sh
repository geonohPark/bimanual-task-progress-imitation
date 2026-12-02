#!/usr/bin/env bash
# High-resolution stills (2560x1600, every 0.2 s, plus per-step traces) of the four example episodes
# used in the EE poster: same checkpoints and starts (seed 3000) as the summary-report videos.
#
#   setsid nohup bash scripts/tools/render_poster_stills.sh > logs/poster_stills.log 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
F=data/tmp/poster_frames
rec() { local task=$1 tag=$2 n=$3 envs=$4 ms=$5; shift 5
  $PY scripts/eval_relay.py --headless --task $task --tag $tag --num_envs $n --episodes $n --max_steps $ms \
    --retry --no_budget --video_size 2560 1600 --frame_dir $F/$tag --frame_envs $envs --trace data/tmp/$tag.npz \
    --out results/poster_stills.jsonl "$@" > logs/poster_$tag.log 2>&1
  echo "[$(date '+%H:%M')] $tag: $(grep '^RESULT' logs/poster_$tag.log | cut -c1-200)"; }
rec relay hp_relay_joint4s 4 0 5000 --ckpt runs/relay/d300_none_q4s_n10/best.pt
rec relay hp_relay_base    4 0 5000 --ckpt runs/relay/d300_none_none/best.pt
rec stack hp_stack_stagein_img3s 4 0 8000 --ckpt runs/stack/d300_stagein_img3s/best.pt --stage_src est
rec stack hp_stack_base    8 6 8000 --ckpt runs/stack/d300_none_none/best.pt
echo STILLS_DONE
