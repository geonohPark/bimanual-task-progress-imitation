#!/usr/bin/env bash
# Record example episodes (4 per method, seed 3000 = the first 4 starts of the main evaluation)
# into figures/relay_report/videos/<tag>_env<k>_<outcome>.mp4.
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-python}  # Isaac Lab 2.3 환경의 python
V=figures/relay_report/videos
rec() { local tag=$1 label=$2; shift 2
  $PY scripts/eval_relay.py --headless --tag $tag --label "$label" --num_envs 4 --episodes 4 --max_steps 5000 \
    --retry --no_budget --video_dir $V --out results/relay_videos.jsonl "$@" > logs/relay/video_$tag.log 2>&1
  echo "[$(date '+%H:%M')] $tag: $(grep '^RESULT' logs/relay/video_$tag.log | cut -c1-160)"; }
rec v1_base       "기본"                --ckpt runs/relay/d300_none_none/best.pt
rec v2_stagein    "단계 입력"           --ckpt runs/relay/d300_stagein_none/best.pt --stage_src est
rec v3_joint4s    "관절 기억 4초"       --ckpt runs/relay/d300_none_q4s_n10/best.pt
rec v4_stagein_img4s "단계 입력 + 이미지 기억 4초" --ckpt runs/relay/d300_stagein_img4s/best.pt --stage_src est
echo VIDEOS_DONE
