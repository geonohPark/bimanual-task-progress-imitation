# Task-Progress Information for Bimanual Long-Horizon Imitation

> 같은 장면이 반복되는 양팔 장기 작업에서, 모방학습 정책에 "지금까지 무슨 일이 있었는지"를 알려 주는 33가지 방식을 같은 조건·같은 비용 기준으로 비교한 연구

**경희대학교 전자공학과 졸업 프로젝트 (2026.11)** · 지도교수: 김동한 교수님 · 공동 연구: 박건오, 석다윗, WANG YUERU
[연구 요약 PDF](docs/research_summary.pdf) · [논문 PDF](docs/thesis.pdf) · [포스터 PDF](docs/poster.pdf)

<p align="center">
  <img src="assets/task1_fail_vs_success.gif" width="800" alt="Task 1: base policy vs joint memory"><br>
  <sub>과제 1 (4배속). 왼쪽: 기본 정책은 받침대에 놓은 큐브를 왼팔이 다시 가져가는 동작을 반복합니다. 오른쪽: 최근 4초의 관절값을 추가한 정책은 오른팔이 이어받아 왕복을 끝냅니다.</sub>
</p>

---

## Problem

로봇이 긴 작업을 할 때는 **겉보기에 똑같은 장면이 여러 번** 나오는데, 그때마다 해야 할 다음 행동은 다를 수 있습니다.
과제 1에서 "큐브가 받침대 위에 있고 두 손이 비어 있는" 장면은 ①단계 뒤와 ③단계 뒤에 똑같이 나오지만, 다음에 움직일 팔은 반대입니다.

![Task 1](assets/task1_relay.jpg)

현재 카메라 화면과 관절값만 보는 정책은 이 둘을 구분할 수 없습니다. 실제로 기본 정책의 성공률은 **1–5%**였습니다.

## Highlights

- **33가지 방식을 같은 조건에서 비교:** 과거 기억 11종 × 단계 정보 3종을 같은 시연 300개, 같은 100개 시작 조건으로 평가했습니다. 성공률뿐 아니라 파라미터, 학습 시간, GPU 메모리, 추론 지연도 함께 측정했습니다.
- **거의 공짜인 해법:** 최근 3–4초의 관절값만 추가해도 성공률이 **1–5% → 79–89%**로 올랐습니다. 파라미터는 약 0.7%만 늘고 학습 시간은 같아서, 두 과제 모두 효율(학습 GPU 1시간당 성공률) 1위였습니다.
- **학습이 필요 없는 단계 추정기:** 집게가 큐브를 쥐었다 놓는 횟수만 세서 현재 단계를 추정합니다. 시연의 단계 전환 시점을 **99.8%** 맞혔고 계산 비용은 사실상 0입니다.
- **실패 원인 분해:** 실패를 "헷갈림"(현재 단계를 모름)과 "분실"(큐브를 놓침)로 나눴습니다. 단계 번호는 헷갈림만 줄였고(77% → 1%), 관절 기억은 두 가지를 모두 줄였습니다.
- **긴 기억이 오히려 손해인 이유를 측정:** 기억이 길수록 정책이 현재 화면 대신 직전 동작에 기대는 copycat 현상을 화면 교체 실험으로 직접 측정했습니다.

## My Role

3인 공동 연구에서 다음을 맡았습니다.

- **연구 설계:** 반복 장면 문제를 정의하고 33조건(기억 11종 × 단계 정보 3종) 비교 틀과 두 과제의 단계 구성을 설계했습니다. 관련 연구 조사도 맡았습니다.
- **시뮬레이션·데이터:** Isaac Lab 과제 환경과 OMX-F 로봇·물체 모델을 세팅하고, IK 기반 스크립트 전문가를 구현해 과제별 시연 300개를 수집했습니다.
- **학습:** ACT 모델, 관절·이미지 기억 입력, 단계 분할 정책을 구현하고 33조건 × 2과제 학습을 실행했습니다.
- **평가·분석:** 평가 파이프라인(100회, 재시도 로직), 효율 지표와 결과표, 실패 유형(헷갈림·분실) 분석, 영상 의존도(copycat) 분석, 새 시작 조건·시드 3개 재검증을 맡았습니다.
- **결과물:** 포스터와 그림을 제작했습니다.

## Setup

![Policy architecture](assets/policy_architecture.jpg)

| 항목 | 내용 |
|---|---|
| 로봇 · 시뮬레이터 | ROBOTIS OMX-F 양팔 (팔당 5자유도 + 집게), Isaac Sim 5.1 / Isaac Lab 2.3, 50Hz |
| 정책 입력 | 상단 카메라 1대 (160×96) + 양팔 관절값 14개. 물체 좌표 같은 시뮬레이터 내부 정보는 쓰지 않음 |
| 정책 | ACT (ResNet18 + Transformer, CVAE, 2초 동작 묶음 + 시간 앙상블), 약 49M 파라미터 |
| 과거 기억 (11종) | 없음 / 관절 기억 1·2·3·4·8초 (최근 N초 관절값 10개) / 이미지 기억 1·2·3·4·8초 (N초 전 화면 1장) |
| 단계 정보 (3종) | 없음 / 단계 입력 (단계 번호를 정책에 추가) / 단계 분할 (단계마다 정책을 따로 학습) |
| 데이터 · 평가 | 스크립트 전문가 시연 300개, 방법마다 같은 시작 조건 100회 |

### Tasks

| | 과제 1. 큐브 릴레이 | 과제 2. 교대 쌓기 |
|---|---|---|
| 내용 | 큐브 1개를 받침대를 거쳐 두 팔이 왕복 전달 (4단계) | 큐브 3개를 번갈아 쌓았다가 해체 (6단계) |
| 반복 장면 | ①과 ③ 뒤: 어느 팔이 움직일지 | ②와 ④, ①과 ⑤ 뒤: 무엇을 집을지 |

![Task 2](assets/task2_stack.jpg)

## Results

### 33가지 조합의 성공률과 효율

![Grid](assets/grid_33.jpg)

| | 과제 1 | 과제 2 |
|---|---|---|
| 기본 정책 (정보 없음) | 1% | 5% |
| 단계 번호만 | 31% | 7% |
| **관절 기억 4초 (효율 1위)** | **89%** | **79%** |
| 최고 성공률 | 93% (이미지 4초 + 단계 입력) | 89% (단계 분할 + 이미지 4초) |

- 과제 1의 관절 기억 4초는 새 시작 조건과 학습 시드 3개로 재검증했습니다 (평균 86.7%).
- 단계 분할은 성공률이 비슷하지만 정책을 4–6개 학습해야 해서 학습 시간이 약 4배입니다 (과제 1: 28분 → 111분).

### 기억 길이

![Memory length](assets/memory_length.jpg)

기억은 **2–4초가 적정**했고, 8초로 늘리면 대부분 성능이 떨어졌습니다. 특히 단계 분할 + 8초 이미지 기억은 2–31%로 무너졌습니다. 단계가 바뀔 때 기억이 초기화되어 8초 전 화면이 단계 시작 장면에 고정되기 때문입니다.

### 왜 긴 기억이 손해인가

![Image reliance](assets/image_reliance.jpg)

현재 화면을 다른 화면으로 바꿨을 때 예측 오차가 얼마나 늘어나는지로 "영상 의존도"를 측정했습니다.

- 기억이 길수록 영상 의존도가 떨어졌습니다 (과제 2: 969% → 361%). 정책이 현재 화면보다 직전 동작의 연장에 기댄다는 뜻입니다.
- 검증 오차는 거의 같은데(0.0077 vs 0.0079) 실행 성공률은 79% vs 51%로 갈렸습니다. 과적합이 아니라 **실행 중에 생기는 문제**라는 근거입니다.
- 8초 전 화면만 주는 대신 2초 전 화면을 함께 주면 64% → 81%로 회복됐습니다.

### 실패 유형

![Outcome breakdown](assets/outcome_breakdown.jpg)

![Base policy failures](assets/base_failures.jpg)

## Practical Recommendations

| 상황 | 추천 |
|---|---|
| 자원이 제한적이고 빠르게 성능을 올리고 싶을 때 | **관절 기억 3–4초** (모델 1개, 학습 시간 그대로) |
| 최고 성공률이 필요할 때 | 이미지 기억 2–3초 + 단계 입력 (87–89%, 학습 시간 약 15% 증가) |
| 피해야 할 조합 | 단계 분할 + 단계 길이에 가까운 긴 기억 |

## Repository Structure

```
omx_relay/                 Python 패키지
├─ tasks/                  Isaac Lab 과제 환경 (relay, stack), 진행·성공 판정
├─ control/                스크립트 전문가 (IK 기반 시연 생성)
├─ learning/               ACT 모델, 기억 입력 데이터셋, 정책 래퍼, 단계 추정기
└─ assets/                 OMX-F 로봇 모델 (USD), 물체 모델
scripts/
├─ collect_demos.py        시연 수집
├─ train_act.py            학습
├─ eval_relay.py           평가
├─ run_*.sh                실험 파이프라인
└─ tools/                  결과표 생성, 영상 의존도 분석, 단계 추정기 검증
figures/                   보고서·포스터 그림 생성 스크립트
results/                   성공률·효율 격자표 (csv/md), 에피소드별 평가 원본 (jsonl)
docs/                      논문, 연구 요약, 포스터 PDF
```

| 기능 | 파일 |
|---|---|
| 과제 환경 | [omx_relay/tasks/relay_env_cfg.py](omx_relay/tasks/relay_env_cfg.py), [stack_env_cfg.py](omx_relay/tasks/stack_env_cfg.py) |
| 진행·성공 판정 | [omx_relay/tasks/progress.py](omx_relay/tasks/progress.py) |
| 스크립트 전문가 | [omx_relay/control/relay_expert.py](omx_relay/control/relay_expert.py), [stack_expert.py](omx_relay/control/stack_expert.py) |
| ACT 모델 | [omx_relay/learning/act.py](omx_relay/learning/act.py) |
| 기억 입력 (관절·이미지 이력) | [omx_relay/learning/data.py](omx_relay/learning/data.py), [policy.py](omx_relay/learning/policy.py) |
| 단계 추정기 | [omx_relay/learning/stage_estimator.py](omx_relay/learning/stage_estimator.py) |
| 영상 의존도 분석 | [scripts/tools/analyze_memory.py](scripts/tools/analyze_memory.py) |

## Usage

Isaac Sim 5.1 + Isaac Lab 2.3 환경이 필요합니다. 실행 스크립트는 환경 변수 `PY`로 파이썬 경로를 받습니다.

```bash
# 시연 수집
python scripts/collect_demos.py --task stack ...

# 학습 (관절 기억 4초 = 0.4초 간격 관절값 10개)
python scripts/train_act.py --task stack --hist_q 10 20 ...

# 평가
python scripts/eval_relay.py --headless --task stack --retry --no_budget --ckpt <best.pt>
```

시연 데이터(약 63GB)와 학습된 모델(약 39GB)은 용량 때문에 포함하지 않았습니다.

## Tech Stack

Python · PyTorch · Isaac Sim 5.1 / Isaac Lab 2.3 · ACT (Action Chunking with Transformers)

## References

1. T. Z. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware," RSS 2023.
2. C. Wen et al., "Fighting Copycat Agents in Behavioral Cloning from Observation Histories," NeurIPS 2020.
