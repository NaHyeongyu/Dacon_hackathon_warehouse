# EXP-009 Core15 Seed Ensemble Results

## 목적

`EXP-008` ablation에서 `FS04_core15_full`이 single seed 기준으로 가장 유망했다. 이번 실험은 같은 구조를 현재 제출 기준과 동일하게 seed ensemble로 검증하는 것이다.

## 기준

| model | scenario MAE | layout MAE | Public Score |
| --- | ---: | ---: | ---: |
| EXP-007 FS-04 full L1 seed ensemble | 8.799663 | 8.815271 | 10.2519772928 |
| EXP-009 FS-04 core15 L1 seed ensemble | 8.792140 | 8.798772 | 10.2511186749 |

## Feature Set

- feature set: `FS-04_core15_operation_layout_queue_time_context`
- objective: `regression_l1`
- seeds: `[42, 2024, 2025, 3407, 777]`
- context 대상 변수: domain-priority 15개
- feature count: `215`

핵심 15개 context 변수:

- `order_inflow_15m`
- `unique_sku_15m`
- `urgent_order_ratio`
- `robot_active`
- `robot_utilization`
- `low_battery_ratio`
- `charge_queue_length`
- `avg_charge_wait`
- `congestion_score`
- `blocked_path_15m`
- `fault_count_15m`
- `pack_utilization`
- `loading_dock_util`
- `orders_per_active_robot`
- `pack_pressure`

## 결과

| split | model | MAE | delta vs EXP-007 |
| --- | --- | ---: | ---: |
| scenario_group_kfold | EXP-007 full seed ensemble | 8.799663 | 0.000000 |
| scenario_group_kfold | EXP-009 core15 seed ensemble | 8.792140 | -0.007523 |
| layout_group_holdout | EXP-007 full seed ensemble | 8.815271 | 0.000000 |
| layout_group_holdout | EXP-009 core15 seed ensemble | 8.798772 | -0.016499 |

해석:

- scenario MAE는 `-0.007523` 개선됐다.
- layout holdout도 `-0.016499` 개선됐다.
- single seed 개선폭은 작았지만, seed ensemble에서도 방향이 유지됐다.
- feature 수가 `329 -> 215`로 줄어 코드 검증과 설명도 더 단순해졌다.

## Test Prediction 분포

| model | mean | p50 | p95 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| EXP-007 full seed ensemble | 18.880332 | 14.538187 | 38.072901 | 43.384004 | 61.571641 |
| EXP-009 core15 seed ensemble | 18.839790 | 14.484067 | 37.951251 | 44.153254 | 65.180132 |

해석:

- 평균과 중앙값은 소폭 낮아졌다.
- p95는 소폭 낮아졌지만 p99와 max는 올라갔다.
- tail이 약간 커졌으므로 Public에서 반드시 개선된다고 단정하면 안 된다.

## 제출 파일

- `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv`
- `submission.csv`

Sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- sample submission ID 순서 일치
- 결측 없음
- 음수 없음
- root `submission.csv`와 `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv` SHA-256 일치
- EXP-007 제출 파일과는 SHA-256이 다름

## 판단

현재 루트 `submission.csv`는 `EXP-009 FS-04 core15 + regression_l1 seed ensemble` 제출 후보로 갱신했다.

Public Score는 `10.2511186749`로 확인됐다. 기존 최고 `EXP-007`의 `10.2519772928` 대비 `0.0008586179` 낮아졌으므로, 점수 기준으로는 `EXP-009 FS-04 core15 + regression_l1 seed ensemble`을 새 기준 모델로 채택한다.

개선폭은 매우 작다. 따라서 이 결과는 core15 구조가 Public에서 망가지지 않았고 소폭 이득을 냈다는 신호로 보되, 이후 실험에서 Public 30%에 과하게 맞추는 방향은 피한다.

## 다음 단계

1. EXP-009를 현재 기준 모델로 채택한다.
2. 이후 실험은 core15 기준 objective/blending 재검증을 우선 검토한다.
3. 개선폭이 매우 작으므로 제출 횟수를 아끼고, local/layout이 동시에 좋아지는 후보만 제출한다.
4. Private 대응 관점에서는 EXP-007 full과 EXP-009 core15의 차이가 작다는 점을 PPT/코드 검증 자료에 함께 남긴다.

## Public Score 리뷰

- 제출 모델: `EXP-009 FS-04 core15 + regression_l1 seed ensemble`
- Public Score: `10.2511186749`
- 이전 최고: `EXP-007 FS-04 full + regression_l1 seed ensemble`, `10.2519772928`
- 개선폭: `10.2511186749 - 10.2519772928 = -0.0008586179`
- 판단: 소폭이지만 새 기준 모델로 채택한다.
