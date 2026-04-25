# EXP-007 Scenario Time Context Results

## 목적

`EXP-006 FS-03 + regression_l1 seed ensemble`의 Public Score는 `10.6442133763`이었다. 개선폭을 크게 만들기 위해서는 단순 병목 비율보다 시나리오 내부의 시간 흐름을 모델이 볼 필요가 있다고 판단했다.

이번 실험은 시나리오의 미래 정보를 쓰지 않고, 행 순서에서 알 수 있는 현재/과거 문맥만 추가한다.

## Feature Set

- 기준: `FS-03_operation_layout_queue`
- 신규: `FS-04_operation_layout_queue_time_context`
- 추가한 주요 정보:
  - `scenario_time_idx`, `scenario_elapsed_minutes`, `scenario_time_remaining`, `scenario_remaining_minutes`, `scenario_time_progress`
  - 핵심 운영/병목 변수의 `lag1`, `diff_lag1`, `rolling3_mean`, `rolling3_max`, `expanding_mean`, `expanding_max`
- 미래 행의 feature aggregate는 사용하지 않았다.
- 행 순서가 시간 순서라는 가정은 train/test 모두 `scenario_id`별 25행이 연속 배치되어 있음을 확인한 뒤 적용했다.

## Single Seed 비교

| feature_set | split | features | MAE | delta_vs_fs03 |
| --- | --- | ---: | ---: | ---: |
| FS-03 | scenario_group_kfold | 120 | 9.147907 | 0.000000 |
| FS-04 | scenario_group_kfold | 329 | 8.829092 | -0.318815 |
| FS-03 | layout_group_holdout | 120 | 9.162395 | 0.000000 |
| FS-04 | layout_group_holdout | 329 | 8.841973 | -0.320422 |

해석:

- 주 검증과 layout holdout이 동시에 약 `0.32` 낮아졌다.
- 기존 최고 `EXP-006`의 scenario MAE `9.138474`보다도 `0.309382` 낮다.
- 개선폭이 기존 실험 대비 크고, split 두 개에서 방향이 같아 제출 후보로 올릴 가치가 있다.

## Seed Ensemble 결과

| model | scenario MAE | layout MAE | Public Score |
| --- | ---: | ---: | ---: |
| EXP-006 FS-03 L1 seed ensemble | 9.138474 | 9.149033 | 10.6442133763 |
| EXP-007 FS-04 L1 seed ensemble | 8.799663 | 8.815271 | 10.2519772928 |

제출 파일:

- `outputs/submissions/submission_exp007_fs04_l1_seed_ensemble.csv`
- `submission.csv`

Sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- sample submission ID 순서 일치
- 결측 없음
- 음수 없음
- root `submission.csv`와 `outputs/submissions/submission_exp007_fs04_l1_seed_ensemble.csv` SHA-256 일치

Test prediction 분포:

| mean | p50 | p95 | p99 | max |
| ---: | ---: | ---: | ---: | ---: |
| 18.880332 | 14.538187 | 38.072901 | 43.384004 | 61.571641 |

## 판단

현재 루트 `submission.csv`는 `EXP-007 FS-04 + regression_l1 seed ensemble` 제출 후보로 갱신했다.

Public Score는 `10.2519772928`로 확인됐다. 기존 최고 `EXP-006`의 `10.6442133763` 대비 `0.3922360835` 낮아졌으므로, `EXP-007 FS-04 + regression_l1 seed ensemble`을 새 기준 모델로 채택한다.

local 개선폭 `-0.338811`보다 Public 개선폭 `-0.3922360835`가 약간 더 컸다. 이번에는 scenario time context가 로컬 검증뿐 아니라 Public 분포에서도 실제로 유효했다.

## 다음 작업 후보

1. FS-04를 기준 모델로 고정한다.
2. 다음 실험은 FS-04 기준 feature pruning 또는 time-context 경량화를 먼저 검토한다.
3. 이후 결측 indicator, seed 확장, objective/blending 재검증을 순서대로 본다.
4. 코드 검증/PPT에서는 미래 정보를 쓰지 않고 현재/과거 row-order context만 사용했다는 점을 명확히 설명한다.

## Public Score 리뷰

- 제출 모델: `EXP-007 FS-04 + regression_l1 seed ensemble`
- Public Score: `10.2519772928`
- 이전 최고: `EXP-006 FS-03 + regression_l1 seed ensemble`, `10.6442133763`
- 개선폭: `10.2519772928 - 10.6442133763 = -0.3922360835`
- 판단: 새 기준 모델로 채택한다.
