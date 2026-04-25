# EXP-006 Seed Ensemble Results

## 목적

`FS-03 + regression_l1`은 현재 최고 Public Score `10.653710`을 만들었다.

`EXP-005 blending`은 로컬에서는 좋아졌지만 Public에서는 `10.6570314455`로 미세하게 악화됐다. 따라서 tail을 올리는 방향은 우선순위를 낮추고, 현재 맞는 방향인 `regression_l1`을 더 안정화하는 실험을 진행했다.

## 실험 설정

- feature set: `FS-03_operation_layout_queue`
- objective: `regression_l1`
- model: `LGBMRegressor`
- seeds: `42`, `2024`, `2025`, `3407`, `777`
- split:
  - 주 검증: `scenario_group_kfold`
  - 보조 검증: `layout_group_holdout`
- submission prediction:
  - scenario GroupKFold 5-fold prediction을 seed별로 만들고, seed/fold 전체 평균을 사용한다.

## 로컬 결과

| split | seed | MAE | delta vs L1 | test p99 | test max |
| --- | --- | ---: | ---: | ---: | ---: |
| scenario_group_kfold | 42 | 9.154994 | +0.007087 | 38.188494 | 45.464095 |
| scenario_group_kfold | 2024 | 9.146176 | -0.001731 | 39.041885 | 45.609631 |
| scenario_group_kfold | 2025 | 9.158119 | +0.010212 | 38.760405 | 44.374925 |
| scenario_group_kfold | 3407 | 9.164362 | +0.016455 | 38.236817 | 44.152378 |
| scenario_group_kfold | 777 | 9.157602 | +0.009695 | 39.047388 | 46.334182 |
| scenario_group_kfold | ensemble | 9.138474 | -0.009433 | 38.510076 | 44.783016 |

보조 검증:

| split | seed | MAE |
| --- | --- | ---: |
| layout_group_holdout | 42 | 9.171696 |
| layout_group_holdout | 2024 | 9.169628 |
| layout_group_holdout | 2025 | 9.171553 |
| layout_group_holdout | 3407 | 9.166620 |
| layout_group_holdout | 777 | 9.166227 |
| layout_group_holdout | ensemble | 9.149033 |

## 해석

seed별 단일 모델은 L1 단독 baseline과 비슷하거나 조금 나쁘지만, 5개 seed 평균은 주 검증에서 `9.147907 -> 9.138474`로 개선됐다.

layout holdout에서도 ensemble이 단일 seed보다 낮은 MAE를 보여 안정화 효과가 확인됐다.

예측 분포는 기존 L1 단독과 거의 같다.

| model | test mean | test median | test p95 | test p99 | test max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FS-03 regression_l1` | 18.022182 | 13.404250 | 36.549458 | 38.752752 | 46.468300 |
| `EXP-006 seed ensemble` | 17.999935 | 13.342926 | 36.489127 | 38.510076 | 44.783016 |

이는 seed ensemble이 tail을 새로 올리는 실험이 아니라, L1 방향을 더 안정화하는 실험이라는 점에서 현재 전략과 잘 맞는다.

## 제출 후보

`make seed-ensemble` 실행 결과, ensemble이 L1 baseline보다 로컬 MAE가 낮아 루트 `submission.csv`가 자동으로 갱신됐다.

생성 파일:

- `submission.csv`
- `outputs/submissions/submission_exp006_fs03_l1_seed_ensemble.csv`
- `reports/seed_ensemble_summary.csv`
- `reports/seed_ensemble_summary.json`
- `reports/seed_ensemble_summary.md`

제출 sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- sample submission ID 순서 일치
- 결측 예측값 없음
- 음수 예측값 없음
- test prediction mean: `17.999935`
- test prediction median: `13.342926`
- test prediction p95: `36.489127`
- test prediction p99: `38.510076`
- test prediction max: `44.783016`

## 제출 판단

현재 루트 `submission.csv`는 `EXP-006 seed ensemble` 제출 후보이다.

제출 가치가 있다.

이유:

- 로컬 주 검증이 L1 단독보다 `-0.009433` 개선됐다.
- layout holdout에서도 ensemble 안정화 효과가 보인다.
- 예측 분포가 L1 단독과 거의 같아서 Public에서 크게 흔들릴 가능성이 상대적으로 낮다.

주의:

- 개선폭은 작다.
- Public Score가 L1 단독 `10.653710`보다 반드시 좋아진다고 단정할 수는 없다.

결정:

- 제출 후 Public Score가 `10.653710`보다 낮으면 seed ensemble을 채택한다.
- 악화되면 `FS-03 + regression_l1` 단독으로 되돌린다.

## Public Score 결과

사용자가 `EXP-006 seed ensemble` 제출 후 확인한 Public Score는 `10.6442133763`이다.

비교:

| submission | public score |
| --- | ---: |
| `FS-03 regression_l1` | 10.653710 |
| `EXP-006 seed ensemble` | 10.644213 |

개선폭:

- `seed ensemble - L1 단독 = -0.009497`

해석:

- 개선폭은 작지만, 로컬 OOF 개선 방향이 실제 Public에서도 이어졌다.
- seed ensemble은 현재 최고 Public Score 모델로 채택한다.
- 예측 분포가 L1 단독과 거의 같기 때문에, 이번 개선은 방향 전환이 아니라 안정화 효과로 보는 것이 맞다.

다음 판단:

- seed를 더 늘리면 소폭 안정화 가능성은 있지만, 기대 개선폭은 작고 학습 비용이 증가한다.
- 다음 실험은 seed 확장보다 `regression_l1` 기준 결측 indicator가 더 정보량 있는 후보로 보인다.
