# EXP-005 Blending Plan

## 배경

현재 최고 Public Score는 `FS-03 + regression_l1` 제출의 `10.653710`이다.

이전 결과:

| submission | local OOF | public |
| --- | ---: | ---: |
| `FS-02 regression` | 9.852182 | 11.676860 |
| `FS-03 regression` | 9.816998 | 11.676860 |
| `FS-03 regression_l1` | 9.147907 | 10.653710 |

핵심 판단:

- `regression_l1`은 현재 기준 모델로 채택한다.
- 이번 문제는 평균 회귀보다 MAE/중앙값 계열 objective가 훨씬 잘 맞는다.
- 다만 `regression_l1`은 예측 tail을 크게 낮춘다.

예측 분포 차이:

| model | test mean | test median | test p99 | test max |
| --- | ---: | ---: | ---: | ---: |
| `FS-03 regression` | 23.313154 | 19.099173 | 75.125157 | 118.259913 |
| `FS-03 regression_l1` | 18.022182 | 13.404250 | 38.752752 | 46.468300 |

## 다음 질문

`regression_l1`의 중앙 구간 정확도를 유지하면서, 너무 낮아진 tail을 조금만 복원하면 Public Score가 더 좋아질 수 있는가?

## 실험 가설

`regression_l1` 단독은 MAE 기준으로 가장 강하지만, test가 train보다 어려운 분포이므로 고지연 구간을 지나치게 낮게 예측했을 수 있다.

기존 `regression` 예측을 소량 섞으면 아래 효과를 기대할 수 있다.

- 중저지연 구간 MAE는 크게 잃지 않는다.
- test p95/p99가 조금 올라간다.
- Public의 고지연 샘플에서 과소예측이 줄어들 수 있다.

반대로 위험도 있다.

- Public에서 이미 높은 tail 예측이 손해였기 때문에, 많이 섞으면 점수가 다시 나빠질 수 있다.
- 전체 scale-up처럼 작동하면 `regression_l1` 개선 효과를 훼손한다.

따라서 작은 비율부터 검증한다.

## 후보 blending 식

`p_l1`을 `FS-03 regression_l1` 예측, `p_reg`를 `FS-03 regression` 예측으로 둔다.

```text
p_blend(w) = (1 - w) * p_l1 + w * p_reg
```

검토 후보:

- `w = 0.00`: 현재 최고 제출, 기준선
- `w = 0.05`
- `w = 0.10`
- `w = 0.15`
- `w = 0.20`
- `w = 0.30`
- `w = 0.50`: 참고용, 제출 후보 가능성은 낮음

## 검증 방식

주 검증:

- `scenario_group_kfold`
- 각 fold에서 같은 validation index에 대해 `regression` OOF와 `regression_l1` OOF를 만든 뒤 blending MAE를 계산한다.

보조 검증:

- `layout_group_holdout`
- unseen layout 스트레스 테스트에서 blending이 크게 무너지지 않는지 본다.

확인할 수치:

- 전체 MAE
- fold별 MAE 표준편차
- target band별 MAE
- target 상위 10%, 상위 5% 구간의 MAE와 bias
- test prediction mean/median/p95/p99/max

## 채택 기준

제출 후보로 보려면 아래 조건을 만족해야 한다.

- `w=0.00` 대비 local MAE 악화가 작아야 한다.
- layout holdout에서 과도하게 악화되지 않아야 한다.
- test p99가 너무 급격히 올라가면 보류한다.
- Public 하나에 맞춘 과도한 scale 보정처럼 보이면 제출하지 않는다.

현실적인 제출 후보는 `w=0.05` 또는 `w=0.10`일 가능성이 높다.

## 구현 계획

1. `scripts/blending_experiment.py` 추가
   - `FS-03` 피처 고정
   - `regression`, `regression_l1` 두 objective의 OOF 예측 생성
   - 후보 weight별 local MAE와 tail diagnostics 계산
   - 기존 test submission 파일을 읽어 weight별 test prediction 분포 계산

2. 산출물 저장
   - `reports/blending_summary.csv`
   - `reports/blending_summary.json`
   - `reports/blending_summary.md`

3. 제출 파일 생성은 결과 확인 후 별도 진행
   - 가장 타당한 weight만 `submission.csv`로 생성한다.
   - 무리하게 여러 개를 제출하지 않는다.

## 예상 결론

로컬 MAE만 보면 `w=0.00`, 즉 L1 단독이 가장 좋을 가능성이 높다.

하지만 Public은 train보다 어려운 test 일부를 평가하므로, `w=0.05` 또는 `w=0.10`이 Public에서 더 나을 가능성은 있다.

이번 실험의 목적은 "무조건 blending 제출"이 아니라, tail 복원이 로컬 검증에서 어느 정도 비용을 요구하는지 수치화하는 것이다.

## 실험 결과

`make blending`으로 `regression_l1`과 `regression`의 OOF 예측을 생성하고 weight별 MAE를 계산했다.

주요 결과:

| w_regression | scenario MAE | delta vs L1 | layout MAE | test p99 | test max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 9.147907 | 0.000000 | 9.162395 | 38.752752 | 46.468300 |
| 0.05 | 9.139315 | -0.008592 | 9.153917 | 39.662793 | 49.178998 |
| 0.10 | 9.136212 | -0.011694 | 9.150611 | 40.638507 | 52.115300 |
| 0.15 | 9.138483 | -0.009424 | 9.152507 | 41.777184 | 55.531863 |
| 0.20 | 9.145526 | -0.002381 | 9.159662 | 42.971826 | 58.948425 |
| 0.30 | 9.174173 | +0.026266 | 9.188464 | 45.794061 | 65.781549 |
| 0.50 | 9.283868 | +0.135961 | 9.299611 | 53.210674 | 80.114765 |

해석:

- `w=0.10`이 주 검증과 layout holdout에서 모두 가장 좋았다.
- L1 단독보다 local MAE가 소폭 좋아졌고, test p99는 `38.752752 -> 40.638507`로 과하지 않게 올라갔다.
- `w=0.30` 이상은 local MAE가 악화되므로 현재 단계에서는 제출 후보로 보지 않는다.

## 제출 후보 생성 결과

`make submission-blend`로 `w=0.10` 제출 파일을 생성했다.

생성 파일:

- `submission.csv`
- `outputs/submissions/submission_exp005_blend_w010.csv`
- `reports/submission_exp005_blend_w010_summary.md`
- `reports/submission_exp005_blend_w010_summary.json`

제출 sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- sample submission ID 순서 일치
- 결측 예측값 없음
- 음수 예측값 없음
- test prediction mean: `18.551279`
- test prediction median: `14.101035`
- test prediction p95: `37.223176`
- test prediction p99: `40.638507`
- test prediction max: `52.115300`

제출 판단:

- 현재 루트 `submission.csv`는 `EXP-005 w=0.10 blend` 후보로 갱신됐다.
- 로컬 기준으로 L1 단독보다 개선됐고, tail 상승도 작으므로 제출 가치가 있다.
- 제출 후 Public Score가 개선되면 blending을 채택하고, 악화되면 L1 단독을 유지한다.

## Public Score 결과

사용자가 `EXP-005 w=0.10 blend` 제출 후 확인한 Public Score는 `10.6570314455`이다.

비교:

| submission | public score |
| --- | ---: |
| `FS-03 regression_l1` | 10.653710 |
| `EXP-005 w=0.10 blend` | 10.657031 |

차이:

- `w=0.10 blend - L1 단독 = +0.003321`

해석:

- 거의 같은 수준이지만, 최고 Public Score는 여전히 `FS-03 regression_l1` 단독이다.
- blending은 로컬 검증에서는 좋아졌지만 Public에서는 미세하게 손해였다.
- Public 30%에서는 tail을 조금 올리는 것보다 L1 단독의 낮은 예측 분포가 더 적합했다.

결정:

- `EXP-005 w=0.10 blend`는 채택하지 않는다.
- 현재 기준 제출 모델은 `FS-03 + regression_l1`로 되돌린다.
- 다음 실험은 tail을 올리는 방향보다 L1 기준에서 feature/결측/seed 안정성을 확인하는 방향이 더 타당하다.
