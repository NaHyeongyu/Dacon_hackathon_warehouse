# EXP-004 Objective Comparison Results

## 목적

`FS-03 queue ratio features`는 local validation에서 소폭 개선됐지만 Public Score는 `11.676860`으로 변하지 않았다.

따라서 다음 질문을 검증했다.

- MAE 평가지표에 맞게 평균 회귀보다 중앙값/절대오차 계열 objective가 더 유리한가?
- objective 변경이 unseen scenario와 unseen layout 검증 양쪽에서 모두 버티는가?
- 예측 tail이 너무 낮아지는 부작용은 없는가?

## 실험 설정

- feature set: `FS-03_operation_layout_queue`
- model: `LGBMRegressor`
- base params: 기존 `LGBM_BASELINE_PARAMS`
- split:
  - 주 검증: `scenario_group_kfold`
  - 보조 검증: `layout_group_holdout`
- 비교 objective:
  - `regression`
  - `regression_l1`
  - `huber`
  - `quantile_p50`

## 로컬 검증 결과

| rank | objective | scenario MAE | layout holdout MAE | delta vs regression |
| ---: | --- | ---: | ---: | ---: |
| 1 | `regression_l1` | 9.147907 | 9.162395 | -0.669092 |
| 2 | `quantile_p50` | 9.160604 | 9.160915 | -0.656394 |
| 3 | `huber` | 9.512734 | 9.529653 | -0.304265 |
| 4 | `regression` | 9.816998 | 9.834390 | 0.000000 |

## 해석

`regression_l1`이 주 검증에서 가장 좋았고, layout holdout에서도 거의 같은 수준으로 좋아졌다.

이 결과는 MAE 문제에서 조건부 평균보다 조건부 중앙값에 가까운 예측이 유리하다는 수학적 예상과 맞다. 특히 target이 긴 꼬리를 가지므로, 평균 회귀는 일부 큰 지연값에 끌려 전체 중앙 구간의 절대오차를 키울 수 있다.

다만 중요한 부작용도 있다.

| objective | OOF p99 | test p99 | test max | test mean |
| --- | ---: | ---: | ---: | ---: |
| `regression` | 68.869808 | 75.125157 | 118.259913 | 23.313154 |
| `regression_l1` | 39.266668 | 38.752752 | 46.468300 | 18.022182 |

`regression_l1`은 tail 예측을 크게 낮춘다. local MAE는 좋아졌지만, Public 30%가 고지연 tail에 많이 걸려 있다면 점수가 나빠질 수 있다.

반대로 Public 구간이 train의 다수 구간처럼 중저지연 샘플 중심이라면, `regression_l1` 제출은 개선 가능성이 높다.

## 제출 후보

`make submission-l1`로 `FS-03 + regression_l1` 제출 파일을 생성했다.

생성 파일:

- `submission.csv`
- `outputs/submissions/submission_exp004_fs03_regression_l1_lgbm.csv`
- `reports/submission_fs03_regression_l1_summary.md`
- `reports/submission_fs03_regression_l1_summary.json`

제출 sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- sample submission ID 순서 일치
- 결측 예측값 없음
- 음수 예측값 없음
- OOF raw MAE: `9.148278`
- OOF clip0 MAE: `9.147907`
- clipping 사용: `True`
- test prediction mean: `18.022182`
- test prediction median: `13.404250`
- test prediction p99: `38.752752`
- test prediction max: `46.468300`

## 제출 판단

이번 후보는 제출 가치가 높다.

이유:

- local 주 검증 개선폭이 `-0.669092`로 지금까지의 실험 중 가장 크다.
- layout holdout도 `9.834390 -> 9.162395`로 같이 개선됐다.
- `regression_l1`은 MAE 평가식과 수학적으로 더 잘 맞는다.

주의:

- 고지연 tail 예측은 기존 `regression`보다 훨씬 낮아졌다.
- 첫 Public Score와 test 분포 차이를 보면 tail 리스크가 완전히 사라진 것은 아니다.

결론:

- 현재 루트 `submission.csv`를 다음 제출 후보로 둔다.
- 제출 후 Public Score가 개선되면 `regression_l1`을 기준 objective로 채택한다.
- 제출 후 Public Score가 악화되면 tail 보정 또는 `regression`/`regression_l1` blending을 다음 실험으로 진행한다.

## Public Score 결과

사용자가 `FS-03 + regression_l1` 제출 후 확인한 Public Score는 `10.653710`이다.

비교:

| submission | public score |
| --- | ---: |
| `FS-02 regression` | 11.676860 |
| `FS-03 regression` | 11.676860 |
| `FS-03 regression_l1` | 10.653710 |

개선폭:

- 첫 제출 대비: `-1.023150`
- 직전 제출 대비: `-1.023150`

해석:

- objective 변경은 이번 문제에서 현재까지 가장 큰 개선 요인이다.
- `regression_l1`의 낮은 tail 예측에도 Public Score가 개선됐으므로, Public 30%에서는 기존 `regression`의 높은 tail보다 중앙값 계열 예측이 더 적합했다.
- `regression_l1`을 기준 objective로 채택한다.

다음 판단:

- 지금부터는 `regression_l1`을 baseline으로 두고, tail을 얼마나 되살릴지 조심스럽게 확인한다.
- 단순히 전체 예측을 키우는 방식은 이번 결과와 충돌하므로 위험하다.
- 다음 실험은 `regression_l1`과 `regression` 예측을 소량 blending해서, 중앙 구간 MAE를 크게 잃지 않으면서 tail 리스크를 줄일 수 있는지 확인한다.

## 다음 실험 후보

1. `EXP-005 regression/regression_l1 blending`
   - 기존 `regression`은 tail을 높게 잡고, `regression_l1`은 중앙 구간 MAE가 좋다.
   - 두 예측을 `0.2/0.8`, `0.3/0.7`, `0.5/0.5` 등으로 섞어 local MAE와 tail 균형을 확인한다.

2. `EXP-006 tail calibration`
   - OOF residual 기준으로 고위험 구간만 보정한다.
   - 단순 전체 scale-up은 Public 과적합 위험이 있어 피한다.

3. `EXP-007 missing indicator`
   - 결측 자체가 운영 상태 신호인지 확인한다.
