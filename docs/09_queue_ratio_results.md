# EXP-003 Queue Ratio Feature Results

## 목적

첫 제출 Public Score가 `11.676860`으로 local OOF `9.852182`보다 높게 나왔다.

현재 해석은 다음과 같다.

- test/Public 구간은 train 평균보다 주문 유입, 충전 병목, 장애, 혼잡 조건이 더 강하다.
- 기존 `FS-02 operation + layout structure` 모델은 고지연 tail을 충분히 크게 예측하지 못할 가능성이 있다.
- 따라서 단순 feature 값보다 `수요 / 처리능력`, `병목 / 용량`, `혼잡 x 장애`처럼 대기열 관점의 비율 피처를 추가해본다.

## 구현한 feature set

`FS-03_operation_layout_queue`는 기존 `FS-02`에 아래 13개 파생 피처를 추가했다.

- `orders_per_active_robot`
- `orders_per_total_robot`
- `orders_per_pack_station`
- `charge_queue_per_charger`
- `charging_robot_ratio`
- `active_robot_ratio`
- `staff_per_order`
- `congestion_trip`
- `battery_pressure`
- `dock_pressure`
- `pack_pressure`
- `urgent_congestion_pressure`
- `blocked_intersection_pressure`

분모가 0이거나 결측이면 `NaN`을 유지했다. LightGBM은 결측 방향을 학습할 수 있으므로 임의의 0 대체보다 안전하다고 판단했다.

## 로컬 검증 결과

| split | FS-02 MAE | FS-03 MAE | delta |
| --- | ---: | ---: | ---: |
| scenario_group_kfold | 9.852246 | 9.816998 | -0.035247 |
| layout_group_holdout | 9.916942 | 9.834390 | -0.082552 |
| random_kfold | 8.480070 | 8.503712 | +0.023642 |

## 해석

주 검증인 `scenario_group_kfold`와 보조 검증인 `layout_group_holdout`에서 모두 개선됐다.

`random_kfold`에서는 나빠졌지만, 이 split은 같은 scenario가 train/valid에 동시에 들어가는 구조라 이미 낙관 평가 위험이 확인됐다. 이번 실험의 의사결정에는 `scenario_group_kfold`와 `layout_group_holdout`을 더 신뢰한다.

개선 폭은 크지 않다. 따라서 이 실험은 "큰 모델 성능 상승"이라기보다 "물류 병목 비율 피처가 방향성 있게 도움이 된다"는 확인으로 보는 것이 맞다.

## 제출 후보 생성

`make submission-queue`로 `FS-03_operation_layout_queue` 기준 5-fold scenario ensemble 제출 파일을 생성했다.

생성 파일:

- `submission.csv`
- `outputs/submissions/submission_exp003_fs03_lgbm.csv`
- `reports/submission_fs03_summary.md`
- `reports/submission_fs03_summary.json`

제출 sanity check:

- 행 수: `50,000`
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- 결측 예측값: 없음
- 음수 예측값: 없음
- OOF MAE: `9.816998`
- test prediction mean: `23.313154`
- test prediction median: `19.099173`
- test prediction p99: `75.125157`

## 제출 판단

`submission.csv`는 현재 `FS-03` 후보로 제출 가능한 상태다.

다만 Public 개선은 보장할 수 없다. 로컬 개선 폭이 약 `0.035` MAE로 작고, Public 30% 샘플이 어떤 난이도 구간을 포함했는지 알 수 없기 때문이다.

제출 횟수 여유가 있다면 제출해볼 만하다. 제출 횟수가 아깝다면 다음으로 objective 비교(`regression` vs `regression_l1` 또는 quantile/Huber 계열)를 먼저 한 뒤 더 강한 후보를 제출하는 편이 낫다.

## Public Score 결과

사용자가 `FS-03` 제출 후 확인한 Public Score는 `11.676860`으로, 첫 제출 `FS-02`의 Public Score `11.676860`과 동일했다.

파일 검증:

- 루트 `submission.csv`의 SHA-256은 `outputs/submissions/submission_exp003_fs03_lgbm.csv`와 일치한다.
- `FS-02` 제출 파일과 `FS-03` 제출 파일은 50,000개 test 행 전체에서 예측값이 다르다.
- `FS-03 - FS-02` 예측 차이의 평균은 `+0.171137`, 표준편차는 `3.760398`, 최소는 `-40.411413`, 최대는 `+51.342936`이다.

해석:

- 제출 파일이 잘못 올라간 문제보다는 Public 30% 기준에서 이번 피처 변경의 효과가 거의 없었다고 보는 것이 타당하다.
- local OOF에서의 작은 개선폭 `0.035247`은 Public의 난이도/샘플링 차이를 이길 만큼 강한 신호가 아니었다.
- queue ratio 피처는 버릴 근거까지는 없지만, 단독으로 점수를 낮추는 핵심 개선은 아니었다.

결정:

- `FS-03`는 유지 후보로 두되, 다음 제출 후보는 단순 피처 추가가 아니라 objective/loss와 tail 예측 방식에서 찾아야 한다.
- 다음 우선순위는 `EXP-004 objective comparison`이다.

## 다음 실험 후보

1. `EXP-004 objective comparison`
   - 같은 `FS-03` 피처에서 `regression`, `regression_l1`, `huber`, 필요 시 `quantile alpha=0.5`를 비교한다.
   - 목적: MAE 평가식에 더 맞는 loss가 tail 과소예측을 완화하는지 확인한다.

2. `EXP-005 missing indicator`
   - 결측이 많은 운영 피처에 indicator를 추가한다.
   - 목적: 결측 자체가 운영 상태 신호인지 확인한다.

3. `EXP-006 tail calibration`
   - OOF 기준으로 고위험 구간의 residual을 보고 보정한다.
   - 목적: Public 점수만 보고 전체 scale을 올리는 과적합을 피하면서 tail 과소예측만 점검한다.
