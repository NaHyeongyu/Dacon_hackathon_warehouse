# Public Score Review and Next Plan

## 제출 결과

제출 파일:

- `submission.csv`
- `outputs/submissions/submission_exp001_fs02_lgbm.csv`

모델:

- `EXP-001`
- `FS-02 operation + layout structure`
- `LGBMRegressor`
- 5-fold `scenario_group_kfold` ensemble

점수:

| metric | value |
| --- | ---: |
| Local OOF MAE | 9.852182 |
| Public MAE | 11.676860 |
| gap | +1.824678 |

Public이 local보다 약 1.82 MAE 나쁘다.

## 1차 해석

현재 local validation은 방향성은 맞지만 Public test 난이도를 충분히 재현하지 못했다.

가장 가능성 높은 이유:

1. test/Public 분포가 train의 평균적 scenario보다 어렵다.
2. test에는 주문 유입, 충전 병목, 경로 차단, 장애, 저배터리, 혼잡 지표가 train보다 높다.
3. 현재 모델은 고지연 구간의 tail을 충분히 크게 예측하지 못할 수 있다.
4. layout holdout fold 변동성이 컸기 때문에 Public subset에 어려운 layout/scenario가 더 많이 포함됐을 수 있다.

## 이미 확인한 분포 이동

test에서 train보다 높은 주요 변수:

| column | train mean | test mean | ratio |
| --- | ---: | ---: | ---: |
| `charge_queue_length` | 2.6330 | 4.0260 | 1.5291 |
| `robot_charging` | 6.1287 | 9.2472 | 1.5088 |
| `avg_charge_wait` | 2.4176 | 3.5567 | 1.4712 |
| `blocked_path_15m` | 0.4630 | 0.6632 | 1.4323 |
| `order_inflow_15m` | 94.5857 | 131.6763 | 1.3921 |
| `fault_count_15m` | 0.3366 | 0.4670 | 1.3875 |
| `low_battery_ratio` | 0.1362 | 0.1867 | 1.3710 |
| `congestion_score` | 9.9860 | 12.6969 | 1.2715 |

모두 지연 증가와 관련이 큰 변수다.

## 현재 모델의 의심 지점

### 1. 고지연 tail 과소 예측 가능성

train target:

```text
99% = 120.854721
max = 715.858119
```

submission prediction:

```text
99% = 68.887225
max = 122.268369
```

현재 예측은 고지연 tail을 많이 눌러서 예측한다.

MAE에서는 극단값 전체를 맞힐 필요는 없지만, Public에 고지연 구간이 많이 있으면 손해가 커질 수 있다.

### 2. objective와 clipping

현재 모델은 `objective=regression`이다.

MAE 대회이므로 아래 비교가 필요하다.

- `regression`
- `regression_l1`
- `huber`
- `quantile`, alpha 후보

### 3. 분포 이동에 대응하는 비율 피처 부족

현재 모델은 원본 변수와 layout 구조 피처만 쓴다.

대기열 관점에서는 절대값보다 아래 비율이 중요할 수 있다.

- 주문량 / 로봇 수
- 주문량 / 패킹 스테이션 수
- 충전 대기 / 충전기 수
- 충전 중 로봇 / 전체 로봇 수
- 혼잡도 * 이동거리
- 저배터리 비율 * 로봇 사용률

## 다음 작업 우선순위

### EXP-002: prediction calibration check

목적:

- Public 점수 악화가 전체적인 스케일 문제인지, tail 문제인지 판단한다.

실험:

- 기존 OOF 예측에 대해 간단한 post-processing을 비교한다.
- 예: `pred * scale`, `pred + bias`, 상위 분위수만 확대, clipping upper/lower.

주의:

- Public 점수 하나에 과적합하면 안 된다.
- OOF MAE가 크게 나빠지는 보정은 보류한다.

### EXP-003: queue ratio features

목적:

- test에서 증가한 수요/병목 지표를 더 잘 반영한다.

우선 추가 후보:

- `orders_per_active_robot = order_inflow_15m / robot_active`
- `orders_per_total_robot = order_inflow_15m / robot_total`
- `orders_per_pack_station = order_inflow_15m / pack_station_count`
- `charge_queue_per_charger = charge_queue_length / charger_count`
- `charging_robot_ratio = robot_charging / robot_total`
- `active_robot_ratio = robot_active / robot_total`
- `congestion_trip = congestion_score * avg_trip_distance`
- `battery_pressure = low_battery_ratio * robot_utilization`
- `dock_pressure = order_inflow_15m * loading_dock_util`
- `pack_pressure = order_inflow_15m * pack_utilization`

채택 기준:

- `scenario_group_kfold` 개선
- `layout_group_holdout` 유지 또는 개선
- test prediction tail이 비정상적으로 폭주하지 않음

### EXP-004: objective comparison

목적:

- MAE에 더 맞는 objective가 Public gap을 줄이는지 확인한다.

비교:

- `regression`
- `regression_l1`
- `huber`

채택 기준:

- local scenario_group_kfold 개선
- prediction distribution sanity check 통과

### EXP-005: missing indicator

목적:

- 결측 자체가 운영 상태의 신호인지 확인한다.

방식:

- 핵심 변수 또는 전체 변수의 missing indicator 추가
- 결측률 train/test 차이 확인

## 추천 진행 순서

가장 먼저 `EXP-003 queue ratio features`를 한다.

이유:

- Public gap의 원인이 test의 수요/병목 분포 이동일 가능성이 크다.
- 비율 피처는 수학적 대기열 관점과도 맞다.
- 구현 범위가 작고 해석 가능하다.

다음으로 `EXP-004 objective comparison`을 한다.

이유:

- 현재 objective가 MAE와 완전히 일치하지 않는다.
- 하지만 `regression_l1`은 느릴 수 있으므로 feature set이 정리된 뒤 비교하는 편이 낫다.

## 제출 전략

남은 제출 횟수를 아끼려면 바로 추가 제출하지 않는다.

다음 제출 조건:

```text
scenario_group_kfold가 개선되고
layout_group_holdout이 크게 무너지지 않고
prediction distribution sanity check가 통과하면 제출
```

Public 11.676860은 기준점으로 기록한다.
