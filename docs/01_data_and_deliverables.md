# 데이터 구성과 결과물 정의

## 로컬 데이터 확인 결과

| 파일 | 행 수 | 컬럼 수 | 역할 |
| --- | ---: | ---: | --- |
| `train.csv` | 250,000 | 94 | 학습 데이터 |
| `test.csv` | 50,000 | 93 | 평가 데이터 |
| `layout_info.csv` | 300 | 15 | 창고 레이아웃 보조 정보 |
| `sample_submission.csv` | 50,000 | 2 | 제출 양식 |

`train.csv`와 `test.csv`의 운영 피처는 90개로 일치한다.

`train.csv`에는 타깃 컬럼 `avg_delay_minutes_next_30m`이 있고, `test.csv`에는 없다.

## 기본 키와 타깃

### 식별 컬럼

- `ID`: 행 단위 고유 ID
- `layout_id`: 창고 레이아웃 ID
- `scenario_id`: 독립 시뮬레이션 시나리오 ID

### 타깃

- `avg_delay_minutes_next_30m`
- 현재 시점 기준 향후 30분간 출고되는 주문들의 평균 지연 시간
- 단위: 분
- 평가 지표: MAE

## 시나리오 구조

데이터는 시나리오 단위로 생성되어 있다.

확인 결과:

- train: 10,000개 `scenario_id`
- test: 2,000개 `scenario_id`
- 각 시나리오는 정확히 25개 행
- train/test 간 `scenario_id` 겹침 없음

해석:

- 하나의 시나리오는 특정 창고 레이아웃과 운영 조건에서 진행된 독립적인 창고 운영 시뮬레이션이다.
- 각 행은 그 시나리오 안의 특정 시점 스냅샷이다.
- 공고 기준으로 약 6시간 동안 15분 간격의 상태가 들어 있다.
- 예측은 시나리오 전체 1개 값이 아니라, 각 시점 행마다 1개 값이다.

예시:

```text
SC_07598 / WH_136
├── snapshot 01 -> next 30m delay
├── snapshot 02 -> next 30m delay
├── ...
└── snapshot 25 -> next 30m delay
```

## 레이아웃 구조

`layout_info.csv`는 `layout_id` 기준으로 merge할 수 있다.

확인 결과:

- 전체 레이아웃: 300개
- train에 등장하는 레이아웃: 250개
- test에 등장하는 레이아웃: 100개
- train/test 공통 레이아웃: 50개
- test에만 등장하는 레이아웃: 50개
- `layout_info.csv`는 train/test의 모든 레이아웃을 포함한다.

중요한 의미:

- test에는 train에서 한 번도 본 적 없는 레이아웃이 50개 있다.
- 따라서 `layout_id` 자체를 외우는 방식은 위험하다.
- 레이아웃의 구조적 수치 피처를 잘 활용해야 unseen layout 일반화에 도움이 될 수 있다.

`layout_type` 분포:

- `grid`: 106개
- `hybrid`: 98개
- `narrow`: 50개
- `hub_spoke`: 46개

## 결측치

확인 결과:

- `train.csv`: 결측 셀 2,553,807개
- `test.csv`: 결측 셀 512,031개
- `layout_info.csv`: 결측 없음
- `sample_submission.csv`: 결측 없음

중요한 의미:

- 결측 처리는 모델링 전 반드시 설계해야 한다.
- LightGBM/CatBoost/XGBoost는 결측을 직접 처리할 수 있지만, 결측 여부 자체가 신호일 수 있으므로 missing indicator 실험도 후보가 된다.

## 타깃 분포

train 타깃 `avg_delay_minutes_next_30m` 확인 결과:

- mean: 18.962296
- min: 0.000000
- median: 9.032674
- 75%: 25.791857
- 90%: 45.243662
- 99%: 120.854653
- max: 715.858119

중요한 의미:

- 오른쪽 꼬리가 긴 분포다.
- MAE 평가에서는 극단값을 완전히 맞히는 것보다 전체 구간의 절대오차를 안정적으로 줄이는 것이 중요하다.
- 다만 큰 지연 구간을 지나치게 낮게 예측하면 MAE 손실이 커질 수 있으므로, 고지연 구간을 구분하는 피처가 중요하다.

## 운영 피처 묶음

컬럼명 기준으로 보면 운영 피처는 대략 아래 그룹으로 나눌 수 있다.

### 주문/상품

- `order_inflow_15m`
- `unique_sku_15m`
- `avg_items_per_order`
- `urgent_order_ratio`
- `heavy_item_ratio`
- `cold_chain_ratio`
- `sku_concentration`
- `return_order_ratio`
- `bulk_order_ratio`

### 로봇/배터리/충전

- `robot_active`
- `robot_idle`
- `robot_charging`
- `robot_utilization`
- `avg_trip_distance`
- `task_reassign_15m`
- `battery_mean`
- `battery_std`
- `low_battery_ratio`
- `charge_queue_length`
- `avg_charge_wait`
- `charge_efficiency_pct`
- `battery_cycle_count_avg`
- `agv_task_success_rate`
- `robot_calibration_score`

### 혼잡/장애/안전

- `congestion_score`
- `max_zone_density`
- `blocked_path_15m`
- `near_collision_15m`
- `fault_count_15m`
- `avg_recovery_time`
- `manual_override_ratio`
- `safety_score_monthly`
- `aisle_traffic_score`
- `intersection_wait_time_avg`

### 패킹/출고/도크

- `pack_utilization`
- `label_print_queue`
- `loading_dock_util`
- `conveyor_speed_mps`
- `staging_area_util`
- `pallet_wrap_time_min`
- `outbound_truck_wait_min`
- `quality_check_rate`
- `kpi_otd_pct`
- `backorder_ratio`
- `shift_handover_delay_min`
- `sort_accuracy_pct`

### 환경/인프라

- `warehouse_temp_avg`
- `humidity_pct`
- `external_temp_c`
- `wind_speed_kmh`
- `precipitation_mm`
- `lighting_level_lux`
- `ambient_noise_db`
- `floor_vibration_idx`
- `air_quality_idx`
- `co2_level_ppm`
- `hvac_power_kw`
- `wms_response_time_ms`
- `scanner_error_rate`
- `wifi_signal_db`
- `network_latency_ms`

### 시간/인력/수요 계획

- `day_of_week`
- `shift_hour`
- `staff_on_floor`
- `worker_avg_tenure_months`
- `prev_shift_volume`
- `daily_forecast_accuracy`
- `order_wave_count`
- `pick_list_length_avg`

## 우리가 만들어야 하는 결과물

### 1차 결과물: 제출 파일

최종 제출 파일은 `sample_submission.csv`와 같은 구조여야 한다.

```text
ID,avg_delay_minutes_next_30m
TEST_000000,prediction
TEST_000001,prediction
...
```

조건:

- 행 수: 50,000
- `ID`: test의 ID 그대로 유지
- `avg_delay_minutes_next_30m`: 예측값
- CSV 인코딩: UTF-8
- index 저장 금지

### 2차 평가 대비 결과물

상위권 진입 시 코드와 자료 제출이 필요하므로 처음부터 아래를 준비한다.

- 재현 가능한 학습 코드
- 추론 및 제출 생성 코드
- 환경 정보와 라이브러리 버전
- 실험 로그
- 검증 방식 설명
- 피처 엔지니어링 설명
- 최종 모델/앙상블 설명
- PDF 발표 자료

## 대표 시나리오 가설

아래는 모델이 잡아야 할 가능성이 높은 운영 상황이다.

### 시나리오 A: 주문 폭주와 긴급 주문 증가

상황:

- `order_inflow_15m` 증가
- `urgent_order_ratio` 증가
- `pick_list_length_avg` 증가
- `pack_utilization` 상승

예상:

- 피킹과 패킹 대기열이 늘어나 향후 30분 지연이 커질 수 있다.

### 시나리오 B: 로봇 배터리 부족과 충전 병목

상황:

- `battery_mean` 하락
- `low_battery_ratio` 상승
- `robot_charging` 증가
- `charge_queue_length` 증가
- `avg_charge_wait` 증가

예상:

- 가용 로봇 수가 줄고 작업 재배정이 늘어 지연이 커질 수 있다.

### 시나리오 C: 통로 혼잡과 경로 차단

상황:

- `congestion_score` 상승
- `max_zone_density` 상승
- `blocked_path_15m` 증가
- `intersection_wait_time_avg` 증가
- `near_collision_15m` 증가

예상:

- 로봇 이동 시간이 늘고 작업 완료율이 낮아져 지연이 증가할 수 있다.

### 시나리오 D: 패킹/도크 병목

상황:

- `pack_utilization` 상승
- `label_print_queue` 증가
- `loading_dock_util` 상승
- `outbound_truck_wait_min` 증가
- `staging_area_util` 상승

예상:

- 피킹은 끝났지만 포장/상차 단계에서 출고 지연이 발생할 수 있다.

### 시나리오 E: 레이아웃 구조로 인한 병목

상황:

- 좁은 통로
- 교차로 수 많음
- 충전기 수 부족
- compactness 또는 zone dispersion이 극단적
- robot_total 대비 처리량 과다

예상:

- 동일한 주문량이라도 레이아웃 구조에 따라 혼잡과 이동 지연이 다르게 나타날 수 있다.

## 다음 논의 포인트

1. 검증 기준을 `scenario_id` 중심으로 둘지, `layout_id` 일반화까지 같이 볼지 결정한다.
2. 결측치를 모델에 그대로 맡길지, missing indicator를 추가할지 논의한다.
3. 타깃의 긴 꼬리를 어떻게 다룰지 논의한다.
4. 첫 baseline은 단순하고 재현 가능한 구조로 제한한다.
