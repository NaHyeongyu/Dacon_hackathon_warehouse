# 30분 후 출고 처리량/지연에 영향을 줄 수 있는 변수 정리

## 전제

대회 타깃은 실제 생산량이나 출고 건수가 아니라 `avg_delay_minutes_next_30m`이다.

따라서 여기서 말하는 "30분 후 생산량"은 직접 관측된 미래 처리량이 아니라, 현재 스냅샷에서 추론할 수 있는 향후 30분 출고 처리 능력과 지연 요인을 의미한다.

모든 변수는 실제 CSV에 존재하는 컬럼만 기준으로 정리한다.

## 큰 구조

향후 30분 지연은 아래 구조로 볼 수 있다.

```text
향후 지연 = 수요 압력 - 유효 처리 능력 + 병목/장애 + 이동/레이아웃 비효율
```

즉, 중요한 변수는 네 종류다.

1. 앞으로 처리해야 할 일이 얼마나 많은가
2. 현재 처리할 수 있는 능력이 얼마나 되는가
3. 어디에서 병목이 발생하고 있는가
4. 창고 구조상 같은 일을 처리하는 데 얼마나 오래 걸리는가

## 1순위 변수군

### 1. 수요 압력

향후 30분 동안 처리해야 할 작업량을 직접적으로 밀어 올릴 수 있는 변수다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `order_inflow_15m` | 최근 15분 주문 유입량 | 높을수록 지연 증가 가능 |
| `unique_sku_15m` | SKU 다양성 | 높을수록 피킹 복잡도 증가 |
| `avg_items_per_order` | 주문당 평균 품목 수 | 높을수록 작업량 증가 |
| `urgent_order_ratio` | 긴급 주문 비율 | 높을수록 작업 재배치/우선순위 혼잡 가능 |
| `heavy_item_ratio` | 중량품 비율 | 높을수록 이동/취급 시간 증가 |
| `cold_chain_ratio` | 콜드체인 비율 | 높을수록 제약 있는 작업 증가 |
| `bulk_order_ratio` | 대량 주문 비율 | 높을수록 한 주문 처리 시간이 증가 가능 |
| `return_order_ratio` | 반품 주문 비율 | 높을수록 예외 처리 증가 가능 |
| `order_wave_count` | 주문 wave 수 | 높을수록 특정 시간대 부하 증가 가능 |
| `pick_list_length_avg` | 평균 피킹 리스트 길이 | 높을수록 피킹 작업량 증가 |
| `prev_shift_volume` | 이전 shift 물량 | 높을수록 누적 부하/잔여 작업 가능 |

우선순위:

- `order_inflow_15m`
- `pick_list_length_avg`
- `avg_items_per_order`
- `urgent_order_ratio`
- `order_wave_count`
- `prev_shift_volume`

### 2. 로봇 가용 능력

AMR 기반 창고라면 실제 처리량을 좌우하는 핵심 변수군이다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `robot_active` | 작업 중 로봇 수 | 높을수록 처리 능력 증가 가능 |
| `robot_idle` | 대기 중 로봇 수 | 너무 높으면 수요 부족 또는 배정 비효율 가능 |
| `robot_charging` | 충전 중 로봇 수 | 높을수록 당장 가용 로봇 감소 |
| `robot_utilization` | 로봇 사용률 | 적정 수준은 좋지만 과도하면 병목 가능 |
| `robot_total` | 레이아웃별 총 로봇 수 | 높을수록 잠재 처리 능력 증가 |
| `avg_idle_duration_min` | 평균 idle 시간 | 높을수록 배정 비효율 가능 |
| `task_reassign_15m` | 최근 작업 재배정 수 | 높을수록 운영 불안정 가능 |
| `agv_task_success_rate` | AGV 작업 성공률 | 높을수록 지연 감소 가능 |
| `robot_calibration_score` | 로봇 보정 점수 | 높을수록 이동/작업 안정성 증가 |

우선순위:

- `robot_active`
- `robot_utilization`
- `robot_charging`
- `robot_total`
- `task_reassign_15m`
- `agv_task_success_rate`

### 3. 배터리와 충전 병목

현재 잘 움직이는 로봇 수보다 향후 30분에는 배터리와 충전 상태가 더 중요할 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `battery_mean` | 평균 배터리 | 낮을수록 향후 가용성 하락 |
| `battery_std` | 배터리 편차 | 높으면 일부 로봇 저전력 가능 |
| `low_battery_ratio` | 저배터리 로봇 비율 | 높을수록 지연 증가 가능 |
| `charge_queue_length` | 충전 대기열 | 높을수록 충전 병목 |
| `avg_charge_wait` | 평균 충전 대기 시간 | 높을수록 로봇 회전율 하락 |
| `charger_count` | 충전기 수 | 많을수록 충전 병목 완화 가능 |
| `charge_efficiency_pct` | 충전 효율 | 높을수록 가용성 회복 빠름 |
| `battery_cycle_count_avg` | 평균 배터리 사이클 | 높을수록 배터리 성능 저하 가능 |

우선순위:

- `low_battery_ratio`
- `battery_mean`
- `charge_queue_length`
- `avg_charge_wait`
- `charger_count`
- `charge_efficiency_pct`

### 4. 혼잡과 이동 효율

로봇이 있어도 경로가 막히면 처리량은 줄어든다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `congestion_score` | 창고 혼잡도 | 높을수록 지연 증가 가능 |
| `max_zone_density` | 최대 구역 밀도 | 높을수록 특정 구역 병목 가능 |
| `blocked_path_15m` | 최근 경로 차단 수 | 높을수록 이동 지연 |
| `near_collision_15m` | 근접 충돌 이벤트 | 높을수록 속도 저하/재경로 증가 |
| `aisle_traffic_score` | 통로 트래픽 점수 | 높을수록 혼잡 가능 |
| `intersection_wait_time_avg` | 교차로 평균 대기 시간 | 높을수록 이동 지연 |
| `avg_trip_distance` | 평균 이동 거리 | 높을수록 처리 시간 증가 |
| `path_optimization_score` | 경로 최적화 점수 | 높을수록 지연 감소 가능 |

우선순위:

- `congestion_score`
- `blocked_path_15m`
- `intersection_wait_time_avg`
- `avg_trip_distance`
- `path_optimization_score`
- `max_zone_density`

### 5. 패킹/스테이징/도크 병목

출고 지연은 피킹보다 후단 공정에서 발생할 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `pack_utilization` | 패킹 공정 사용률 | 높을수록 패킹 병목 가능 |
| `pack_station_count` | 패킹 스테이션 수 | 많을수록 병목 완화 가능 |
| `label_print_queue` | 라벨 출력 대기열 | 높을수록 후단 지연 가능 |
| `staging_area_util` | 스테이징 구역 사용률 | 높을수록 출고 전 대기 증가 |
| `loading_dock_util` | 도크 사용률 | 높을수록 상차 병목 가능 |
| `outbound_truck_wait_min` | 출고 트럭 대기 시간 | 높을수록 도크 병목 가능 |
| `conveyor_speed_mps` | 컨베이어 속도 | 높을수록 처리 능력 증가 가능 |
| `pallet_wrap_time_min` | 팔레트 랩핑 시간 | 높을수록 후단 처리 시간 증가 |
| `express_lane_util` | 익스프레스 레인 사용률 | 높을수록 긴급 물량 병목 가능 |
| `cross_dock_ratio` | 크로스도킹 비율 | 구조에 따라 지연 완화 또는 병목 가능 |

우선순위:

- `pack_utilization`
- `loading_dock_util`
- `staging_area_util`
- `label_print_queue`
- `outbound_truck_wait_min`
- `pack_station_count`

### 6. 장애, 품질, 예외 처리

작업 중단이나 재작업은 향후 30분 지연에 직접적일 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `fault_count_15m` | 최근 장애 수 | 높을수록 지연 증가 가능 |
| `avg_recovery_time` | 평균 복구 시간 | 높을수록 장애 영향 장기화 |
| `manual_override_ratio` | 수동 개입 비율 | 높을수록 자동화 흐름 불안정 |
| `maintenance_schedule_score` | 정비 스케줄 점수 | 높을수록 안정성 증가 가능 |
| `fleet_age_months_avg` | 로봇 평균 연식 | 높을수록 장애 가능성 증가 |
| `robot_firmware_update_days` | 펌웨어 업데이트 경과일 | 길수록 안정성 저하 가능 |
| `quality_check_rate` | 품질 검사 비율 | 높을수록 처리 시간 증가 가능 |
| `sort_accuracy_pct` | 분류 정확도 | 높을수록 재작업 감소 |
| `barcode_read_success_rate` | 바코드 성공률 | 높을수록 스캔 지연 감소 |

우선순위:

- `fault_count_15m`
- `avg_recovery_time`
- `manual_override_ratio`
- `sort_accuracy_pct`
- `barcode_read_success_rate`
- `maintenance_schedule_score`

## 2순위 변수군

### 7. 인력과 장비 보조 능력

완전 자동화가 아니므로 사람과 보조 장비도 병목을 완화하거나 악화시킬 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `staff_on_floor` | 현장 인력 수 | 많을수록 예외 처리/패킹 보조 가능 |
| `worker_avg_tenure_months` | 평균 근속 월수 | 높을수록 숙련도 증가 가능 |
| `forklift_active_count` | 활성 지게차 수 | 높을수록 중량/팔레트 작업 처리 능력 증가 |
| `safety_score_monthly` | 월간 안전 점수 | 높을수록 운영 안정성 증가 가능 |
| `shift_handover_delay_min` | 교대 인수인계 지연 | 높을수록 처리 지연 가능 |

우선순위:

- `staff_on_floor`
- `forklift_active_count`
- `shift_handover_delay_min`
- `worker_avg_tenure_months`

### 8. 시스템/IT 인프라

WMS, 네트워크, 스캐너 지연은 자동화 흐름 전체를 느리게 만들 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `wms_response_time_ms` | WMS 응답 시간 | 높을수록 작업 지시 지연 |
| `network_latency_ms` | 네트워크 지연 | 높을수록 로봇/스캐너 통신 지연 |
| `wifi_signal_db` | Wi-Fi 신호 | 약할수록 통신 문제 가능 |
| `scanner_error_rate` | 스캐너 오류율 | 높을수록 재스캔/예외 증가 |
| `ups_battery_pct` | UPS 배터리 | 낮을수록 시스템 안정성 위험 |

우선순위:

- `wms_response_time_ms`
- `network_latency_ms`
- `scanner_error_rate`
- `barcode_read_success_rate`
- `wifi_signal_db`

### 9. 재고/보관 밀도

피킹 경로와 접근성에 영향을 준다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `inventory_turnover_rate` | 재고 회전율 | 높으면 물류 흐름 활발 |
| `storage_density_pct` | 보관 밀도 | 높을수록 접근/이동 병목 가능 |
| `vertical_utilization` | 수직 공간 활용도 | 높을수록 피킹 난이도 증가 가능 |
| `racking_height_avg_m` | 평균 랙 높이 | 높을수록 피킹 시간 증가 가능 |
| `avg_package_weight_kg` | 평균 패키지 무게 | 높을수록 처리 시간 증가 가능 |
| `packaging_material_cost` | 포장재 비용 | 상품/포장 복잡도의 간접 신호 가능 |

우선순위:

- `storage_density_pct`
- `vertical_utilization`
- `avg_package_weight_kg`
- `inventory_turnover_rate`

### 10. 시간과 계획 품질

시점과 계획 정확도는 수요 패턴과 운영 준비도를 설명할 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `day_of_week` | 요일 | 요일별 주문/인력 패턴 가능 |
| `shift_hour` | shift 내 시간 | 피크 시간대/교대 전후 패턴 가능 |
| `daily_forecast_accuracy` | 일일 예측 정확도 | 높을수록 인력/로봇 배치가 적절할 가능성 |
| `kpi_otd_pct` | 정시 배송 KPI | 높을수록 전반 운영 안정성 가능 |
| `backorder_ratio` | 백오더 비율 | 높을수록 누적 지연/재고 문제 가능 |

우선순위:

- `shift_hour`
- `day_of_week`
- `daily_forecast_accuracy`
- `backorder_ratio`
- `kpi_otd_pct`

## 레이아웃 변수

test에는 train에서 못 본 `layout_id`가 있으므로, `layout_id` 자체보다 구조 변수를 보는 것이 중요하다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `layout_type` | 레이아웃 유형 | 유형별 이동/병목 패턴 차이 |
| `aisle_width_avg` | 평균 통로 폭 | 넓을수록 혼잡 완화 가능 |
| `intersection_count` | 교차로 수 | 많을수록 대기/충돌 가능 |
| `one_way_ratio` | 일방통행 비율 | 높으면 흐름 안정 또는 우회 증가 가능 |
| `layout_compactness` | 레이아웃 조밀도 | 너무 높으면 혼잡, 낮으면 이동거리 증가 가능 |
| `zone_dispersion` | 구역 분산도 | 높을수록 이동거리 증가 가능 |
| `floor_area_sqm` | 창고 면적 | 크면 이동거리 증가, 수용력 증가 가능 |
| `ceiling_height_m` | 천장 높이 | 보관 방식/수직 활용과 관련 가능 |
| `building_age_years` | 건물 연식 | 인프라 노후 신호 가능 |
| `fire_sprinkler_count` | 스프링클러 수 | 면적/시설 규모의 간접 신호 가능 |
| `emergency_exit_count` | 비상구 수 | 면적/시설 규모의 간접 신호 가능 |

우선순위:

- `layout_type`
- `aisle_width_avg`
- `intersection_count`
- `pack_station_count`
- `charger_count`
- `robot_total`
- `layout_compactness`
- `zone_dispersion`

## 환경 변수

환경 변수는 직접 영향이 약할 수 있지만, 냉장/중량/작업 안정성과 상호작용할 수 있다.

| 변수 | 의미 | 예상 영향 |
| --- | --- | --- |
| `warehouse_temp_avg` | 창고 평균 온도 | 극단값이면 작업/냉장 이슈 가능 |
| `humidity_pct` | 습도 | 상품/설비 영향 가능 |
| `external_temp_c` | 외부 온도 | 도크/냉장 부하 영향 가능 |
| `wind_speed_kmh` | 풍속 | 출입/트럭 운영 영향 가능 |
| `precipitation_mm` | 강수량 | 입출고 도크 영향 가능 |
| `lighting_level_lux` | 조도 | 작업 안정성 영향 가능 |
| `lighting_zone_variance` | 구역별 조도 편차 | 스캔/안전 영향 가능 |
| `ambient_noise_db` | 소음 | 작업 환경 신호 가능 |
| `floor_vibration_idx` | 바닥 진동 | 장비 안정성 신호 가능 |
| `air_quality_idx` | 공기질 | 작업 환경 신호 가능 |
| `co2_level_ppm` | CO2 농도 | 작업 환경 신호 가능 |
| `hvac_power_kw` | HVAC 전력 | 온도/냉장 부하 신호 가능 |
| `cold_storage_temp_c` | 냉장 구역 온도 | 콜드체인 작업 영향 가능 |
| `zone_temp_variance` | 구역 온도 편차 | 온도 제어 불균형 신호 가능 |

우선순위:

- `cold_storage_temp_c`
- `warehouse_temp_avg`
- `external_temp_c`
- `precipitation_mm`
- `zone_temp_variance`
- `hvac_power_kw`

## 1차 집중 변수 후보

초기 EDA와 검증에서 가장 먼저 볼 변수 후보는 아래다.

```text
order_inflow_15m
pick_list_length_avg
avg_items_per_order
urgent_order_ratio
robot_active
robot_charging
robot_utilization
low_battery_ratio
battery_mean
charge_queue_length
avg_charge_wait
congestion_score
blocked_path_15m
intersection_wait_time_avg
pack_utilization
loading_dock_util
staging_area_util
label_print_queue
outbound_truck_wait_min
fault_count_15m
avg_recovery_time
manual_override_ratio
staff_on_floor
shift_hour
layout_type
aisle_width_avg
intersection_count
pack_station_count
charger_count
robot_total
layout_compactness
zone_dispersion
```

## 파생 변수 후보

코드 작업 전 논의용 후보만 정리한다.

| 후보 | 구성 | 이유 |
| --- | --- | --- |
| 로봇 총가용률 | `robot_active / robot_total` | 레이아웃 규모 대비 실제 작업 로봇 비율 |
| 충전 압박 | `charge_queue_length / charger_count` | 충전기 수 대비 대기열 |
| 주문 대비 로봇 | `order_inflow_15m / robot_active` | 로봇 1대당 주문 압력 |
| 패킹 압박 | `order_inflow_15m / pack_station_count` | 패킹 스테이션당 주문 압력 |
| 도크 압박 | `order_inflow_15m * loading_dock_util` | 주문량과 도크 혼잡의 상호작용 |
| 이동 압박 | `avg_trip_distance * congestion_score` | 거리와 혼잡의 결합 |
| 저전력 작업 위험 | `low_battery_ratio * robot_utilization` | 바쁜데 배터리가 부족한 상황 |
| 긴급 혼잡 위험 | `urgent_order_ratio * congestion_score` | 긴급 주문과 혼잡의 결합 |
| 후단 병목 | `pack_utilization + loading_dock_util + staging_area_util` | 패킹/스테이징/도크 병목의 통합 신호 |

## 다음 확인 질문

1. 우리는 "생산량"을 향후 30분 출고 처리 능력의 의미로 계속 볼 것인가, 아니면 별도의 처리량 예측 보조 타깃을 생각할 것인가?
2. 1차 EDA는 위 1차 집중 변수 후보만 먼저 볼 것인가, 전체 변수를 동시에 볼 것인가?
3. 파생 변수는 운영 논리에 맞는 것부터 소수만 실험할 것인가, 모델에 맡길 것인가?
