# 수학적 접근 초안

## 문제를 수식으로 정의

데이터의 한 행을 아래처럼 본다.

```text
s = scenario_id
t = scenario 안의 시점, 1..25
l = layout_id
x_{s,t} = 현재 시점 운영 피처 90개
z_l = layout_info의 레이아웃 피처
y_{s,t} = avg_delay_minutes_next_30m
```

우리가 찾는 것은 함수 `f`다.

```text
yhat_{s,t} = f(x_{s,t}, z_l)
```

평가 지표는 MAE다.

```text
R(f) = E[ |Y - f(X, Z)| ]
```

실제 목표는 test 분포에서의 `R(f)`를 최소화하는 것이다.

## MAE에서의 최적 예측값

MSE에서는 최적 예측값이 조건부 평균이다.

```text
f*(x) = E[Y | X=x]
```

하지만 MAE에서는 최적 예측값이 조건부 중앙값이다.

```text
f*(x) = median(Y | X=x)
```

의미:

- 평균 지연 시간이 긴 꼬리를 가지므로 평균을 맞히는 모델이 항상 MAE에 최적인 것은 아니다.
- 극단적으로 큰 지연값 몇 개보다, 대부분의 샘플에서 절대오차를 줄이는 쪽이 중요하다.
- LightGBM/XGBoost/CatBoost를 쓰더라도 평가 기준은 "조건부 중앙값에 가까운 예측"이라는 점을 기억해야 한다.

## 생산량이 아니라 지연을 예측한다

제공 데이터에는 미래 실제 처리량이 없다.

따라서 직접적으로 아래 값을 알 수 없다.

```text
orders_shipped_next_30m
items_processed_next_30m
throughput_next_30m
```

대신 현재 상태 변수로 숨은 병목을 추정한다.

```text
현재 수요 압력
현재 처리 능력
현재 대기열/혼잡
현재 장애/복구 상태
현재 레이아웃 구조
        ↓
향후 30분 평균 지연
```

## 대기열 관점

창고 운영을 단순화하면 여러 공정이 연결된 대기열로 볼 수 있다.

```text
주문 유입 -> 피킹/이동 -> 패킹 -> 스테이징 -> 도크/출고
```

각 공정에는 수요율과 처리율이 있다.

```text
lambda = 단위 시간당 들어오는 작업량
mu = 단위 시간당 처리 가능한 작업량
rho = lambda / mu
```

일반적인 대기열에서는 `rho`가 1에 가까워질수록 대기시간이 비선형적으로 커진다.

예를 들어 단순 M/M/1 형태에서는 대기시간이 대략 아래처럼 폭증한다.

```text
Wq ∝ rho / (mu - lambda)
```

정확한 창고 공식으로 쓰려는 것이 아니라, 중요한 직관은 이것이다.

- 주문량이 조금 늘어도 처리 여유가 충분하면 지연은 크게 늘지 않을 수 있다.
- 이미 포화 상태라면 주문량이 조금만 늘어도 지연은 급격히 커질 수 있다.
- 그래서 단순 선형 모델보다 비선형 모델이나 비율/상호작용 피처가 유리할 가능성이 높다.

## 변수군을 수학적으로 해석하기

### 수요율 lambda 후보

```text
order_inflow_15m
avg_items_per_order
unique_sku_15m
urgent_order_ratio
heavy_item_ratio
cold_chain_ratio
bulk_order_ratio
order_wave_count
pick_list_length_avg
prev_shift_volume
```

가능한 해석:

```text
effective_demand
≈ order_inflow_15m
  * avg_items_per_order
  * complexity_factor
```

`complexity_factor`에는 SKU 다양성, 긴급 주문, 중량품, 콜드체인, 대량 주문 비율이 들어갈 수 있다.

### 처리율 mu 후보

```text
robot_active
robot_total
robot_utilization
agv_task_success_rate
staff_on_floor
forklift_active_count
pack_station_count
charger_count
conveyor_speed_mps
```

가능한 해석:

```text
robot_capacity
≈ robot_active * agv_task_success_rate / avg_trip_distance
```

```text
pack_capacity
≈ pack_station_count * pack_station_efficiency
```

실제 처리율은 한 공정만으로 결정되지 않고, 가장 약한 공정에 의해 제한된다.

```text
system_capacity ≈ min(pick_capacity, robot_capacity, pack_capacity, dock_capacity)
```

### 병목과 대기열 후보

```text
charge_queue_length
avg_charge_wait
congestion_score
blocked_path_15m
intersection_wait_time_avg
pack_utilization
label_print_queue
staging_area_util
loading_dock_util
outbound_truck_wait_min
```

이 변수들은 이미 관측된 병목 상태에 가깝다.

따라서 예측력은 강할 가능성이 높지만, 너무 현재 상태에만 의존하면 시나리오 일반화에서 약할 수 있으므로 검증이 필요하다.

## 가장 중요한 파생 비율 후보

수학적으로는 "절대량"보다 "수요 / 처리능력" 비율이 중요할 수 있다.

| 후보 | 의미 |
| --- | --- |
| `order_inflow_15m / robot_active` | 로봇 1대당 주문 압력 |
| `order_inflow_15m / robot_total` | 전체 로봇 규모 대비 주문 압력 |
| `order_inflow_15m / pack_station_count` | 패킹 스테이션당 주문 압력 |
| `charge_queue_length / charger_count` | 충전기당 충전 대기 압력 |
| `robot_charging / robot_total` | 전체 로봇 중 충전 중인 비율 |
| `robot_active / robot_total` | 전체 로봇 중 작업 중인 비율 |
| `staff_on_floor / order_inflow_15m` | 주문량 대비 인력 여유 |

단, 0으로 나누는 상황과 결측 처리를 조심해야 한다.

## 중요한 상호작용 후보

대기열 관점에서는 단일 변수보다 상호작용이 중요하다.

| 후보 | 이유 |
| --- | --- |
| `order_inflow_15m * pack_utilization` | 주문이 많은데 패킹도 포화된 상황 |
| `order_inflow_15m * loading_dock_util` | 주문이 많은데 도크도 포화된 상황 |
| `congestion_score * avg_trip_distance` | 멀리 이동해야 하는데 혼잡한 상황 |
| `low_battery_ratio * robot_utilization` | 로봇이 바쁜데 배터리 여유가 없는 상황 |
| `urgent_order_ratio * congestion_score` | 긴급 주문이 많은데 경로도 혼잡한 상황 |
| `blocked_path_15m * intersection_wait_time_avg` | 막힌 경로와 교차로 대기가 함께 있는 상황 |

## 검증을 수학적으로 봐야 하는 이유

데이터의 행들은 완전히 독립이 아니다.

같은 `scenario_id` 안에는 25개 시점이 있고, 같은 시나리오의 행들은 서로 강하게 관련될 수 있다.

간단히 쓰면:

```text
Y_{s,t} = g(X_{s,t}, Z_l) + U_s + E_{s,t}
```

여기서 `U_s`는 시나리오 고유 효과다.

랜덤 KFold는 같은 `s`의 일부 시점을 train에 넣고, 일부 시점을 validation에 넣을 수 있다.

그러면 validation이 실제 test처럼 "처음 보는 시나리오"가 아니라 "이미 일부를 본 시나리오의 다른 시점"이 된다.

그래서 로컬 위험 추정값이 낙관적일 수 있다.

```text
Random KFold MAE <= 실제 unseen scenario MAE
```

항상 수학적으로 보장되는 부등식은 아니지만, 이 데이터 구조에서는 그럴 위험이 크다.

## layout 일반화

레이아웃 효과까지 쓰면 아래처럼 볼 수 있다.

```text
Y_{s,t} = g(X_{s,t}, Z_l) + V_l + U_s + E_{s,t}
```

여기서 `V_l`은 레이아웃 고유 효과다.

test에는 train에 없는 `layout_id`가 50개 있다.

따라서 `layout_id`를 외우는 방식은 위험하다.

좋은 접근:

```text
layout_id 자체 암기 < layout_info의 구조 변수로 일반화
```

별도로 검증할 필요가 있는 것:

- scenario 기준 GroupKFold: 처음 보는 시나리오 일반화
- layout 기준 holdout: 처음 보는 레이아웃 일반화

## 가장 먼저 세워야 할 기준선

MAE에서 상수 예측의 최적값은 타깃의 중앙값이다.

```text
c* = median(y_train)
baseline MAE = mean(|y_i - c*|)
```

이 기준선은 반드시 필요하다.

이유:

- 어떤 모델이든 최소한 전체 중앙값 예측보다는 좋아야 한다.
- fold별 중앙값 baseline을 두면 fold 난이도를 비교할 수 있다.
- 복잡한 모델의 개선폭이 의미 있는지 판단할 수 있다.

## 모델링 방향의 수학적 결론

현재까지의 수학적 판단은 아래와 같다.

1. 문제는 tabular supervised regression이다.
2. 목표 손실은 MAE이므로 조건부 중앙값을 근사하는 방향이 맞다.
3. 데이터는 시나리오 단위 의존성이 있으므로 row-level random split은 위험하다.
4. test에는 unseen layout이 있으므로 layout 구조 피처 일반화가 중요하다.
5. 지연은 대기열처럼 비선형적으로 커질 수 있으므로 ratio, interaction, tree-based model이 유리할 가능성이 높다.
6. 첫 기준선은 global median 또는 fold median baseline으로 잡아야 한다.
7. 이후 모델 개선은 같은 fold에서 feature group별 MAE 감소량으로 판단해야 한다.

## 제안하는 풀이 순서

아직 구현하지 않고, 수학적 순서만 정리한다.

1. fold별 median baseline을 계산한다.
2. Random KFold와 GroupKFold의 점수 차이를 비교한다.
3. `scenario_id` GroupKFold를 주 검증으로 삼을지 확정한다.
4. layout holdout 검증을 보조 지표로 둘지 결정한다.
5. 운영 피처만 사용한 baseline을 만든다.
6. layout 피처 추가 효과를 같은 fold에서 비교한다.
7. 비율/상호작용 피처를 소수만 추가하고 MAE 개선 여부를 본다.
8. 최종적으로 public score보다 local validation과 private 일반화 가능성을 우선한다.

## 아직 보류할 결정

- 첫 모델의 loss를 MAE 계열로 둘지, 기본 RMSE 계열로 두고 후처리할지
- target `log1p` 변환을 쓸지
- `layout_id` 자체를 categorical로 쓸지, 구조 피처만 쓸지
- missing indicator를 추가할지
- layout holdout 검증을 필수 기준으로 둘지 보조 기준으로 둘지
