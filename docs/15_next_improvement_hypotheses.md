# Next Improvement Hypotheses

## 현재 기준

- 기준 모델: `EXP-007 FS-04 + regression_l1 seed ensemble`
- Local scenario MAE: `8.799663`
- Layout holdout MAE: `8.815271`
- Public Score: `10.2519772928`

`FS-04`의 핵심 개선은 각 row를 독립 스냅샷으로 보지 않고, 같은 scenario 안의 현재/과거 흐름을 모델에 제공한 것이다. 다음 개선은 이 방향을 유지하되, 과한 피처를 줄이거나 시간 문맥을 더 정확하게 표현하는 쪽이 우선이다.

## H1. Time Context Feature Pruning

가설:

- FS-04는 feature 수가 `120 -> 329`로 크게 늘었다.
- 모든 lag/rolling/expanding 피처가 유효하지는 않을 가능성이 높다.
- 중요도가 낮거나 Public에 불안정한 time-context 피처를 제거하면 과적합이 줄어들 수 있다.

수정 방향:

- LightGBM gain/split importance를 seed/fold별로 집계한다.
- 항상 낮은 중요도를 보이는 context 피처를 제거한다.
- 제거 단위는 개별 컬럼보다 feature family 단위로 먼저 본다.

후보 ablation:

- `lag1 + diff_lag1`만 유지
- `rolling3_*`만 제거
- `expanding_*`만 제거
- 원본 핵심 변수 34개 중 상위 중요 변수만 context 생성

기대 효과:

- Public 과적합 완화
- 학습/제출 생성 시간 단축
- 코드 검증/PPT 설명 단순화

리스크:

- 현재 개선의 일부가 많은 context 피처의 조합에서 나온 것일 수 있어, 너무 빨리 줄이면 성능이 떨어질 수 있다.

우선순위:

- 가장 높음

## H2. Time Window Variant

가설:

- 현재는 최근 3개 slot, 즉 45분 window를 사용한다.
- 타깃은 향후 30분 평균 지연이므로 최근 2개 slot, 즉 30분 window가 더 직접적일 수 있다.
- 반대로 병목 누적은 60분 이상 영향을 줄 수 있어 rolling4도 의미가 있을 수 있다.

수정 방향:

- 현재 `rolling3_mean/max`를 기준으로 아래 window를 비교한다.

후보:

- `rolling2_mean/max`
- `rolling4_mean/max`
- `rolling5_mean/max`
- `rolling2 + rolling3` 조합

검증 기준:

- scenario MAE
- layout holdout MAE
- test prediction p95/p99가 과도하게 상승하는지

기대 효과:

- 타깃 시간 범위와 피처 시간 범위를 더 잘 맞출 수 있다.

리스크:

- window를 많이 늘리면 feature 수가 다시 증가하고, local만 좋아질 수 있다.

우선순위:

- 높음

## H3. Trend/Slope Features

가설:

- 단순 `diff_lag1`은 바로 직전 변화만 본다.
- 병목은 순간 변화보다 최근 몇 slot의 추세가 더 중요할 수 있다.
- 예를 들어 주문 유입, 혼잡, 충전 대기가 계속 증가 중이면 향후 30분 지연이 커질 가능성이 높다.

수정 방향:

- 핵심 변수에 대해 짧은 추세 피처를 추가한다.

후보 계산식:

```math
trend3(a)_{s,t} = a_{s,t} - a_{s,t-2}
```

```math
momentum3(a)_{s,t} =
\frac{a_{s,t} - a_{s,t-2}}{2}
```

```math
rolling3\_range(a)_{s,t}
=
rolling3\_max(a)_{s,t} - rolling3\_min(a)_{s,t}
```

적용 후보 변수:

- `order_inflow_15m`
- `charge_queue_length`
- `congestion_score`
- `blocked_path_15m`
- `fault_count_15m`
- `pack_utilization`
- `loading_dock_util`
- `orders_per_active_robot`
- `battery_pressure`
- `pack_pressure`

기대 효과:

- 현재 상태보다 "나빠지는 중인지/회복 중인지"를 모델이 구분할 수 있다.

리스크:

- noisy한 변수에는 diff 계열이 오히려 불안정할 수 있다.

우선순위:

- 높음

## H4. FS-04 Objective/Blending 재검증

가설:

- FS-03에서는 `regression_l1`이 압도적으로 좋았고, L1/regression blend는 Public에서 미세하게 악화됐다.
- 하지만 FS-04는 tail 예측 분포가 바뀌었다.
- 따라서 FS-04 기준에서는 objective/blending 최적점이 달라졌을 수 있다.

수정 방향:

- FS-04 feature를 고정하고 objective를 다시 비교한다.

후보:

- `regression_l1`
- `quantile alpha=0.45`
- `quantile alpha=0.50`
- `quantile alpha=0.55`
- `huber`
- `regression_l1 + small regression blend`

기대 효과:

- Public에 맞는 예측 scale을 다시 찾을 수 있다.

리스크:

- Public 제출 횟수가 제한되어 있으므로 local/layout 검증이 모두 좋아지는 후보만 제출해야 한다.

우선순위:

- 중상

## H5. Seen/Unseen Layout 대응 분리

가설:

- test layout은 train과 겹치는 layout, train에 없는 layout이 섞여 있다.
- 현재 모델은 layout 구조 피처만 사용하고, layout이 seen인지 여부를 직접 활용하지 않는다.
- seen layout에서는 layout별 패턴을 더 강하게 써도 되고, unseen layout에서는 구조 일반화가 더 중요할 수 있다.

수정 방향:

- train 기준 seen layout 여부를 test에 표시하는 feature는 사용할 수 있다.
- 다만 target leakage가 없도록 layout target encoding은 신중하게 검토한다.

후보:

- `layout_seen_in_train` flag
- `layout_id` frequency/count feature
- layout 구조 피처 기반 cluster label
- seen layout 전용 보정과 unseen layout 보정 분리

기대 효과:

- test의 seen/unseen layout 혼합 구조에 더 잘 대응할 수 있다.

리스크:

- Public 30%의 seen/unseen 비율에 과적합될 수 있다.
- raw `layout_id` one-hot은 unseen layout에 약하므로 우선순위가 낮다.

우선순위:

- 중간

## H6. Missing Indicator

가설:

- 결측은 단순 누락이 아니라 특정 운영 상태의 신호일 수 있다.
- LightGBM은 missing direction을 학습하지만, 결측 여부 자체를 명시하면 일부 변수에서 도움이 될 수 있다.

수정 방향:

- 결측이 존재하는 컬럼에 대해 `{col}_is_missing` indicator를 추가한다.
- FS-04 기준으로만 실험한다.

기대 효과:

- 결측 패턴과 지연의 관계를 직접 학습할 수 있다.

리스크:

- 결측이 거의 없거나 train/test 결측 패턴이 다르면 효과가 작을 수 있다.

우선순위:

- 중간

## H7. Seed 확장

가설:

- EXP-006에서 seed ensemble은 Public을 소폭 개선했다.
- EXP-007에서도 seed 5개 평균이 단일 seed보다 좋아졌다.
- seed를 10개로 늘리면 추가 안정화가 가능할 수 있다.

수정 방향:

- 현재 seeds `[42, 2024, 2025, 3407, 777]`에 5개 seed 추가
- scenario OOF ensemble과 test prediction 분포를 비교

기대 효과:

- 작은 추가 개선과 예측 안정화

리스크:

- 계산 시간이 늘어나는 것 대비 개선폭은 작을 가능성이 높다.

우선순위:

- 중하

## 추천 실행 순서

1. `H1 Time Context Feature Pruning`
2. `H2 Time Window Variant`
3. `H3 Trend/Slope Features`
4. `H4 FS-04 Objective/Blending 재검증`
5. `H6 Missing Indicator`
6. `H5 Seen/Unseen Layout 대응`
7. `H7 Seed 확장`

## 다음 실험으로 가장 적합한 후보

가장 먼저 할 실험은 `H1 + H2`를 합친 작은 ablation이다.

추천 후보:

- 기준: 현재 FS-04
- 후보 A: `lag1 + diff_lag1 + rolling3`만 유지하고 `expanding` 제거
- 후보 B: `lag1 + diff_lag1 + expanding`만 유지하고 `rolling3` 제거
- 후보 C: `rolling2`로 변경
- 후보 D: 중요 변수 15개에만 context 생성

채택 기준:

- scenario MAE가 `8.799663`보다 낮거나 거의 같아야 한다.
- layout holdout MAE가 `8.815271`보다 크게 나빠지면 제외한다.
- test p99가 현재 `43.384004`에서 과도하게 올라가거나 내려가면 제출 전 보류한다.
