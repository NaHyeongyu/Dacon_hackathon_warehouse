# Bold Next Direction After EXP-016

## 현재 기준

현재 최고 Public Score:

```text
EXP-016 refined residual stacking
Public Score = 10.2066342670
```

핵심 흐름:

| experiment | 핵심 변경 | Public |
| --- | --- | ---: |
| EXP-012 | selective tail gate | 10.2338212757 |
| EXP-015 | OOF residual stacking | 10.2106043199 |
| EXP-016 | stronger residual stacking | 10.2066342670 |

EXP-015와 EXP-016의 Public 결과를 보면 residual correction 강화 방향은 맞았다. 하지만 EXP-016의 개선폭은 `-0.0039700529`로 작아졌고, test p99/max는 더 올라갔다.

따라서 다음은 전체 row에 alpha를 더 올리는 방식이 아니라, 강한 보정을 적용할 row를 더 좁히는 방향이 맞다.

## 원칙

1. EXP-016을 기준 모델로 유지한다.
2. 더 강한 correction은 전체 row에 적용하지 않는다.
3. high-risk/high-delay 후보 row에만 추가 보정을 적용한다.
4. low prediction band와 low pressure band는 EXP-016 값을 유지하거나 약화한다.
5. local scenario, layout stress, test p99/max를 함께 보고 제출한다.

## 과감한 후보

### H1. Selective Aggressive Residual Booster

가설:

- EXP-016에서도 고지연 tail 과소예측이 일부 남아 있을 가능성이 높다.
- 하지만 전체 alpha를 더 올리면 저지연/중간 지연 구간이 깨질 수 있다.
- 따라서 residual prediction, base prediction, pressure, time index 조건을 모두 만족하는 row에만 더 강한 correction을 적용한다.

수식:

```math
g_i =
1[\hat{r}_i \ge q_r]
\cdot
1[\hat{y}^{EXP016}_i \ge c_y]
\cdot
1[pressure_i \ge q_p]
\cdot
1[time_i \ge c_t]
```

```math
\hat{y}^{EXP017}_i
=
\hat{y}^{EXP016}_i
+
g_i \cdot \beta \cdot \max(0, \hat{r}_i)
```

탐색 후보:

- residual quantile gate: `q80`, `q85`, `q90`, `q95`
- base prediction cutoff: `30`, `35`, `40`
- pressure feature: `orders_per_pack_station`, `pack_pressure`, `loading_dock_util`
- pressure quantile: `q75`, `q85`, `q90`, `q95`
- time gate: `time_idx >= 12`, `16`, `20`, 또는 time gate 없음
- beta: `0.10`, `0.20`, `0.30`, `0.50`

장점:

- EXP-016의 성공 방향을 더 밀 수 있다.
- false positive correction을 줄인다.
- Public에서 먹힌 tail 강화 방향을 유지한다.

위험:

- target tail을 정확히 모르는 상태라 gate가 빗나가면 Public에서 손해가 날 수 있다.
- test p99/max가 빠르게 상승할 수 있다.

우선순위:

- 가장 높음

### H2. Segment-Wise Residual Scaling

가설:

- 같은 residual model이라도 prediction band별 최적 alpha가 다를 수 있다.
- 저지연 구간은 alpha를 낮추고, 고예측/고압력 구간은 alpha를 높이면 전체 성능이 좋아질 수 있다.

구조:

```math
\alpha_i = A(B_{pred}, B_{pressure}, B_{time})
```

```math
\hat{y}_i =
\max(0, \hat{y}^{EXP014}_i + \alpha_i \cdot clip(\hat{r}_i, -c_{neg}, c_{pos}))
```

탐색 후보:

- low band alpha: `0.60`, `0.75`, `0.90`
- high band alpha: `1.10`, `1.20`, `1.30`, `1.50`
- high band 기준: base pred `>= 30`, `>= 35`, `>= 40`
- pressure gate 유무 비교

장점:

- 전체 row 강화보다 정교하다.
- EXP-016의 p99/max 상승 리스크를 조절할 수 있다.

위험:

- 후보 공간이 커져 Public 과적합 위험이 있다.

우선순위:

- 높음

### H3. Residual Model Diversity Ensemble

가설:

- 현재 residual model은 `compact_l1` 하나에 의존한다.
- `compact_l2`, `quantile`, 다른 regularization의 residual prediction을 섞으면 tail ranking이 더 안정화될 수 있다.

구조:

```math
\hat{r}^{ens}_i
=
w_1\hat{r}^{l1}_i
+
w_2\hat{r}^{l2}_i
+
w_3\hat{r}^{q60}_i
```

장점:

- residual ranking 안정화 가능성이 있다.
- EXP-015에서 l2/quantile 단독은 약했지만, gate용 signal로는 쓸 수 있다.

위험:

- 단독 성능이 낮은 모델을 섞으면 노이즈가 커질 수 있다.

우선순위:

- 중상

### H4. Layout/Pressure Cluster Calibration

가설:

- layout stress가 계속 개선 방향을 보였으므로, layout 구조와 pressure regime의 상호작용이 남아 있을 수 있다.
- layout_info 기반 cluster와 pressure band별 residual median 또는 residual scaling을 추가한다.

장점:

- Private에서 unseen layout 대응에 도움이 될 수 있다.

위험:

- local scenario 개선이 작고, cluster 개수가 많으면 과적합된다.

우선순위:

- 중간

### H5. Future Row Context

가설:

- test에는 같은 scenario의 25개 row가 모두 주어지므로, 미래 row aggregate를 만들면 점수가 크게 좋아질 가능성이 있다.

판단:

- 대회 설명은 현재 시점에서 향후 30분 예측이다.
- 실제 운영 시점에서는 미래 스냅샷을 알 수 없으므로 코드 검증/PPT에서 공격받을 수 있다.
- 규칙상 명시 금지는 아닐 수 있지만 문제 정의와 충돌한다.

결정:

- 기본 전략에서는 사용하지 않는다.
- 사용하려면 별도 합의 후 `high-risk experimental branch`로만 검증한다.

## 추천 실행 순서

### Step 1. EXP-017 Residual Diagnostics After EXP-016

먼저 EXP-016 OOF prediction을 기준으로 residual을 다시 분해한다.

진단 축:

- target band
- prediction band
- residual prediction quantile
- scenario time index
- `orders_per_pack_station`
- `pack_pressure`
- `loading_dock_util`
- low-delay false positive 비용

목적:

- 어디에 강한 보정을 더 넣어야 하는지 찾는다.

### Step 2. EXP-018 Selective Aggressive Residual Booster

EXP-016을 유지하면서 high residual/high pressure/high prediction row에만 추가 보정을 적용한다.

채택 기준:

- EXP-016 대비 scenario MAE `-0.002` 이상 개선
- layout stress 악화 `+0.001` 이하
- low5 delta가 크게 악화되지 않음
- test p99 `65` 이하
- test max `100` 이하

### Step 3. EXP-019 Segment-Wise Residual Scaling

EXP-018이 실패하거나 개선폭이 작으면, alpha를 segment별로 다르게 주는 방식으로 이동한다.

## 현재 결론

가장 과감하지만 설명 가능한 다음 작업은 `EXP-017 residual diagnostics after EXP-016` 후 `EXP-018 selective aggressive residual booster`다.

전체 alpha를 더 높이는 단순 강화는 중단한다. 남은 개선은 high-risk row를 잘 고르는 데서 나올 가능성이 높다.

## EXP-018 실행 후 업데이트

EXP-018은 별도 EXP-017 문서 진단을 길게 분리하지 않고, 후보 탐색 스크립트 내부에서 residual prediction, base prediction, pressure, time gate를 동시에 평가하는 방식으로 진행했다.

채택 후보:

```text
rq90_b40_pack_pressureq75_t20_bt0.50_cap8
```

검증 결과:

- EXP-016 대비 scenario MAE `-0.001058`
- EXP-016 대비 layout stress delta `-0.001668`
- test selected rate `0.008340`
- test p99 `57.067927`
- test max `90.091449`

판단:

- 제출 후보로 활성화할 정도의 local/layout 개선은 있다.
- 최초 목표였던 scenario MAE `-0.002`에는 못 미쳤다.
- Public 확인 전까지 기준 모델은 EXP-016이고, 현재 루트 제출 파일만 EXP-018로 전환한다.
