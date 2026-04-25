# Next Big Improvement Plan

## 현재 상황

현재 기준 모델:

- `EXP-009 FS-04 core15 + regression_l1 seed ensemble`
- Local scenario MAE: `8.792140`
- Layout holdout MAE: `8.798772`
- Public Score: `10.2511186749`

최근 개선 흐름:

| experiment | 핵심 변경 | Public |
| --- | --- | ---: |
| EXP-004 | `regression_l1` objective | 10.653710 |
| EXP-006 | seed ensemble | 10.6442133763 |
| EXP-007 | scenario time context | 10.2519772928 |
| EXP-009 | core15 context pruning | 10.2511186749 |

가장 큰 개선은 objective나 seed가 아니라 `scenario time context`였다. 다음 대폭 개선도 단순 하이퍼파라미터보다 문제 구조를 더 잘 표현하는 방향에서 나올 가능성이 높다.

## 원칙

1. Public Score에 과적합하지 않는다.
2. `scenario_group_kfold`와 `layout_group_holdout`이 동시에 납득되어야 제출한다.
3. 대회 설명상 현재 시점 예측 문제이므로 미래 row feature를 직접 쓰는 방식은 고위험으로 분류한다.
4. 큰 개선 후보부터 검증하고, seed 확장/미세 blending은 뒤로 둔다.
5. 모든 실험은 OOF 기반으로 비교하고, 제출 파일은 채택 기준을 통과한 경우에만 갱신한다.

## 1단계. 오차 진단부터 한다

목적:

- 어떤 구간에서 MAE가 남는지 확인하지 않으면 대폭 개선 실험이 운에 가까워진다.

진단 축:

- scenario time index별 MAE
- target band별 MAE: `[0,5)`, `[5,10)`, `[10,20)`, `[20,50)`, `[50,+)`
- layout seen/unseen 성격별 proxy
- congestion/charging/packing pressure 상위 구간
- residual bias: `prediction - target`
- Public에 가까운 test distribution shift 확인

산출물:

- `reports/error_diagnostics_summary.*`
- `docs/19_error_diagnostics.md`

의사결정:

- tail에서 오차가 크면 two-stage/tail model로 간다.
- 특정 time index에서 오차가 크면 time-specific calibration을 본다.
- layout 쪽 오차가 크면 layout cluster/seen-unseen 대응을 본다.

## 2단계. 대폭 개선 후보

### H1. OOF residual correction / stacking

가설:

- 현재 LightGBM L1 모델은 강하지만, 일부 체계적인 residual이 남아 있을 수 있다.
- 1차 예측값과 원본 피처를 함께 넣은 2차 모델이 residual bias를 보정할 수 있다.

구조:

```math
\hat{y}^{(1)}_i = f_1(x_i)
```

```math
r_i = y_i - \hat{y}^{(1)}_i
```

```math
\hat{r}_i = f_2(x_i, \hat{y}^{(1)}_i)
```

```math
\hat{y}^{final}_i = \hat{y}^{(1)}_i + \alpha \hat{r}_i
```

중요 조건:

- `f_2` 학습에는 반드시 OOF prediction만 사용한다.
- test prediction도 fold/seed 구조에 맞춰 재현 가능해야 한다.
- `alpha`는 `0.1~0.5` 정도로 작게 검증한다.

기대 효과:

- residual이 구조적으로 남아 있으면 큰 개선 가능성이 있다.

리스크:

- OOF 설계가 틀리면 누수 위험이 있다.
- residual 모델은 쉽게 과적합된다.

우선순위:

- 매우 높음

### H2. Tail-aware two-stage model

가설:

- MAE는 중앙값 예측이 유리하지만, Public/test가 지연이 큰 운영 조건을 많이 포함하면 tail 과소/과대 예측이 점수를 좌우한다.
- 고지연 구간을 먼저 분류하고, 해당 구간에만 보정을 적용하면 전체 예측 scale을 망가뜨리지 않고 tail을 조정할 수 있다.

구조:

```math
p_i = P(y_i \ge q_{90} | x_i)
```

```math
\hat{y}^{tail}_i = f_{tail}(x_i)
```

```math
\hat{y}^{final}_i =
(1 - w_i)\hat{y}^{base}_i + w_i\hat{y}^{tail}_i
```

여기서:

```math
w_i = clip(p_i, 0, w_{max})
```

검증 후보:

- target threshold: `q80`, `q90`, `q95`
- `w_max`: `0.1`, `0.2`, `0.3`
- tail regressor objective: `regression_l1`, `quantile alpha=0.60`, `huber`

기대 효과:

- 상위 지연 구간에서 MAE를 줄일 수 있다.

리스크:

- Public에서는 tail 조정이 미세하게 손해였던 적이 있다.
- 전체 test p99/max가 크게 올라가면 보류한다.

우선순위:

- 높음

### H3. Time-index specific calibration

가설:

- 같은 feature라도 scenario 초반/중반/후반의 target 분포가 다를 수 있다.
- 현재 모델은 `scenario_time_idx`를 feature로 보지만, 예측 후 time index별 bias가 남을 수 있다.

구조:

```math
b_t = median(y_i - \hat{y}_i | time\_idx_i = t)
```

```math
\hat{y}^{cal}_i = \hat{y}_i + \lambda b_{time(i)}
```

검증 후보:

- `lambda`: `0.1`, `0.25`, `0.5`, `0.75`, `1.0`
- time index 단독 보정
- time index + target band proxy 보정

기대 효과:

- 남은 bias가 시간축에 따라 안정적이면 작지만 확실한 개선 가능성이 있다.

리스크:

- Public time distribution이 train과 다르면 악화될 수 있다.

우선순위:

- 중상

### H4. Core15 objective / quantile 재검증

가설:

- FS-03에서 L1이 강했지만, core15 context에서는 최적 quantile이 정확히 0.50이 아닐 수 있다.
- Public 기준으로 약간 낮거나 높은 quantile이 더 맞을 가능성이 있다.

후보:

- `regression_l1`
- `quantile alpha=0.45`
- `quantile alpha=0.50`
- `quantile alpha=0.55`
- `quantile alpha=0.60`
- `huber`
- `regression_l1 + 0.05~0.15 regression blend`

기대 효과:

- 예측 median/scale 조정으로 Public이 좋아질 수 있다.

리스크:

- 이미 L1이 강하므로 대폭 개선 가능성은 중간 이하.

우선순위:

- 중상

### H5. Layout structure clustering

가설:

- raw layout_id는 unseen layout에 약하지만, layout_info 구조를 cluster로 요약하면 layout별 운영 패턴을 더 잘 일반화할 수 있다.

후보:

- layout_info numeric features standardization
- KMeans/GMM cluster: `k=5, 10, 20`
- cluster one-hot
- cluster별 residual calibration

기대 효과:

- layout holdout이 더 좋아질 수 있다.

리스크:

- layout cluster가 target과 무관하면 noise가 된다.

우선순위:

- 중간

### H6. Missing indicator

가설:

- 결측 자체가 운영 상태 신호일 수 있다.

후보:

- 결측 컬럼별 `{col}_is_missing`
- 결측 개수 feature
- FS-04 core15 기준으로만 검증

기대 효과:

- 특정 결측 패턴이 target과 연결돼 있으면 개선된다.

리스크:

- 결측이 거의 없거나 LightGBM 기본 missing handling으로 충분하면 효과가 작다.

우선순위:

- 중간

### H7. 미래 row context 사용

가설:

- test에는 같은 scenario의 전체 25개 row가 모두 있으므로, batch prediction 관점에서는 미래 row feature aggregate를 만들 수 있다.

예시:

```math
future2\_mean(a)_{s,t}
=
\frac{a_{s,t+1} + a_{s,t+2}}{2}
```

판단:

- 이건 점수 개선 가능성이 매우 크지만, 문제 정의가 "현재 시점에서 향후 30분 예측"이므로 실제 운영 시점에서는 미래 feature를 모른다.
- 코드 검증/PPT에서 논리적으로 공격받을 수 있다.

우선순위:

- 대회 규칙/윤리 리스크 때문에 보류
- 사용하려면 반드시 별도 합의 필요

## 추천 실행 순서

### Step A. Error diagnostics

먼저 남은 오차 구조를 본다.

실행 후 결정:

- tail bias가 크면 `H2`
- time index bias가 크면 `H3`
- residual 구조가 전반적으로 남으면 `H1`

### Step B. Residual correction

가장 대폭 개선 가능성이 큰 안전한 후보는 `OOF residual correction`이다.

이유:

- 기존 모델을 버리지 않는다.
- 남은 오차 구조만 따로 학습한다.
- 보정 강도 `alpha`로 리스크를 제어할 수 있다.

### Step C. Tail-aware two-stage

error diagnostics에서 상위 target 구간 오차가 크면 진행한다.

### Step D. Core15 objective 재검증

큰 구조 실험이 실패하면 objective/quantile/blending을 본다.

## 다음 작업 제안

바로 다음 작업은 `EXP-010 error diagnostics`다.

구체적으로:

1. 현재 기준 `EXP-009`의 OOF prediction을 재생성하거나 저장한다.
2. residual을 time index, target band, 주요 pressure band, layout group 기준으로 분해한다.
3. 대폭 개선 가능성이 가장 높은 후속 실험을 하나만 선택한다.

이 단계를 생략하고 residual/tail 모델을 바로 만들면, 어떤 오차를 줄였는지 설명하기 어렵고 Public 제출 판단도 흔들린다.
