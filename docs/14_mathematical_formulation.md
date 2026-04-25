# Mathematical Formulation

## 문제 정의

각 행은 하나의 창고 운영 스냅샷이다.

```text
s: scenario_id
t: scenario 내부 time slot
l: layout_id
x_{s,t}: 운영 피처 90개
z_l: layout_info 피처
y_{s,t}: avg_delay_minutes_next_30m
```

목표는 현재 스냅샷에서 향후 30분 평균 출고 지연 시간을 예측하는 함수 `f`를 학습하는 것이다.

```math
\hat{y}_{s,t} = f(x_{s,t}, z_l)
```

최종 제출은 test의 모든 행에 대해 아래 값을 만드는 것이다.

```math
\hat{y}_i = \max(0, f(x_i, z_{l_i}))
```

음수 지연 시간은 운영적으로 불가능하므로 제출 전 `clip0`를 적용한다.

## 평가 지표

대회 평가지표는 MAE다.

```math
MAE(y, \hat{y}) = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|
```

local validation에서도 같은 지표를 사용했다.

```math
OOF\ MAE = \frac{1}{N_{train}}\sum_{i=1}^{N_{train}} |y_i - \hat{y}^{OOF}_i|
```

## MAE와 중앙값

MAE를 최소화하는 상수 예측값은 평균이 아니라 중앙값이다.

상수 `c`를 예측한다고 하면 목적함수는 아래와 같다.

```math
L(c) = \sum_{i=1}^{n}|y_i - c|
```

이 함수의 최적해는 `y`의 median이다.

```math
c^* \in Median(y)
```

조건부 예측에서도 같은 원리가 적용된다.

```math
f^*(x) \in Median(Y | X=x)
```

그래서 `regression` objective보다 `regression_l1` objective가 이 대회에서 더 적합하다는 가설을 세웠고, 실제로 local/Public 모두 크게 개선됐다.

## 검증 split

train/test 간 `scenario_id`는 겹치지 않는다. 따라서 row random split은 같은 scenario의 다른 시점이 train과 validation에 동시에 들어갈 수 있어 낙관적이다.

주 검증은 scenario 단위 GroupKFold다.

```math
G_i = scenario\_id_i
```

각 fold `k`에 대해:

```math
Train_k = \{i: G_i \notin V_k\}
```

```math
Valid_k = \{i: G_i \in V_k\}
```

검증 조건:

```math
\{scenario\_id_i: i \in Train_k\}
\cap
\{scenario\_id_i: i \in Valid_k\}
= \emptyset
```

layout 일반화 확인용으로 layout holdout도 보조 검증으로 사용했다.

```math
\{layout\_id_i: i \in Train_k\}
\cap
\{layout\_id_i: i \in Valid_k\}
= \emptyset
```

## 대기열 관점

창고 지연은 수요 압력과 처리 능력의 비율 문제로 볼 수 있다.

```math
\rho = \frac{\lambda}{\mu}
```

여기서:

```text
\lambda: 주문 유입률 또는 작업 수요
\mu: 로봇/패킹/도크 처리 능력
\rho: 부하율
```

일반적인 대기열 시스템에서는 `rho`가 1에 가까워질수록 대기 시간이 비선형적으로 증가한다.

```math
W \propto \frac{\rho}{1-\rho}
```

따라서 raw feature만 쓰는 것보다 수요/처리능력 비율을 추가했다.

## FS-03 Queue Ratio Features

대표 파생식은 아래와 같다.

```math
orders\_per\_active\_robot =
\frac{order\_inflow\_15m}{robot\_active}
```

```math
orders\_per\_total\_robot =
\frac{order\_inflow\_15m}{robot\_total}
```

```math
orders\_per\_pack\_station =
\frac{order\_inflow\_15m}{pack\_station\_count}
```

```math
charge\_queue\_per\_charger =
\frac{charge\_queue\_length}{charger\_count}
```

```math
charging\_robot\_ratio =
\frac{robot\_charging}{robot\_total}
```

```math
active\_robot\_ratio =
\frac{robot\_active}{robot\_total}
```

```math
staff\_per\_order =
\frac{staff\_on\_floor}{order\_inflow\_15m}
```

분모가 0이면 `NaN`으로 두고 LightGBM이 missing 방향을 학습하게 했다.

상호작용 피처:

```math
congestion\_trip =
congestion\_score \times avg\_trip\_distance
```

```math
battery\_pressure =
low\_battery\_ratio \times robot\_utilization
```

```math
dock\_pressure =
order\_inflow\_15m \times loading\_dock\_util
```

```math
pack\_pressure =
order\_inflow\_15m \times pack\_utilization
```

```math
urgent\_congestion\_pressure =
urgent\_order\_ratio \times congestion\_score
```

```math
blocked\_intersection\_pressure =
blocked\_path\_15m \times intersection\_wait\_time\_avg
```

## FS-04 Scenario Time Context

각 scenario는 25개 time slot으로 구성된다. 행 순서가 시간 순서라고 보고, 시나리오 내부 인덱스를 만들었다.

```math
t_{s,i} = 0, 1, 2, ..., 24
```

15분 간격이므로 경과 시간은:

```math
elapsed\_minutes_{s,t} = 15t
```

남은 슬롯 수:

```math
remaining\_slots_{s,t} = (T_s - 1) - t
```

남은 시간:

```math
remaining\_minutes_{s,t} = 15 \times remaining\_slots_{s,t}
```

진행률:

```math
progress_{s,t} =
\frac{t}{T_s - 1}
```

여기서 `T_s = 25`다.

## 현재/과거 문맥 피처

운영 변수 하나를 `a_{s,t}`라고 하면, FS-04는 미래 정보를 쓰지 않고 `t` 시점 이하의 값만 사용한다.

직전값:

```math
lag1(a)_{s,t} = a_{s,t-1}
```

직전 대비 변화량:

```math
diff\_lag1(a)_{s,t} = a_{s,t} - a_{s,t-1}
```

최근 3개 슬롯 평균:

```math
rolling3\_mean(a)_{s,t}
=
\frac{1}{m}
\sum_{j=\max(0,t-2)}^{t} a_{s,j}
```

여기서:

```math
m = t - \max(0,t-2) + 1
```

최근 3개 슬롯 최대:

```math
rolling3\_max(a)_{s,t}
=
\max_{j \in [\max(0,t-2), t]} a_{s,j}
```

현재까지 누적 평균:

```math
expanding\_mean(a)_{s,t}
=
\frac{1}{t+1}
\sum_{j=0}^{t} a_{s,j}
```

현재까지 누적 최대:

```math
expanding\_max(a)_{s,t}
=
\max_{0 \le j \le t} a_{s,j}
```

이 방식은 `a_{s,t+1}`, `a_{s,t+2}` 같은 미래 슬롯을 사용하지 않는다.

## LightGBM 학습 목표

`regression_l1` objective는 아래 손실을 최소화하는 방향으로 학습한다.

```math
\min_f
\sum_{i \in Train}
|y_i - f(x_i)|
```

fold별 모델 `f_k`는 해당 fold의 train row로 학습하고 validation row에만 OOF 예측을 만든다.

```math
\hat{y}^{OOF}_i = f_k(x_i), \quad i \in Valid_k
```

## 5-Fold Test Prediction

scenario GroupKFold의 5개 모델 예측을 평균한다.

```math
\hat{y}^{test}_i =
\frac{1}{5}
\sum_{k=1}^{5} f_k(x^{test}_i)
```

제출 전 음수는 0으로 자른다.

```math
\hat{y}^{submit}_i =
\max(0, \hat{y}^{test}_i)
```

## Seed Ensemble

EXP-006, EXP-007은 seed 5개의 ensemble이다.

사용한 seed:

```text
42, 2024, 2025, 3407, 777
```

seed `r`의 5-fold test prediction을 아래처럼 둔다.

```math
\hat{y}^{(r)}_i =
\frac{1}{5}
\sum_{k=1}^{5} f_{r,k}(x^{test}_i)
```

최종 seed ensemble:

```math
\hat{y}^{ensemble}_i =
\frac{1}{R}
\sum_{r=1}^{R}
\hat{y}^{(r)}_i
```

여기서 `R=5`다.

최종 제출값:

```math
\hat{y}^{submit}_i =
\max(0, \hat{y}^{ensemble}_i)
```

## Blending 실험식

EXP-005에서는 L1 예측과 regression 예측을 섞었다.

```math
\hat{y}^{blend}_i(w)
=
(1-w)\hat{y}^{L1}_i
+
w\hat{y}^{regression}_i
```

실험한 weight:

```text
w in {0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}
```

local에서는 `w=0.10`이 가장 좋았지만 Public은 L1 단독보다 미세하게 악화되어 채택하지 않았다.

## 실험별 핵심 수치

### Objective 비교

```math
MAE_{regression} = 9.816998
```

```math
MAE_{regression\_l1} = 9.147907
```

개선폭:

```math
\Delta = 9.147907 - 9.816998 = -0.669091
```

### Seed Ensemble

```math
MAE_{EXP006} = 9.138474
```

```math
Public_{EXP006} = 10.6442133763
```

### Scenario Time Context

단일 seed:

```math
MAE_{FS03} = 9.147907
```

```math
MAE_{FS04} = 8.829092
```

개선폭:

```math
\Delta = 8.829092 - 9.147907 = -0.318815
```

seed ensemble:

```math
MAE_{EXP007} = 8.799663
```

기존 최고 대비 개선폭:

```math
\Delta = 8.799663 - 9.138474 = -0.338811
```

Public Score:

```math
Public_{EXP007} = 10.2519772928
```

기존 최고 Public 대비 개선폭:

```math
\Delta_{Public}
=
10.2519772928 - 10.6442133763
=
-0.3922360835
```

### Core15 Context

EXP-009는 FS-04의 context 생성 대상을 핵심 15개 변수로 줄인 후보이다.

```math
MAE_{EXP009} = 8.792140
```

EXP-007 seed ensemble 대비 local 개선폭:

```math
\Delta
=
8.792140 - 8.799663
=
-0.007523
```

layout holdout 개선폭:

```math
\Delta_{layout}
=
8.798772 - 8.815271
=
-0.016499
```

## 현재 제출 후보

현재 루트 `submission.csv`는 아래 모델의 결과다.

```text
EXP-009 FS-04 core15 operation + layout + queue ratio + scenario time context
objective = regression_l1
seed ensemble = [42, 2024, 2025, 3407, 777]
Public Score = TBD
```

현재 최고 Public Score는 아래 모델이다.

```text
EXP-007 FS-04 full operation + layout + queue ratio + scenario time context
Public Score = 10.2519772928
```

수식으로 쓰면:

```math
\hat{y}^{submit}_i =
\max
\left(
0,
\frac{1}{5}
\sum_{r \in Seeds}
\left[
\frac{1}{5}
\sum_{k=1}^{5}
f_{r,k}^{FS04\_core15,L1}(x_i)
\right]
\right)
```
