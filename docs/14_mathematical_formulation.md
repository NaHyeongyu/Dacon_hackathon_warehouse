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

Public Score:

```math
Public_{EXP009} = 10.2511186749
```

EXP-007 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2511186749 - 10.2519772928
=
-0.0008586179
```

## EXP-009 Core15 Seed Ensemble

EXP-009 기준 예측은 아래 모델의 결과다.

```text
EXP-009 FS-04 core15 operation + layout + queue ratio + scenario time context
objective = regression_l1
seed ensemble = [42, 2024, 2025, 3407, 777]
Public Score = 10.2511186749
```

이전 최고 Public Score는 아래 모델이다.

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

## EXP-012 Selective Tail Gate

EXP-012는 기준 예측값을 직접 새 모델로 대체하지 않고, 선택된 tail 후보 row에만 양의 보정을 적용한다.

tail 확률:

```math
p_i = P(y_i \ge \tau | x_i)
```

tail 전용 회귀 예측:

```math
\hat{y}^{tail}_i = f_{tail}(x_i)
```

선택 gate:

```math
g_i =
1[p_i \ge c_p]
\cdot
1[\hat{y}^{base}_i \ge c_b]
\cdot
1[pressure_i \ge c_{pressure}]
```

최종 보정:

```math
\hat{y}^{final}_i
=
\hat{y}^{base}_i
+
\alpha g_i
\max(0, \hat{y}^{tail}_i - \hat{y}^{base}_i)
```

채택 후보:

```text
tau = 45
c_p = 0.35
c_b = 25
pressure = orders_per_pack_station >= train q90
alpha = 0.10
weight = hard gate
```

local 개선폭:

```math
\Delta_{scenario}
=
8.779961 - 8.792140
=
-0.012179
```

layout stress 개선폭:

```math
\Delta_{layout}
=
8.815674 - 8.832514
=
-0.016840
```

EXP-012는 최초에는 별도 후보 파일로만 생성했고, 제출 전까지 루트 `submission.csv`는 EXP-009로 유지했다.

이후 제출 결과 Public Score가 개선되어 EXP-012를 기준 모델로 채택한다.

```math
Public_{EXP012} = 10.2338212757
```

EXP-009 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2338212757 - 10.2511186749
=
-0.0172973992
```

## EXP-014 Bin Residual Median Calibration

EXP-014는 EXP-012 예측을 기준으로 남은 residual을 bin별 median으로 보정한다.

기준 residual:

```math
r_i
=
y_i - \hat{y}^{EXP012}_i
```

선택한 group은 prediction band, `orders_per_pack_station` pressure band, scenario time group의 조합이다.

```math
g_i
=
\left(
B_{pred}(\hat{y}^{EXP012}_i),
B_{pressure}(orders\_per\_pack\_station_i),
B_{time}(t_i)
\right)
```

OOF 검증에서는 validation fold의 target을 보정값 계산에 쓰지 않는다.

```math
b_g^{(-k)}
=
median
\left(
r_j
\,|\,
j \notin Fold_k,\; g_j = g,\; count(g) \ge 500
\right)
```

최종 보정:

```math
\hat{y}^{EXP014}_i
=
\max
\left(
0,
\hat{y}^{EXP012}_i
+
\lambda
\cdot
clip(b_{g_i}, -c, c)
\right)
```

채택 후보:

```text
group = prediction band + orders_per_pack_station pressure bin + scenario time group
lambda = 0.75
c = 3.0
min_bin_count = 500
candidate = pred_orders_time_s0.75_cap3.0
```

local 개선폭:

```math
\Delta_{scenario}
=
8.773926 - 8.779961
=
-0.006035
```

layout stress 개선폭:

```math
\Delta_{layout}
=
8.810715 - 8.815674
=
-0.004959
```

저지연 구간 개선폭:

```math
\Delta_{low5}
=
-0.061545
```

EXP-014 실행 직후 루트 `submission.csv`는 EXP-014 bin residual calibration 결과였다.

EXP-014는 이후 EXP-015 residual stacking의 기준 예측으로 사용했다.

## EXP-015 OOF Residual Stacking

EXP-015는 EXP-014 예측 이후의 residual을 2차 모델로 직접 학습한다.

기준 residual:

```math
r_i
=
y_i - \hat{y}^{EXP014}_i
```

2차 residual model:

```math
\hat{r}_i
=
h(z_i)
```

여기서 `z_i`는 아래 feature의 조합이다.

```math
z_i
=
\left[
x_i^{compact},
\hat{y}^{EXP014}_i,
B_{pred}(\hat{y}^{EXP014}_i),
\hat{y}^{EXP014}_i \cdot pressure_i,
\hat{y}^{EXP014}_i \cdot time_i
\right]
```

OOF 검증에서는 fold `k`의 residual prediction을 아래처럼 만든다.

```math
\hat{r}_i^{(-k)}
=
h^{(-k)}(z_i),
\quad
i \in Fold_k
```

여기서 `h^{(-k)}`는 `Fold_k`를 제외한 행의 OOF residual로만 학습한다.

최종 보정:

```math
\hat{y}^{EXP015}_i
=
\max
\left(
0,
\hat{y}^{EXP014}_i
+
\alpha
\cdot
clip(\hat{r}_i, -c_{neg}, c_{pos})
\right)
```

채택 후보:

```text
candidate = compact_l1_a0.75_cap8_16
residual objective = regression_l1
alpha = 0.75
c_neg = 8
c_pos = 16
```

local 개선폭:

```math
\Delta_{scenario}
=
8.752667 - 8.773926
=
-0.021258
```

layout stress 개선폭:

```math
\Delta_{layout}
=
8.785220 - 8.810715
=
-0.025495
```

EXP-015 실행 직후 루트 `submission.csv`는 EXP-015 residual stacking 결과였다.

Public Score:

```math
Public_{EXP015} = 10.2106043199
```

EXP-012 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2106043199 - 10.2338212757
=
-0.0232169558
```

EXP-015는 이후 EXP-016 refined residual stacking의 기준 모델로 사용했다.

## EXP-016 Refined Residual Stacking

EXP-016은 EXP-015와 같은 residual model `h(z_i)`를 사용하되, correction 강도와 cap을 더 강화한 후보를 탐색한다.

EXP-015:

```text
alpha = 0.75
c_neg = 8
c_pos = 16
```

EXP-016 채택 후보:

```text
alpha = 1.10
c_neg = 12
c_pos = 24
candidate = compact_l1_a1.10_cap12_24
```

수식은 EXP-015와 동일하다.

```math
\hat{y}^{EXP016}_i
=
\max
\left(
0,
\hat{y}^{EXP014}_i
+
1.10
\cdot
clip(\hat{r}_i, -12, 24)
\right)
```

EXP-015 대비 local 개선폭:

```math
\Delta_{scenario}
=
8.750421 - 8.752667
=
-0.002246
```

EXP-015 대비 layout stress 개선폭:

```math
\Delta_{layout}
=
8.783284 - 8.785220
=
-0.001936
```

현재 루트 `submission.csv`는 EXP-016 refined residual stacking 결과다.

Public Score:

```math
Public_{EXP016} = 10.2066342670
```

EXP-015 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2066342670 - 10.2106043199
=
-0.0039700529
```

현재 확인된 최고 Public Score는 EXP-016의 `10.2066342670`이다.

## EXP-018 Selective Aggressive Residual Booster

EXP-018은 EXP-016을 기준 예측으로 두고, 고지연 과소예측 가능성이 높은 row에만 추가 양의 residual correction을 적용한다.

기준 예측:

```math
\hat{y}^{base}_i
=
\hat{y}^{EXP016}_i
```

residual model 예측:

```math
\hat{r}_i
=
h(z_i)
```

선택 gate:

```math
g_i
=
1[\hat{r}_i \ge Q_{0.90}(\hat{r})]
\cdot
1[\hat{y}^{EXP016}_i \ge 40]
\cdot
1[pack\_pressure_i \ge Q_{0.75}(pack\_pressure)]
\cdot
1[scenario\_time\_idx_i \ge 20]
```

추가 correction:

```math
b_i
=
0.50
\cdot
clip(\max(0, \hat{r}_i), 0, 8)
\cdot
g_i
```

최종 예측:

```math
\hat{y}^{EXP018}_i
=
\max(0, \hat{y}^{EXP016}_i + b_i)
```

채택 후보:

```text
candidate = rq90_b40_pack_pressureq75_t20_bt0.50_cap8
```

EXP-016 대비 local 개선폭:

```math
\Delta_{scenario}
=
8.749363 - 8.750421
=
-0.001058
```

EXP-016 대비 layout stress 개선폭:

```math
\Delta_{layout}
=
8.781616 - 8.783284
=
-0.001668
```

선택 비율:

```text
train_selected_rate = 0.005048
test_selected_rate = 0.008340
test_changed_rows = 417 / 50000
```

현재 루트 `submission.csv`는 EXP-018 selective aggressive residual booster 결과다.

```text
sha256 = 585e98c859a5df79ec3a14c4c72e0e115f1323ea47686d13d7fd65a86601672a
```

Public Score:

```math
Public_{EXP018} = 10.2060559807
```

EXP-016 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2060559807 - 10.2066342670
=
-0.0005782863
```

현재 확인된 최고 Public Score는 EXP-018의 `10.2060559807`이다.

## EXP-019 Segment-Wise Residual Scaling

EXP-019는 EXP-014 base prediction과 residual model `h(z_i)`를 유지하되, 모든 row에 같은 alpha를 쓰지 않고 row별 alpha를 적용한다.

기준 residual prediction:

```math
\hat{r}_i = h(z_i)
```

EXP-019 선택 후보의 alpha는 다음과 같다.

```math
\alpha_i = 1.10
```

low positive row:

```math
1[\hat{y}^{EXP016}_i \le 25] \cdot 1[\hat{r}_i > 0]
\Rightarrow
\alpha_i = 0.80
```

negative residual row:

```math
1[\hat{r}_i \le Q_{0.10}(\hat{r})]
\Rightarrow
\alpha_i = 1.25
```

high segment:

```math
g_i
=
1[\hat{y}^{EXP016}_i \ge 40]
\cdot
1[pack\_pressure_i \ge Q_{0.75}(pack\_pressure)]
\cdot
1[\hat{r}_i \ge Q_{0.90}(\hat{r})]
\cdot
1[scenario\_time\_idx_i \ge 20]
```

```math
g_i = 1
\Rightarrow
\alpha_i = 1.65
```

segment-wise prediction:

```math
\hat{y}^{seg}_i
=
\max
\left(
0,
\hat{y}^{EXP014}_i
+
\alpha_i \cdot clip(\hat{r}_i, -16, 32)
\right)
```

EXP-018 booster를 마지막에 유지한다.

```math
b_i
=
0.50
\cdot
clip(\max(0, \hat{r}_i), 0, 8)
\cdot
g_i
```

최종 예측:

```math
\hat{y}^{EXP019}_i
=
\max(0, \hat{y}^{seg}_i + b_i)
```

채택 후보:

```text
candidate = b1.10_low25a0.80_negq10a1.25_hi40pack_pressureq75_rq90t20a1.65_cap16_32_boost
```

EXP-018 대비 local 개선폭:

```math
\Delta_{scenario}
=
8.747884 - 8.749363
=
-0.001479
```

EXP-018 대비 layout stress 개선폭:

```math
\Delta_{layout}
=
8.779854 - 8.781616
=
-0.001762
```

현재 루트 `submission.csv`는 EXP-019 segment-wise residual scaling 결과다.

```text
sha256 = 6eeb599cf321e9147643b415bceb4bd2d0395387d06678f3e261edccaacfb841
```

Public Score:

```math
Public_{EXP019} = 10.2056838241
```

EXP-018 대비 Public 개선폭:

```math
\Delta_{Public}
=
10.2056838241 - 10.2060559807
=
-0.0003721566
```

현재 확인된 최고 Public Score는 EXP-019의 `10.2056838241`이다.

## EXP-020 Risk-Reduced Segment Scaling

EXP-020은 EXP-019와 같은 segment-wise 구조를 유지하되, test max와 변경률을 낮추기 위해 일부 gate를 보수화한다.

EXP-020 선택 후보의 alpha:

```math
\alpha_i = 1.10
```

low positive row:

```math
1[\hat{y}^{EXP016}_i \le 20] \cdot 1[\hat{r}_i > 0]
\Rightarrow
\alpha_i = 0.80
```

negative residual row:

```math
1[\hat{r}_i \le Q_{0.05}(\hat{r})]
\Rightarrow
\alpha_i = 1.25
```

high segment:

```math
g_i
=
1[\hat{y}^{EXP016}_i \ge 40]
\cdot
1[pack\_pressure_i \ge Q_{0.75}(pack\_pressure)]
\cdot
1[\hat{r}_i \ge Q_{0.90}(\hat{r})]
\cdot
1[scenario\_time\_idx_i \ge 20]
```

```math
g_i = 1
\Rightarrow
\alpha_i = 1.45
```

segment-wise prediction:

```math
\hat{y}^{seg020}_i
=
\max
\left(
0,
\hat{y}^{EXP014}_i
+
\alpha_i \cdot clip(\hat{r}_i, -16, 32)
\right)
```

EXP-018 booster는 유지한다.

```math
b_i
=
0.50
\cdot
clip(\max(0, \hat{r}_i), 0, 8)
\cdot
g_i
```

최종 예측:

```math
\hat{y}^{EXP020}_i
=
\max(0, \hat{y}^{seg020}_i + b_i)
```

채택 후보:

```text
candidate = b1.10_low20a0.80_negq5a1.25_hi40pack_pressureq75_rq90t20a1.45_cap16_32_boost
```

EXP-019 대비 local 변화:

```math
\Delta_{scenario,EXP019}
=
8.747963 - 8.747884
=
+0.000079
```

EXP-018 대비 local 개선폭:

```math
\Delta_{scenario,EXP018}
=
8.747963 - 8.749363
=
-0.001400
```

EXP-019 대비 layout stress 변화:

```math
\Delta_{layout,EXP019}
=
8.780303 - 8.779854
=
+0.000449
```

현재 루트 `submission.csv`는 EXP-020 risk-reduced segment scaling 결과다.

```text
sha256 = d8003554ea040bca3b64b3021d96d9856215ab9e5ca791d13256936b5b3dfb20
```

EXP-020의 Public Score는 아직 미확인이다. 현재 확인된 최고 Public Score는 EXP-019의 `10.2056838241`이다.
