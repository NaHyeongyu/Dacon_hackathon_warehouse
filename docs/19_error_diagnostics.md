# EXP-010 Error Diagnostics

## 목적

현재 기준 모델 `EXP-009 FS-04 core15 + regression_l1 seed ensemble`의 남은 오차를 분해했다.

목표는 바로 제출 파일을 바꾸는 것이 아니라, 다음 대폭 개선 실험을 고르기 위한 근거를 만드는 것이다.

## 실행

명령:

```bash
make error-diagnostics
```

생성 산출물:

- `reports/error_diagnostics_summary.csv`
- `reports/error_diagnostics_summary.json`
- `reports/error_diagnostics_summary.md`
- `reports/error_diagnostics_oof.csv`
- `reports/error_diagnostics_scenario_summary.csv`
- `reports/error_diagnostics_test_shift.csv`

검증:

- `py_compile`: 통과
- `make error-diagnostics`: 통과
- OOF MAE: `8.792140`
- OOF bias `prediction - target`: `-3.600079`
- 루트 `submission.csv`는 변경하지 않음

## 계산식

각 row의 residual은 아래처럼 둔다.

```math
e_i = \hat{y}_i - y_i
```

```math
MAE = \frac{1}{N}\sum_{i=1}^{N}|e_i|
```

그룹별 MAE 기여도는 아래처럼 계산한다.

```math
C_g = \frac{n_g}{N} \cdot MAE_g
```

따라서 전체 MAE는 그룹 기여도의 합이다.

```math
MAE = \sum_g C_g
```

## 핵심 결과

### Target Band

| target band | rows | row share | MAE | MAE contribution | bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[50,inf)` | 19,880 | 7.952% | 52.082622 | 4.141610 | -52.082273 |
| `[20,50)` | 57,487 | 22.995% | 8.337690 | 1.917235 | -2.379036 |
| `[10,20)` | 40,048 | 16.019% | 7.154960 | 1.146167 | 1.423569 |
| `[0,5)` | 75,049 | 30.020% | 3.070538 | 0.921763 | 2.791851 |
| `[5,10)` | 57,536 | 23.014% | 2.891078 | 0.665364 | 0.097376 |

판단:

- 실제 지연 `50분 이상` 구간은 전체의 `7.95%`뿐이지만 전체 MAE `8.792140` 중 `4.141610`을 만든다.
- 이 구간의 실제 평균은 `84.758341`, 예측 평균은 `32.676068`이다.
- 현재 모델은 고지연 tail을 거의 구조적으로 과소예측한다.
- 반대로 `[0,5)` 구간은 평균 `+2.791851` 과대예측이다.
- 따라서 전체 예측을 단순히 올리는 scale 보정은 저지연 구간을 망가뜨릴 가능성이 높다.

### Prediction Tail

OOF 예측 분포:

- train target mean: `18.962296`
- OOF prediction mean: `15.362216`
- target p90: `45.243711`
- target p95: `60.792706`
- target p99: `120.854721`
- prediction p99: `41.994207`
- prediction max: `73.740774`

실제 `target >= 50`인 row에서 예측값:

- prediction median: `33.864896`
- prediction p90: `39.854942`
- prediction p95: `43.655656`
- prediction p99: `50.571999`

판단:

- 실제 tail row 대부분이 30~40분대 예측에 눌려 있다.
- 이전의 단순 regression blending은 Public에서 이득이 없었지만, 그 실험은 tail row를 정확히 식별해서 올린 것이 아니었다.
- 다음 실험은 전체 scale 보정보다 tail probability로 gated correction을 해야 한다.

### Time Index

가장 나쁜 시간대:

| time_idx | MAE | bias | target_mean | pred_mean |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 10.454524 | -5.052317 | 21.860795 | 16.808477 |
| 22 | 10.431093 | -4.899431 | 21.693194 | 16.793763 |
| 20 | 10.369913 | -5.135918 | 21.806259 | 16.670341 |
| 21 | 10.345669 | -4.924915 | 21.740667 | 16.815752 |
| 23 | 10.255004 | -4.855615 | 21.586646 | 16.731031 |
| 19 | 10.223825 | -5.006602 | 21.551530 | 16.544928 |

판단:

- 후반 time index에서 tail 비율이 높고 과소예측도 크다.
- 하지만 time index만의 문제라기보다, 시간이 갈수록 병목이 누적되어 tail이 늘어나는 구조로 보는 것이 맞다.
- time calibration은 보조 실험으로 유효하지만, 단독으로는 `[50,inf)` 오차를 충분히 해결하기 어렵다.

### Pressure Feature Band

가장 나쁜 feature band:

| feature | band | rows | MAE | bias | target_mean | pred_mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `orders_per_pack_station` | q5 | 21,993 | 28.875952 | -15.236194 | 47.582779 | 32.346584 |
| `pack_pressure` | q5 | 19,435 | 19.942604 | -10.268146 | 30.964980 | 20.696834 |
| `pack_utilization` | q4 | 55,103 | 17.035774 | -8.974246 | 26.609228 | 17.634982 |
| `robot_active` | q5 | 24,287 | 16.767334 | -8.441587 | 26.875315 | 18.433728 |
| `order_inflow_15m` | q5 | 21,895 | 15.607004 | -6.388200 | 33.772162 | 27.383962 |
| `loading_dock_util` | q5 | 22,046 | 15.228287 | -6.463144 | 31.475220 | 25.012076 |
| `urgent_order_ratio` | q5 | 22,004 | 15.139603 | -6.659888 | 31.404469 | 24.744581 |

판단:

- 패킹 처리 압력, 도크 사용률, 주문 유입, 긴급 주문 비율이 높은 구간에서 과소예측이 크다.
- `orders_per_pack_station` 상위 구간은 특히 강하다.
- 다음 모델은 tail 여부를 단순 target threshold로만 볼 것이 아니라, packing pressure 계열 feature를 중심으로 gated correction을 설계해야 한다.

### Test Shift

test는 train보다 운영 압력이 높다.

| feature | train mean | test mean | delta |
| --- | ---: | ---: | ---: |
| `order_inflow_15m` | 94.585662 | 131.676343 | +37.090681 |
| `unique_sku_15m` | 108.275673 | 140.775678 | +32.500005 |
| `robot_active` | 13.379388 | 17.122220 | +3.742832 |
| `charge_queue_length` | 2.632955 | 4.025957 | +1.393002 |
| `congestion_score` | 9.985956 | 12.696899 | +2.710943 |
| `orders_per_pack_station` | 13.006280 | 17.795769 | +4.789488 |
| `pack_pressure` | 50.535867 | 69.809151 | +19.273283 |

test prediction:

- train OOF prediction mean: `15.362216`
- test prediction mean: `18.839790`
- test prediction p99: `44.153254`

판단:

- test 예측 평균은 train OOF보다 올라갔지만, p99는 여전히 40분대 중반이다.
- train에서 실제 p99가 `120.854721`인 것을 보면, test의 고압력 구간에서 hidden target tail이 존재할 경우 현재 모델은 계속 낮게 볼 가능성이 있다.

## 결론

가장 큰 손실 원인은 고지연 tail 과소예측이다.

다만 저지연 구간은 이미 과대예측이므로, 단순히 전체 예측값을 올리면 MAE가 악화될 수 있다. 다음 실험은 아래 순서가 합리적이다.

1. `EXP-011 tail-aware two-stage correction`
2. `EXP-012 time-index calibration`
3. `EXP-013 OOF residual correction / stacking`

`EXP-011` 후보 수식:

```math
p_i = P(y_i \ge \tau | x_i)
```

```math
\hat{y}^{tail}_i = f_{tail}(x_i)
```

```math
\hat{y}^{final}_i =
\hat{y}^{base}_i + \alpha \cdot p_i \cdot max(0, \hat{y}^{tail}_i - \hat{y}^{base}_i)
```

검증 후보:

- tail threshold `tau`: `45`, `50`, `60`
- alpha: `0.10`, `0.20`, `0.30`, `0.50`
- tail model objective: `regression_l1`, `quantile alpha=0.60`, `quantile alpha=0.70`
- 채택 기준: scenario MAE와 layout holdout이 동시에 개선되고, test p99/max가 비정상적으로 튀지 않아야 한다.

보류:

- 전역 scale-up
- Public 점수 하나에 맞춘 수동 보정
- 미래 row context
