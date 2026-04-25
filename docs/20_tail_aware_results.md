# EXP-011 Tail-Aware Two-Stage Results

## 목적

`EXP-010`에서 확인한 고지연 tail 과소예측을 직접 보정할 수 있는지 검증했다.

기준 모델:

- `EXP-009 FS-04 core15 + regression_l1 seed ensemble`
- Public Score: `10.2511186749`
- scenario OOF MAE: `8.792140`
- layout holdout MAE: `8.798772`

## 방법

기준 예측값은 `EXP-009`의 OOF/test prediction을 사용했다.

tail classifier:

```math
p_i = P(y_i \ge \tau | x_i)
```

tail regressor:

```math
\hat{y}^{tail}_i = f_{tail}(x_i)
```

보정식:

```math
\hat{y}^{final}_i =
\hat{y}^{base}_i
+ \alpha \cdot p_i \cdot max(0, \hat{y}^{tail}_i - \hat{y}^{base}_i)
```

검증 후보:

- threshold `tau`: `45`, `50`, `60`
- tail regressor objective: `regression_l1`, `quantile_q60`, `quantile_q70`
- alpha: `0.05`, `0.10`, `0.20`, `0.30`, `0.50`

layout holdout은 계산량을 줄이기 위해 scenario 상위 후보 4개 pair만 단일 seed base 기준으로 stress test했다.

## 실행

명령:

```bash
make tail-aware
```

생성 산출물:

- `reports/tail_aware_summary.csv`
- `reports/tail_aware_summary.json`
- `reports/tail_aware_summary.md`

`submission_exp011_tail_aware_two_stage.csv`는 생성되지 않았다. 보수 게이트를 통과한 후보가 없었기 때문이다.

루트 `submission.csv`는 변경하지 않았다.

## 결과

### Top Scenario Candidates

| candidate | scenario MAE | delta | tail50 delta | low5 delta | test p99 | layout delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base EXP-009 | 8.792140 | 0.000000 | 0.000000 | 0.000000 | 44.153254 | 0.000000 |
| `tau60_regression_l1_a0.05` | 8.794652 | +0.002512 | -0.456753 | +0.145398 | 45.032811 | +0.001075 |
| `tau60_quantile_q60_a0.05` | 8.794913 | +0.002773 | -0.509269 | +0.159883 | 45.133995 | +0.001244 |
| `tau50_regression_l1_a0.05` | 8.795197 | +0.003057 | -0.554731 | +0.171579 | 45.209435 | +0.002087 |
| `tau45_regression_l1_a0.05` | 8.795272 | +0.003132 | -0.620233 | +0.182427 | 45.361703 | +0.001540 |

가장 좋은 후보도 scenario MAE가 `+0.002512` 악화됐다.

layout stress에서도 같은 방향으로 악화됐다.

### 왜 실패했는가

best 후보 `tau60_regression_l1_a0.05` 기준:

- `target >= 50` MAE는 `-0.456753` 개선
- `target < 5` MAE는 `+0.145398` 악화

기여도 관점:

```math
0.07952 \cdot (-0.456753) \approx -0.0363
```

```math
0.300196 \cdot (+0.145398) \approx +0.0436
```

tail 개선보다 저지연 구간 악화 기여가 더 컸다. 중간 구간까지 합치면 전체 MAE는 `+0.002512` 악화된다.

즉, 현재 classifier probability를 그대로 곱하는 방식은 tail row를 충분히 선별하지 못하고, 저지연 row에도 작은 양의 보정을 퍼뜨린다.

## 결론

이번 형태의 tail-aware two-stage correction은 채택하지 않는다.

판단:

- 고지연 tail 문제는 실제로 존재한다.
- 하지만 tail 보정은 "얼마나 올릴지"보다 "어떤 row만 올릴지"가 더 중요하다.
- 현재 방식은 false positive correction 비용이 tail 개선보다 크다.
- 루트 `submission.csv`는 기존 `EXP-009`로 유지한다.

## 다음 가설

다음 실험은 더 선택적인 gate가 필요하다.

후보 보정식:

```math
g_i =
1[p_i \ge c_p]
\cdot 1[\hat{y}^{base}_i \ge c_b]
\cdot 1[pressure_i \ge c_{pressure}]
```

```math
\hat{y}^{final}_i =
\hat{y}^{base}_i
+ \alpha \cdot g_i \cdot max(0, \hat{y}^{tail}_i - \hat{y}^{base}_i)
```

우선 후보:

- probability cutoff: `0.25`, `0.35`, `0.45`, `0.55`
- base prediction cutoff: `25`, `30`, `35`
- pressure gate: `orders_per_pack_station`, `pack_pressure`, `loading_dock_util` 상위 quantile
- alpha: `0.05`, `0.10`, `0.20`

대안:

- tail classifier를 calibration 용도가 아니라 ranking 용도로만 사용한다.
- 보정 대상 row 비율을 test/train 모두에서 `1~5%` 수준으로 제한한다.
- 또는 tail 보정 대신 `base prediction x time_idx x pressure` bin별 residual median calibration을 먼저 검증한다.
