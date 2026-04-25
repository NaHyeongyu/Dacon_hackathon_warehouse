# EXP-014 Bin Residual Calibration Results

## 목적

EXP-012 selective tail gate가 Public에서 개선됐지만, 같은 gate를 더 강하게 미는 EXP-013은 리스크 대비 개선폭이 작았다.

EXP-014에서는 tail correction을 추가로 키우지 않고, EXP-012 예측의 남은 residual을 bin별 median으로 작게 보정했다.

## 가설

예측값 구간, 시나리오 시점, 패킹 압력 구간별로 체계적인 residual이 남아 있을 수 있다.

```math
r_i = y_i - \hat{y}^{EXP012}_i
```

bin별 보정값:

```math
b_g = median(r_i | i \in g)
```

최종 보정:

```math
\hat{y}^{cal}_i =
\max(0, \hat{y}^{EXP012}_i + \lambda \cdot clip(b_{g(i)}, -c, c))
```

검증 누수를 막기 위해 OOF calibration에서는 validation fold의 target을 해당 fold의 보정값 계산에 사용하지 않았다.

## 실행

명령:

```bash
make bin-residual-calibration
```

생성 산출물:

- `reports/bin_residual_calibration_summary.csv`
- `reports/bin_residual_calibration_summary.json`
- `reports/bin_residual_calibration_summary.md`
- `outputs/submissions/submission_exp014_bin_residual_calibration.csv`

## 선택 후보

선택 후보:

```text
pred_orders_time_s0.75_cap3.0
```

해석:

- bin: prediction band + `orders_per_pack_station` pressure bin + scenario time group
- shrinkage: `0.75`
- correction cap: `3.0`
- min bin count: `500`

## 결과

| metric | EXP-012 | EXP-014 selected | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.779961 | 8.773926 | -0.006035 |
| layout stress delta vs EXP-012 | 0.000000 | -0.004959 | -0.004959 |
| low5 MAE delta vs EXP-012 base | 0.000000 | -0.061545 | -0.061545 |
| test correction mean | 0.000000 | +0.014637 | +0.014637 |
| test correction p99 | 0.000000 | +1.752321 | +1.752321 |
| test p99 | 50.084304 | 50.105298 | +0.020994 |
| test max | 73.102839 | 75.352839 | +2.250000 |

제출 파일 sanity check:

- rows: `50,000`
- columns: `2`
- sample submission ID 순서 일치: `True`
- null prediction: `0`
- negative prediction: `0`
- changed rows vs EXP-012: `48,829` rows (`97.658%`)
- correction mean: `+0.014637`
- correction p99: `+1.752321`
- correction min/max: `-2.250000 / +2.250000`

## 판단

EXP-014는 제출 후보로 채택한다.

좋은 점:

- scenario MAE와 layout stress가 모두 EXP-012보다 개선됐다.
- 저지연 구간 MAE도 개선됐다.
- test p99는 거의 유지된다.
- 평균 보정은 매우 작아서 전체 scale을 크게 흔들지 않는다.

리스크:

- 거의 모든 row가 작은 보정을 받으므로, Public/Private 분포가 train residual 구조와 다르면 손해가 날 수 있다.
- test max는 `+2.25` 올라간다.

## 제출 상태

루트 `submission.csv`를 EXP-014 후보와 동일하게 전환했다.

```text
submission.csv
= outputs/submissions/submission_exp014_bin_residual_calibration.csv
```

SHA-256:

```text
2ddebbfc1ca4d3952e2e1ae3e562be1c35f6e079b7763800083d37e1c767564f
```

제출 후 Public Score를 확인한다.
