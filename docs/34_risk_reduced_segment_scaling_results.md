# EXP-020 Risk-Reduced Segment Scaling Results

## 목적

EXP-019는 Public에서 소폭 개선됐지만 test row 변경률과 test max가 올라갔다. EXP-020은 EXP-019 구조를 유지하되 high alpha, negative alpha, low positive cutoff, booster 여부를 조정해 리스크를 낮춘 후보를 찾는다.

## 기준

```text
current best = EXP-019 segment-wise residual scaling
Public Score = 10.2056838241
```

## 채택 기준

- EXP-018 대비 scenario MAE 개선
- EXP-019 대비 scenario MAE 손실 +0.00075 이하
- EXP-019 대비 layout stress 악화 +0.001 이하
- test max 94 이하 후보 우선
- EXP-018 대비 changed rate 0.25 이하 후보 우선

## 결과

실험 후보 수는 4,608개다.

선택 후보:

```text
b1.10_low20a0.80_negq5a1.25_hi40pack_pressureq75_rq90t20a1.45_cap16_32_boost
```

후보 해석:

```text
base_alpha = 1.10
low_positive: prediction <= 20 and residual_prediction > 0 -> alpha 0.80
negative_residual: residual_prediction <= q05 -> alpha 1.25
high_segment:
  EXP-016 prediction >= 40
  pack_pressure >= q75
  residual_prediction >= q90
  scenario_time_idx >= 20
  alpha = 1.45
cap_neg = 16
cap_pos = 32
EXP-018 booster = on
```

| metric | EXP-019 | EXP-020 | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.747884 | 8.747963 | +0.000079 |
| layout stress MAE | 8.779854 | 8.780303 | +0.000449 |

EXP-018 대비:

| metric | EXP-020 delta |
| --- | ---: |
| scenario MAE | -0.001400 |
| layout stress MAE | -0.001313 |

test prediction distribution:

| metric | EXP-019 | EXP-020 |
| --- | ---: | ---: |
| changed rate vs EXP-018 | 0.312080 | 0.247660 |
| changed rate vs EXP-019 | 0.000000 | 0.072760 |
| mean | 19.301179 | 19.298737 |
| p50 | 13.955428 | 13.962226 |
| p95 | 38.785243 | 38.797961 |
| p99 | 57.949697 | 57.569044 |
| max | 95.460754 | 93.508280 |

## 판단

EXP-020은 EXP-019 대비 local MAE가 아주 소폭 악화되지만, EXP-018 대비 개선은 유지하면서 changed rate와 test max를 낮춘다. Public 확인 전까지 기준 모델은 EXP-019로 유지하고, 루트 `submission.csv`만 EXP-020 제출 후보로 전환한다.

## 제출 파일

```text
outputs/submissions/submission_exp020_risk_reduced_segment_scaling.csv
submission.csv
sha256 = d8003554ea040bca3b64b3021d96d9856215ab9e5ca791d13256936b5b3dfb20
```

다음 액션은 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 확인하는 것이다.
