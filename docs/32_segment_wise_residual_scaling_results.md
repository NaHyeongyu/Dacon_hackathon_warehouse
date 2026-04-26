# EXP-019 Segment-Wise Residual Scaling Results

## 목적

EXP-018의 selective booster는 Public에서 소폭 개선됐지만 개선폭이 작았다. EXP-019는 residual correction을 모든 row에 동일하게 적용하지 않고, row 상태별로 scaling alpha를 다르게 주어 추가 개선을 노린다.

## 가설

- high prediction, high pressure, late time row는 EXP-016보다 더 강한 residual correction이 필요할 수 있다.
- low prediction 또는 negative residual prediction row는 correction을 약화하면 false positive 비용을 줄일 수 있다.
- EXP-018 booster는 매우 좁은 gate에서 개선됐으므로 segment-wise scaling 위에 선택적으로 유지할 수 있다.

## 채택 기준

```text
baseline = EXP-018 selective aggressive residual booster
Public baseline = 10.2060559807
```

- EXP-018 대비 scenario MAE 개선
- EXP-018 대비 layout stress 악화 +0.001 이하
- test p99 65 이하
- test max 105 이하
- low5 delta 과도 악화 없음

## 결과

실험 후보 수는 2,304개다.

선택 후보:

```text
b1.10_low25a0.80_negq10a1.25_hi40pack_pressureq75_rq90t20a1.65_cap16_32_boost
```

후보 해석:

```text
base_alpha = 1.10
low_positive: prediction <= 25 and residual_prediction > 0 -> alpha 0.80
negative_residual: residual_prediction <= q10 -> alpha 1.25
high_segment:
  EXP-016 prediction >= 40
  pack_pressure >= q75
  residual_prediction >= q90
  scenario_time_idx >= 20
  alpha = 1.65
cap_neg = 16
cap_pos = 32
EXP-018 booster = on
```

| metric | EXP-018 | EXP-019 | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.749363 | 8.747884 | -0.001479 |
| layout stress MAE | 8.781616 | 8.779854 | -0.001762 |

test prediction distribution:

| metric | value |
| --- | ---: |
| changed rate vs EXP-018 | 0.312080 |
| mean | 19.301179 |
| p50 | 13.955428 |
| p95 | 38.785243 |
| p99 | 57.949697 |
| max | 95.460754 |

## 판단

EXP-019는 local scenario, layout stress, low5가 모두 개선되어 제출 후보로 활성화한다. 다만 EXP-018 대비 test row의 31.2%가 바뀌고 max가 상승했으므로, Public 확인 전까지 확인된 최고 기준 모델은 EXP-018로 유지한다.

## Public Score

제출 결과:

```text
EXP-019 Public Score = 10.2056838241
EXP-018 Public Score = 10.2060559807
delta = -0.0003721566
```

EXP-019는 Public에서도 소폭 개선되어 현재 기준 모델로 채택한다. 단, 개선폭은 작고 test row 변경률이 높았으므로 다음 실험은 같은 구조에서 변경률과 max 리스크를 줄이는 방향이 우선이다.

## 제출 파일

```text
outputs/submissions/submission_exp019_segment_wise_residual_scaling.csv
submission.csv
sha256 = 6eeb599cf321e9147643b415bceb4bd2d0395387d06678f3e261edccaacfb841
```

현재 루트 `submission.csv`는 EXP-019 결과이며, 현재 확인된 최고 Public Score는 `10.2056838241`이다.
