# EXP-018 Selective Aggressive Residual Booster Results

## 목적

EXP-016의 Public 개선 방향을 유지하되, 전체 row에 더 강한 alpha를 적용하지 않고 고지연 과소예측 가능성이 높은 row만 선택적으로 보정한다.

## 방법

EXP-016 예측과 residual model 예측을 기준으로 아래 조건을 모두 만족하는 row에 추가 양의 correction을 적용했다.

```text
residual_prediction >= q90
EXP-016 prediction >= 40
pack_pressure >= q75
scenario_time_idx >= 20
beta = 0.50
additional_cap = 8
```

최종 후보:

```text
rq90_b40_pack_pressureq75_t20_bt0.50_cap8
```

## 결과

| metric | EXP-016 | EXP-018 | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.750421 | 8.749363 | -0.001058 |
| layout stress MAE | 8.783284 | 8.781616 | -0.001668 |

선택 비율:

| split | selected rate | rows |
| --- | ---: | ---: |
| train | 0.005048 | 1262 / 250000 |
| test | 0.008340 | 417 / 50000 |

test prediction distribution:

| metric | value |
| --- | ---: |
| mean | 19.303113 |
| p50 | 13.983145 |
| p95 | 38.844556 |
| p99 | 57.067927 |
| max | 90.091449 |

## 판단

EXP-018은 local scenario와 layout stress가 동시에 개선되어 제출 후보로 활성화한다. 다만 개선폭이 작고 test p99/max가 EXP-016보다 상승했으므로, Public 확인 전까지 확인된 최고 기준 모델은 EXP-016으로 유지한다.

## 제출 파일

```text
outputs/submissions/submission_exp018_selective_aggressive_residual_booster.csv
submission.csv
sha256 = 585e98c859a5df79ec3a14c4c72e0e115f1323ea47686d13d7fd65a86601672a
```

다음 액션은 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 확인하는 것이다.
