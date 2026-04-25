# EXP-008 Time Context Ablation Results

## 목적

`EXP-007 FS-04 + regression_l1 seed ensemble`이 Public Score `10.2519772928`로 현재 기준 모델이 됐다. 다음 개선은 FS-04의 time-context 구성을 줄이거나 바꿔서 과적합을 낮추는 방향으로 검증했다.

이번 실험은 제출 파일을 바꾸지 않는 validation-only 실험이다.

## 기준

| model | scenario MAE | layout MAE | Public Score |
| --- | ---: | ---: | ---: |
| EXP-007 FS-04 L1 seed ensemble | 8.799663 | 8.815271 | 10.2519772928 |
| FS-04 full single seed | 8.829092 | 8.841973 | - |

비교 기준은 single seed ablation이므로 `FS-04 full single seed`와 직접 비교한다.

## 후보

| candidate | 설명 |
| --- | --- |
| `FS04_full` | 현재 FS-04. lag/diff/rolling3/expanding 전체 사용 |
| `FS04_no_expanding` | expanding mean/max 제거 |
| `FS04_no_rolling` | rolling3 mean/max 제거 |
| `FS04_lag_diff_only` | lag1, diff_lag1만 유지 |
| `FS04_rolling2` | rolling3 대신 rolling2 사용 |
| `FS04_core15_full` | 핵심 15개 변수에만 full context 생성 |

## 결과

| candidate | scenario MAE | delta vs full | layout MAE | layout delta | features | test p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FS04_full` | 8.829092 | 0.000000 | 8.841973 | 0.000000 | 329 | 42.614815 |
| `FS04_no_expanding` | 8.977842 | +0.148751 | 8.986650 | +0.144677 | 261 | 41.765143 |
| `FS04_no_rolling` | 8.841823 | +0.012732 | 8.853589 | +0.011616 | 261 | 43.651109 |
| `FS04_lag_diff_only` | 9.037927 | +0.208835 | 9.043565 | +0.201592 | 193 | 42.101848 |
| `FS04_rolling2` | 8.833194 | +0.004103 | 8.835400 | -0.006573 | 329 | 42.165459 |
| `FS04_core15_full` | 8.813126 | -0.015966 | 8.840195 | -0.001778 | 215 | 43.460303 |

## 해석

1. `expanding`은 핵심이다.
   - 제거 시 scenario MAE가 `+0.148751`, layout MAE가 `+0.144677` 악화됐다.
   - feature importance에서도 `congestion_score_expanding_mean`, `max_zone_density_expanding_mean`, `pack_utilization_expanding_mean`이 상위권이었다.

2. `rolling3`은 보조 신호다.
   - 제거 시 scenario MAE `+0.012732`, layout MAE `+0.011616` 악화에 그쳤다.
   - 큰 핵심은 아니지만 full FS-04에는 도움이 된다.

3. `lag/diff`만으로는 부족하다.
   - scenario MAE가 `9.037927`까지 악화됐다.
   - 직전 변화보다 누적 문맥이 더 중요하다는 해석이 가능하다.

4. `rolling2`는 layout holdout에는 소폭 좋지만 scenario 기준은 full보다 나쁘다.
   - 타깃이 30분이라고 해서 최근 2개 slot만 보는 것이 항상 더 좋은 것은 아니다.

5. `core15_full`이 가장 유망하다.
   - feature 수를 `329 -> 215`로 줄이면서 scenario MAE가 `8.829092 -> 8.813126`으로 개선됐다.
   - layout holdout도 `8.841973 -> 8.840195`로 소폭 개선됐다.
   - test p99는 `43.460303`으로 현재 seed ensemble test p99 `43.384004`와 거의 같다.

## 판단

`FS04_core15_full`을 다음 후보로 올릴 가치가 있다. 다만 아직 single seed 결과라 바로 제출 파일을 바꾸지는 않는다.

다음 단계는 `FS04_core15_full + regression_l1 seed ensemble`을 현재 `EXP-007`과 같은 seeds `[42, 2024, 2025, 3407, 777]`로 실행하는 것이다.

후속 실행 결과:

- `EXP-009 FS04_core15_full + regression_l1 seed ensemble`을 실행했다.
- scenario MAE는 `8.792140`으로 현재 기준 `8.799663`보다 `-0.007523` 개선됐다.
- layout holdout MAE도 `8.798772`로 현재 기준 `8.815271`보다 `-0.016499` 개선됐다.
- 현재 루트 `submission.csv`는 EXP-009 후보로 갱신됐다.

채택 기준:

- seed ensemble scenario MAE가 현재 `8.799663`보다 낮아야 한다.
- layout holdout이 현재 `8.815271`보다 크게 나빠지면 보류한다.
- test p99가 현재 `43.384004` 주변에서 크게 흔들리지 않아야 한다.

## 산출물

- `reports/time_context_ablation_summary.csv`
- `reports/time_context_ablation_summary.json`
- `reports/time_context_ablation_summary.md`
- `reports/time_context_ablation_importance.csv`

루트 `submission.csv`는 변경하지 않았다.
