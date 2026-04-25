# EXP-013 Refined Selective Tail Gate Results

## 목적

EXP-012가 Public에서 개선됐으므로, 같은 selective gate 주변부를 좁게 탐색했다.

현재 기준:

- 기준 모델: `EXP-012 selective tail gate`
- Public Score: `10.2338212757`
- EXP-012 local scenario MAE: `8.779961`
- EXP-012 layout stress MAE: `8.815674`

## 탐색 범위

EXP-012 선택 후보 주변만 비교했다.

- tail pair: `(45, regression_l1)`, `(50, regression_l1)`
- probability cutoff: `0.30`, `0.35`, `0.40`
- base prediction cutoff: `23`, `25`, `27`, `30`
- pressure gate: `orders_per_pack_station` q85/q88/q90/q92/q95
- alpha: `0.07`, `0.10`, `0.13`
- weight mode: `hard`, `probability`

## 실행

명령:

```bash
make refined-selective-tail-gate
```

생성 산출물:

- `reports/refined_selective_tail_gate_summary.csv`
- `reports/refined_selective_tail_gate_summary.json`
- `reports/refined_selective_tail_gate_summary.md`

제출 파일은 생성하지 않았다.

## 결과

가장 좋은 scenario 후보:

```text
tau45_regression_l1_p0.35_b23_orders_per_pack_stationq90_a0.13_hard
```

| metric | EXP-012 | EXP-013 best scenario | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.779961 | 8.778738 | -0.001223 |
| layout stress delta vs EXP-012 | 0.000000 | -0.002053 | -0.002053 |
| train selected rate | 0.0456 | 0.0468 | +0.0012 |
| test selected rate | 0.0745 | 0.0761 | +0.0016 |
| low5 MAE delta vs base | +0.104112 | +0.144589 | +0.040477 |
| test p99 | 50.084304 | 51.848419 | +1.764115 |
| test max | 73.102839 | 75.479652 | +2.376813 |

## 판단

EXP-013은 제출 후보로 채택하지 않는다.

이유:

- local scenario와 layout stress는 EXP-012보다 더 좋아졌다.
- 하지만 개선폭은 `-0.001223`으로 작다.
- 반면 저지연 구간 비용과 test p99/max 상승은 EXP-012보다 커졌다.
- Public에서 EXP-012가 이미 개선된 상황이므로, 이 정도 local 이득으로 더 공격적인 tail 상승을 제출하는 것은 리스크 대비 이득이 작다.

안전 후보:

- `a0.10` 계열은 EXP-012보다 아주 소폭 좋아지고 p99/max가 유지된다.
- 하지만 local 개선폭이 `-0.000873` 이하로 매우 작아 Public 흔들림 범위에 묻힐 가능성이 높다.

## 결론

루트 `submission.csv`는 EXP-012로 유지한다.

다음 실험은 같은 post-correction을 더 밀기보다, 아래 중 하나가 낫다.

1. `EXP-014 bin residual median calibration`
2. EXP-012 gate를 5-seed/full layout 방식으로 더 안정 검증
3. selective gate를 제출 반복하지 말고 Private 안정성 관점에서 현 상태 유지

추천은 `EXP-014 bin residual median calibration`이다.
