# EXP-012 Public Score Review

## 제출 결과

제출 파일:

```text
submission.csv
= outputs/submissions/submission_exp012_selective_tail_gate.csv
```

Public Score:

```text
10.2338212757
```

기존 최고:

```text
EXP-009 FS-04 core15 + regression_l1 seed ensemble
Public Score = 10.2511186749
```

개선폭:

```math
10.2338212757 - 10.2511186749
=
-0.0172973992
```

개선율:

```math
\frac{10.2511186749 - 10.2338212757}{10.2511186749}
\times 100
=
0.168737\%
```

## 판단

EXP-012를 현재 최고 Public 기준 모델로 채택한다.

이유:

- local scenario MAE 개선: `8.792140 -> 8.779961`
- layout stress MAE 개선: `8.832514 -> 8.815674`
- Public Score 개선: `10.2511186749 -> 10.2338212757`
- local/layout/Public 방향이 모두 일치한다.

## 해석

EXP-011의 단순 probability-weighted correction은 실패했지만, EXP-012의 selective gate는 유효했다.

핵심 차이:

- EXP-011: tail probability가 낮은 row에도 작은 보정이 넓게 퍼짐
- EXP-012: `orders_per_pack_station q90`, `base_pred >= 25`, `p_tail >= 0.35`로 보정 row를 제한

현재 선택 후보:

```text
tau45_regression_l1_p0.35_b25_orders_per_pack_stationq90_a0.10_hard
```

## 다음 실험 방향

다음은 EXP-012 주변부를 좁게 탐색한다.

우선 후보:

- `orders_per_pack_station` q85/q90/q92/q95
- `p_tail` cutoff `0.30/0.35/0.40`
- `base_pred` cutoff `23/25/27/30`
- `alpha` `0.07/0.10/0.13`
- `tau45 regression_l1` 우선, `tau50 regression_l1` 보조

보류:

- no-pressure gate 후보는 local scenario가 더 좋아도 test selected rate가 높아 Public 과적합 위험이 크다.
- max/p99를 크게 올리는 pack pressure q80 계열은 후순위로 둔다.
