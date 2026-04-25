# EXP-012 Selective Tail Gate Results

## 목적

`EXP-011`의 실패 원인은 tail 보정 방향이 아니라 보정 대상 row가 너무 넓었던 것이다.

`EXP-012`에서는 tail classifier/regressor는 유지하되, 아래 gate를 추가해 false positive correction을 줄였다.

## 수식

gate:

```math
g_i =
1[p_i \ge c_p]
\cdot
1[\hat{y}^{base}_i \ge c_b]
\cdot
1[pressure_i \ge c_{pressure}]
```

보정:

```math
\hat{y}^{final}_i =
\hat{y}^{base}_i
+
\alpha \cdot g_i \cdot max(0, \hat{y}^{tail}_i - \hat{y}^{base}_i)
```

비교한 후보:

- tail pair: `(60, regression_l1)`, `(50, regression_l1)`, `(45, regression_l1)`, `(60, quantile_q60)`
- probability cutoff: `0.25`, `0.35`, `0.45`, `0.55`
- base prediction cutoff: `25`, `30`, `35`
- pressure gate: 없음, `orders_per_pack_station`, `pack_pressure`, `loading_dock_util`의 상위 quantile
- alpha: `0.05`, `0.10`, `0.20`
- weight mode: `hard`, `probability`

## 실행

명령:

```bash
make selective-tail-gate
```

생성 산출물:

- `reports/selective_tail_gate_summary.csv`
- `reports/selective_tail_gate_summary.json`
- `reports/selective_tail_gate_summary.md`
- `outputs/submissions/submission_exp012_selective_tail_gate.csv`

루트 `submission.csv`는 변경하지 않았다.

## 선택 후보

선택된 후보:

```text
tau45_regression_l1_p0.35_b25_orders_per_pack_stationq90_a0.10_hard
```

해석:

- tail threshold: `45`
- tail regressor objective: `regression_l1`
- tail probability cutoff: `0.35`
- base prediction cutoff: `25`
- pressure gate: `orders_per_pack_station` train q90 이상
- correction alpha: `0.10`
- weight mode: `hard`

## 결과

| metric | EXP-009 base | EXP-012 selected | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.792140 | 8.779961 | -0.012179 |
| layout stress MAE | 8.832514 | 8.815674 | -0.016840 |
| target >= 50 MAE delta | 0.000000 | -1.046584 | -1.046584 |
| target < 5 MAE delta | 0.000000 | +0.104112 | +0.104112 |
| train selected rate | 0.0000 | 0.0456 | +0.0456 |
| test selected rate | 0.0000 | 0.0745 | +0.0745 |
| test p99 | 44.153254 | 50.084304 | +5.931050 |
| test max | 65.180132 | 73.102839 | +7.922707 |

제출 파일 sanity check:

- rows: `50,000`
- columns: `2`
- sample submission ID 순서 일치: `True`
- null prediction: `0`
- negative prediction: `0`
- changed test rows vs EXP-009: `3,727` rows (`7.454%`)
- correction mean: `+0.310326`
- correction p99: `+6.323255`
- correction max: `+11.229032`

## 판단

EXP-012는 로컬 기준으로 제출 후보가 될 수 있다.

좋은 점:

- scenario MAE와 layout stress MAE가 모두 개선됐다.
- EXP-011과 달리 보정 대상을 `orders_per_pack_station` q90 이상으로 좁혔다.
- test prediction p99는 `50.084304`로 올라갔지만 max `73.102839`라 과도한 폭발은 아니다.

리스크:

- `target < 5` 구간 MAE가 `+0.104112` 악화된다.
- test selected rate `7.454%`가 train selected rate `4.5552%`보다 높다. test가 더 어려운 분포라는 기존 분석과 맞지만, Public split에서 false positive가 많으면 악화될 수 있다.
- layout stress는 단일 seed base 기준이다. 완전한 5-seed layout ensemble 검증은 아직 아니다.

## 제출 판단

초기 생성 시점에는 루트 `submission.csv`를 안전하게 EXP-009로 유지했다.

제출 실험을 한다면 아래 파일을 사용한다.

```text
outputs/submissions/submission_exp012_selective_tail_gate.csv
```

현재 기준으로는 "제출해볼 만한 후보"지만, EXP-009를 대체 확정할 수는 없다. Public Score 확인 후 채택 여부를 결정한다.

이후 제출 진행 결정에 따라 루트 `submission.csv`를 EXP-012 후보와 동일하게 전환했다.

```text
submission.csv
= outputs/submissions/submission_exp012_selective_tail_gate.csv
```

전환 후 SHA-256:

```text
e188a8c90d04f5ba83929a0609058522bc4009f17c7b5563bf9662cd215e34b0
```

## Public Score

사용자 제출 결과:

```text
10.2338212757
```

기존 최고 `EXP-009` Public Score:

```text
10.2511186749
```

개선폭:

```math
10.2338212757 - 10.2511186749
=
-0.0172973992
```

판단:

- EXP-012는 Public에서도 개선됐다.
- 현재 최고 Public 기준 모델로 채택한다.
- 다음 실험은 EXP-012 selective gate 주변부를 좁게 탐색한다.

## 다음 후보

EXP-012 Public이 개선되면:

- 같은 selective gate를 seed ensemble tail model로 확장한다.
- `orders_per_pack_station q80/q90`, `tau45/tau50` 주변을 더 좁게 탐색한다.

EXP-012 Public이 악화되면:

- tail post-correction은 보류한다.
- `base_pred x time_idx x pressure` bin별 residual median calibration으로 이동한다.
