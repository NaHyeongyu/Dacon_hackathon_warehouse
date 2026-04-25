# EXP-016 Public Score Review

## 제출 결과

사용자가 공유한 EXP-016 Public Score:

```text
10.206634267
```

비교 기준:

| model | Public Score |
| --- | ---: |
| EXP-012 selective tail gate | 10.2338212757 |
| EXP-015 residual stacking | 10.2106043199 |
| EXP-016 refined residual stacking | 10.2066342670 |

## 개선폭

EXP-015 대비:

```math
10.2066342670 - 10.2106043199
=
-0.0039700529
```

EXP-012 대비:

```math
10.2066342670 - 10.2338212757
=
-0.0271870087
```

EXP-009 대비:

```math
10.2066342670 - 10.2511186749
=
-0.0444844079
```

EXP-015 대비 개선율:

```math
\frac{-0.0039700529}{10.2106043199}
\times
100
=
-0.038882\%
```

## 판단

EXP-016은 새 기준 모델로 채택한다.

이유:

- EXP-015 대비 local scenario MAE가 `-0.002246` 개선됐다.
- EXP-015 대비 layout stress MAE도 `-0.001936` 개선됐다.
- Public Score도 EXP-015 대비 `-0.0039700529` 개선됐다.
- 강화한 residual correction 방향이 Public에서도 유효했다.

리스크:

- 개선폭은 EXP-015보다 작다.
- test p99/max가 EXP-015보다 높아졌기 때문에, 추가 강화는 tail 과보정 위험이 커진다.

## 다음 실험 방향

EXP-016을 기준으로 바로 alpha를 더 올리기보다는 먼저 잔차를 다시 진단한다.

우선순위:

1. EXP-016 OOF residual을 target band, time band, pressure band로 재진단한다.
2. 아직 고지연 tail 과소예측이 남아 있으면 `alpha 1.15~1.30` 주변을 제한적으로 탐색한다.
3. 저지연 구간이 악화되기 시작했다면 tail segment에만 강화하고 low segment는 EXP-016 또는 EXP-015 값을 유지하는 selective residual correction을 검토한다.

현재 루트 `submission.csv`는 EXP-016 후보 파일이다.
