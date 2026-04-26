# EXP-019 Public Review

## 제출 결과

```text
EXP-019 segment-wise residual scaling
Public Score = 10.2056838241
```

직전 최고 기준:

```text
EXP-018 selective aggressive residual booster
Public Score = 10.2060559807
```

## 개선폭

```math
10.2056838241 - 10.2060559807
=
-0.0003721566
```

추가 비교:

```text
vs EXP-016 = -0.0009504429
vs EXP-009 = -0.0454348508
```

## 판단

EXP-019는 local scenario, layout stress, Public Score가 모두 같은 방향으로 개선됐다. 따라서 현재 최고 기준 모델로 채택한다.

다만 개선폭은 매우 작고, EXP-019 제출 파일은 EXP-018 대비 test row의 `31.208%`를 변경했다. Public에서는 이득이었지만 Private에서는 분산 리스크가 남아 있다.

## 다음 방향

1. EXP-019를 현재 기준 모델로 유지한다.
2. 같은 구조에서 high alpha, cap, booster를 약간 줄여 변경률과 max를 낮춘 후보를 검증한다.
3. residual model diversity는 다음 보조 ranking signal로 검토한다.
