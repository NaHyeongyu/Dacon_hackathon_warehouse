# EXP-018 Public Review

## 제출 결과

```text
EXP-018 selective aggressive residual booster
Public Score = 10.2060559807
```

직전 최고 기준:

```text
EXP-016 refined residual stacking
Public Score = 10.2066342670
```

## 개선폭

```math
10.2060559807 - 10.2066342670
=
-0.0005782863
```

추가 비교:

```text
vs EXP-015 = -0.0045483392
vs EXP-009 = -0.0450626942
```

## 판단

EXP-018은 local scenario, layout stress, Public Score가 모두 같은 방향으로 개선됐다. 따라서 현재 최고 기준 모델로 채택한다.

다만 개선폭은 매우 작다. EXP-016 이후에는 residual correction 방향이 아직 유효하지만, 단일 selective gate를 더 세게 미는 방식만으로는 대폭 개선을 기대하기 어렵다.

## 다음 방향

1. EXP-018을 현재 기준 모델로 유지한다.
2. 같은 booster gate의 beta/cap 단순 강화는 보류한다.
3. 다음 실험은 `EXP-019 segment-wise residual scaling` 또는 residual model diversity를 우선한다.
