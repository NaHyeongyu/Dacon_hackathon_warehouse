# EXP-016 Refined Residual Stacking Results

## 목적

EXP-015 residual stacking이 Public에서 개선됐으므로, 같은 구조에서 correction 강도를 더 촘촘히 탐색했다.

목표는 새 모델 구조를 바꾸는 것이 아니라 `compact_l1` residual model은 유지하고, `alpha`와 residual correction cap을 강화해 추가 개선 후보를 찾는 것이다.

## 기준

현재 Public 최고:

```text
EXP-015 residual stacking
Public Score = 10.2106043199
```

EXP-015 local:

```text
scenario MAE = 8.752667
layout stress MAE = 8.785220
```

## 실행

명령:

```bash
make refined-residual-stacking
```

생성 산출물:

- `reports/refined_residual_stacking_summary.csv`
- `reports/refined_residual_stacking_summary.json`
- `reports/refined_residual_stacking_summary.md`
- `outputs/submissions/submission_exp016_refined_residual_stacking.csv`

## 선택 후보

```text
candidate = compact_l1_a1.10_cap12_24
alpha = 1.10
cap_neg = 12
cap_pos = 24
```

## 결과

| metric | EXP-015 | EXP-016 selected | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.752667 | 8.750421 | -0.002246 |
| layout stress MAE | 8.785220 | 8.783284 | -0.001936 |
| test mean | 19.243442 | 19.280256 | +0.036814 |
| test p99 | 54.260126 | 56.345601 | +2.085475 |
| test max | 82.674619 | 86.091449 | +3.416830 |

EXP-015 대비 correction:

- changed rows: `49,984`
- changed rate: `99.968%`
- correction mean: `+0.036814`
- correction p95: `+0.511895`
- correction p99: `+1.973128`
- correction min/max: `-1.620544 / +5.451244`

제출 파일 sanity check:

- rows: `50,000`
- columns: `2`
- sample submission ID 순서 일치: `True`
- null prediction: `0`
- negative prediction: `0`
- SHA-256: `6b211a32802227f76541dce7fbffa6444c5caf90cb2e0287a33bceb79c6250a6`

## 판단

EXP-016은 제출 후보로 채택한다.

좋은 점:

- EXP-015 대비 scenario와 layout stress가 모두 개선됐다.
- correction 평균은 `+0.036814`로 작다.
- Public에서 EXP-015의 residual stacking 방향이 이미 유효했다.

리스크:

- 개선폭은 EXP-015만큼 크지 않고 `-0.002246` 수준이다.
- test p99와 max가 더 올라가므로 tail 과보정 위험이 있다.
- 현재 확인된 최고 Public은 아직 EXP-015 `10.2106043199`다.

## 제출 상태

루트 `submission.csv`를 EXP-016 후보와 동일하게 전환했다.

```text
submission.csv
= outputs/submissions/submission_exp016_refined_residual_stacking.csv
```

## Public Score

사용자가 공유한 Public Score:

```text
10.206634267
```

EXP-015 기존 최고 `10.2106043199` 대비 개선폭:

```math
10.2066342670 - 10.2106043199
=
-0.0039700529
```

EXP-016을 현재 기준 모델로 채택한다.
