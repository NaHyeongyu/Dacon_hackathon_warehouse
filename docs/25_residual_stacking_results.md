# EXP-015 Residual Stacking Results

## 목적

EXP-014는 bin별 residual median으로 작은 보정을 적용했다.

EXP-015는 더 큰 개선을 노리기 위해, EXP-014 예측의 남은 residual을 별도 LightGBM residual model로 학습했다.

## 가설

EXP-014 이후에도 아래 residual이 비선형 구조를 가진다고 본다.

```math
r_i = y_i - \hat{y}^{EXP014}_i
```

2차 모델은 현재 예측값과 핵심 운영 압력 feature를 함께 사용해 residual을 예측한다.

```math
\hat{r}_i = h(\hat{y}^{EXP014}_i, x_i)
```

최종 예측은 보정 강도와 cap으로 제한한다.

```math
\hat{y}^{EXP015}_i
=
\max
\left(
0,
\hat{y}^{EXP014}_i
+
\alpha \cdot clip(\hat{r}_i, -c_{neg}, c_{pos})
\right)
```

OOF residual을 사용해 2차 모델을 학습했기 때문에, validation row의 target이 해당 row의 1차 예측 생성에 직접 들어가지 않는다.

## 실행

명령:

```bash
make residual-stacking
```

생성 산출물:

- `reports/residual_stacking_summary.csv`
- `reports/residual_stacking_summary.json`
- `reports/residual_stacking_summary.md`
- `outputs/submissions/submission_exp015_residual_stacking.csv`

## 선택 후보

```text
candidate = compact_l1_a0.75_cap8_16
feature_set = compact pressure/time/meta features
objective = regression_l1
alpha = 0.75
cap_neg = 8
cap_pos = 16
```

## 결과

| metric | EXP-014 | EXP-015 selected | delta |
| --- | ---: | ---: | ---: |
| scenario MAE | 8.773926 | 8.752667 | -0.021258 |
| layout stress MAE | 8.810715 | 8.785220 | -0.025495 |
| low5 delta vs EXP-014 | 0.000000 | +0.000801 | +0.000801 |
| test correction mean | 0.000000 | +0.078689 | +0.078689 |
| test correction p99 | 0.000000 | +4.228131 | +4.228131 |
| test p99 | 50.105298 | 54.260126 | +4.154828 |
| test max | 75.352839 | 82.674619 | +7.321780 |

제출 파일 sanity check:

- rows: `50,000`
- columns: `2`
- sample submission ID 순서 일치: `True`
- null prediction: `0`
- negative prediction: `0`
- SHA-256: `391dc82f0c0baea7e2ee92935fa13128ce6af3aa45e90a518e64416460caea79`

## 판단

EXP-015는 제출 후보로 채택한다.

좋은 점:

- EXP-014 대비 scenario MAE 개선폭이 `-0.021258`로 크다.
- layout stress도 `-0.025495` 개선되어 local overfit 신호가 약하다.
- 저지연 구간 악화가 거의 없다.

리스크:

- test p99와 max가 EXP-014보다 올라간다.
- residual model은 post-correction보다 과적합 위험이 크다.
- Public Score 확인 전까지 현재 확인된 최고 Public은 EXP-012 `10.2338212757`로 유지한다.

## 제출 상태

루트 `submission.csv`를 EXP-015 후보와 동일하게 전환했다.

```text
submission.csv
= outputs/submissions/submission_exp015_residual_stacking.csv
```

## Public Score

사용자가 공유한 Public Score:

```text
10.2106043199
```

EXP-012 기존 최고 `10.2338212757` 대비 개선폭:

```math
10.2106043199 - 10.2338212757
=
-0.0232169558
```

EXP-015를 현재 기준 모델로 채택한다.
