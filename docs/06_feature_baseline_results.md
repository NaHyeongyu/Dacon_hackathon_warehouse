# EXP-001 Feature Baseline Results

## 실험 개요

`EXP-001: feature baseline split stress test`를 실행했다.

목적:

- feature 모델에서 Random KFold가 낙관적인지 확인
- `scenario_id` GroupKFold를 주 검증으로 둘 근거 확인
- `layout_info.csv`의 구조 피처가 도움이 되는지 확인

사용 모델:

- `LGBMRegressor`
- `objective=regression`
- `metric=mae`
- `n_estimators=300`
- `early_stopping_rounds=30`

주의:

- 최초 계획의 `regression_l1`, `n_estimators=1000`은 첫 split stress test 목적에는 너무 오래 걸려 중단했다.
- 이번 실험은 모델 튜닝이 아니라 검증 구조와 feature set의 상대 비교가 목적이다.
- 최종 모델 단계에서는 `regression_l1` 또는 MAE 계열 objective를 별도 비교한다.

## 실행 환경

환경과 패키지 전체 목록은 `reports/environment_versions.txt`에 저장했다.

핵심 버전:

- Python: 3.14.3
- numpy: 2.4.4
- pandas: 3.0.2
- scikit-learn: 1.8.0
- lightgbm: 4.6.0
- libomp: 22.1.4

macOS에서 LightGBM 로딩에 `libomp.dylib`가 필요해 `brew install libomp`로 설치했다.

## 결과 파일

- `reports/feature_baseline_summary.csv`
- `reports/feature_baseline_summary.json`
- `reports/feature_baseline_summary.md`
- `reports/environment_versions.txt`

## 요약 결과

| feature set | split | weighted MAE | fold std | 비고 |
| --- | --- | ---: | ---: | --- |
| FS-01 operation only | random_kfold | 9.634609 | 0.054731 | 참고용 |
| FS-01 operation only | scenario_group_kfold | 10.450925 | 0.079409 | 주 검증 |
| FS-01 operation only | layout_group_holdout | 10.461186 | 0.683980 | unseen layout stress |
| FS-02 operation + layout | random_kfold | 8.480070 | 0.053332 | 참고용 |
| FS-02 operation + layout | scenario_group_kfold | 9.852246 | 0.107040 | 주 검증 |
| FS-02 operation + layout | layout_group_holdout | 9.916942 | 0.795147 | unseen layout stress |

## Median Baseline 대비

이전 median baseline:

```text
scenario_group_kfold MAE = 14.610945
```

feature baseline:

```text
FS-01 scenario_group_kfold MAE = 10.450925
FS-02 scenario_group_kfold MAE = 9.852246
```

해석:

- 운영 피처만으로도 median baseline 대비 크게 개선됐다.
- layout 구조 피처를 추가하면 scenario 기준 MAE가 추가로 개선됐다.

## Random KFold 낙관 편향

FS-01:

```text
random_kfold MAE = 9.634609
scenario_group_kfold MAE = 10.450925
차이 = 0.816316
```

FS-02:

```text
random_kfold MAE = 8.480070
scenario_group_kfold MAE = 9.852246
차이 = 1.372176
```

해석:

- feature 모델에서는 Random KFold가 Scenario GroupKFold보다 확실히 낮은 MAE를 보였다.
- Random KFold는 validation fold마다 대부분의 scenario가 train에도 섞인다.
- 따라서 Random KFold는 이후 모델 선택의 주 지표로 쓰면 안 된다.

결론:

```text
scenario_id GroupKFold를 주 검증으로 둔 결정은 유지한다.
```

## layout_info 효과

Scenario GroupKFold:

```text
FS-01 = 10.450925
FS-02 = 9.852246
개선 = 0.598679
```

Layout Group Holdout:

```text
FS-01 = 10.461186
FS-02 = 9.916942
개선 = 0.544244
```

해석:

- layout 구조 피처는 scenario 기준과 layout holdout 기준 모두에서 개선됐다.
- 특히 layout holdout에서도 개선됐으므로, unseen layout 일반화에 도움이 될 가능성이 있다.
- raw `layout_id`를 쓰지 않고 구조 피처만 썼는데도 개선된 점이 중요하다.

결론:

```text
layout_info 구조 피처는 채택 후보로 둔다.
```

## 남은 리스크

### layout holdout fold 변동성

`layout_group_holdout`의 fold std가 크다.

```text
FS-01 std = 0.683980
FS-02 std = 0.795147
```

특히 fold 3이 어렵다.

```text
FS-01 layout fold 3 MAE = 11.583007
FS-02 layout fold 3 MAE = 11.250315
```

이는 layout별 target 분포 차이가 크거나 특정 layout 그룹이 어렵다는 신호다.

### Random KFold에서 best_iter가 끝까지 감

Random KFold는 두 feature set 모두 평균 best iteration이 300이다.

이는 validation이 너무 쉬워서 early stopping이 잘 걸리지 않았을 가능성이 있다.

반대로 scenario/layout split에서는 더 이른 iteration에서 멈춘다.

이 역시 Random KFold가 실제 일반화보다 낙관적일 수 있다는 신호다.

### objective

이번 실험은 속도 때문에 `objective=regression`을 사용했다.

MAE 대회이므로 최종 모델 단계에서는 아래를 별도 비교해야 한다.

- `objective=regression`
- `objective=regression_l1`
- target transform
- prediction clipping

## 현재 의사결정

검증 기준:

```text
주 지표 = scenario_group_kfold
보조 지표 = layout_group_holdout
참고 지표 = random_kfold
```

feature set:

```text
FS-02 operation + layout structure를 다음 baseline으로 사용
```

아직 하지 않을 것:

- raw `layout_id` 사용
- raw `scenario_id` 사용
- Public LB 제출
- 앙상블

## 다음 실험 후보

1. train/test-only layout의 `layout_info` 분포 차이 확인
2. 결측 패턴 분석
3. 핵심 비율 파생 변수 소수 추가
4. `regression` vs `regression_l1` objective 비교
5. `FS-02` 기준 feature importance 확인
