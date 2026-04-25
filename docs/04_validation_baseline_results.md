# Validation Baseline Results

## 실험 목적

검증 방향을 실제 코드로 구현하고, 이후 모델 실험과 비교할 기준선을 만든다.

이번 실험은 feature를 사용하는 모델이 아니라 fold별 train target 중앙값을 예측하는 상수 baseline이다.

```text
yhat_valid = median(y_train_fold)
metric = MAE
```

따라서 이번 결과는 모델링 성능 평가라기보다 아래 항목을 확인하기 위한 기준선이다.

- split별 fold 구성
- train/valid 간 `scenario_id` 겹침 여부
- train/valid 간 `layout_id` 겹침 여부
- fold별 target 분포 난이도
- 이후 모델이 최소한 넘어야 할 median baseline MAE

## 실행 명령

```bash
make validation-baseline
```

생성 파일:

- `reports/validation_baseline_summary.csv`
- `reports/validation_baseline_summary.json`
- `reports/validation_baseline_summary.md`

## 요약 결과

| split | weighted MAE | min fold MAE | max fold MAE | scenario overlap | layout overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_kfold` | 14.608386 | 14.506463 | 14.746367 | 9960.40 | 250.00 |
| `scenario_group_kfold` | 14.610945 | 14.264503 | 14.814552 | 0.00 | 249.80 |
| `layout_group_holdout` | 14.614088 | 13.094903 | 16.628621 | 0.00 | 0.00 |

## 해석

### Random KFold

`random_kfold`는 평균적으로 validation fold마다 약 9,960개의 시나리오가 train에도 동시에 존재한다.

이는 10,000개 시나리오 대부분이 train/valid에 동시에 걸친다는 뜻이다.

따라서 feature를 사용하는 모델에서는 실제 test 상황보다 validation이 쉬워질 위험이 크다.

이번 median baseline에서는 feature를 쓰지 않으므로 MAE 차이가 거의 없지만, 이것이 random split이 안전하다는 뜻은 아니다.

### Scenario GroupKFold

`scenario_group_kfold`는 train/valid 간 `scenario_id` 겹침이 0이다.

실제 test도 train과 scenario가 겹치지 않으므로, 주 검증 지표로 가장 적절하다.

다만 대부분의 layout은 train/valid에 같이 존재한다.

따라서 처음 보는 layout에 대한 일반화 리스크는 별도 검증이 필요하다.

### Layout Group Holdout

`layout_group_holdout`은 train/valid 간 `layout_id` 겹침이 0이다.

test에 train에서 보지 못한 layout이 포함되어 있으므로 보조 스트레스 테스트로 의미가 있다.

단, 실제 test는 seen layout과 unseen layout이 섞여 있으므로 이 점수만 주 지표로 삼으면 과하게 보수적일 수 있다.

fold별 MAE 범위가 가장 넓다.

```text
min: 13.094903
max: 16.628621
```

이는 layout 단위로 target 분포 차이가 있을 수 있음을 시사한다.

## 현재 결론

검증 우선순위는 그대로 유지한다.

```text
1순위: scenario_id GroupKFold MAE
2순위: layout_id holdout MAE
3순위: Random KFold MAE
```

실험 채택 기준:

```text
scenario_group_kfold에서 개선되고
layout_group_holdout에서 크게 무너지지 않으면 채택 후보
```

주의:

- 이번 baseline은 상수 중앙값 예측이다.
- split leakage 영향은 feature 기반 모델을 돌려야 더 분명하게 보인다.
- 이후 모델 실험에서는 같은 fold 정의를 재사용해야 공정하게 비교할 수 있다.

## 다음 단계 후보

1. 같은 split에서 단순 feature 기반 모델을 돌린다.
2. 운영 피처만 사용한 baseline과 layout merge baseline을 비교한다.
3. layout holdout에서 무너지는 feature가 있는지 확인한다.
4. 실험 결과는 이 문서 또는 별도 experiment log에 계속 누적한다.
