# Next Experiment Plan

## 실험 이름

`EXP-001: feature baseline split stress test`

## 목적

median baseline 다음 단계로, 실제 feature를 사용하는 단순 모델을 같은 split에서 비교한다.

이번 실험의 목적은 고성능 모델을 만드는 것이 아니다.

확인하려는 것은 세 가지다.

1. Random KFold가 feature 모델에서 실제로 낙관적인 점수를 만드는지
2. `scenario_id` GroupKFold를 주 검증으로 써도 되는지
3. `layout_info.csv`가 unseen layout 일반화에 도움이 되는지

## 핵심 가설

### H1. Random KFold는 낙관적일 것이다

같은 scenario의 25개 row가 train/valid에 섞이면 모델이 시나리오 고유 패턴을 간접적으로 학습할 수 있다.

따라서 feature 모델에서는 아래 관계가 나올 가능성이 있다.

```text
Random KFold MAE < Scenario GroupKFold MAE
```

median baseline에서는 feature를 쓰지 않았기 때문에 이 차이가 거의 보이지 않았다.

### H2. layout_info는 보조 검증에서 가치가 드러날 수 있다

test에는 train에서 못 본 `layout_id`가 있다.

따라서 raw `layout_id` 암기보다 `layout_info`의 구조 변수 사용이 중요하다.

기대하는 방향:

```text
operation features only
    vs
operation features + layout_info
```

`scenario_group_kfold`에서 개선되고, `layout_group_holdout`에서도 무너지지 않으면 layout feature를 채택 후보로 본다.

### H3. raw layout_id는 조심해야 한다

`layout_id`는 강한 신호일 수 있지만 unseen layout에는 직접 일반화되지 않는다.

첫 실험에서는 raw `layout_id`를 모델 feature로 사용하지 않는다.

나중에 별도 실험으로만 비교한다.

## 실험 범위

### 이번에 포함

- `random_kfold`
- `scenario_group_kfold`
- `layout_group_holdout`
- median baseline과 비교
- operation feature baseline
- operation + layout_info baseline
- fold별 MAE 저장
- split별 weighted MAE 저장
- feature set별 비교표 저장

### 이번에 제외

- 앙상블
- 제출 파일 생성
- public leaderboard 제출
- target transform
- raw `scenario_id` 사용
- raw `layout_id` 사용
- 복잡한 파생 변수 대량 추가
- hyperparameter tuning

## 데이터 사용

### train

학습과 로컬 검증에만 사용한다.

사용하지 않는 컬럼:

- `ID`
- `scenario_id`
- `layout_id`, 첫 실험에서는 raw ID로 쓰지 않음
- `avg_delay_minutes_next_30m`, target

### layout_info

`layout_id`로 merge한다.

사용 후보:

- `layout_type`
- `aisle_width_avg`
- `intersection_count`
- `one_way_ratio`
- `pack_station_count`
- `charger_count`
- `layout_compactness`
- `zone_dispersion`
- `robot_total`
- `building_age_years`
- `floor_area_sqm`
- `ceiling_height_m`
- `fire_sprinkler_count`
- `emergency_exit_count`

`layout_type`은 category 또는 one-hot으로 처리한다.

### test

이번 실험에서는 사용하지 않는다.

단, 별도 EDA 단계에서 train/test feature distribution 비교는 할 수 있다.

## Feature Set

### FS-00: median baseline

이미 실행 완료.

```text
yhat = median(y_train_fold)
```

### FS-01: operation only

train/test 공통 90개 운영 피처만 사용한다.

목적:

- feature 모델에서 split별 점수 차이가 실제로 벌어지는지 확인한다.
- layout 없이도 모델이 어느 정도 설명력을 갖는지 본다.

### FS-02: operation + layout structure

90개 운영 피처에 `layout_info` 구조 피처를 merge한다.

목적:

- layout 구조 정보가 MAE를 줄이는지 확인한다.
- `layout_group_holdout`에서 unseen layout 대응력이 좋아지는지 본다.

## 모델 후보

첫 모델은 하나만 쓴다.

추천:

```text
LightGBM Regressor
objective = regression_l1 또는 mae
metric = mae
```

이유:

- tabular 데이터에 강하다.
- 결측치를 기본적으로 처리할 수 있다.
- 빠르게 fold 비교가 가능하다.
- feature importance를 이후 분석에 활용할 수 있다.

대안:

- 의존성 설치가 막히면 scikit-learn의 HistGradientBoostingRegressor를 임시 대체로 고려한다.
- 하지만 최종 제출 가능성과 성능을 생각하면 LightGBM을 우선한다.

## Split 구성

기존 `src/splits.py` 기준을 재사용한다.

### random_kfold

참고용.

목적:

- 기존 baseline 방식과 비교
- 낙관 평가 크기 확인

### scenario_group_kfold

주 지표.

목적:

- 처음 보는 scenario 일반화 확인

### layout_group_holdout

보조 스트레스 테스트.

목적:

- 처음 보는 layout 일반화 확인

## 평가 기준

각 실험은 아래를 저장한다.

- split
- feature set
- fold
- train rows
- valid rows
- scenario overlap
- layout overlap
- fold MAE
- weighted MAE
- fold MAE mean/std/min/max

기준선:

```text
median baseline scenario_group_kfold MAE = 14.610945
```

첫 feature 모델은 최소한 이 값보다 좋아야 한다.

## 채택 기준

### 검증 split 채택

아래 결과가 나오면 현재 검증 전략을 유지한다.

```text
Random KFold MAE가 Scenario GroupKFold보다 의미 있게 낮다.
Scenario GroupKFold는 scenario overlap 0을 유지한다.
Layout Holdout은 fold별 난이도 차이를 보여준다.
```

### layout_info 채택

`FS-02`가 `FS-01`보다 아래 조건을 만족하면 layout feature를 채택한다.

```text
scenario_group_kfold MAE 개선
layout_group_holdout MAE 유지 또는 개선
fold별 개선이 한두 fold에만 치우치지 않음
```

### 보류 조건

아래 중 하나가 나오면 채택을 보류한다.

```text
scenario_group_kfold는 좋아지지만 layout_group_holdout이 크게 나빠진다.
개선이 특정 fold 하나에만 의존한다.
Random KFold에서만 좋아진다.
```

## 예상 산출물

코드:

- `scripts/feature_baseline.py`
- 필요 시 `src/features.py`
- 필요 시 `src/experiment.py`

리포트:

- `reports/feature_baseline_summary.csv`
- `reports/feature_baseline_summary.json`
- `reports/feature_baseline_summary.md`

문서:

- `docs/06_feature_baseline_results.md`
- `docs/work_log.md`
- `docs/brainstorming.md`

## 실행 전 확인

현재 로컬 Python에는 `pandas`가 설치되어 있지 않았다.

구현 전에 아래 중 하나가 필요하다.

1. `.venv` 생성 후 `requirements.txt` 설치
2. 이미 있는 Python 환경에 필요한 패키지 설치

예상 명령:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

또는 프로젝트 정책에 맞춰 `python3` 직접 환경을 사용한다.

## 실험 순서

1. 의존성 설치 또는 실행 환경 확정
2. 기존 split 생성 로직 재사용 가능 여부 확인
3. feature set 정의
4. LightGBM feature baseline 스크립트 작성
5. `FS-01` operation only 실행
6. `FS-02` operation + layout_info 실행
7. 세 split의 MAE 비교
8. 결과 문서화
9. 다음 실험으로 넘어갈지, 검증 설계를 수정할지 결정

## 아직 결정할 것

- LightGBM을 바로 설치해서 사용할지
- 첫 모델 objective를 `regression_l1`로 둘지, 기본 regression으로 둘지
- `layout_type` 처리 방식을 one-hot으로 할지 category로 둘지
- 첫 실험에서 결측 indicator를 넣을지 말지

추천 기본값:

```text
LightGBM 사용
objective = regression_l1
layout_type = one-hot 또는 category, 구현이 단순한 쪽
missing indicator = 첫 실험에서는 제외
raw layout_id = 제외
raw scenario_id = 제외
```

실행 중 조정:

- `regression_l1`, `n_estimators=1000` 설정은 첫 split stress test 목적에는 너무 오래 걸렸다.
- `EXP-001`은 모델 튜닝이 아니라 split과 layout feature의 상대 비교가 목적이므로, 빠른 기준 실험으로 `objective=regression`, `n_estimators=300`, `early_stopping_rounds=30`을 사용한다.
- 최종 모델 단계에서 `regression_l1` 또는 quantile/MAE 계열 objective를 별도 실험으로 다시 비교한다.
