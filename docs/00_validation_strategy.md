# 검증 전략 초안

## 목표

예측 대상은 각 시점에서 향후 30분간 출고되는 주문의 평균 지연 시간입니다.

평가 지표는 MAE입니다.

```text
MAE = (1 / n) * sum(|y_i - yhat_i|)
```

따라서 큰 오차 몇 개보다 전체 샘플에서 일관되게 절대오차를 줄이는 모델이 유리합니다.

## 가장 먼저 검증할 가설

랜덤 KFold는 실제 성능보다 낙관적일 가능성이 있습니다.

이유:

- 데이터는 독립적인 12,000개 시나리오에서 생성되었습니다.
- 각 시나리오는 약 25개 타임슬롯을 가집니다.
- 랜덤 KFold를 쓰면 같은 `scenario_id`의 다른 타임슬롯이 train과 validation에 동시에 들어갈 수 있습니다.
- 이 경우 모델이 시나리오 고유 패턴을 간접적으로 외워 validation MAE가 과도하게 낮아질 수 있습니다.

## 1차 검증 기준

주 검증은 `scenario_id` 기준 GroupKFold로 둡니다.

```text
train groups ∩ valid groups = empty
group = scenario_id
metric = MAE
```

이 검증은 unseen scenario에 대한 일반화 성능을 더 보수적으로 추정합니다.

## 로컬 검증과 실제 채점의 차이

### 로컬 검증

로컬 검증은 `train.csv` 안에서만 수행한다.

이유:

- `train.csv`에는 정답인 `avg_delay_minutes_next_30m`이 있다.
- `test.csv`에는 정답이 없다.
- 따라서 모델 개발 중에는 train 일부를 validation으로 떼어내고, 그 validation 정답과 예측값을 비교한다.

절차:

```text
train.csv
├── local train fold: 모델 학습에 사용
└── local valid fold: 모델 검증에 사용

valid prediction vs valid target -> MAE 계산
```

이 점수는 우리가 모델을 선택하기 위한 내부 기준이다.

### 데이콘 실제 채점

실제 채점은 `test.csv`에 대한 제출 파일로 이루어진다.

절차:

```text
test.csv
└── 모델 예측값 생성

submission.csv
├── ID
└── avg_delay_minutes_next_30m

데이콘 서버가 숨겨진 test 정답과 제출 예측값을 비교 -> MAE 계산
```

참가자는 `test.csv`의 실제 정답을 볼 수 없다.

공고 기준:

- Public Score: 전체 test 데이터 중 샘플링된 30%
- Private Score: 나머지 70%
- 최종 1차 평가는 Private Score 100%

따라서 Public Score는 참고용이고, 모델 선택 기준은 보수적인 로컬 검증 점수와 Private 일반화 가능성에 둔다.

### 중요한 리스크

로컬 검증 방식이 실제 채점 상황과 다르면 Public/Private 점수가 흔들릴 수 있다.

특히 이 데이터는 같은 `scenario_id` 안에 25개 시점이 있으므로 랜덤 KFold는 같은 시나리오의 일부 시점을 학습하고 다른 시점을 검증할 수 있다.

이 경우 로컬 점수는 좋아 보이지만, 실제 test처럼 처음 보는 시나리오에는 약할 수 있다.

## 비교 실험

초기에는 아래 두 점수를 같이 기록합니다.

| Split | 목적 |
| --- | --- |
| Random KFold | 기존 baseline과 비교하기 위한 참고 점수 |
| GroupKFold by scenario_id | 주 검증 점수 |

두 점수 차이가 크면 leakage 또는 시나리오 의존성이 강하다고 보고, GroupKFold 점수를 기준으로 의사결정합니다.

## 권장 검증 운영 방식

주 지표는 `scenario_id` 기준 GroupKFold로 둔다.

이유:

- 실제 test의 `scenario_id`는 train과 겹치지 않는다.
- 각 시나리오의 25개 행은 서로 독립이라고 보기 어렵다.
- 따라서 처음 보는 시나리오에 대한 일반화 성능을 보는 것이 가장 중요하다.

다만 `layout_id` 기준 holdout도 보조 지표로 둔다.

이유:

- test에는 train에서 보지 못한 layout이 포함되어 있다.
- `scenario_id` GroupKFold만으로는 unseen layout 리스크를 충분히 확인하지 못할 수 있다.
- 반대로 layout holdout만 주 지표로 삼으면, 실제 test에 존재하는 seen layout 효과를 과소평가할 수 있다.

따라서 의사결정 우선순위는 아래처럼 둔다.

```text
1순위: scenario_id GroupKFold MAE
2순위: layout_id holdout MAE
3순위: Random KFold MAE
```

Random KFold는 참고용으로만 사용한다.

## layout 정보 사용 검증

`layout_info.csv`는 `layout_id`로 train/test에 merge합니다.

비교 순서:

1. 운영 피처만 사용
2. 운영 피처 + layout 피처 사용
3. layout 파생 피처 추가

각 단계는 동일한 fold index에서 비교해야 합니다.

## 실험 기록 원칙

모든 실험은 최소한 아래 항목을 남깁니다.

- 실행 날짜
- 코드 버전 또는 파일명
- feature set
- split 방식
- fold별 MAE
- OOF MAE
- public LB score, 제출한 경우
- 주요 변경점

## 다음 구현 순서

1. 데이터 스키마 확인
2. GroupKFold fold 생성 코드 작성
3. Random KFold와 GroupKFold의 baseline MAE 차이 측정
4. layout merge 전후 차이 측정
5. 모델/피처 개선 진행
