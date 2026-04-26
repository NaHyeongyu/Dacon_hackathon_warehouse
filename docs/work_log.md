# Work Log

## 2026-04-24

### 프로젝트 기본 세팅

- 작업 내용: 프로젝트 폴더 구조, 설정 파일, 데이터 점검 스크립트, 검증 전략 초안을 추가했다.
- 이유: 모델링 전에 재현 가능한 구조와 데이터 스키마 확인 기준을 먼저 고정하기 위해서다.
- 변경한 파일: `README.md`, `requirements.txt`, `pyproject.toml`, `Makefile`, `src/`, `scripts/check_data.py`, `docs/00_validation_strategy.md`
- 검증 여부: `make check-data` 실행으로 train/test/layout/sample submission의 행 수와 컬럼 구조를 확인했다.
- 다음 단계: 검증 전략을 수학적으로 검토한 뒤 baseline 구현 여부를 결정한다.

### 작업 운영 규칙 추가

- 작업 내용: 에이전트 작업 원칙과 기록 규칙을 추가했다.
- 이유: 코드 작업 전에 브레인스토밍과 검증 합의를 먼저 남기기 위한 협업 기준이 필요해서다.
- 변경한 파일: `agent.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 추가 작업이라 실행 검증은 없음.
- 다음 단계: 다음 논의부터 `docs/brainstorming.md`에 판단 과정을 분리해 기록한다.

### 데이터 구성과 결과물 정의

- 작업 내용: 로컬 CSV의 행 수, 컬럼 수, 시나리오 수, 레이아웃 겹침, 결측치, 타깃 분포를 확인하고 브리핑 문서로 정리했다.
- 이유: 모델링 전에 문제의 단위가 행인지 시나리오인지, train/test 일반화 조건이 무엇인지 명확히 하기 위해서다.
- 변경한 파일: `docs/01_data_and_deliverables.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: `scripts/check_data.py`와 표준 라이브러리 CSV 스캔으로 확인했다. `pandas`는 현재 환경에 설치되어 있지 않았다.
- 다음 단계: 검증 split을 `scenario_id` 중심으로 할지, `layout_id` 일반화 검증도 병행할지 논의한다.

### 영향 변수 가설 정리

- 작업 내용: 실제 CSV에 존재하는 변수만 기준으로 향후 30분 출고 처리량/지연에 영향을 줄 수 있는 변수군을 정리했다.
- 이유: 모델링 전에 운영 논리에 맞는 변수 우선순위와 파생 변수 후보를 합의하기 위해서다.
- 변경한 파일: `docs/02_variable_hypotheses.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 표준 라이브러리로 `train.csv`와 `layout_info.csv` 헤더를 재확인했다. 모델링/통계 검증은 아직 하지 않았다.
- 다음 단계: 1차 집중 변수 후보를 기준으로 EDA 범위를 합의한다.

### 검증과 채점 방식 정리

- 작업 내용: 로컬 검증과 데이콘 실제 채점의 차이를 문서화했다.
- 이유: test 정답이 없는 상황에서 어떤 점수를 믿고 모델을 선택해야 하는지 명확히 하기 위해서다.
- 변경한 파일: `docs/00_validation_strategy.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 공고에 제공된 MAE, Public 30%, Private 70% 기준을 반영했다.
- 다음 단계: 로컬 검증 split 후보를 확정한다.

### 수학적 접근 초안 정리

- 작업 내용: 문제를 MAE 회귀, 조건부 중앙값 추정, 대기열 관점, 시나리오/레이아웃 일반화 관점으로 정리했다.
- 이유: 모델 구현 전에 어떤 기준선과 검증 방식, 파생 변수 후보가 수학적으로 타당한지 합의하기 위해서다.
- 변경한 파일: `docs/03_mathematical_approach.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 구현이나 수치 실험은 하지 않았다. 현재 단계는 수학적 브레인스토밍이다.
- 다음 단계: median baseline, GroupKFold, layout holdout의 우선순위를 합의한다.

### 검증 우선순위 의견 기록

- 작업 내용: `scenario_id` GroupKFold를 주 검증, `layout_id` holdout을 보조 검증으로 두는 방향을 기록했다.
- 이유: 실제 test가 unseen scenario 전체와 seen/unseen layout 혼합 구조를 동시에 가지기 때문이다.
- 변경한 파일: `docs/00_validation_strategy.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 아직 수치 실험은 하지 않았다. 현재는 검증 설계에 대한 판단 기록이다.
- 다음 단계: 사용자가 동의하면 median baseline과 split 비교 실험 설계를 구체화한다.

### 검증 baseline 구현 및 실행

- 작업 내용: 표준 라이브러리 기반 split/metric 유틸과 validation baseline 스크립트를 구현했다.
- 이유: 이후 모델 실험을 같은 기준으로 비교하고, Random/Scenario/Layout split의 구조적 차이를 기록하기 위해서다.
- 변경한 파일: `src/metrics.py`, `src/splits.py`, `scripts/validation_baselines.py`, `Makefile`, `README.md`, `docs/04_validation_baseline_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/validation_baseline_summary.csv`, `reports/validation_baseline_summary.json`, `reports/validation_baseline_summary.md`
- 검증 여부: `make check-data`, `python3 -B -m py_compile ...`, `make validation-baseline`을 실행했다.
- 주요 결과: median baseline MAE는 `random_kfold=14.608386`, `scenario_group_kfold=14.610945`, `layout_group_holdout=14.614088`이었다.
- 해석: 상수 baseline이라 MAE 차이는 작지만, Random KFold는 scenario overlap이 매우 커서 feature 모델에서는 낙관 평가 위험이 있다.
- 다음 단계: 같은 split 기준으로 feature 기반 baseline을 구현할지 논의한다.

### 현재 접근 비판적 검토 기록

- 작업 내용: 지금까지의 검증 설계와 median baseline 결과에 대한 장점, 약점, 다음 확인 사항을 정리했다.
- 이유: 현재 방식이 타당한지 과신하지 않고, 다음 실험에서 확인해야 할 리스크를 명확히 하기 위해서다.
- 변경한 파일: `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 다음 단계: 단순 feature 모델로 split별 점수 차이를 실제로 확인한다.

### 다음 실험 계획 수립

- 작업 내용: median baseline 이후 첫 feature 기반 실험 계획을 수립했다.
- 이유: 모델 구현 전에 실험 목적, feature set, split, 채택 기준, 산출물을 명확히 하기 위해서다.
- 변경한 파일: `docs/05_next_experiment_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 계획 작업으로 별도 실행 검증은 없음.
- 다음 단계: 사용자가 동의하면 LightGBM 실행 환경을 준비하고 feature baseline을 구현한다.

### EXP-001 feature baseline 구현 및 실행

- 작업 내용: LightGBM 기반 feature baseline을 구현하고 `FS-01 operation only`, `FS-02 operation + layout structure`를 세 split에서 실행했다.
- 이유: Random KFold 낙관 편향과 layout_info 구조 피처의 유효성을 실제 feature 모델로 확인하기 위해서다.
- 변경한 파일: `src/features.py`, `scripts/feature_baseline.py`, `Makefile`, `README.md`, `docs/05_next_experiment_plan.md`, `docs/06_feature_baseline_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/feature_baseline_summary.csv`, `reports/feature_baseline_summary.json`, `reports/feature_baseline_summary.md`, `reports/environment_versions.txt`
- 환경 작업: `.venv` 생성, `requirements.txt` 설치, LightGBM 로딩을 위한 `libomp 22.1.4` 설치.
- 검증 여부: `scripts/check_data.py`, `py_compile`, `make feature-baseline`을 실행했다.
- 주요 결과: `FS-02 scenario_group_kfold MAE=9.852246`, `FS-02 layout_group_holdout MAE=9.916942`, `FS-02 random_kfold MAE=8.480070`.
- 해석: Random KFold는 feature 모델에서 낙관적이며, layout_info 구조 피처는 주 검증과 보조 검증 모두에서 개선을 보였다.
- 다음 단계: train/test layout 분포, 결측 패턴, 핵심 비율 파생 변수를 순서대로 검토한다.

### 현재 상태 브리핑 기록

- 작업 내용: 현재 실험 결과, 가설 대비 해석, 제출 가능 여부, 다음 작업 우선순위를 정리했다.
- 이유: 제출로 넘어가기 전에 현재 기준선의 의미와 아직 부족한 부분을 명확히 하기 위해서다.
- 변경한 파일: `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 다음 단계: 제출용 full train/test prediction 파이프라인을 만들지, 추가 검증을 먼저 할지 결정한다.

### EXP-001 제출 파이프라인 구현 및 실행

- 작업 내용: `FS-02 operation + layout structure` 기준 scenario GroupKFold 5-fold ensemble 제출 스크립트를 구현하고 실행했다.
- 이유: 검증된 feature baseline을 실제 데이콘 제출 양식으로 변환하고, OOF/예측값 sanity check를 남기기 위해서다.
- 변경한 파일: `src/features.py`, `src/modeling.py`, `scripts/feature_baseline.py`, `scripts/make_submission.py`, `Makefile`, `README.md`, `docs/07_submission_exp001_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `outputs/submissions/submission_exp001_fs02_lgbm.csv`, `submission.csv`, `reports/submission_exp001_summary.json`, `reports/submission_exp001_summary.md`
- 검증 여부: `py_compile`, `scripts/check_data.py`, `make submission`, 제출 파일 행 수/컬럼/결측/음수/ID 순서 sanity check를 실행했다.
- 주요 결과: OOF raw MAE 9.852246, OOF clip0 MAE 9.852182, test prediction mean 23.142018, median 19.403895.
- 해석: test 예측값이 높은 것은 test의 주문 유입, 충전 병목, 경로 차단, 장애, 저배터리, 혼잡 지표가 train보다 높기 때문으로 보인다.
- 다음 단계: 첫 baseline 제출 여부를 결정하고, 이후 objective/파생 변수/결측 indicator 실험을 진행한다.

### Public Score 리뷰 및 다음 플랜

- 작업 내용: 첫 제출 Public Score 11.676860을 local OOF 9.852182와 비교하고 다음 실험 우선순위를 정리했다.
- 이유: 로컬 검증과 Public 점수 차이의 원인을 가설화하고, 다음 제출 전 개선 방향을 명확히 하기 위해서다.
- 변경한 파일: `docs/08_public_score_review_and_next_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 계획 작업으로 별도 실행 검증은 없음.
- 해석: test/Public은 train 평균보다 지연 유발 조건이 강하고, 현재 모델은 고지연 tail을 낮게 예측할 가능성이 있다.
- 다음 단계: `EXP-003 queue ratio features`를 우선 진행하고, 이후 objective 비교를 진행한다.

### EXP-003 queue ratio features 구현 및 실행

- 작업 내용: `FS-02 operation + layout structure`에 대기열/처리능력 관점의 비율 및 상호작용 피처 13개를 추가한 `FS-03_operation_layout_queue`를 구현했다.
- 이유: 첫 Public Score가 local OOF보다 높았고, test 분포가 주문 유입/충전/혼잡/장애 쪽으로 더 어려워 보여 절대값보다 병목 압력 비율이 필요하다고 판단했기 때문이다.
- 변경한 파일: `src/features.py`, `scripts/queue_ratio_experiment.py`, `scripts/make_submission.py`, `Makefile`, `README.md`, `docs/09_queue_ratio_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/queue_ratio_summary.csv`, `reports/queue_ratio_summary.json`, `reports/queue_ratio_summary.md`
- 검증 여부: `make queue-ratio`를 실행했고, `FS-03` feature matrix의 train/test 컬럼 정렬과 inf 값 부재를 확인했다.
- 주요 결과: `scenario_group_kfold` MAE는 `9.852246 -> 9.816998`, `layout_group_holdout` MAE는 `9.916942 -> 9.834390`으로 개선됐다. `random_kfold`는 `8.480070 -> 8.503712`로 악화됐지만 참고 split으로만 본다.
- 해석: 개선 폭은 작지만 주 검증과 unseen layout 스트레스 테스트가 같은 방향으로 좋아졌으므로 `FS-03`를 다음 제출 후보로 채택한다.
- 다음 단계: `FS-03` 기준 제출 파일을 생성하고 sanity check를 진행한다.

### EXP-003 제출 파일 생성

- 작업 내용: `FS-03_operation_layout_queue` 기준 scenario GroupKFold 5-fold ensemble 제출 파이프라인을 실행했다.
- 이유: 로컬 주 검증과 layout holdout에서 모두 개선된 후보를 Public Score로 확인하기 위해서다.
- 변경한 파일: `scripts/make_submission.py`, `Makefile`, `README.md`, `docs/09_queue_ratio_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `outputs/submissions/submission_exp003_fs03_lgbm.csv`, `submission.csv`, `reports/submission_fs03_summary.json`, `reports/submission_fs03_summary.md`
- 검증 여부: 제출 파일 행 수가 header 포함 `50,001`줄인지 확인했고, 예측값에 결측/음수가 없으며 sample submission 구조를 따르는지 확인했다.
- 주요 결과: OOF MAE는 `9.816998`, test prediction mean은 `23.313154`, median은 `19.099173`, p99는 `75.125157`이다.
- 해석: 현재 루트의 `submission.csv`는 `FS-03` 제출 후보이며, 첫 제출 `FS-02`보다 local OOF가 `0.035247` 개선된 버전이다.
- 다음 단계: 사용자가 `submission.csv`를 데이콘에 제출하고 Public Score를 알려주면 objective 비교와 tail calibration 우선순위를 다시 정한다.

### EXP-003 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `FS-03` Public Score `11.676860`을 기록하고, `FS-02` 제출 파일과 실제 예측값 차이를 확인했다.
- 이유: Public 점수가 첫 제출과 동일했기 때문에 파일 제출 실수인지, 실험 효과가 Public에 반영되지 않은 것인지 구분하기 위해서다.
- 변경한 파일: `docs/09_queue_ratio_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: `submission.csv`와 `outputs/submissions/submission_exp003_fs03_lgbm.csv`의 SHA-256이 같고, `outputs/submissions/submission_exp001_fs02_lgbm.csv`와는 전체 50,000행 예측값이 다름을 확인했다.
- 주요 결과: `FS-03 - FS-02` 예측 차이는 평균 `+0.171137`, 표준편차 `3.760398`, 최소 `-40.411413`, 최대 `+51.342936`이었다.
- 해석: 같은 파일을 잘못 제출한 문제가 아니라, Public 30% 기준에서는 queue ratio 피처의 작은 local 개선이 점수 차이로 이어지지 않은 것으로 판단한다.
- 다음 단계: 단순 피처 추가보다 `EXP-004 objective comparison`으로 MAE/tail 예측 방식을 비교한다.

### EXP-004 objective comparison 구현 및 실행

- 작업 내용: `FS-03_operation_layout_queue` 피처를 고정하고 LightGBM objective를 `regression`, `regression_l1`, `huber`, `quantile_p50`로 비교하는 스크립트를 구현하고 실행했다.
- 이유: MAE 평가지표에서는 조건부 평균보다 조건부 중앙값 예측이 유리할 수 있어, objective 선택이 Public gap의 핵심 원인인지 확인하기 위해서다.
- 변경한 파일: `scripts/objective_comparison.py`, `Makefile`, `README.md`, `docs/10_objective_comparison_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/objective_comparison_summary.csv`, `reports/objective_comparison_summary.json`, `reports/objective_comparison_summary.md`
- 검증 여부: `py_compile`, `make objective-comparison`을 실행했다.
- 주요 결과: 주 검증 `scenario_group_kfold` MAE는 `regression=9.816998`, `regression_l1=9.147907`, `huber=9.512734`, `quantile_p50=9.160604`였다.
- 해석: `regression_l1`이 가장 좋고, layout holdout도 `9.162395`로 안정적이다. 다만 예측 p99가 낮아져 tail 과소예측 리스크가 커졌다.
- 다음 단계: `regression_l1` 제출 후보를 생성한다.

### EXP-004 regression_l1 제출 파일 생성

- 작업 내용: 제출 스크립트가 objective를 환경변수로 받을 수 있게 확장하고, `FS-03 + regression_l1` 제출 후보를 생성했다.
- 이유: objective comparison에서 `regression_l1`이 주 검증과 layout holdout 모두에서 가장 강한 후보였기 때문이다.
- 변경한 파일: `scripts/make_submission.py`, `Makefile`, `README.md`, `docs/10_objective_comparison_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `outputs/submissions/submission_exp004_fs03_regression_l1_lgbm.csv`, `submission.csv`, `reports/submission_fs03_regression_l1_summary.json`, `reports/submission_fs03_regression_l1_summary.md`
- 검증 여부: 제출 파일 행 수, 컬럼, ID 순서, 결측, 음수 여부를 확인했다. 루트 `submission.csv`와 `outputs/submissions/submission_exp004_fs03_regression_l1_lgbm.csv`의 SHA-256이 같음을 확인했다.
- 주요 결과: OOF clip0 MAE는 `9.147907`, test prediction mean은 `18.022182`, median은 `13.404250`, p99는 `38.752752`, max는 `46.468300`이다.
- 해석: 지금까지 local 검증 기준 가장 강한 후보지만, tail 예측이 낮아 Public이 고지연 구간 중심이면 악화 가능성이 있다.
- 다음 단계: 사용자가 현재 `submission.csv`를 제출하고 Public Score를 공유하면, `regression_l1` 채택 여부와 blending/tail calibration 필요성을 결정한다.

### EXP-004 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `FS-03 + regression_l1` Public Score `10.653710`을 기록했다.
- 이유: objective comparison 결과가 실제 Public에서도 개선되는지 확인하고, 다음 실험 방향을 정하기 위해서다.
- 변경한 파일: `docs/10_objective_comparison_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 주요 결과: Public Score가 `11.676860 -> 10.653710`으로 `1.023150` 낮아졌다.
- 해석: `regression_l1` objective가 현재까지 가장 강한 개선 요인이며, MAE/중앙값 계열 접근이 실제 Public에도 유효했다.
- 다음 단계: `regression_l1`을 기준 objective로 채택하고, `regression` 예측과의 소량 blending 또는 tail calibration을 검증한다.

### EXP-005 blending 실험 계획 수립

- 작업 내용: 다음 실험을 `regression_l1` 기준 예측과 기존 `regression` 예측의 소량 blending으로 정의했다.
- 이유: `regression_l1`이 Public을 크게 개선했지만 test p99가 `38.752752`로 낮아져 tail 과소예측 가능성이 남아 있기 때문이다.
- 변경한 파일: `docs/11_blending_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 계획 작업으로 별도 실행 검증은 없음.
- 주요 계획: `p_blend(w) = (1-w) * p_l1 + w * p_regression`으로 두고 `w=0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50`을 비교한다.
- 채택 기준: L1 단독 대비 local MAE 악화가 작고, layout holdout이 무너지지 않으며, test tail이 과도하게 올라가지 않는 후보만 제출 대상으로 본다.
- 다음 단계: 사용자가 동의하면 `scripts/blending_experiment.py`를 구현하고 `reports/blending_summary.*`를 생성한다.

### EXP-005 blending 실험 구현 및 실행

- 작업 내용: `FS-03 regression_l1` OOF와 `FS-03 regression` OOF를 생성해 weight별 blending 성능을 비교했다.
- 이유: L1 단독의 중앙 구간 강점을 유지하면서 낮아진 tail을 소량 복원할 수 있는지 검증하기 위해서다.
- 변경한 파일: `scripts/blending_experiment.py`, `Makefile`, `README.md`, `docs/11_blending_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/blending_summary.csv`, `reports/blending_summary.json`, `reports/blending_summary.md`
- 검증 여부: `py_compile`, `make blending`을 실행했다.
- 주요 결과: `w=0.10`이 `scenario_group_kfold` MAE `9.136212`, `layout_group_holdout` MAE `9.150611`로 가장 좋았다. L1 단독은 각각 `9.147907`, `9.162395`였다.
- 해석: `10% regression + 90% regression_l1` blending은 L1 단독보다 local MAE를 낮추면서 test p99를 `38.752752 -> 40.638507`로 소폭 복원했다.
- 다음 단계: `w=0.10` 제출 파일을 생성한다.

### EXP-005 blending 제출 파일 생성

- 작업 내용: `w=0.10` blending 제출 파일을 생성하고 루트 `submission.csv`를 갱신했다.
- 이유: 로컬 주 검증과 layout holdout 모두에서 가장 좋은 blending weight였기 때문이다.
- 변경한 파일: `scripts/make_blend_submission.py`, `Makefile`, `README.md`, `docs/11_blending_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `outputs/submissions/submission_exp005_blend_w010.csv`, `submission.csv`, `reports/submission_exp005_blend_w010_summary.json`, `reports/submission_exp005_blend_w010_summary.md`
- 검증 여부: 제출 파일 행 수, 컬럼, ID 순서, 결측, 음수 여부를 확인했다. 루트 `submission.csv`와 `outputs/submissions/submission_exp005_blend_w010.csv`의 SHA-256이 같음을 확인했다.
- 주요 결과: test prediction mean은 `18.551279`, median은 `14.101035`, p95는 `37.223176`, p99는 `40.638507`, max는 `52.115300`이다.
- 해석: 현재 루트 `submission.csv`는 `EXP-005 w=0.10 blend` 제출 후보이다.
- 다음 단계: 사용자가 제출 후 Public Score를 공유하면 blend 채택 여부를 결정한다.

### EXP-005 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-005 w=0.10 blend` Public Score `10.6570314455`를 기록했다.
- 이유: 로컬에서 가장 좋았던 blend가 실제 Public에서도 개선되는지 판단하기 위해서다.
- 변경한 파일: `docs/11_blending_plan.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 주요 결과: L1 단독 Public `10.653710` 대비 blend Public은 `+0.003321` 악화됐다.
- 해석: 거의 동급이지만 최고점은 여전히 `FS-03 + regression_l1` 단독이다. Public에서는 tail을 조금 올리는 blending이 이득이 아니었다.
- 다음 단계: 기준 모델을 `FS-03 + regression_l1`로 되돌리고, L1 기준 feature/결측/seed 안정성 실험을 검토한다.

### 활성 제출 파일 복구

- 작업 내용: 루트 `submission.csv`를 `outputs/submissions/submission_exp004_fs03_regression_l1_lgbm.csv`로 되돌렸다.
- 이유: blend는 Public에서 미세하게 악화됐으므로, 현재 활성 제출 파일을 최고 Public Score 모델인 L1 단독으로 맞추기 위해서다.
- 변경한 파일: `submission.csv`, `docs/work_log.md`
- 검증 여부: 루트 `submission.csv`와 `outputs/submissions/submission_exp004_fs03_regression_l1_lgbm.csv`의 SHA-256이 동일함을 확인했다. 행 수 `50,000`, 결측 없음, 음수 없음, sample submission ID 순서 일치도 확인했다.
- 주요 결과: 현재 루트 `submission.csv`의 예측 분포는 mean `18.022182`, median `13.404250`, p95 `36.549458`, p99 `38.752752`, max `46.468300`이다.
- 다음 단계: 다음 제출을 한다면 현재 루트 `submission.csv`는 `FS-03 + regression_l1` 단독 모델이다.

### EXP-006 seed ensemble 구현 및 실행

- 작업 내용: `FS-03 + regression_l1` 구조를 고정하고 seeds `42, 2024, 2025, 3407, 777`로 seed ensemble 실험을 구현하고 실행했다.
- 이유: tail을 올리는 blending은 Public에서 미세하게 악화됐으므로, 현재 맞는 L1 방향을 더 안정화하는 실험이 필요했기 때문이다.
- 변경한 파일: `scripts/seed_ensemble_experiment.py`, `Makefile`, `README.md`, `docs/12_seed_ensemble_results.md`, `docs/work_log.md`, `docs/brainstorming.md`
- 생성한 결과 파일: `reports/seed_ensemble_summary.csv`, `reports/seed_ensemble_summary.json`, `reports/seed_ensemble_summary.md`, `outputs/submissions/submission_exp006_fs03_l1_seed_ensemble.csv`, `submission.csv`
- 검증 여부: `py_compile`, `make seed-ensemble`, 제출 파일 행 수/컬럼/ID 순서/결측/음수/해시 확인을 실행했다.
- 주요 결과: seed ensemble `scenario_group_kfold` MAE는 `9.138474`로 L1 단독 `9.147907`보다 `0.009433` 낮았다. `layout_group_holdout` ensemble MAE는 `9.149033`이었다.
- 해석: 개선폭은 작지만 L1 단독과 예측 분포가 거의 같고, seed 평균화로 로컬 검증이 좋아졌으므로 제출 후보로 볼 수 있다.
- 다음 단계: 현재 루트 `submission.csv`를 제출하고 Public Score가 `10.653710`보다 낮아지는지 확인한다.

### EXP-006 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-006 seed ensemble` Public Score `10.6442133763`을 기록했다.
- 이유: seed ensemble의 작은 로컬 개선이 실제 Public에서도 이어지는지 확인하고 기준 모델을 갱신하기 위해서다.
- 변경한 파일: `docs/12_seed_ensemble_results.md`, `docs/work_log.md`, `docs/brainstorming.md`, `README.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 주요 결과: L1 단독 Public `10.653710` 대비 seed ensemble Public은 `-0.009497` 개선됐다.
- 해석: seed ensemble은 현재 최고 Public Score 모델로 채택한다. 개선폭은 작지만 로컬 검증과 Public 방향이 일치했다.
- 다음 단계: 다음 실험은 seed 확장보다 `regression_l1` 기준 결측 indicator를 우선 검토한다.

### EXP-007 scenario time context 리팩토링 및 단일 비교

- 작업 내용: `FS-03_operation_layout_queue`에 시나리오 내부 시간 순서와 현재/과거 lag/rolling/expanding 문맥을 더한 `FS-04_operation_layout_queue_time_context`를 추가했다.
- 이유: 기존 모델은 각 row를 거의 독립 스냅샷처럼 다뤘고, 지연은 직전 주문/혼잡/충전 흐름의 누적 영향을 받을 가능성이 높기 때문이다.
- 변경한 파일: `src/features.py`, `scripts/scenario_context_experiment.py`, `scripts/make_submission.py`, `Makefile`, `docs/13_scenario_context_results.md`, `docs/work_log.md`, `docs/brainstorming.md`, `README.md`
- 생성한 결과 파일: `reports/scenario_context_summary.csv`, `reports/scenario_context_summary.json`, `reports/scenario_context_summary.md`
- 검증 여부: `py_compile`, 소규모 FS-04 feature 생성, `make scenario-context`를 실행했다.
- 주요 결과: 단일 seed 기준 `scenario_group_kfold` MAE는 `9.147907 -> 8.829092`, `layout_group_holdout` MAE는 `9.162395 -> 8.841973`로 개선됐다.
- 해석: 주 검증과 보조 검증이 동시에 약 `0.32` 개선되어, 시나리오 시간 문맥은 현재까지 가장 큰 feature 개선 요인이다.
- 다음 단계: `FS-04 + regression_l1` 기준 seed ensemble 제출 후보를 생성한다.

### EXP-007 FS-04 seed ensemble 제출 후보 생성

- 작업 내용: seed ensemble 스크립트를 `FEATURE_SET=fs03/fs04`로 선택 가능하게 리팩토링하고, `FS-04 + regression_l1` seed ensemble을 실행했다.
- 이유: 현재 최고 제출 방식이 seed ensemble이므로, FS-04도 같은 제출 조건에서 비교해야 한다.
- 변경한 파일: `scripts/seed_ensemble_experiment.py`, `Makefile`, `docs/13_scenario_context_results.md`, `docs/work_log.md`, `docs/brainstorming.md`, `README.md`
- 생성한 결과 파일: `reports/scenario_context_seed_ensemble_summary.csv`, `reports/scenario_context_seed_ensemble_summary.json`, `reports/scenario_context_seed_ensemble_summary.md`, `outputs/submissions/submission_exp007_fs04_l1_seed_ensemble.csv`, `submission.csv`
- 검증 여부: `py_compile`, `make seed-ensemble-context`, 제출 파일 행 수/컬럼/ID 순서/결측/음수/해시 확인을 실행했다.
- 주요 결과: FS-04 seed ensemble `scenario_group_kfold` MAE는 `8.799663`, `layout_group_holdout` MAE는 `8.815271`이었다. 기존 최고 EXP-006 scenario MAE `9.138474` 대비 `-0.338811` 개선됐다.
- 제출 파일 상태: 현재 루트 `submission.csv`는 `outputs/submissions/submission_exp007_fs04_l1_seed_ensemble.csv`와 동일하다.
- 해석: 로컬 기준 개선폭이 충분히 크고 layout holdout도 같이 좋아졌으므로 제출 가치가 높다. 단, Public 30%에서 row-order time context 효과가 같은 폭으로 반영될지는 제출 후 확인해야 한다.
- 다음 단계: 현재 `submission.csv`를 제출하고 Public Score를 확인한다.

### 수학 계산식 문서 추가

- 작업 내용: 지금까지 사용한 문제 정의, MAE, median/L1 근거, GroupKFold, queue ratio, scenario time context, 5-fold prediction, seed ensemble, blending 계산식을 별도 문서로 정리했다.
- 이유: 제출 자료나 추후 비교에서 "왜 이 방향으로 실험했는지"를 수식 기준으로 설명할 수 있어야 하기 때문이다.
- 변경한 파일: `docs/14_mathematical_formulation.md`, `docs/work_log.md`
- 검증 여부: 문서 작업이라 실행 검증은 없음.
- 다음 단계: Public Score 확인 후 이 문서에 최종 채택 모델과 점수를 갱신한다.

## 2026-04-25

### EXP-007 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-007 FS-04 + regression_l1 seed ensemble` Public Score `10.2519772928`을 기록했다.
- 이유: 로컬에서 크게 개선된 scenario time context가 실제 Public에서도 유효한지 확인하고, 기준 모델을 갱신하기 위해서다.
- 변경한 파일: `docs/13_scenario_context_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 주요 결과: 기존 최고 `EXP-006` Public `10.6442133763` 대비 `-0.3922360835` 개선됐다.
- 해석: FS-04 time context는 local scenario MAE와 Public Score 모두에서 큰 폭으로 개선되어 새 기준 모델로 채택한다.
- 다음 단계: FS-04 기준 feature pruning/time-context 경량화, seed 확장, 결측 indicator 순서로 후속 실험을 검토한다.

### 다음 개선 가설 정리

- 작업 내용: `EXP-007` 이후 추가 개선 가능성이 있는 수정 방향을 7개 가설로 정리했다.
- 이유: 바로 구현에 들어가기보다, 어떤 실험이 성능 개선 가능성과 리스크 대비 효율이 높은지 먼저 합의하기 위해서다.
- 변경한 파일: `docs/15_next_improvement_hypotheses.md`, `docs/brainstorming.md`, `docs/work_log.md`
- 검증 여부: 문서 가설 정리 단계라 실행 검증은 없음.
- 주요 내용: time context feature pruning, rolling window 변형, trend/slope 피처, FS-04 objective/blending 재검증, seen/unseen layout 대응, missing indicator, seed 확장을 후보로 정리했다.
- 다음 단계: 사용자가 동의하면 `H1 + H2` ablation부터 구현한다.

### EXP-008 time context ablation 구현 및 실행

- 작업 내용: FS-04 time-context 생성 함수를 파라미터화하고, `expanding 제거`, `rolling 제거`, `lag/diff only`, `rolling2`, `core15_full` 후보를 검증하는 ablation 스크립트를 구현했다.
- 이유: `EXP-007`의 큰 개선이 어떤 time-context family에서 나오는지 확인하고, feature 수를 줄이면서 성능을 높일 수 있는지 검증하기 위해서다.
- 변경한 파일: `src/features.py`, `scripts/time_context_ablation.py`, `scripts/scenario_context_experiment.py`, `scripts/seed_ensemble_experiment.py`, `Makefile`, `docs/16_time_context_ablation_results.md`, `docs/brainstorming.md`, `docs/work_log.md`
- 생성한 결과 파일: `reports/time_context_ablation_summary.csv`, `reports/time_context_ablation_summary.json`, `reports/time_context_ablation_summary.md`, `reports/time_context_ablation_importance.csv`
- 검증 여부: `py_compile`, 후보별 소규모 feature 생성 확인, `make time-context-ablation`을 실행했다.
- 주요 결과: `FS04_core15_full`이 single seed scenario MAE `8.813126`으로 full FS-04 `8.829092`보다 `-0.015966` 개선됐다. layout holdout도 `8.841973 -> 8.840195`로 소폭 개선됐다.
- 해석: `expanding` 계열은 핵심이고, `core15_full`은 feature 수를 `329 -> 215`로 줄이면서 성능을 소폭 개선해 다음 seed ensemble 후보로 적합하다.
- 제출 파일 상태: validation-only 실험이므로 루트 `submission.csv`는 변경하지 않았다.
- 다음 단계: `FS04_core15_full + regression_l1 seed ensemble`을 실행해 현재 기준 `8.799663`보다 개선되는지 확인한다.

### EXP-009 core15 seed ensemble 구현 및 실행

- 작업 내용: seed ensemble 스크립트에 `FEATURE_SET=fs04_core15` 옵션을 추가하고, `FS04_core15_full + regression_l1` seed ensemble을 실행했다.
- 이유: EXP-008 single seed ablation에서 가장 좋았던 core15 후보가 현재 제출 기준인 seed ensemble에서도 개선되는지 확인하기 위해서다.
- 변경한 파일: `scripts/seed_ensemble_experiment.py`, `Makefile`, `docs/16_time_context_ablation_results.md`, `docs/17_core15_seed_ensemble_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`, `docs/14_mathematical_formulation.md`
- 생성한 결과 파일: `reports/scenario_context_core15_seed_ensemble_summary.csv`, `reports/scenario_context_core15_seed_ensemble_summary.json`, `reports/scenario_context_core15_seed_ensemble_summary.md`, `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv`, `submission.csv`
- 검증 여부: `py_compile`, 소규모 core15 feature 생성 확인, `make seed-ensemble-core15`, 제출 파일 행 수/컬럼/ID 순서/결측/음수/해시 확인을 실행했다.
- 주요 결과: scenario MAE는 `8.799663 -> 8.792140`, layout holdout MAE는 `8.815271 -> 8.798772`로 개선됐다.
- 제출 파일 상태: 현재 루트 `submission.csv`는 `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv`와 동일하다.
- 해석: 로컬 검증상 제출 가치가 있다. 다만 test p99가 `43.384004 -> 44.153254`로 올라가 Public에서는 미세하게 흔들릴 수 있다.
- 다음 단계: 현재 `submission.csv`를 제출하고 Public Score를 확인한다.

### EXP-009 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-009 FS-04 core15 + regression_l1 seed ensemble` Public Score `10.2511186749`를 기록했다.
- 이유: core15 후보의 로컬 소폭 개선이 실제 Public에서도 이어지는지 확인하고, 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/17_core15_seed_ensemble_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`
- 검증 여부: 문서 기록 작업으로 별도 실행 검증은 없음.
- 주요 결과: 기존 최고 `EXP-007` Public `10.2519772928` 대비 `-0.0008586179` 개선됐다.
- 해석: 개선폭은 매우 작지만, local/layout/Public 방향이 모두 일치했으므로 EXP-009를 새 기준 모델로 채택한다.
- 다음 단계: core15 기준 objective/blending 재검증을 검토하되, Public 개선폭이 작으므로 제출 후보를 보수적으로 선별한다.

### 다음 대폭 개선 플랜 수립

- 작업 내용: EXP-009 이후 대폭 개선 가능성이 있는 구조 실험 후보와 실행 순서를 정리했다.
- 이유: Public 개선폭이 매우 작아진 상태라, 단순 제출 반복보다 남은 오차 구조를 진단하고 큰 후보부터 검증해야 하기 때문이다.
- 변경한 파일: `docs/18_next_big_improvement_plan.md`, `docs/brainstorming.md`, `docs/work_log.md`
- 검증 여부: 문서 계획 단계라 실행 검증은 없음.
- 주요 내용: error diagnostics, OOF residual correction, tail-aware two-stage model, time-index calibration, core15 objective 재검증, layout clustering, missing indicator를 우선순위로 정리했다.
- 다음 단계: `EXP-010 error diagnostics`를 구현해 현재 기준 모델의 residual을 분해한다.

### EXP-010 error diagnostics 구현 및 실행

- 작업 내용: 현재 기준 모델 `EXP-009 FS-04 core15 + regression_l1 seed ensemble`의 OOF residual을 target band, time index, pressure feature band, scenario, test shift 기준으로 분해하는 진단 스크립트를 구현하고 실행했다.
- 이유: Public 개선폭이 매우 작아진 상태라, 다음 대폭 개선 실험을 tail, time calibration, residual correction 중 어디로 갈지 수치로 결정하기 위해서다.
- 변경한 파일: `scripts/error_diagnostics.py`, `Makefile`, `docs/19_error_diagnostics.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 생성한 결과 파일: `reports/error_diagnostics_summary.csv`, `reports/error_diagnostics_summary.json`, `reports/error_diagnostics_summary.md`, `reports/error_diagnostics_oof.csv`, `reports/error_diagnostics_scenario_summary.csv`, `reports/error_diagnostics_test_shift.csv`
- 검증 여부: `py_compile`, `make error-diagnostics`를 실행했다. 루트 `submission.csv`는 `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv`와 SHA-256이 동일함을 확인했다.
- 주요 결과: OOF MAE는 `8.792140`, 전체 bias `prediction - target`은 `-3.600079`이었다. 실제 지연 `[50,inf)` 구간은 전체 row의 `7.952%`지만 MAE `52.082622`, 전체 MAE 기여도 `4.141610`으로 가장 큰 오차 원인이다.
- 해석: 현재 모델은 저지연 구간을 약간 과대예측하면서 고지연 tail을 크게 과소예측한다. 따라서 전역 scale 보정보다 tail probability 기반 보정이 적합하다.
- 다음 단계: `EXP-011 tail-aware two-stage correction`을 구현해 tail classifier/regressor와 gated correction을 검증한다.

### EXP-011 tail-aware two-stage correction 구현 및 실행

- 작업 내용: `EXP-009` 기준 OOF/test prediction 위에 tail classifier와 tail-only regressor를 학습해 gated correction을 적용하는 실험을 구현하고 실행했다.
- 이유: `EXP-010`에서 실제 지연 `50분 이상` tail이 가장 큰 오차 원인으로 확인됐기 때문에, 전체 scale 보정이 아니라 tail 후보 row에만 보정을 적용할 수 있는지 검증하기 위해서다.
- 변경한 파일: `scripts/tail_aware_experiment.py`, `Makefile`, `docs/20_tail_aware_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 생성한 결과 파일: `reports/tail_aware_summary.csv`, `reports/tail_aware_summary.json`, `reports/tail_aware_summary.md`
- 검증 여부: `py_compile`, `make tail-aware`를 실행했다. 보수 게이트를 통과한 후보가 없어 EXP-011 제출 파일은 생성하지 않았고, 루트 `submission.csv`는 기존 EXP-009 파일과 SHA-256이 동일함을 확인했다.
- 주요 결과: 가장 좋은 후보 `tau60_regression_l1_a0.05`도 scenario MAE `8.792140 -> 8.794652`로 `+0.002512` 악화됐다. `target >= 50` MAE는 `-0.456753` 개선됐지만, `target < 5` MAE가 `+0.145398` 악화됐다.
- 해석: tail 문제는 맞지만 classifier probability를 그대로 곱하는 보정은 false positive correction이 너무 넓게 퍼진다. tail 개선 기여보다 저지연 구간 악화 기여가 더 크다.
- 다음 단계: 보정 대상 row를 `probability cutoff`, `base prediction cutoff`, `pressure quantile`로 더 좁히는 selective gate 또는 bin별 residual median calibration을 검증한다.

### EXP-012 selective tail gate 구현 및 실행

- 작업 내용: `EXP-011`의 tail classifier/regressor 출력을 사용하되, `probability cutoff`, `base prediction cutoff`, `pressure quantile`을 모두 만족하는 row에만 hard/probability correction을 적용하는 selective gate 실험을 구현하고 실행했다.
- 이유: EXP-011에서 tail 보정 방향은 일부 효과가 있었지만 false positive correction이 넓게 퍼져 전체 MAE가 악화됐기 때문에, 보정 대상을 더 좁혀야 했다.
- 변경한 파일: `scripts/selective_tail_gate_experiment.py`, `Makefile`, `docs/21_selective_tail_gate_results.md`, `docs/14_mathematical_formulation.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 생성한 결과 파일: `reports/selective_tail_gate_summary.csv`, `reports/selective_tail_gate_summary.json`, `reports/selective_tail_gate_summary.md`, `outputs/submissions/submission_exp012_selective_tail_gate.csv`
- 검증 여부: `py_compile`, import smoke test, `make selective-tail-gate`, 제출 파일 행 수/ID 순서/결측/음수 sanity check를 실행했다.
- 구현 조정: 최초 선택 기준이 `test_selected_rate=0` 후보를 통과시켜 실질적으로 예측값이 변하지 않는 파일을 만들었다. 이후 `test_selected_rate > 0` 조건을 추가하고 재실행했다.
- 주요 결과: 선택 후보는 `tau45_regression_l1_p0.35_b25_orders_per_pack_stationq90_a0.10_hard`이다. scenario MAE는 `8.792140 -> 8.779961`로 `-0.012179` 개선됐고, layout stress MAE는 `8.832514 -> 8.815674`로 `-0.016840` 개선됐다.
- 제출 파일 상태: EXP-012 후보 파일은 test `3,727`행(`7.454%`)을 보정한다. 평균 보정은 `+0.310326`, p99 보정은 `+6.323255`, max 보정은 `+11.229032`이다. 루트 `submission.csv`는 기존 EXP-009와 동일하게 유지했다.
- 해석: local/layout 기준 제출해볼 만한 후보지만, `target < 5` 구간 MAE가 `+0.104112` 악화되는 리스크가 있어 EXP-009를 바로 대체하지 않는다.
- 다음 단계: 사용자가 `outputs/submissions/submission_exp012_selective_tail_gate.csv`를 제출하고 Public Score를 공유하면, selective gate 채택 또는 bin별 residual calibration 이동을 결정한다.

### EXP-012 제출 파일 활성화

- 작업 내용: 루트 `submission.csv`를 `outputs/submissions/submission_exp012_selective_tail_gate.csv`와 동일하게 전환했다.
- 이유: 사용자가 다음 작업 진행과 제출을 요청했고, EXP-012는 local scenario와 layout stress가 동시에 개선된 제출 후보이기 때문이다.
- 변경한 파일: `submission.csv`, `README.md`, `docs/21_selective_tail_gate_results.md`, `docs/brainstorming.md`, `docs/work_log.md`
- 검증 여부: SHA-256 일치, 제출 파일 행 수 `50,000`, 컬럼 수 `2`, sample submission ID 순서 일치, 결측 `0`, 음수 `0`을 확인했다.
- 주요 결과: 루트 `submission.csv`의 SHA-256은 `e188a8c90d04f5ba83929a0609058522bc4009f17c7b5563bf9662cd215e34b0`이며 EXP-012 후보 파일과 동일하다.
- 다음 단계: 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받은 뒤, EXP-012 채택 여부를 결정한다.

### EXP-012 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-012 selective tail gate` Public Score `10.2338212757`을 기록했다.
- 이유: selective tail gate가 실제 Public에서도 개선되는지 확인하고 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/22_exp012_public_review.md`, `docs/21_selective_tail_gate_results.md`, `docs/14_mathematical_formulation.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 검증 여부: Public Score 기록 및 개선폭 계산. 별도 코드 실행 검증은 없음.
- 주요 결과: 직전 최고 `EXP-009` Public Score `10.2511186749` 대비 `-0.0172973992` 개선됐다.
- 해석: EXP-012는 local scenario, layout stress, Public이 모두 같은 방향으로 개선됐으므로 현재 최고 기준 모델로 채택한다.
- 다음 단계: EXP-012 주변부 selective gate 탐색을 진행한다. 우선 후보는 `orders_per_pack_station q85/q90/q92/q95`, `p_tail 0.30/0.35/0.40`, `base_pred 23/25/27/30`, `alpha 0.07/0.10/0.13`이다.

### EXP-013 refined selective tail gate 구현 및 실행

- 작업 내용: EXP-012 주변부를 좁게 탐색하는 `refined selective tail gate` 실험을 구현하고 실행했다.
- 이유: EXP-012가 Public에서 개선됐으므로, 같은 구조에서 cutoff와 alpha를 미세 조정하면 추가 개선 가능성이 있는지 확인하기 위해서다.
- 변경한 파일: `scripts/refined_selective_tail_gate_experiment.py`, `Makefile`, `docs/23_refined_selective_tail_gate_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 생성한 결과 파일: `reports/refined_selective_tail_gate_summary.csv`, `reports/refined_selective_tail_gate_summary.json`, `reports/refined_selective_tail_gate_summary.md`
- 검증 여부: `py_compile`, import smoke test, `make refined-selective-tail-gate`를 실행했다.
- 주요 결과: best scenario 후보는 `tau45_regression_l1_p0.35_b23_orders_per_pack_stationq90_a0.13_hard`였고, EXP-012 대비 scenario MAE `-0.001223`, layout stress `-0.002053` 개선을 보였다.
- 해석: local/layout은 소폭 좋아졌지만 `target < 5` 비용이 EXP-012보다 커지고 test p99가 `50.084304 -> 51.848419`로 상승했다. 개선폭 대비 tail 상승 리스크가 커서 제출 후보로 채택하지 않는다.
- 제출 파일 상태: EXP-013 제출 파일은 생성하지 않았다. 루트 `submission.csv`는 EXP-012로 유지한다.
- 다음 단계: tail post-correction 주변부 반복보다 `EXP-014 bin residual median calibration`을 검토한다.

### EXP-014 bin residual calibration 구현 및 실행

- 작업 내용: EXP-012 OOF/test 예측을 재구성한 뒤 prediction band, `orders_per_pack_station` pressure bin, scenario time group별 residual median correction을 검증하는 실험을 구현하고 실행했다.
- 이유: EXP-013처럼 tail correction을 더 세게 미는 방식은 리스크 대비 개선폭이 작았고, EXP-012 이후에도 예측 구간/시간/압력별 체계적 residual이 남아 있을 가능성이 있었기 때문이다.
- 변경한 파일: `scripts/bin_residual_calibration_experiment.py`, `Makefile`, `docs/24_bin_residual_calibration_results.md`, `docs/14_mathematical_formulation.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`
- 생성한 결과 파일: `reports/bin_residual_calibration_summary.csv`, `reports/bin_residual_calibration_summary.json`, `reports/bin_residual_calibration_summary.md`, `outputs/submissions/submission_exp014_bin_residual_calibration.csv`
- 검증 여부: `py_compile`, `make bin-residual-calibration`, EXP-012 재구성 예측과 기존 EXP-012 제출 파일 동일성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 주요 결과: 선택 후보는 `pred_orders_time_s0.75_cap3.0`이다. EXP-012 대비 scenario MAE는 `8.779961 -> 8.773926`으로 `-0.006035` 개선됐고, layout stress delta는 `-0.004959`, low5 delta는 `-0.061545`였다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp014_bin_residual_calibration.csv`와 동일하게 전환했다. SHA-256은 `2ddebbfc1ca4d3952e2e1ae3e562be1c35f6e079b7763800083d37e1c767564f`이다.
- 해석: local scenario, layout stress, 저지연 구간이 모두 개선되고 test p99 상승이 `+0.020994`로 작아 제출 가치가 있다. 다만 거의 모든 row가 작은 보정을 받기 때문에 Public/Private 분포가 train residual 구조와 다르면 손해가 날 수 있다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 악화되면 EXP-012 파일로 되돌리고, 개선되면 EXP-014를 새 기준으로 채택한다.

### EXP-015 residual stacking 구현 및 실행

- 작업 내용: EXP-014 예측을 기준으로 OOF residual을 학습하는 2차 LightGBM residual stacking 실험을 구현하고 실행했다.
- 이유: EXP-014의 bin median correction은 안정적이지만 단순한 구간별 보정이라, 남은 비선형 residual 구조를 충분히 잡지 못할 가능성이 있었기 때문이다.
- 변경한 파일: `scripts/residual_stacking_experiment.py`, `Makefile`, `docs/25_residual_stacking_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 생성한 결과 파일: `reports/residual_stacking_summary.csv`, `reports/residual_stacking_summary.json`, `reports/residual_stacking_summary.md`, `outputs/submissions/submission_exp015_residual_stacking.csv`
- 검증 여부: `py_compile`, `make residual-stacking`, EXP-014 재구성 예측과 기존 EXP-014 제출 파일 동일성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 주요 결과: 선택 후보는 `compact_l1_a0.75_cap8_16`이다. EXP-014 대비 scenario MAE는 `8.773926 -> 8.752667`로 `-0.021258` 개선됐고, layout stress는 `8.810715 -> 8.785220`으로 `-0.025495` 개선됐다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp015_residual_stacking.csv`와 동일하게 전환했다. SHA-256은 `391dc82f0c0baea7e2ee92935fa13128ce6af3aa45e90a518e64416460caea79`이다.
- 해석: EXP-015는 최근 실험 중 local/layout 동시 개선폭이 가장 크다. 다만 test p99가 `54.260126`, max가 `82.674619`로 EXP-014보다 상승하므로 Public 확인 전까지 확인된 최고 Public은 EXP-012로 유지한다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 개선되면 residual stacking 계열을 기준으로 채택하고, 악화되면 EXP-014 또는 EXP-012로 되돌린다.

### EXP-015 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-015 residual stacking` Public Score `10.2106043199`를 기록했다.
- 이유: residual stacking이 실제 Public에서도 개선되는지 확인하고 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/26_exp015_public_review.md`, `README.md`, `agent.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `docs/25_residual_stacking_results.md`
- 검증 여부: Public Score 기록 및 개선폭 계산. 별도 모델 실행 검증은 없음.
- 주요 결과: 직전 최고 `EXP-012` Public Score `10.2338212757` 대비 `-0.0232169558` 개선됐다. `EXP-009` 대비로는 `-0.0405143550` 개선됐다.
- 해석: EXP-015는 local scenario, layout stress, Public이 모두 같은 방향으로 개선됐으므로 현재 최고 기준 모델로 채택한다.
- 다음 단계: EXP-015 주변부 residual stacking을 보수적으로 탐색한다. 우선순위는 `compact_l1` shrinkage/cap 미세 조정, residual feature ablation, EXP-015 기준 residual 재진단이다.

### EXP-016 refined residual stacking 구현 및 실행

- 작업 내용: EXP-015에서 효과가 확인된 `compact_l1` residual model을 고정하고, alpha와 residual cap을 더 강하게 촘촘히 탐색하는 EXP-016 실험을 구현하고 실행했다.
- 이유: EXP-015가 Public에서 개선됐기 때문에, residual correction을 조금 더 강화하면 추가 개선 가능성이 있다고 판단했기 때문이다.
- 변경한 파일: `scripts/refined_residual_stacking_experiment.py`, `Makefile`, `docs/27_refined_residual_stacking_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `README.md`, `agent.md`
- 생성한 결과 파일: `reports/refined_residual_stacking_summary.csv`, `reports/refined_residual_stacking_summary.json`, `reports/refined_residual_stacking_summary.md`, `outputs/submissions/submission_exp016_refined_residual_stacking.csv`
- 검증 여부: `py_compile`, `make refined-residual-stacking`, EXP-015 후보 재현성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 주요 결과: 선택 후보는 `compact_l1_a1.10_cap12_24`이다. EXP-015 대비 scenario MAE는 `8.752667 -> 8.750421`로 `-0.002246` 개선됐고, layout stress는 `8.785220 -> 8.783284`로 `-0.001936` 개선됐다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp016_refined_residual_stacking.csv`와 동일하게 전환했다. SHA-256은 `6b211a32802227f76541dce7fbffa6444c5caf90cb2e0287a33bceb79c6250a6`이다.
- 해석: EXP-016은 local/layout이 동시에 개선되어 제출 후보로 채택한다. 다만 개선폭은 작고 test p99 `56.345601`, max `86.091449`로 EXP-015보다 상승했으므로 Public 확인 전까지 최고 기준은 EXP-015로 유지한다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 악화되면 EXP-015로 되돌린다.

### EXP-016 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-016 refined residual stacking` Public Score `10.206634267`을 기록했다.
- 이유: EXP-016의 강화된 residual correction이 실제 Public에서도 개선되는지 확인하고 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/28_exp016_public_review.md`, `README.md`, `agent.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `docs/27_refined_residual_stacking_results.md`
- 검증 여부: Public Score 기록 및 개선폭 계산. 별도 모델 실행 검증은 없음.
- 주요 결과: 직전 최고 `EXP-015` Public Score `10.2106043199` 대비 `-0.0039700529` 개선됐다. `EXP-012` 대비로는 `-0.0271870087`, `EXP-009` 대비로는 `-0.0444844079` 개선됐다.
- 해석: EXP-016은 local scenario, layout stress, Public이 모두 같은 방향으로 개선됐으므로 현재 최고 기준 모델로 채택한다.
- 다음 단계: 무작정 alpha를 더 올리기보다 EXP-016 기준 residual을 target band/time band/pressure band로 재진단하고, 남은 과소예측 구간만 선택적으로 강화한다.

### EXP-016 이후 과감한 다음 방향 수립

- 작업 내용: EXP-016 이후 점수 추가 개선을 위한 과감한 실험 방향을 정리했다.
- 이유: EXP-015와 EXP-016에서 residual correction 강화가 Public 개선으로 이어졌지만, 개선폭이 작아지고 test p99/max가 올라가 전체 alpha 강화 반복은 위험해졌기 때문이다.
- 변경한 파일: `docs/29_bold_next_direction.md`, `docs/brainstorming.md`, `docs/work_log.md`
- 검증 여부: 문서 계획 단계라 모델 실행 검증은 없음.
- 주요 내용: `EXP-017 residual diagnostics after EXP-016`, `EXP-018 selective aggressive residual booster`, `EXP-019 segment-wise residual scaling` 순서로 다음 실험 방향을 잡았다.
- 해석: 다음 대폭 개선은 전체 row 보정 강화가 아니라 high residual/high pressure/high prediction row만 고르는 selective correction에서 나올 가능성이 높다.
- 다음 단계: EXP-016 OOF residual을 target band, prediction band, pressure band, time index 기준으로 재진단하는 스크립트를 구현한다.

### EXP-018 selective aggressive residual booster 구현 및 루트 활성화

- 작업 내용: EXP-016 예측을 기준으로 residual prediction, base prediction, pressure, time gate를 모두 통과한 row에만 추가 양의 residual 보정을 적용하는 EXP-018 실험을 구현하고 실행했다.
- 이유: EXP-016이 Public에서 개선됐지만 개선폭이 작고 test p99/max가 상승했으므로, 전체 alpha 강화 대신 남은 고지연 과소예측 후보만 좁게 보정하기 위해서다.
- 변경한 파일: `scripts/selective_aggressive_residual_booster_experiment.py`, `Makefile`, `docs/30_selective_aggressive_residual_booster_results.md`, `docs/29_bold_next_direction.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 생성한 결과 파일: `reports/selective_aggressive_residual_booster_summary.csv`, `reports/selective_aggressive_residual_booster_summary.json`, `reports/selective_aggressive_residual_booster_summary.md`, `outputs/submissions/submission_exp018_selective_aggressive_residual_booster.csv`
- 검증 여부: `make selective-aggressive-booster`, EXP-016 재구성 예측과 기존 EXP-016 제출 파일 동일성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 주요 결과: 선택 후보는 `rq90_b40_pack_pressureq75_t20_bt0.50_cap8`이다. EXP-016 대비 scenario MAE는 `8.750421 -> 8.749363`으로 `-0.001058` 개선됐고, layout stress는 `8.783284 -> 8.781616`으로 `-0.001668` 개선됐다.
- 선택 범위: train selected rate는 `0.005048`, test selected rate는 `0.008340`이며 test 기준 `417`개 row만 변경했다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp018_selective_aggressive_residual_booster.csv`와 동일하게 전환했다. SHA-256은 `585e98c859a5df79ec3a14c4c72e0e115f1323ea47686d13d7fd65a86601672a`이다.
- 해석: local scenario와 layout stress가 동시에 개선됐고 gate가 매우 좁아 제출할 가치는 있다. 다만 개선폭이 작고 test p99 `57.067927`, max `90.091449`로 EXP-016보다 상승했으므로, Public 확인 전까지 확인된 최고 기준은 EXP-016으로 유지한다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 악화되면 EXP-016 제출 파일로 되돌리고, 개선되면 EXP-018을 새 기준으로 채택한다.

### EXP-018 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-018 selective aggressive residual booster` Public Score `10.2060559807`을 기록했다.
- 이유: EXP-018의 좁은 추가 residual booster가 실제 Public에서도 개선되는지 확인하고 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/31_exp018_public_review.md`, `README.md`, `agent.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `docs/30_selective_aggressive_residual_booster_results.md`
- 검증 여부: Public Score 기록 및 개선폭 계산. 별도 모델 실행 검증은 없음.
- 주요 결과: 직전 최고 `EXP-016` Public Score `10.2066342670` 대비 `-0.0005782863` 개선됐다. `EXP-015` 대비로는 `-0.0045483392`, `EXP-009` 대비로는 `-0.0450626942` 개선됐다.
- 해석: EXP-018은 local scenario, layout stress, Public이 모두 같은 방향으로 개선됐으므로 현재 최고 기준 모델로 채택한다. 다만 개선폭이 매우 작아, 같은 형태의 gate 강화만 반복하면 기대 수익보다 Public/Private 분산 리스크가 커질 수 있다.
- 다음 단계: EXP-018을 기준으로 유지하되, 다음 실험은 `EXP-019 segment-wise residual scaling` 또는 residual model diversity처럼 보정 구조 자체를 넓히는 방향으로 간다.

### EXP-019 segment-wise residual scaling 착수

- 작업 내용: EXP-018 이후 더 과감한 개선을 위해 row별 residual scaling 실험을 시작했다.
- 이유: EXP-018은 Public에서 개선됐지만 개선폭이 `-0.0005782863`으로 작아, 같은 selective booster를 단순 강화하는 방식은 기대 개선보다 과적합 위험이 커졌기 때문이다.
- 변경 예정 파일: `scripts/segment_wise_residual_scaling_experiment.py`, `Makefile`, `docs/32_segment_wise_residual_scaling_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 검증 계획: EXP-016/EXP-018 재현성 확인, scenario GroupKFold, layout stress, test prediction distribution, 제출 파일 sanity check를 함께 확인한다.
- 채택 기준: EXP-018 대비 scenario MAE 개선, layout stress 악화 `+0.001` 이하, test p99 `65` 이하, test max `105` 이하를 우선 기준으로 둔다.

### EXP-019 segment-wise residual scaling 구현 및 루트 활성화

- 작업 내용: EXP-018을 기준으로 row별 residual scaling alpha를 다르게 적용하는 EXP-019 실험을 구현하고 실행했다.
- 이유: EXP-018의 selective booster는 Public에서 개선됐지만 개선폭이 매우 작아, 같은 gate를 단순 강화하기보다 low/negative/high segment별 correction 구조를 바꾸기 위해서다.
- 변경한 파일: `scripts/segment_wise_residual_scaling_experiment.py`, `Makefile`, `docs/32_segment_wise_residual_scaling_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 생성한 결과 파일: `reports/segment_wise_residual_scaling_summary.csv`, `reports/segment_wise_residual_scaling_summary.json`, `reports/segment_wise_residual_scaling_summary.md`, `outputs/submissions/submission_exp019_segment_wise_residual_scaling.csv`
- 검증 여부: `py_compile`, `make segment-wise-scaling`, EXP-018 재구성 예측과 기존 EXP-018 제출 파일 동일성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 실행 메모: 초기 후보 공간은 너무 넓어 후보 평가가 비효율적이어서 중단했고, high segment 조건 중심의 2,304개 후보로 축소해 재실행했다.
- 주요 결과: 선택 후보는 `b1.10_low25a0.80_negq10a1.25_hi40pack_pressureq75_rq90t20a1.65_cap16_32_boost`이다. EXP-018 대비 scenario MAE는 `8.749363 -> 8.747884`로 `-0.001479` 개선됐고, layout stress는 `8.781616 -> 8.779854`로 `-0.001762` 개선됐다.
- test 분포: EXP-018 대비 test changed rate는 `0.312080`, test p99는 `57.949697`, max는 `95.460754`이다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp019_segment_wise_residual_scaling.csv`와 동일하게 전환했다. SHA-256은 `6eeb599cf321e9147643b415bceb4bd2d0395387d06678f3e261edccaacfb841`이다.
- 해석: local scenario, layout stress, low5가 모두 개선되어 제출 가치가 있다. 다만 test row의 31.2%가 바뀌고 max가 EXP-018보다 상승했으므로, Public 확인 전까지 확인된 최고 기준은 EXP-018로 유지한다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 악화되면 EXP-018 제출 파일로 되돌리고, 개선되면 EXP-019를 새 기준으로 채택한다.

### EXP-019 Public Score 리뷰

- 작업 내용: 사용자가 공유한 `EXP-019 segment-wise residual scaling` Public Score `10.2056838241`을 기록했다.
- 이유: EXP-019의 segment-wise residual scaling이 실제 Public에서도 개선되는지 확인하고 기준 모델 채택 여부를 결정하기 위해서다.
- 변경한 파일: `docs/33_exp019_public_review.md`, `README.md`, `agent.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `docs/32_segment_wise_residual_scaling_results.md`
- 검증 여부: Public Score 기록 및 개선폭 계산. 별도 모델 실행 검증은 없음.
- 주요 결과: 직전 최고 `EXP-018` Public Score `10.2060559807` 대비 `-0.0003721566` 개선됐다. `EXP-016` 대비로는 `-0.0009504429`, `EXP-009` 대비로는 `-0.0454348508` 개선됐다.
- 해석: EXP-019는 local scenario, layout stress, Public이 모두 같은 방향으로 개선됐으므로 현재 최고 기준 모델로 채택한다. 다만 EXP-018 대비 개선폭이 작고 test row 변경률이 `31.208%`였으므로, 다음 실험은 더 과감한 확장보다 EXP-019의 리스크를 줄이는 방향이 낫다.
- 다음 단계: EXP-019 구조를 유지하되 high segment alpha/cap/booster를 조금 줄인 후보나 residual model diversity를 보조 ranking signal로 쓰는 후보를 검증한다.

### EXP-020 risk-reduced segment scaling 착수

- 작업 내용: EXP-019 이후 변경률과 test max 리스크를 줄이는 risk-reduced segment-wise scaling 실험을 시작했다.
- 이유: EXP-019가 Public에서 개선됐지만 개선폭이 `-0.0003721566`으로 작고 test row 변경률이 `31.208%`라, 같은 구조를 더 키우기보다 안정성을 개선하는 후보를 확인해야 하기 때문이다.
- 변경 예정 파일: `scripts/risk_reduced_segment_scaling_experiment.py`, `Makefile`, `docs/34_risk_reduced_segment_scaling_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 검증 계획: EXP-018/EXP-019 재현성 확인, scenario GroupKFold, layout stress, test prediction distribution, 제출 파일 sanity check를 함께 확인한다.
- 채택 기준: EXP-018 대비 scenario MAE 개선, EXP-019 대비 local 손실 `+0.00075` 이하, layout stress 악화 `+0.001` 이하, test max `94` 이하 또는 changed rate 감소를 우선 기준으로 둔다.

### EXP-020 risk-reduced segment scaling 구현 및 루트 활성화

- 작업 내용: EXP-019 구조를 유지하되 low cutoff, negative residual quantile/alpha, high alpha, cap, booster 여부를 주변부에서 탐색하는 EXP-020 실험을 구현하고 실행했다.
- 이유: EXP-019는 Public에서 개선됐지만 test row 변경률 `31.208%`, test max `95.460754`로 Private 분산 리스크가 남아 있어, local 이득을 대부분 유지하면서 risk distribution을 낮추는 후보를 찾기 위해서다.
- 변경한 파일: `scripts/risk_reduced_segment_scaling_experiment.py`, `Makefile`, `docs/34_risk_reduced_segment_scaling_results.md`, `docs/brainstorming.md`, `docs/work_log.md`, `docs/14_mathematical_formulation.md`, `README.md`, `agent.md`
- 생성한 결과 파일: `reports/risk_reduced_segment_scaling_summary.csv`, `reports/risk_reduced_segment_scaling_summary.json`, `reports/risk_reduced_segment_scaling_summary.md`, `outputs/submissions/submission_exp020_risk_reduced_segment_scaling.csv`
- 검증 여부: `py_compile`, `make risk-reduced-scaling`, EXP-019 재구성 예측과 기존 EXP-019 제출 파일 동일성 확인, 제출 파일 행 수/컬럼/ID 순서/결측/음수 sanity check를 실행했다.
- 실행 메모: 첫 실행은 q05/q85 threshold가 기존 EXP-019 helper에 없어 중단됐고, EXP-020 전용 threshold builder를 추가해 재실행했다.
- 주요 결과: 선택 후보는 `b1.10_low20a0.80_negq5a1.25_hi40pack_pressureq75_rq90t20a1.45_cap16_32_boost`이다. EXP-019 대비 scenario MAE는 `8.747884 -> 8.747963`으로 `+0.000079` 손실이고, EXP-018 대비로는 `-0.001400` 개선을 유지했다.
- layout/risk: EXP-019 대비 layout stress delta는 `+0.000449`로 허용 범위 안이며, EXP-018 대비 changed rate는 `0.247660`, EXP-019 대비 changed rate는 `0.072760`, test p99는 `57.569044`, max는 `93.508280`이다.
- 제출 파일 상태: 루트 `submission.csv`를 `outputs/submissions/submission_exp020_risk_reduced_segment_scaling.csv`와 동일하게 전환했다. SHA-256은 `d8003554ea040bca3b64b3021d96d9856215ab9e5ca791d13256936b5b3dfb20`이다.
- 해석: EXP-020은 EXP-019보다 local은 아주 소폭 나빠지지만, test max와 변경률 리스크를 의미 있게 낮춘다. Public 확인 전까지 확인된 최고 기준은 EXP-019로 유지한다.
- 다음 단계: 현재 루트 `submission.csv`를 데이콘에 제출하고 Public Score를 공유받는다. 악화되면 EXP-019로 되돌리고, 개선되면 EXP-020을 새 기준으로 채택한다.
