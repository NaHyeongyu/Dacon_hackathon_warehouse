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
