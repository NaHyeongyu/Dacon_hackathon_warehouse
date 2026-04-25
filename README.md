# Smart Warehouse Delay Prediction

데이콘 스마트 창고 출고 지연 예측 AI 경진대회용 프로젝트입니다.

현재 단계의 목표는 모델링 전에 재현 가능한 프로젝트 구조와 검증 기준을 먼저 고정하는 것입니다.

## 데이터

현재 원본 CSV는 프로젝트 루트에 둔 상태로 사용합니다.

- `train.csv`
- `test.csv`
- `layout_info.csv`
- `sample_submission.csv`

나중에 `data/` 폴더로 옮겨도 `scripts/check_data.py`는 루트와 `data/`를 모두 확인하도록 되어 있습니다.

## 구조

```text
.
├── docs/                  # 검증 전략, 실험 기록 문서
├── notebooks/             # EDA 노트북
├── outputs/
│   ├── figures/           # EDA/모델링 그림
│   ├── models/            # 학습된 모델
│   └── submissions/       # 제출 파일
├── reports/               # 최종 제출 자료 초안
├── scripts/               # 실행 스크립트
└── src/                   # 공통 설정/유틸 코드
```

## 환경 설정

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 첫 점검

```bash
python3 -B scripts/check_data.py
```

또는

```bash
make check-data
```

## 검증 baseline

모델링 전에 split별 median baseline과 그룹 누수 여부를 확인합니다.

```bash
make validation-baseline
```

결과는 `reports/validation_baseline_summary.*`에 저장됩니다.

## Feature Baseline

합의된 `EXP-001` 실험을 실행합니다. `.venv` 환경과 `requirements.txt` 설치가 필요합니다.

```bash
make feature-baseline
```

결과는 `reports/feature_baseline_summary.*`와 `reports/environment_versions.txt`에 저장됩니다.

## Submission

`FS-02 operation + layout structure` 기준 scenario GroupKFold 앙상블 제출 파일을 생성합니다.

```bash
make submission
```

결과는 `outputs/submissions/submission_exp001_fs02_lgbm.csv`와 루트 `submission.csv`에 저장됩니다.

`FS-03 operation + layout + queue ratio` 제출 후보는 아래 명령으로 생성합니다.

```bash
make submission-queue
```

`EXP-004`에서 선택한 `FS-03 + regression_l1` 제출 후보는 아래 명령으로 생성합니다.

```bash
make submission-l1
```

`EXP-005`에서 선택한 `90% regression_l1 + 10% regression` blend 제출 후보는 아래 명령으로 생성합니다.

```bash
make submission-blend
```

## Queue Ratio Experiment

`EXP-003` queue ratio features를 검증합니다.

```bash
make queue-ratio
```

결과는 `reports/queue_ratio_summary.*`에 저장됩니다.

## Objective Comparison

`EXP-004` objective/loss 비교를 실행합니다. 피처는 `FS-03 operation + layout + queue ratio`로 고정합니다.

```bash
make objective-comparison
```

결과는 `reports/objective_comparison_summary.*`에 저장됩니다.

## Blending Experiment

`EXP-005`에서 `FS-03 regression_l1` 예측과 `FS-03 regression` 예측을 섞어 tail 복원 비용을 확인합니다.

```bash
make blending
```

결과는 `reports/blending_summary.*`에 저장됩니다.

## Seed Ensemble

`EXP-006`에서 `FS-03 + regression_l1` 구조를 고정하고 seed ensemble 안정성을 확인합니다.

```bash
make seed-ensemble
```

결과는 `reports/seed_ensemble_summary.*`에 저장됩니다.

## Scenario Context Experiment

`EXP-007`에서 `FS-03`에 시나리오 내부 시간 순서와 현재/과거 lag/rolling/expanding 문맥을 추가한 `FS-04`를 검증합니다.

```bash
make scenario-context
```

결과는 `reports/scenario_context_summary.*`에 저장됩니다.

`FS-04 + regression_l1` seed ensemble 제출 후보는 아래 명령으로 생성합니다.

```bash
make seed-ensemble-context
```

결과는 `reports/scenario_context_seed_ensemble_summary.*`, `outputs/submissions/submission_exp007_fs04_l1_seed_ensemble.csv`, 루트 `submission.csv`에 저장됩니다.

`EXP-009`에서 `FS04_core15_full + regression_l1` seed ensemble 제출 후보는 아래 명령으로 생성합니다.

```bash
make seed-ensemble-core15
```

결과는 `reports/scenario_context_core15_seed_ensemble_summary.*`, `outputs/submissions/submission_exp009_fs04_core15_l1_seed_ensemble.csv`, 루트 `submission.csv`에 저장됩니다.

## Time Context Ablation

`EXP-008`에서 FS-04 time-context 구성을 줄이거나 바꾼 후보를 검증합니다.

```bash
make time-context-ablation
```

결과는 `reports/time_context_ablation_summary.*`와 `reports/time_context_ablation_importance.csv`에 저장됩니다.

## 다음 단계

1. 현재 루트의 `submission.csv`는 `EXP-009 FS-04 core15 + regression_l1 seed ensemble` 제출 후보입니다.
2. 현재 최고 Public Score 기준 모델은 `EXP-007 seed ensemble`이며, 점수는 `10.2519772928`입니다.
3. `EXP-009`는 local scenario MAE `8.792140`, layout holdout MAE `8.798772`로 `EXP-007`보다 개선되어 다음 제출 후보입니다.
4. 제출 후 Public Score가 `10.2519772928`보다 낮으면 EXP-009를 기준 모델로 채택합니다.
5. Public이 악화되면 루트 `submission.csv`를 EXP-007 제출 파일로 되돌립니다.
