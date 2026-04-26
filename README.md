# Smart Warehouse Delay Prediction

데이콘 스마트 창고 출고 지연 예측 AI 경진대회용 프로젝트입니다.

현재 단계의 목표는 재현 가능한 실험 파이프라인을 유지하면서 Public Score가 개선되는 후보만 보수적으로 제출하는 것입니다.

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

## Error Diagnostics

`EXP-010`에서 현재 기준 모델 `EXP-009 FS-04 core15 + regression_l1 seed ensemble`의 OOF residual을 target band, time index, pressure band, test shift 기준으로 분해합니다.

```bash
make error-diagnostics
```

결과는 `reports/error_diagnostics_summary.*`, `reports/error_diagnostics_oof.csv`, `reports/error_diagnostics_scenario_summary.csv`, `reports/error_diagnostics_test_shift.csv`에 저장됩니다. 이 작업은 루트 `submission.csv`를 변경하지 않습니다.

## Tail-Aware Experiment

`EXP-011`에서 tail classifier/regressor 기반 two-stage correction을 검증합니다.

```bash
make tail-aware
```

결과는 `reports/tail_aware_summary.*`에 저장됩니다. 현재 실험 결과에서는 모든 후보가 `EXP-009`보다 악화되어 루트 `submission.csv`를 변경하지 않았습니다.

## Selective Tail Gate

`EXP-012`에서 probability, base prediction, pressure 조건을 함께 사용해 tail 보정 대상을 좁힌 후보를 검증합니다.

```bash
make selective-tail-gate
```

결과는 `reports/selective_tail_gate_summary.*`에 저장됩니다. 선택 후보는 `outputs/submissions/submission_exp012_selective_tail_gate.csv`에 저장되며, 루트 `submission.csv`는 자동 변경하지 않습니다.

`EXP-013`에서 EXP-012 주변부를 더 좁게 탐색합니다.

```bash
make refined-selective-tail-gate
```

결과는 `reports/refined_selective_tail_gate_summary.*`에 저장됩니다. 현재 실험에서는 EXP-012 대비 local 개선폭이 작고 tail 상승 리스크가 커서 제출 파일을 생성하지 않았습니다.

## Bin Residual Calibration

`EXP-014`에서 EXP-012 예측의 남은 residual을 prediction/order pressure/time bin별 median으로 작게 보정합니다.

```bash
make bin-residual-calibration
```

결과는 `reports/bin_residual_calibration_summary.*`와 `outputs/submissions/submission_exp014_bin_residual_calibration.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-014 후보 파일과 동일하게 전환했습니다.

## Residual Stacking

`EXP-015`에서 EXP-014 예측의 남은 residual을 OOF 기반 2차 LightGBM 모델로 학습합니다.

```bash
make residual-stacking
```

결과는 `reports/residual_stacking_summary.*`와 `outputs/submissions/submission_exp015_residual_stacking.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-015 후보 파일과 동일하게 전환했습니다.

`EXP-016`에서 EXP-015의 `compact_l1` residual stacking 주변부를 더 강하게 탐색합니다.

```bash
make refined-residual-stacking
```

결과는 `reports/refined_residual_stacking_summary.*`와 `outputs/submissions/submission_exp016_refined_residual_stacking.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-016 후보 파일과 동일하게 전환했습니다.

`EXP-018`에서 EXP-016 예측을 기준으로 high residual, high prediction, high pressure, late time row에만 추가 양의 보정을 적용합니다.

```bash
make selective-aggressive-booster
```

결과는 `reports/selective_aggressive_residual_booster_summary.*`와 `outputs/submissions/submission_exp018_selective_aggressive_residual_booster.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-018 후보 파일과 동일하게 전환했습니다.

`EXP-019`에서 EXP-018을 기준으로 row 상태별 residual scaling alpha를 다르게 적용합니다.

```bash
make segment-wise-scaling
```

결과는 `reports/segment_wise_residual_scaling_summary.*`와 `outputs/submissions/submission_exp019_segment_wise_residual_scaling.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-019 후보 파일과 동일하게 전환했습니다.

`EXP-020`에서 EXP-019 구조를 유지하되 changed rate와 test max를 낮춘 risk-reduced 후보를 탐색합니다.

```bash
make risk-reduced-scaling
```

결과는 `reports/risk_reduced_segment_scaling_summary.*`와 `outputs/submissions/submission_exp020_risk_reduced_segment_scaling.csv`에 저장됩니다. 루트 `submission.csv`는 검증 후 EXP-020 후보 파일과 동일하게 전환했습니다.

## 다음 단계

1. 현재 루트의 `submission.csv`는 `EXP-020 risk-reduced segment scaling` 제출 후보입니다.
2. 현재 최고 Public Score 기준 모델은 `EXP-019 segment-wise residual scaling`이며, 점수는 `10.2056838241`입니다.
3. 직전 최고 `EXP-009`는 local scenario MAE `8.792140`, layout holdout MAE `8.798772`, Public Score `10.2511186749`였습니다.
4. `EXP-010` 잔차 진단 결과, 실제 지연 `50분 이상` tail이 전체 MAE의 약 `4.141610 / 8.792140`을 차지하며 가장 큰 오차 원인입니다.
5. `EXP-011` 단순 tail probability 보정은 tail MAE를 줄였지만 저지연 구간 false positive 비용이 더 커서 채택하지 않습니다.
6. `EXP-012` selective tail gate는 scenario MAE `8.792140 -> 8.779961`, layout stress MAE `8.832514 -> 8.815674`로 개선되어 별도 제출 후보를 생성했습니다.
7. EXP-012 Public Score는 `10.2338212757`로 EXP-009 대비 `-0.0172973992` 개선되어 현재 기준 모델로 채택합니다.
8. EXP-013 주변부 탐색은 제출 후보로 채택하지 않았습니다.
9. EXP-014 bin residual calibration은 scenario MAE `8.779961 -> 8.773926`, layout stress delta `-0.004959`, low5 delta `-0.061545`로 개선되어 제출 후보로 활성화했습니다.
10. EXP-015 residual stacking은 scenario MAE `8.773926 -> 8.752667`, layout stress delta `-0.025495`로 크게 개선되어 제출 후보로 활성화했습니다.
11. EXP-015 Public Score는 `10.2106043199`로 EXP-012 대비 `-0.0232169558` 개선되어 현재 기준 모델로 채택합니다.
12. EXP-016 refined residual stacking은 EXP-015 대비 scenario MAE `8.752667 -> 8.750421`, layout stress delta `-0.001936`으로 추가 개선되어 제출 후보로 활성화했습니다.
13. EXP-016 Public Score는 `10.2066342670`로 EXP-015 대비 `-0.0039700529` 개선되어 현재 기준 모델로 채택합니다.
14. EXP-018 selective aggressive residual booster는 EXP-016 대비 scenario MAE `8.750421 -> 8.749363`, layout stress delta `-0.001668`로 소폭 개선되어 제출 후보로 활성화했습니다.
15. EXP-018 Public Score는 `10.2060559807`로 EXP-016 대비 `-0.0005782863` 개선되어 현재 기준 모델로 채택합니다.
16. EXP-019 segment-wise residual scaling은 EXP-018 대비 scenario MAE `8.749363 -> 8.747884`, layout stress delta `-0.001762`로 개선되어 제출 후보로 활성화했습니다.
17. EXP-019 Public Score는 `10.2056838241`로 EXP-018 대비 `-0.0003721566` 개선되어 현재 기준 모델로 채택합니다.
18. EXP-020 risk-reduced segment scaling은 EXP-019 대비 scenario MAE가 `+0.000079`로 거의 유지되고, EXP-018 대비 changed rate를 `0.312080 -> 0.247660`, test max를 `95.460754 -> 93.508280`로 낮춰 제출 후보로 활성화했습니다.
19. 다음 액션은 현재 루트 `submission.csv`를 제출해 Public Score를 확인하는 것입니다. 악화되면 EXP-019로 되돌리고, 개선되면 EXP-020을 새 기준으로 채택합니다.
