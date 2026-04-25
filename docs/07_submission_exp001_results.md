# EXP-001 Submission Results

## 작업 개요

`FS-02 operation + layout structure` 기준으로 제출 파이프라인을 만들고 실행했다.

방식:

- split: `scenario_group_kfold`
- folds: 5
- model: `LGBMRegressor`
- feature set: 운영 피처 90개 + layout 구조 피처
- raw `scenario_id`: 사용하지 않음
- raw `layout_id`: 사용하지 않음
- test prediction: 5개 fold 모델 예측 평균

## 생성 파일

- `outputs/submissions/submission_exp001_fs02_lgbm.csv`
- `submission.csv`
- `reports/submission_exp001_summary.json`
- `reports/submission_exp001_summary.md`

`submission.csv`는 데이콘 제출 양식과 같은 50,000행, 2컬럼 구조다.

## OOF 결과

| metric | value |
| --- | ---: |
| OOF raw MAE | 9.852246 |
| OOF clip0 MAE | 9.852182 |

음수 지연은 물리적으로 말이 되지 않고, OOF에서도 0 하한 clipping이 미세하게 개선되어 submission에는 `clip0` 예측을 사용했다.

fold별 결과:

| fold | raw MAE | clip0 MAE | best iter |
| ---: | ---: | ---: | ---: |
| 1 | 9.766429 | 9.766245 | 167 |
| 2 | 10.028842 | 10.028809 | 114 |
| 3 | 9.868706 | 9.868706 | 79 |
| 4 | 9.718890 | 9.718789 | 133 |
| 5 | 9.878362 | 9.878362 | 80 |

## 제출 파일 sanity check

확인 결과:

- 행 수: 50,000
- 컬럼 수: 2
- 컬럼: `ID`, `avg_delay_minutes_next_30m`
- 결측 예측값: 0개
- 음수 예측값: 0개
- `sample_submission.csv`와 ID 순서 일치

예측값 분포:

| statistic | value |
| --- | ---: |
| min | 1.527069 |
| 1% | 3.288236 |
| 5% | 4.359255 |
| 25% | 6.377206 |
| 50% | 19.403895 |
| 75% | 37.677231 |
| 95% | 48.788155 |
| 99% | 68.887225 |
| max | 122.268369 |
| mean | 23.142018 |

## test 예측값이 높은 이유 점검

test 예측 중앙값이 train target 중앙값보다 높았다.

```text
train target median = 9.032652
test prediction median = 19.403895
```

버그 가능성을 확인하기 위해 주요 지연 유발 변수의 train/test 평균을 비교했다.

test에서 더 높은 변수:

| column | train mean | test mean | ratio |
| --- | ---: | ---: | ---: |
| `charge_queue_length` | 2.6330 | 4.0260 | 1.5291 |
| `robot_charging` | 6.1287 | 9.2472 | 1.5088 |
| `avg_charge_wait` | 2.4176 | 3.5567 | 1.4712 |
| `blocked_path_15m` | 0.4630 | 0.6632 | 1.4323 |
| `order_inflow_15m` | 94.5857 | 131.6763 | 1.3921 |
| `fault_count_15m` | 0.3366 | 0.4670 | 1.3875 |
| `low_battery_ratio` | 0.1362 | 0.1867 | 1.3710 |
| `congestion_score` | 9.9860 | 12.6969 | 1.2715 |

해석:

- test는 train보다 주문 유입, 충전 병목, 경로 차단, 장애, 저배터리, 혼잡이 전반적으로 높다.
- 따라서 test 예측값이 train target 중앙값보다 높은 것은 버그라기보다 분포 차이에 따른 결과로 보는 것이 타당하다.

## 제출 판단

현재 submission은 기술적으로 제출 가능하다.

다만 이 파일은 첫 baseline 제출용이다.

기대:

- Public LB와 로컬 `scenario_group_kfold`의 관계를 확인하는 기준 제출로 가치가 있다.

주의:

- 아직 objective 비교, 결측 indicator, 파생 비율 변수, feature importance 검토를 하지 않았다.
- 하루 제출 제한이 있으므로, 대회 일정이 넉넉하면 추가 개선 후 제출해도 된다.

현재 판단:

```text
첫 리더보드 기준점이 필요하면 제출해도 된다.
점수 최적화를 더 하고 싶다면 다음 개선 실험 후 제출한다.
```

## 다음 작업 후보

1. `regression` vs `regression_l1` objective 비교
2. 핵심 비율 파생 변수 추가
3. 결측 indicator 추가 여부 검증
4. feature importance 확인
5. Public LB 제출 후 로컬 검증과의 차이 기록
