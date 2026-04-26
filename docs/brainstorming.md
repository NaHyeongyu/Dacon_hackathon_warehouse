# Brainstorming

## 2026-04-24

### 초기 진행 방식

논의한 질문:

- 해커톤 제출용 프로젝트를 바로 구현할지, 검증 전략부터 나눠서 볼지.

합의된 방향:

- 한 번에 모델링까지 진행하지 않는다.
- 프로젝트 세팅을 먼저 끝낸다.
- 이후 수학적인 검증과 실험 설계를 먼저 확정한다.
- 코드 작업은 브레인스토밍이 끝나고 서로 확신이 들 때 진행한다.

현재 후보 접근:

- Random KFold baseline은 참고용으로만 둔다.
- `scenario_id` 기준 GroupKFold를 주 검증 후보로 본다.
- `layout_info.csv`는 merge 전후 실험으로 효과를 검증한다.

보류한 결정:

- 최종 검증 split 방식
- 첫 baseline 모델 종류
- layout 파생 피처 설계

### 데이터 구성 이해

논의한 질문:

- 우리가 예측해야 하는 단위가 무엇인지.
- train/test가 어떤 방식으로 나뉘어 있는지.
- 최종 제출물과 2차 평가 대비 산출물이 무엇인지.

확인한 사실:

- 예측 단위는 시나리오가 아니라 각 스냅샷 행이다.
- train은 10,000개 시나리오, test는 2,000개 시나리오로 구성된다.
- 각 시나리오는 25개 행이다.
- train/test 간 `scenario_id`는 겹치지 않는다.
- test에는 train에서 보지 못한 `layout_id` 50개가 포함된다.

현재 판단:

- `scenario_id` 기준 일반화는 반드시 검증해야 한다.
- `layout_id` unseen 일반화도 별도 점검 후보로 둬야 한다.
- 제출 파일은 50,000개 test 행 각각에 대한 예측값이어야 한다.

### 변수 영향 가설

논의한 질문:

- 실제 데이터에 있는 변수 중 향후 30분 출고 처리량/지연에 영향을 줄 수 있는 요소가 무엇인지.

현재 판단:

- 타깃은 실제 생산량이 아니라 향후 30분 평균 지연 시간이므로, 생산량은 "출고 처리 능력" 또는 "처리량을 떨어뜨리는 병목" 관점으로 해석한다.
- 가장 중요한 축은 수요 압력, 로봇 가용 능력, 배터리/충전, 혼잡/이동 효율, 패킹/도크 병목, 장애/복구, 레이아웃 구조다.
- 환경/IT/인력 변수도 영향이 가능하지만 1차 우선순위는 운영 병목에 직접 연결되는 변수로 둔다.

보류한 결정:

- 1차 EDA를 핵심 후보 변수 중심으로 좁힐지, 전체 변수를 동시에 볼지.
- 파생 변수를 수동으로 소수만 만들지, GBDT 모델에 상호작용을 맡길지.

### 검증과 채점 방식 이해

논의한 질문:

- 실제 정답이 없는 test 데이터에서 검증과 채점이 어떻게 이루어지는지.

현재 판단:

- 로컬 검증은 `train.csv`를 다시 학습/검증 fold로 나누어 수행한다.
- 데이콘 실제 채점은 `test.csv` 예측 제출 파일을 서버의 숨겨진 정답과 비교해서 수행한다.
- Public Score는 test의 30%, Private Score는 test의 70% 기준이다.
- 최종 판단은 Public보다 Private 일반화에 맞춰야 한다.
- 같은 시나리오의 25개 행 구조 때문에 랜덤 KFold는 낙관적일 수 있고, `scenario_id` 기준 GroupKFold가 더 적절한 주 검증 후보이다.

### 수학적 접근

논의한 질문:

- 이 문제를 수학적으로 어떤 형태로 보고 풀어야 하는지.

현재 판단:

- 한 행은 `x_{s,t}`와 `z_l`로 표현하고, 타깃은 `y_{s,t}`로 둔다.
- 목표 함수는 `E[|Y - f(X, Z)|]`를 최소화하는 것이다.
- MAE에서는 최적 예측값이 조건부 평균이 아니라 조건부 중앙값이다.
- 창고 운영은 `수요율 lambda`, `처리율 mu`, `혼잡/병목`이 연결된 대기열 문제처럼 해석할 수 있다.
- 지연은 `lambda / mu`가 커질수록 비선형적으로 증가할 가능성이 높다.
- 따라서 절대값 변수뿐 아니라 `order_inflow_15m / robot_active`, `charge_queue_length / charger_count` 같은 비율이 중요할 수 있다.
- 같은 시나리오 행들은 독립이 아니므로 `Y_{s,t} = g(X_{s,t}, Z_l) + U_s + E_{s,t}`처럼 시나리오 효과를 고려해야 한다.
- test에 unseen layout이 있으므로 `Y_{s,t} = g(X_{s,t}, Z_l) + V_l + U_s + E_{s,t}` 관점도 필요하다.

보류한 결정:

- 첫 모델의 loss를 MAE 계열로 둘지.
- target 변환을 할지.
- layout holdout 검증을 필수로 둘지 보조로 둘지.
- 파생 비율/상호작용 피처를 얼마나 일찍 넣을지.

추천 방향:

- 주 검증 지표는 `scenario_id` 기준 GroupKFold로 둔다.
- `layout_id` holdout은 최종 의사결정용 주 지표가 아니라 unseen layout 대응력을 확인하는 보조 스트레스 테스트로 둔다.
- 이유는 실제 test가 seen layout과 unseen layout을 함께 포함하기 때문이다.
- layout holdout만 주 지표로 삼으면 train/test에 공통으로 존재하는 layout 효과를 과소평가할 수 있다.
- 반대로 scenario GroupKFold만 보면 unseen layout 리스크를 놓칠 수 있으므로, 둘을 같이 본다.

구현 결과:

- `random_kfold`, `scenario_group_kfold`, `layout_group_holdout` 세 split을 구현했다.
- fold별 train target median을 예측하는 상수 baseline을 계산했다.
- median baseline MAE는 세 split 모두 약 14.61로 비슷했다.
- `random_kfold`는 validation fold마다 평균 약 9,960개 scenario가 train에도 존재해 feature 모델에서는 누수성 낙관 평가 위험이 크다.
- `scenario_group_kfold`는 scenario overlap이 0이라 주 검증으로 적합하다.
- `layout_group_holdout`은 layout overlap이 0이고 fold별 MAE 변동이 가장 커서 unseen layout 스트레스 테스트로 적합하다.

### 현재 접근에 대한 비판적 검토

좋은 점:

- 바로 모델을 만들지 않고 문제 단위, 타깃, 검증 구조를 먼저 확인했다.
- `scenario_id`와 `layout_id` 일반화 문제를 분리해서 보기 시작했다.
- MAE에서 median baseline이 맞다는 수학적 기준선을 세웠다.
- 실험 결과를 `reports/`와 `docs/`에 남겨 추후 비교 가능하게 했다.

약한 점:

- median baseline은 feature를 전혀 쓰지 않으므로 Random KFold의 낙관 평가 문제를 수치로 증명하지는 못한다.
- `layout_group_holdout`은 보조 스트레스 테스트로 유용하지만, 실제 test의 seen/unseen layout 혼합 구조와 완전히 같지는 않다.
- 아직 train/test의 feature 분포 차이를 확인하지 않았다.
- `layout_info`의 구조 변수가 실제로 unseen layout 일반화에 도움이 되는지 아직 검증하지 않았다.
- 같은 scenario 안의 25개 row가 시간 순서인지, row 순서에서 파생 가능한 안전한 시점 변수가 있는지 확인하지 않았다.
- 결측치가 단순 누락인지, 운영 상태 자체의 신호인지 아직 판단하지 않았다.

다음에 꼭 확인할 것:

- 단순 feature 모델에서 Random KFold와 Scenario GroupKFold 점수 차이가 실제로 벌어지는지 확인한다.
- train/test-only layout의 `layout_info` 분포 차이를 확인한다.
- 결측 패턴이 train/test 및 target과 어떤 관계인지 확인한다.
- target의 긴 꼬리 때문에 MAE 기준에서 고지연 구간을 얼마나 포기하거나 잡아야 하는지 검토한다.

### 다음 실험 계획

논의한 질문:

- median baseline 이후 어떤 실험을 먼저 해야 하는지.

합의 후보:

- 다음 실험은 `EXP-001: feature baseline split stress test`로 둔다.
- 목적은 고성능 모델이 아니라 split 리스크와 layout_info의 가치를 확인하는 것이다.
- 첫 모델은 LightGBM 단일 모델을 후보로 둔다.
- feature set은 `FS-01 operation only`, `FS-02 operation + layout structure`만 비교한다.
- raw `scenario_id`와 raw `layout_id`는 첫 실험에서 제외한다.
- 세 split은 기존처럼 `random_kfold`, `scenario_group_kfold`, `layout_group_holdout`을 모두 본다.

채택 기준:

- `scenario_group_kfold`에서 median baseline보다 개선되어야 한다.
- `FS-02`가 `FS-01`보다 좋아지고 `layout_group_holdout`에서 크게 무너지지 않으면 layout_info를 채택 후보로 본다.
- Random KFold에서만 좋아지는 개선은 보류한다.

보류한 결정:

- LightGBM 의존성을 설치할지.
- objective를 `regression_l1`로 둘지.
- `layout_type`을 one-hot으로 할지 category로 둘지.
- 결측 indicator를 첫 실험에 넣을지.

### EXP-001 결과

구현/실행:

- `.venv`를 만들고 `requirements.txt`를 설치했다.
- LightGBM import를 위해 macOS OpenMP 런타임 `libomp`를 설치했다.
- `FS-01 operation only`, `FS-02 operation + layout structure`를 실행했다.
- `random_kfold`, `scenario_group_kfold`, `layout_group_holdout` 세 split을 모두 비교했다.

중요 조정:

- 최초 `regression_l1`, `n_estimators=1000` 설정은 첫 실험 목적 대비 너무 오래 걸려 중단했다.
- `EXP-001`은 split stress test이므로 `objective=regression`, `n_estimators=300`으로 조정했다.
- MAE objective는 최종 모델 단계에서 별도 비교한다.

확인한 사실:

- `FS-01`에서 Random KFold MAE는 9.634609, Scenario GroupKFold MAE는 10.450925였다.
- `FS-02`에서 Random KFold MAE는 8.480070, Scenario GroupKFold MAE는 9.852246이었다.
- feature 모델에서는 Random KFold가 확실히 낙관적인 점수를 만든다.
- `FS-02`는 `FS-01`보다 scenario 기준과 layout holdout 기준 모두에서 개선됐다.

현재 판단:

- 주 검증은 `scenario_group_kfold`로 유지한다.
- `layout_group_holdout`은 보조 스트레스 테스트로 유지한다.
- `layout_info` 구조 피처는 채택 후보로 둔다.
- 다음 baseline은 `FS-02 operation + layout structure`를 기준으로 한다.

### EXP-001 브리핑 판단

현재 상태:

- 제출 파일은 아직 생성하지 않았다.
- 현재 결과는 로컬 검증용 feature baseline이다.
- `FS-02 operation + layout structure`가 현재 기준 baseline이다.

가설 대비 결과:

- Random KFold가 낙관적일 것이라는 가설은 맞았다.
- `layout_info`가 도움이 될 것이라는 가설도 현재까지는 맞았다.
- layout holdout fold 변동성이 클 것이라는 리스크도 확인됐다.

제출 판단:

- 지금 바로 제출할 수 있는 상태는 아니다.
- full train 학습과 test 예측, submission 생성 코드가 아직 없다.
- 설령 급하게 제출 파일을 만들 수는 있어도, 아직 objective/결측/파생 변수/분포 점검이 부족해 전략적으로 이르다.

다음 작업 후보:

- `FS-02` 기준으로 full train 학습 + test prediction submission 생성 스크립트 작성
- 제출 전 train/test 분포와 test-only layout 점검
- 결측 패턴 분석
- 핵심 비율 파생 변수 소수 추가 실험
- `regression` vs `regression_l1` objective 비교

### EXP-001 제출 파일 생성

구현/실행:

- `FS-02 operation + layout structure` 기준 scenario GroupKFold 5-fold ensemble 제출 파이프라인을 만들었다.
- `submission.csv`와 `outputs/submissions/submission_exp001_fs02_lgbm.csv`를 생성했다.
- OOF raw MAE는 9.852246, 0 하한 clipping 후 OOF MAE는 9.852182였다.
- OOF에서 clipping이 미세하게 좋아져 submission에는 0 하한 clipping 예측을 사용했다.

sanity check:

- 제출 파일은 50,000행, 2컬럼이다.
- 결측 예측값과 음수 예측값은 없다.
- sample_submission과 ID 순서가 일치한다.
- test 예측 중앙값이 train target 중앙값보다 높았지만, test에서 주문 유입, 충전 병목, 경로 차단, 장애, 저배터리, 혼잡 지표가 train보다 높아 분포 차이로 해석하는 것이 타당하다.

제출 판단:

- 기술적으로 제출 가능한 baseline 파일은 준비됐다.
- 첫 Public LB 기준점이 필요하면 제출해도 된다.
- 다만 아직 objective, 결측 indicator, 파생 변수 실험 전이므로 최적화된 제출은 아니다.

### Public Score 1차 리뷰

사용자가 제출한 Public Score:

- `11.676860`

비교:

- local OOF MAE: `9.852182`
- public gap: `+1.824678`

현재 해석:

- local validation은 방향성은 맞지만 Public test 난이도를 충분히 재현하지 못했다.
- test는 train보다 주문 유입, 충전 병목, 경로 차단, 장애, 저배터리, 혼잡 지표가 높다.
- 현재 모델은 prediction tail이 train target tail보다 낮아 고지연 구간을 과소 예측할 수 있다.

다음 우선순위:

- `EXP-003 queue ratio features`를 먼저 진행한다.
- 그다음 `EXP-004 objective comparison`을 진행한다.
- Public 하나에 맞춘 단순 scale 보정은 과적합 위험이 있어 보조로만 검토한다.

### EXP-003 Queue Ratio 결과 판단

논의한 질문:

- Public Score가 local OOF보다 높은 상황에서 어떤 개선을 먼저 시도할지.
- test에서 강해진 주문/충전/혼잡/장애 압력을 feature로 어떻게 표현할지.

가설:

- 지연은 단순 주문량보다 `주문량 / 처리능력`, `대기열 / 충전기 수`, `긴급 주문 x 혼잡`, `경로 차단 x 교차로 복잡도` 같은 병목 압력에서 더 잘 설명될 수 있다.
- MAE 기준에서는 전체 scale을 강제로 올리는 것보다 운영 논리에 맞는 비율 피처를 먼저 추가하는 편이 안전하다.

구현한 방향:

- `FS-02 operation + layout structure`에 13개 queue/pressure 피처를 추가해 `FS-03_operation_layout_queue`를 만들었다.
- 분모가 0이거나 결측인 경우는 `NaN`을 유지해서 LightGBM이 결측 방향을 학습하게 했다.
- raw `scenario_id`, raw `layout_id`는 계속 제외했다.

결과:

- `scenario_group_kfold` MAE: `9.852246 -> 9.816998`
- `layout_group_holdout` MAE: `9.916942 -> 9.834390`
- `random_kfold` MAE: `8.480070 -> 8.503712`

현재 판단:

- 우리가 신뢰하는 주 검증과 보조 스트레스 테스트에서 모두 개선됐으므로 `FS-03`는 제출 후보로 충분하다.
- 개선 폭이 작기 때문에 Public Score가 반드시 내려간다고 단정할 수는 없다.
- 그래도 `FS-02`보다 수학적/운영적 설명력이 있고, test 분포 shift에 더 맞는 방향이다.

제출 판단:

- 현재 `submission.csv`는 `FS-03` 후보로 갱신됐다.
- 제출 횟수 여유가 있다면 지금 제출해 Public 변화를 확인할 가치가 있다.
- 다음 실험은 `EXP-004 objective comparison`을 우선한다. 이유는 MAE 채점식에서 평균 예측 모델이 tail/중앙값 균형을 잘못 잡을 수 있기 때문이다.

### EXP-003 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `FS-03` Public Score: `11.676860`
- `FS-02` Public Score: `11.676860`

확인한 사실:

- 루트 `submission.csv`는 `FS-03` 제출 파일과 해시가 같다.
- `FS-03`는 `FS-02`와 전체 test 50,000행의 예측값이 다르다.
- 따라서 동일 파일을 다시 제출했을 가능성은 낮다.

현재 판단:

- queue ratio 피처는 local validation에서는 약간 좋았지만, Public 30%에서는 유효한 개선으로 나타나지 않았다.
- 이 결과는 `FS-03` 피처가 완전히 무의미하다는 뜻은 아니다. 개선 폭이 작아 Public 샘플링과 test 난이도 차이에 묻혔을 가능성이 크다.
- 다음 개선은 feature를 조금씩 더 추가하는 방식보다 objective/loss, tail 예측, 결측 신호 쪽이 더 우선이다.

다음 우선순위:

- `EXP-004 objective comparison`을 먼저 진행한다.
- 비교 후보는 `regression`, `regression_l1`, `huber`, 가능하면 `quantile alpha=0.5`다.
- 채택 기준은 Public이 아니라 `scenario_group_kfold`와 `layout_group_holdout` 모두에서 버티는지로 둔다.

### EXP-004 Objective 결과 판단

논의한 질문:

- MAE 평가식에서 기존 평균 회귀(`regression`)가 맞는 선택인지.
- 중앙값/절대오차 계열 objective가 unseen scenario와 unseen layout 모두에서 더 나은지.
- objective를 바꾸면 tail 과소예측이 심해지는지.

결과:

- `regression`: scenario MAE `9.816998`, layout holdout MAE `9.834390`
- `regression_l1`: scenario MAE `9.147907`, layout holdout MAE `9.162395`
- `huber`: scenario MAE `9.512734`, layout holdout MAE `9.529653`
- `quantile_p50`: scenario MAE `9.160604`, layout holdout MAE `9.160915`

현재 판단:

- `regression_l1`이 가장 강한 후보이다.
- `quantile_p50`도 거의 같은 수준이지만 scenario 기준으로는 `regression_l1`이 조금 더 좋다.
- 개선폭이 `-0.669092`로 커서, 이전 queue ratio 실험보다 제출 가치가 훨씬 높다.

주의할 점:

- `regression_l1`은 test prediction p99가 `38.752752`로 기존 `regression` 후보의 `75.125157`보다 훨씬 낮다.
- 이는 MAE 관점에서는 다수 중저지연 구간을 잘 맞추는 방향이지만, Public 30%가 고지연 tail에 몰려 있으면 손해가 될 수 있다.

제출 판단:

- 현재 루트 `submission.csv`는 `FS-03 + regression_l1` 후보로 갱신됐다.
- 제출 후 Public Score가 개선되면 `regression_l1`을 기준 objective로 채택한다.
- 제출 후 Public Score가 악화되면 `regression`과 `regression_l1`의 blending 또는 tail calibration을 다음 실험으로 둔다.

### EXP-004 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `FS-03 + regression_l1` Public Score: `10.653710`
- 이전 Public Score: `11.676860`
- 개선폭: `-1.023150`

현재 판단:

- `regression_l1`은 로컬 검증뿐 아니라 Public에서도 유효했다.
- 이번 문제는 평균 회귀보다 MAE/중앙값 계열 objective가 더 맞는다.
- `FS-03 regression_l1`을 현재 기준 baseline으로 채택한다.

주의:

- L1 후보는 test p99가 낮기 때문에 tail을 완전히 포기한 형태에 가깝다.
- 그럼에도 Public이 크게 좋아졌다는 것은 Public 30%에서는 기존 높은 tail 예측이 손해였다는 뜻이다.
- 따라서 다음 실험에서 전체 예측을 크게 올리는 보정은 위험하다.

다음 우선순위:

- `EXP-005 regression/regression_l1 blending`을 진행한다.
- 기준은 L1 예측을 중심으로 두고, `regression` 예측을 10~30%만 섞는 작은 tail 복원부터 확인한다.
- Public 과적합을 피하기 위해 local OOF와 layout holdout에서 악화 폭을 먼저 확인한다.

### EXP-005 Blending 계획

논의할 질문:

- `regression_l1`의 중앙 구간 강점을 유지하면서 tail 과소예측만 조금 줄일 수 있는가?
- 기존 `regression` 예측을 얼마나 섞으면 local MAE 손실이 감당 가능한가?
- Public Score가 개선될 가능성이 있는 후보를 제출 전에 걸러낼 수 있는가?

현재 가설:

- `regression_l1`은 현재 기준 objective다.
- `regression` 단독은 Public에서 좋지 않았지만, tail을 높게 예측하는 특성은 일부 사용할 수 있다.
- 따라서 `regression`을 많이 섞는 것은 위험하고, `5%~10%` 정도의 작은 blending부터 보는 것이 합리적이다.

실험 설계:

- blending 식은 `p_blend(w) = (1-w) * p_l1 + w * p_regression`으로 둔다.
- 후보 weight는 `0.00`, `0.05`, `0.10`, `0.15`, `0.20`, `0.30`, `0.50`이다.
- `0.00`은 현재 최고 Public Score `10.653710`인 L1 단독 기준선이다.

검증 기준:

- 주 검증은 `scenario_group_kfold`다.
- 보조 검증은 `layout_group_holdout`이다.
- 전체 MAE뿐 아니라 target 상위 10%, 상위 5% 구간의 bias와 MAE도 본다.
- test 예측 분포의 mean, median, p95, p99, max를 확인한다.

현재 판단:

- local MAE만 보면 L1 단독이 가장 좋을 가능성이 높다.
- Public 분포가 train보다 어렵다면 `w=0.05` 또는 `w=0.10`이 더 나을 가능성은 있다.
- `w=0.20` 이상은 tail을 너무 올릴 수 있어 보수적으로 판단한다.

다음 작업:

- `scripts/blending_experiment.py`를 구현한다.
- 결과를 `reports/blending_summary.*`에 저장한다.
- 문서 확인 후 가장 타당한 weight 하나만 제출 후보로 만든다.

### EXP-005 Blending 결과 판단

실험 결과:

- `w=0.00`: scenario MAE `9.147907`, layout MAE `9.162395`, test p99 `38.752752`
- `w=0.05`: scenario MAE `9.139315`, layout MAE `9.153917`, test p99 `39.662793`
- `w=0.10`: scenario MAE `9.136212`, layout MAE `9.150611`, test p99 `40.638507`
- `w=0.15`: scenario MAE `9.138483`, layout MAE `9.152507`, test p99 `41.777184`
- `w=0.20`: scenario MAE `9.145526`, layout MAE `9.159662`, test p99 `42.971826`
- `w=0.30`: scenario MAE `9.174173`, layout MAE `9.188464`, test p99 `45.794061`
- `w=0.50`: scenario MAE `9.283868`, layout MAE `9.299611`, test p99 `53.210674`

현재 판단:

- `w=0.10`이 주 검증과 layout holdout 모두에서 가장 좋다.
- tail도 L1 단독보다 소폭만 올라갔으므로 과도한 scale-up으로 보이지 않는다.
- `w=0.30` 이상은 local MAE가 뚜렷하게 악화되어 보류한다.

제출 판단:

- 현재 루트 `submission.csv`는 `w=0.10` blend 후보로 갱신됐다.
- 제출 가치가 있다.
- Public Score가 개선되면 blending을 채택하고, 악화되면 L1 단독을 유지한다.

### EXP-005 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-005 w=0.10 blend`: `10.6570314455`
- 기존 최고 `FS-03 + regression_l1`: `10.653710`

현재 판단:

- 차이는 `+0.003321`로 매우 작지만, 점수 기준으로는 blend가 미세하게 나쁘다.
- 로컬에서 `w=0.10`이 가장 좋았던 결과가 Public에는 그대로 이어지지 않았다.
- Public 30%에서는 tail을 약간 복원하는 것보다 L1 단독의 낮은 예측 분포가 더 맞았다.

결정:

- blend는 채택하지 않는다.
- 현재 기준 모델은 `FS-03 + regression_l1` 단독으로 유지한다.
- 다음 실험은 tail을 올리는 방향보다 L1 objective 기준에서 결측 indicator, seed ensemble, 또는 feature pruning을 검토한다.

후속 정리:

- 루트 `submission.csv`는 다시 `FS-03 + regression_l1` 단독 제출 파일로 되돌렸다.
- 따라서 현재 활성 제출 파일은 Public `10.653710`을 낸 모델이다.

### EXP-006 Seed Ensemble 결과 판단

논의한 질문:

- L1 objective 방향을 유지하면서 seed 평균화만으로 안정성을 높일 수 있는가?
- Public에서 손해였던 tail 상승 없이 로컬 검증을 개선할 수 있는가?

실험 결과:

- L1 단독 기준 MAE: `9.147907`
- seed ensemble scenario MAE: `9.138474`
- seed ensemble layout holdout MAE: `9.149033`
- seed ensemble test p99: `38.510076`
- L1 단독 test p99: `38.752752`

현재 판단:

- seed ensemble은 L1 단독보다 로컬 주 검증이 좋아졌다.
- layout holdout에서도 단일 seed보다 ensemble이 안정적이다.
- 예측 분포가 L1 단독과 거의 같아서, blending보다 리스크가 낮다.

제출 판단:

- 현재 루트 `submission.csv`는 `EXP-006 seed ensemble` 후보로 갱신됐다.
- 제출 가치가 있다.
- Public Score가 `10.653710`보다 낮아지면 seed ensemble을 채택하고, 악화되면 L1 단독으로 되돌린다.

### EXP-006 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-006 seed ensemble`: `10.6442133763`
- 기존 최고 `FS-03 + regression_l1`: `10.653710`

현재 판단:

- 개선폭은 `-0.009497`로 작지만 유효하다.
- seed ensemble은 현재 최고 Public Score 모델로 채택한다.
- 로컬 OOF 개선이 Public에서도 같은 방향으로 이어졌다는 점에서 검증 신뢰도가 조금 올라갔다.

다음 우선순위:

- seed를 10개로 늘리는 것도 가능하지만 기대 개선폭은 작다.
- 다음은 `regression_l1` 기준 결측 indicator 실험이 더 가치 있어 보인다.
- 결측 자체가 창고 운영 상태의 신호라면 현재 L1 모델에 추가 정보를 줄 수 있다.

### EXP-007 Scenario Time Context 판단

논의한 질문:

- 개선폭을 크게 줄일 수 있는 방향이 무엇인가?
- 각 row를 독립 스냅샷으로만 보는 기존 방식이 충분한가?
- 시나리오 내부 25개 타임슬롯의 순서를 feature로 쓰는 것이 타당한가?

현재 가설:

- 지연은 현재 상태뿐 아니라 직전 주문 유입, 혼잡, 충전 대기, 장애 흐름의 누적 영향을 받는다.
- 따라서 같은 row의 절대값보다 `직전 대비 변화`, `최근 3개 슬롯 평균`, `현재까지 누적 평균/최대`가 병목 상태를 더 잘 설명할 수 있다.
- 다만 미래 행의 aggregate를 쓰면 실제 예측 상황과 어긋날 수 있으므로, 이번 실험은 현재/과거 정보만 사용한다.

확인한 사실:

- train/test 모두 `scenario_id`별 25개 row가 연속 배치되어 있다.
- `scenario_id`는 train/test 간 겹치지 않는다.
- row 순서를 시간 순서로 해석할 수 있다는 가정 아래 `scenario_time_idx`와 현재/과거 문맥 피처를 만들었다.

구현 결정:

- `FS-04_operation_layout_queue_time_context`를 새 feature set으로 추가한다.
- 기존 `FS-03`는 보존한다.
- 신규 피처는 핵심 병목 변수에 대해 `lag1`, `diff_lag1`, `rolling3_mean`, `rolling3_max`, `expanding_mean`, `expanding_max`를 추가한다.
- `make scenario-context`로 단일 seed 비교를 먼저 수행한다.
- 단일 seed에서 충분히 좋아질 때만 seed ensemble 제출 후보를 만든다.

실험 결과:

- 단일 seed scenario MAE: `9.147907 -> 8.829092`
- 단일 seed layout holdout MAE: `9.162395 -> 8.841973`
- FS-04 seed ensemble scenario MAE: `8.799663`
- FS-04 seed ensemble layout holdout MAE: `8.815271`
- 기존 최고 EXP-006 scenario MAE `9.138474` 대비 `-0.338811` 개선됐다.

현재 판단:

- 이번 개선폭은 지금까지의 feature 추가 중 가장 크다.
- layout holdout도 같은 방향으로 개선되어 단순 scenario split 과적합으로 보기는 어렵다.
- 현재 루트 `submission.csv`는 `EXP-007 FS-04 + regression_l1 seed ensemble` 후보로 갱신됐다.

주의:

- Public Score가 같은 폭으로 개선된다고 단정하면 안 된다.
- row-order time feature는 대회 데이터 구조에 강하게 의존하므로, 추후 코드 검증 자료에서 "미래 정보를 쓰지 않고 현재/과거 row 순서만 사용했다"는 점을 명확히 설명해야 한다.
- 미래 전체 시나리오 aggregate는 이번 실험에서 제외했다. 별도 논의 없이 넣지 않는다.

다음 우선순위:

- 현재 `submission.csv`를 제출한다.
- Public Score가 개선되면 FS-04를 기준 모델로 채택한다.
- 이후에는 FS-04 기준 feature pruning, time-context 경량화, 결측 indicator를 순서대로 검토한다.

### EXP-007 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-007 FS-04 + regression_l1 seed ensemble`: `10.2519772928`
- 기존 최고 `EXP-006 seed ensemble`: `10.6442133763`

계산:

- 개선폭은 `10.2519772928 - 10.6442133763 = -0.3922360835`다.
- local scenario MAE 개선폭은 `8.799663 - 9.138474 = -0.338811`이었다.
- Public 개선폭이 local 개선 방향과 일치했고, 크기도 비슷하거나 조금 더 컸다.

현재 판단:

- FS-04 time context는 Public에서도 확실히 유효했다.
- 기존의 결측 indicator보다 먼저 FS-04를 기준으로 후속 실험을 설계하는 것이 맞다.
- 이번 개선폭은 단순 seed/소량 blending 수준이 아니라 feature representation 자체가 바뀐 효과다.

다음 우선순위:

- 기준 모델을 `EXP-007 FS-04 + regression_l1 seed ensemble`로 갱신한다.
- 다음 실험은 time-context feature pruning 또는 경량화다.
- 후보는 `lag1/diff만`, `rolling/expanding만`, `핵심 변수 축소`, `seed 10개 확장` 순서로 검토한다.

### 다음 개선 가설

논의한 질문:

- `EXP-007` 이후 더 좋아질 수 있는 방향은 무엇인가?
- 이제 결측 indicator보다 먼저 볼 실험은 무엇인가?

현재 판단:

- 가장 큰 개선 요인은 scenario time context였다.
- 따라서 다음 실험도 FS-04를 기준으로 두고, time context를 정교화하거나 줄이는 방향이 우선이다.
- 새로운 모델을 급하게 늘리는 것보다 현재 잘 맞은 representation을 검증하는 것이 더 합리적이다.

우선순위 가설:

- H1: time context feature pruning
- H2: rolling window를 2/3/4/5 slot으로 비교
- H3: trend/slope/momentum 피처 추가
- H4: FS-04 기준 objective/blending 재검증
- H5: seen/unseen layout 대응 분리
- H6: missing indicator
- H7: seed 확장

다음 실험 후보:

- 첫 실험은 H1과 H2를 결합한 ablation이 적절하다.
- 후보 A는 `expanding` 제거, 후보 B는 `rolling` 제거, 후보 C는 `rolling2` 변경, 후보 D는 중요 변수 15개로 context 생성 범위를 축소하는 방식이다.
- 채택 기준은 scenario MAE `8.799663` 이하 또는 근접, layout holdout MAE `8.815271`에서 큰 악화 없음, test p99가 현재 `43.384004`에서 과도하게 흔들리지 않는 것이다.

문서:

- 세부 가설은 `docs/15_next_improvement_hypotheses.md`에 정리했다.

### EXP-008 Time Context Ablation 결과 판단

실험 질문:

- FS-04 time-context 피처를 줄이거나 window를 바꾸면 더 좋아지는가?
- 현재 성능 개선이 어떤 context family에서 주로 나오는가?

실험 결과:

- `FS04_full`: scenario `8.829092`, layout `8.841973`
- `FS04_no_expanding`: scenario `8.977842`, layout `8.986650`
- `FS04_no_rolling`: scenario `8.841823`, layout `8.853589`
- `FS04_lag_diff_only`: scenario `9.037927`, layout `9.043565`
- `FS04_rolling2`: scenario `8.833194`, layout `8.835400`
- `FS04_core15_full`: scenario `8.813126`, layout `8.840195`

현재 판단:

- `expanding` 계열은 제거하면 크게 악화되므로 핵심이다.
- `rolling` 계열은 보조 기여가 있지만, 핵심은 expanding 쪽이다.
- `lag/diff`만으로는 부족하다.
- `rolling2`는 layout holdout에서만 소폭 유리하고 scenario 기준으로는 full보다 나쁘다.
- `core15_full`은 feature 수를 줄이면서 scenario와 layout을 모두 소폭 개선해 가장 유망하다.

결정:

- 이번 실험은 validation-only로 두고 root `submission.csv`는 바꾸지 않는다.
- 다음 후보는 `FS04_core15_full + regression_l1 seed ensemble`이다.
- seed ensemble에서 현재 기준 `8.799663`보다 좋아지면 제출 후보로 올린다.

문서:

- 결과는 `docs/16_time_context_ablation_results.md`에 정리했다.

### EXP-009 Core15 Seed Ensemble 결과 판단

실험 질문:

- `FS04_core15_full`의 single seed 개선이 seed ensemble에서도 유지되는가?

실험 결과:

- 현재 기준 EXP-007 scenario MAE: `8.799663`
- EXP-009 core15 scenario MAE: `8.792140`
- 개선폭: `-0.007523`
- 현재 기준 EXP-007 layout holdout MAE: `8.815271`
- EXP-009 core15 layout holdout MAE: `8.798772`
- 개선폭: `-0.016499`

현재 판단:

- core15 개선은 seed ensemble에서도 유지됐다.
- feature 수가 줄었고 layout holdout도 좋아져 모델 구조상 더 깔끔하다.
- 다만 test p99가 `43.384004 -> 44.153254`로 올라갔으므로 Public에서 미세하게 악화될 가능성도 남아 있다.

결정:

- 현재 루트 `submission.csv`는 EXP-009 후보로 갱신됐다.
- 제출 가치가 있다.
- Public Score가 `10.2519772928`보다 낮아지면 EXP-009를 새 기준으로 채택한다.
- Public이 악화되면 EXP-007로 되돌린다.

문서:

- 결과는 `docs/17_core15_seed_ensemble_results.md`에 정리했다.

### EXP-009 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-009 FS-04 core15 + regression_l1 seed ensemble`: `10.2511186749`
- 기존 최고 `EXP-007 FS-04 full + regression_l1 seed ensemble`: `10.2519772928`

계산:

- 개선폭은 `10.2511186749 - 10.2519772928 = -0.0008586179`다.
- local scenario MAE 개선폭은 `8.792140 - 8.799663 = -0.007523`이었다.

현재 판단:

- 개선폭은 매우 작지만 Public에서도 방향이 맞았다.
- `core15`는 feature 수를 줄이면서 local/layout/Public이 모두 소폭 좋아졌으므로 기준 모델로 채택한다.
- 다만 이 정도 차이는 Public split 흔들림 범위일 수 있으므로, 다음 실험부터는 더 보수적으로 제출한다.

다음 우선순위:

- `EXP-009 core15`를 기준 모델로 둔다.
- 다음은 core15 기준 objective/blending 재검증을 우선 검토한다.
- local scenario, layout holdout, test 분포가 모두 납득되는 후보만 제출한다.

### 다음 대폭 개선 플랜

논의한 질문:

- 현재 `10.2511186749`에서 더 크게 낮출 수 있는 방향은 무엇인가?
- 지금처럼 미세 개선을 반복하는 대신 구조적으로 점수를 낮출 수 있는 후보는 무엇인가?

현재 판단:

- 최근 큰 개선은 scenario time context에서 나왔다.
- core15 pruning은 좋은 정리였지만 Public 개선폭은 매우 작았다.
- 따라서 다음 대폭 개선은 새 피처 몇 개 추가보다 "남은 오차 구조"를 분석한 뒤 residual/tail/time calibration으로 가는 것이 맞다.

우선순위:

1. `EXP-010 error diagnostics`
2. OOF residual correction / stacking
3. tail-aware two-stage model
4. time-index specific calibration
5. core15 objective/quantile/blending 재검증
6. layout structure clustering
7. missing indicator

보류:

- 미래 row context는 점수 개선 가능성이 있지만, 현재 시점 예측 문제라는 설명과 충돌할 수 있어 별도 합의 전에는 사용하지 않는다.

다음 작업:

- 바로 모델을 만들기보다 `EXP-010 error diagnostics`를 먼저 진행한다.
- 현재 기준 EXP-009의 OOF residual을 time index, target band, pressure band, layout group 기준으로 분해한다.
- 진단 결과에 따라 residual correction, tail model, time calibration 중 하나를 선택한다.

문서:

- 세부 플랜은 `docs/18_next_big_improvement_plan.md`에 정리했다.

### EXP-010 Error Diagnostics 결과 판단

실험 질문:

- 현재 기준 모델의 남은 오차가 tail, time index, layout, pressure feature 중 어디에서 주로 발생하는가?
- 다음 대폭 개선 실험은 residual correction, tail-aware model, time calibration 중 무엇이 우선인가?

실험 결과:

- OOF MAE는 `8.792140`으로 EXP-009 기준 모델을 재현했다.
- 전체 bias `prediction - target`은 `-3.600079`로 평균적으로 과소예측이다.
- 실제 지연 `[50,inf)` 구간은 `19,880`행, 전체의 `7.952%`다.
- 이 구간의 MAE는 `52.082622`, bias는 `-52.082273`, 전체 MAE 기여도는 `4.141610`이다.
- 전체 MAE `8.792140` 중 거의 절반이 고지연 tail에서 나온다.
- `[0,5)` 구간은 오히려 bias `+2.791851`로 과대예측이다.
- 후반 time index `19~24`는 MAE가 약 `10.22~10.45`이고 bias가 약 `-4.86~-5.14`로 나쁘다.
- `orders_per_pack_station q5`, `pack_pressure q5`, `pack_utilization q4`, `robot_active q5` 등 고압력 구간에서 과소예측이 크다.
- test는 train보다 주문 유입, 충전 큐, 혼잡, 패킹 압력이 높다.

현재 판단:

- 다음 대폭 개선의 1순위는 tail-aware two-stage correction이다.
- 단순 전역 scale-up은 저지연 구간의 과대예측을 키울 가능성이 높아 보류한다.
- time-index calibration은 tail 보정 뒤에 보조로 검증하는 것이 맞다.
- residual correction도 가능하지만, 먼저 tail 식별과 gated correction이 되는지 확인하는 편이 더 직접적이다.

다음 실험 후보:

- `tau`는 `45`, `50`, `60` 후보로 둔다.
- `p_i = P(y_i >= tau | x_i)` tail classifier를 만든다.
- tail regressor는 `regression_l1`, `quantile alpha=0.60`, `quantile alpha=0.70`을 후보로 둔다.
- final prediction은 `base + alpha * p_tail * max(0, tail_pred - base)` 형태를 우선 검증한다.
- `alpha`는 `0.10`, `0.20`, `0.30`, `0.50`을 비교한다.

결정:

- `EXP-010`은 제출 파일을 변경하지 않는 진단 실험으로 유지한다.
- 다음 코드 작업은 `EXP-011 tail-aware two-stage correction`으로 진행한다.

문서:

- 상세 결과는 `docs/19_error_diagnostics.md`에 정리했다.

### EXP-011 Tail-Aware 결과 판단

실험 질문:

- `EXP-010`에서 확인한 고지연 tail 과소예측을 two-stage correction으로 줄이면 전체 MAE도 개선되는가?
- tail classifier probability를 그대로 correction weight로 써도 충분히 선택적인가?

실험 결과:

- 기준 scenario MAE는 `8.792140`이다.
- 가장 좋은 후보는 `tau60_regression_l1_a0.05`였고 scenario MAE는 `8.794652`로 `+0.002512` 악화됐다.
- 이 후보는 `target >= 50` MAE를 `-0.456753` 줄였다.
- 하지만 `target < 5` MAE를 `+0.145398` 키웠다.
- layout stress에서도 best 후보가 `+0.001075` 악화됐다.
- 보수 게이트를 통과한 후보가 없어 제출 파일을 생성하지 않았다.
- 루트 `submission.csv`는 기존 EXP-009로 유지됐다.

현재 판단:

- 고지연 tail을 올리는 방향 자체는 일부 효과가 있다.
- 실패 원인은 tail regressor가 아니라 보정 gate가 충분히 선택적이지 않은 것이다.
- classifier 확률을 그대로 곱하면 저지연 row에도 작은 양의 보정이 넓게 퍼진다.
- 전체 row 중 `target < 5`가 약 30%라서 작은 false positive correction도 MAE 비용이 크다.

결정:

- EXP-011 단순 probability-weighted correction은 채택하지 않는다.
- Public 제출하지 않는다.
- 다음은 tail correction을 폐기하는 것이 아니라 gate를 더 좁히는 방향으로 간다.

다음 후보:

- probability cutoff gate: `p_tail >= 0.25/0.35/0.45/0.55`
- base prediction gate: `base_pred >= 25/30/35`
- pressure gate: `orders_per_pack_station`, `pack_pressure`, `loading_dock_util` 상위 quantile
- 보정 대상 row 비율을 `1~5%` 정도로 제한한다.
- 대안으로 `base_pred x time_idx x pressure` bin별 residual median calibration을 검증한다.

문서:

- 상세 결과는 `docs/20_tail_aware_results.md`에 정리했다.

### EXP-012 Selective Tail Gate 결과 판단

실험 질문:

- EXP-011의 false positive correction 문제를 probability/base prediction/pressure gate로 줄이면 전체 MAE가 개선되는가?
- local scenario와 layout stress가 동시에 좋아지는 제출 후보가 나오는가?

실험 결과:

- 첫 실행에서는 `test_selected_rate=0` 후보가 선택되어 실질적으로 test 예측값이 변하지 않았다.
- 선택 기준에 `test_selected_rate > 0`을 추가하고 재실행했다.
- 최종 선택 후보는 `tau45_regression_l1_p0.35_b25_orders_per_pack_stationq90_a0.10_hard`이다.
- scenario MAE는 `8.792140 -> 8.779961`로 `-0.012179` 개선됐다.
- layout stress MAE는 `8.832514 -> 8.815674`로 `-0.016840` 개선됐다.
- `target >= 50` MAE는 `-1.046584` 개선됐다.
- `target < 5` MAE는 `+0.104112` 악화됐다.
- test에서는 `3,727`행, `7.454%`를 보정한다.
- test p99는 `44.153254 -> 50.084304`, test max는 `65.180132 -> 73.102839`로 올라갔다.

현재 판단:

- EXP-012는 EXP-011과 달리 local scenario와 layout stress가 동시에 개선됐다.
- `orders_per_pack_station q90` gate가 false positive를 충분히 줄이는 데 도움이 됐다.
- 하지만 저지연 구간 악화가 남아 있으므로 EXP-009를 즉시 대체하기보다는 별도 제출 후보로 확인하는 것이 맞다.
- test selected rate가 train보다 높은 것은 test 분포가 더 높은 압력 조건이라는 기존 진단과 일치한다.

결정:

- 루트 `submission.csv`는 EXP-009로 유지한다.
- `outputs/submissions/submission_exp012_selective_tail_gate.csv`를 제출 후보로 생성한다.
- Public Score가 개선되면 selective gate 계열을 더 탐색한다.
- Public Score가 악화되면 tail post-correction을 보류하고 bin별 residual median calibration으로 이동한다.

문서:

- 상세 결과는 `docs/21_selective_tail_gate_results.md`에 정리했다.

### EXP-012 제출 진행

논의한 질문:

- EXP-012 후보를 실제 제출 파일로 전환할지.

결정:

- 사용자가 다음 작업 진행과 제출을 요청했다.
- 루트 `submission.csv`를 EXP-012 후보 파일로 전환한다.
- Public Score가 개선되면 EXP-012 selective gate를 기준으로 후속 탐색한다.
- Public Score가 악화되면 EXP-009로 되돌리고 tail post-correction보다 bin별 residual calibration을 우선 검토한다.

현재 제출 파일:

- `submission.csv`
- 동일 파일: `outputs/submissions/submission_exp012_selective_tail_gate.csv`
- SHA-256: `e188a8c90d04f5ba83929a0609058522bc4009f17c7b5563bf9662cd215e34b0`

### EXP-012 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-012 selective tail gate`: `10.2338212757`
- 기존 최고 `EXP-009`: `10.2511186749`

계산:

- 개선폭은 `10.2338212757 - 10.2511186749 = -0.0172973992`다.
- 개선율은 약 `0.168737%`다.

현재 판단:

- EXP-012는 Public에서도 개선됐다.
- local scenario, layout stress, Public 방향이 모두 일치했으므로 현재 기준 모델로 채택한다.
- selective gate 접근은 유효하다.
- 다만 개선폭이 크지는 않으므로 다음 탐색은 주변부를 좁게 조정해야 한다.

다음 실험 후보:

- `orders_per_pack_station` gate quantile을 `q85/q90/q92/q95`로 비교한다.
- `p_tail` cutoff를 `0.30/0.35/0.40` 중심으로 비교한다.
- `base_pred` cutoff를 `23/25/27/30`으로 비교한다.
- `alpha`를 `0.07/0.10/0.13`으로 비교한다.
- `tau45 regression_l1`을 주 후보로 두고, `tau50 regression_l1`은 보조 후보로 둔다.

보류:

- no-pressure gate는 local scenario는 더 좋아도 test selected rate가 너무 높아 Public 과적합 위험이 있다.
- `pack_pressure q80`처럼 test p99/max를 크게 올리는 후보는 후순위로 둔다.

### EXP-013 Refined Selective Tail Gate 결과 판단

실험 질문:

- EXP-012 주변부만 좁게 조정하면 추가 제출 후보가 나오는가?
- alpha/base cutoff/pressure quantile 미세 조정이 Public 개선 가능성이 있는 수준의 local 이득을 주는가?

실험 결과:

- best scenario 후보는 `tau45_regression_l1_p0.35_b23_orders_per_pack_stationq90_a0.13_hard`였다.
- EXP-012 대비 scenario MAE는 `-0.001223` 개선됐다.
- EXP-012 대비 layout stress도 `-0.002053` 개선됐다.
- 하지만 `target < 5` 비용이 EXP-012보다 커졌고, test p99가 `50.084304 -> 51.848419`로 올라갔다.
- 제출 게이트를 통과한 후보는 없었다.

현재 판단:

- EXP-012 주변부 탐색은 이미 꽤 포화됐다.
- alpha를 높이면 local tail은 좋아지지만 저지연/예측 tail 리스크가 커진다.
- alpha를 유지하면 안전하지만 개선폭이 너무 작다.
- 따라서 같은 post-correction을 계속 미세 조정하는 효율은 낮다.

결정:

- EXP-013은 제출하지 않는다.
- 루트 `submission.csv`는 EXP-012로 유지한다.
- 다음은 `base_pred x time_idx x pressure` bin별 residual median calibration을 검토한다.

## 2026-04-25

### EXP-014 Bin Residual Calibration 결과 판단

논의한 질문:

- EXP-012 이후에도 예측값 구간, 시나리오 시간, 주문/패킹 압력별로 체계적인 residual이 남아 있는가?
- tail correction을 더 키우지 않고 작은 median correction만 적용하면 local/layout/Public에 더 안전한 후보가 되는가?

가설:

- `EXP-012`는 고지연 tail을 일부 복원했지만, 예측 band와 운영 압력 구간별로 과소/과대 예측이 남아 있을 수 있다.
- bin별 residual median은 평균보다 outlier에 덜 흔들리므로 MAE 목적함수와 잘 맞는다.
- 단, test 전체 row에 작게 퍼지는 보정이라 train residual 구조가 Public/Private에 재현되지 않으면 손해가 날 수 있다.

검증 결과:

- 선택 후보는 `pred_orders_time_s0.75_cap3.0`이다.
- EXP-012 대비 scenario MAE는 `-0.006035` 개선됐다.
- EXP-012 대비 layout stress delta는 `-0.004959` 개선됐다.
- EXP-012 대비 low5 delta는 `-0.061545`로 저지연 구간도 좋아졌다.
- test p99는 `50.084304 -> 50.105298`로 거의 유지됐다.
- test max는 `73.102839 -> 75.352839`로 상승했다.
- test의 `48,829`행, `97.658%`가 작은 보정을 받는다.

현재 판단:

- EXP-014는 EXP-013보다 더 나은 방향이다. local 개선폭은 작지만 layout stress와 low5가 같이 개선되어 리스크 신호가 적다.
- 보정이 넓게 적용되므로 Public 점수 확인 전까지는 EXP-012를 완전히 폐기하지 않는다.
- 현재 루트 `submission.csv`는 EXP-014 후보로 전환하고, 확인된 최고 Public 기준은 EXP-012 `10.2338212757`로 유지한다.

결정:

- `outputs/submissions/submission_exp014_bin_residual_calibration.csv`를 루트 `submission.csv`로 활성화한다.
- 현재 파일을 제출해 Public Score를 확인한다.
- Public이 개선되면 EXP-014를 새 기준으로 채택하고 `pred_orders_time` 계열 shrinkage/cap 주변부를 더 좁게 탐색한다.
- Public이 악화되면 EXP-012로 되돌리고, row-wide calibration보다 더 좁은 segment-only calibration을 검토한다.

### EXP-015 OOF Residual Stacking 가설

논의한 질문:

- EXP-014처럼 bin median으로만 residual을 보정하는 방식보다 더 큰 개선을 만들 수 있는가?
- 현재 예측값과 운영 피처를 함께 넣은 2차 residual 모델이 tail 과소예측과 low-delay 과대예측을 동시에 줄일 수 있는가?

가설:

- EXP-012/014 이후에도 residual은 단순 bin 평균보다 복잡한 비선형 구조를 가진다.
- 1차 예측값을 feature로 넣고 `y - y_hat`을 학습하면, 원 모델이 놓친 조합 효과를 보정할 수 있다.
- 검증 누수를 막으려면 2차 모델의 학습 target은 반드시 OOF prediction에서 만든 residual이어야 한다.

후보 접근:

- base prediction은 EXP-014를 우선 사용한다.
- residual target은 `r_i = y_i - yhat_i`로 둔다.
- meta feature는 `base_pred`, scenario time, pressure, congestion, charging, packing 계열을 포함한다.
- residual model은 `regression_l1`, `regression`, `quantile`을 비교한다.
- 최종 예측은 `yhat_final = max(0, yhat_base + alpha * clip(rhat, -cap_neg, cap_pos))`로 제한한다.

위험:

- residual model은 과적합되기 쉽다.
- local scenario만 좋아지고 layout stress가 악화되면 제출하지 않는다.
- test p99/max가 EXP-014보다 과도하게 상승하면 Public tail 과보정 리스크로 본다.

채택 기준:

- EXP-014 대비 scenario MAE가 의미 있게 개선된다.
- layout stress가 악화되지 않는다.
- low5 구간이 크게 나빠지지 않는다.
- test p99는 `55` 이하, test max는 `85` 이하를 우선 안전선으로 둔다.

실험 결과:

- 선택 후보는 `compact_l1_a0.75_cap8_16`이다.
- EXP-014 대비 scenario MAE는 `-0.021258` 개선됐다.
- EXP-014 대비 layout stress는 `-0.025495` 개선됐다.
- low5 delta는 `+0.000801`로 거의 변하지 않았다.
- test p99는 `50.105298 -> 54.260126`으로 상승했다.
- test max는 `75.352839 -> 82.674619`로 상승했다.

현재 판단:

- local scenario와 layout stress가 모두 큰 폭으로 개선되어 제출 가치가 있다.
- residual model이 tail을 더 올리므로 EXP-014보다 Public 리스크는 크다.
- 다만 test p99/max가 사전 안전선 안이고 low5 비용도 작아, EXP-013식 단순 tail 과보정보다 근거가 낫다.

결정:

- `outputs/submissions/submission_exp015_residual_stacking.csv`를 루트 `submission.csv`로 활성화한다.
- 현재 확인된 최고 Public은 EXP-012 `10.2338212757`로 유지한다.
- EXP-015 Public Score가 개선되면 residual stacking을 새 기준으로 채택한다.
- 악화되면 EXP-014 또는 EXP-012로 되돌리고, residual stacking은 더 낮은 alpha/cap 후보만 재검토한다.

### EXP-015 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-015 residual stacking`: `10.2106043199`
- 기존 최고 `EXP-012 selective tail gate`: `10.2338212757`

계산:

- 개선폭은 `10.2106043199 - 10.2338212757 = -0.0232169558`이다.
- 개선율은 약 `0.226865%`다.

현재 판단:

- EXP-015는 Public에서도 개선됐다.
- local scenario, layout stress, Public 방향이 모두 일치했으므로 현재 기준 모델로 채택한다.
- residual stacking 접근은 유효하다.
- 다만 test p99/max가 올라간 구조라, 다음 실험은 공격적으로 tail을 더 올리기보다 안정성을 유지하면서 세밀하게 조정해야 한다.

다음 실험 후보:

- `compact_l1` 계열의 alpha/cap 주변부를 더 촘촘히 탐색한다.
- 현재 선택 후보 `a0.75_cap8_16`보다 약간 보수적인 `a0.60~0.80`, cap `5/10`, `6/12`, `8/16`을 비교한다.
- residual model feature ablation으로 compact feature의 압력/시간/meta feature 기여도를 확인한다.
- EXP-015 OOF residual을 다시 target band/time band/pressure band 기준으로 진단한다.

보류:

- `a1.00_cap8_16`은 local scenario가 더 좋지만 test p99 `55.800560`, max `85.115212`로 사전 안전선을 살짝 넘었으므로 즉시 제출하지 않는다.
- full feature residual stacking은 early stopping이 너무 빨리 걸려 안정성이 낮아 보류한다.

### EXP-016 Refined Residual Stacking 결과 판단

논의한 질문:

- EXP-015가 Public에서 개선됐으므로 residual correction 강도를 더 올려도 되는가?
- `compact_l1` 구조를 유지한 채 alpha/cap만 강화하면 추가 개선 후보가 나오는가?

가설:

- EXP-015의 test p99/max 상승이 Public에서 손해가 아니라 이득으로 나타났으므로, 약간 더 강한 residual correction도 개선될 수 있다.
- 다만 개선폭은 작아질 가능성이 크고, tail 과보정 리스크가 커진다.

실험 결과:

- 선택 후보는 `compact_l1_a1.10_cap12_24`이다.
- EXP-015 대비 scenario MAE는 `8.752667 -> 8.750421`, `-0.002246` 개선됐다.
- EXP-015 대비 layout stress는 `8.785220 -> 8.783284`, `-0.001936` 개선됐다.
- test p99는 `54.260126 -> 56.345601`로 상승했다.
- test max는 `82.674619 -> 86.091449`로 상승했다.
- EXP-015 대비 correction mean은 `+0.036814`, correction p99는 `+1.973128`이다.

현재 판단:

- EXP-016은 EXP-015보다 local/layout이 모두 좋아 제출할 수 있다.
- 하지만 개선폭은 작고 tail 분포가 더 올라가므로, EXP-015보다 리스크는 크다.
- Public 확인 전까지 확인된 최고 기준은 EXP-015 `10.2106043199`로 유지한다.

결정:

- `outputs/submissions/submission_exp016_refined_residual_stacking.csv`를 루트 `submission.csv`로 활성화한다.
- Public Score가 개선되면 EXP-016을 기준 모델로 채택한다.
- Public Score가 악화되면 EXP-015로 되돌리고, 강화 방향은 보수적으로 중단한다.

### EXP-016 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-016 refined residual stacking`: `10.206634267`
- 기존 최고 `EXP-015 residual stacking`: `10.2106043199`

계산:

- 개선폭은 `10.2066342670 - 10.2106043199 = -0.0039700529`다.
- EXP-012 대비 개선폭은 `-0.0271870087`이다.

현재 판단:

- EXP-016은 Public에서도 개선됐다.
- residual correction 강화 방향은 아직 유효하다.
- 다만 EXP-015 대비 개선폭이 작고 test p99/max가 더 올랐으므로, 다음 강화는 무작정 alpha를 높이는 방식보다 잔차가 남은 구간만 좁혀야 한다.

다음 실험 후보:

- EXP-016 OOF residual을 다시 target band/time band/pressure band로 진단한다.
- 고지연 tail 과소예측이 여전히 남아 있으면 `alpha 1.15~1.30`과 cap `12/24`, `14/28`, `16/32`를 제한적으로 탐색한다.
- 저지연 구간 비용이 커졌다면 low prediction band에는 EXP-016 보정을 약화하고, high pressure/high base prediction band에만 추가 보정을 적용한다.

보류:

- 전체 row에 적용되는 alpha 강화만 반복하는 방식은 Private 리스크가 빠르게 커질 수 있어 보류한다.

### EXP-016 이후 과감한 다음 방향

논의한 질문:

- 점수를 더 잘 받기 위해 EXP-016 이후에는 어떤 과감한 방향을 잡을 것인가?
- residual correction 강화가 Public에서 계속 먹혔으니, 더 강하게 밀어도 되는가?

현재 판단:

- EXP-015와 EXP-016이 모두 Public에서 개선됐으므로 residual correction 방향은 맞다.
- 하지만 EXP-016의 개선폭은 작아졌고 test p99/max가 올라갔다.
- 전체 row에 alpha를 더 높이는 방식은 Private 리스크가 빠르게 커질 수 있다.
- 다음 개선은 "어떤 row에 더 강한 보정을 넣을지"를 잘 고르는 데서 나올 가능성이 높다.

과감한 후보:

- `H1 Selective Aggressive Residual Booster`: residual prediction, base prediction, pressure, time 조건을 모두 만족하는 row에만 추가 양의 보정 적용.
- `H2 Segment-Wise Residual Scaling`: low prediction band는 보수적 alpha, high pressure/high prediction band는 공격적 alpha 적용.
- `H3 Residual Model Diversity Ensemble`: compact_l1 외 l2/quantile residual prediction을 ranking signal로 섞음.
- `H4 Layout/Pressure Cluster Calibration`: layout 구조 cluster와 pressure regime별 residual scaling.
- `H5 Future Row Context`: 점수 개선 가능성은 크지만 현재 시점 예측 문제와 충돌하므로 별도 합의 전까지 보류.

결정:

- 바로 전체 alpha를 더 올리지 않는다.
- 먼저 EXP-016 기준 OOF residual을 다시 진단한다.
- 다음 구현 후보는 `EXP-017 residual diagnostics after EXP-016`이다.
- 그 다음은 `EXP-018 selective aggressive residual booster`로 간다.

채택 기준:

- EXP-016 대비 scenario MAE `-0.002` 이상 개선을 1차 목표로 둔다.
- layout stress는 `+0.001`보다 많이 악화되면 보류한다.
- test p99는 우선 `65` 이하, test max는 `100` 이하를 hard risk line으로 둔다.
- low5 delta가 크게 악화되면 제출하지 않는다.

### EXP-018 Selective Aggressive Residual Booster 결과 판단

논의한 질문:

- EXP-016에서 전체 alpha를 더 올리지 않고, 고지연 과소예측 가능성이 높은 일부 row만 더 보정하면 개선될까?
- residual prediction, base prediction, pressure, time gate를 동시에 쓰면 false positive 비용을 충분히 줄일 수 있을까?

가설:

- EXP-016 이후에도 high pressure, high base prediction, late time 구간에는 양의 residual이 남아 있을 가능성이 높다.
- 추가 보정 대상 row를 1% 안팎으로 제한하면 test p99/max 상승을 감수하면서도 MAE 개선 가능성이 있다.

실험 결과:

- 선택 후보는 `rq90_b40_pack_pressureq75_t20_bt0.50_cap8`이다.
- 조건은 residual prediction q90 이상, EXP-016 예측값 `40` 이상, `pack_pressure` q75 이상, `scenario_time_idx >= 20`, beta `0.50`, 추가 cap `8`이다.
- EXP-016 대비 scenario MAE는 `8.750421 -> 8.749363`, `-0.001058` 개선됐다.
- EXP-016 대비 layout stress delta는 `-0.001668`이다.
- train selected rate는 `0.005048`, test selected rate는 `0.008340`이다.
- test p99는 `56.345601 -> 57.067927`, test max는 `86.091449 -> 90.091449`로 상승했다.

현재 판단:

- local scenario와 layout stress가 같은 방향으로 개선됐으므로 제출 후보로 쓸 수 있다.
- 개선폭은 기대한 `-0.002`에는 못 미친다.
- gate가 매우 좁아 리스크는 제한적이지만, p99/max가 상승했으므로 Public 확인 전까지 최고 기준 모델은 EXP-016이다.

결정:

- `outputs/submissions/submission_exp018_selective_aggressive_residual_booster.csv`를 루트 `submission.csv`로 활성화한다.
- Public Score가 개선되면 EXP-018을 기준 모델로 채택한다.
- Public Score가 악화되면 EXP-016으로 되돌리고, 다음은 `EXP-019 segment-wise residual scaling` 또는 residual model diversity로 이동한다.

### EXP-018 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-018 selective aggressive residual booster`: `10.2060559807`
- 기존 최고 `EXP-016 refined residual stacking`: `10.2066342670`

계산:

- 개선폭은 `10.2060559807 - 10.2066342670 = -0.0005782863`이다.
- EXP-015 대비 개선폭은 `-0.0045483392`다.
- EXP-009 대비 개선폭은 `-0.0450626942`다.

현재 판단:

- EXP-018은 Public에서도 개선됐다.
- selective booster 방향은 유효하지만 개선폭은 매우 작다.
- EXP-016 이후 남은 residual은 단일 gate로 더 밀어도 큰 폭의 개선을 얻기 어려워 보인다.
- 같은 booster 조건을 조금씩 바꾸는 반복은 Public 과적합 리스크가 커질 수 있다.

결정:

- EXP-018을 현재 기준 모델로 채택한다.
- 다음은 `EXP-019 segment-wise residual scaling` 또는 residual model diversity처럼 보정 구조를 바꾸는 실험을 우선한다.
- 단순히 beta/cap을 더 올리는 방식은 보류한다.

### EXP-019 Segment-Wise Residual Scaling 계획

논의한 질문:

- EXP-018의 단일 selective booster가 Public에서는 개선됐지만 폭이 작았다. 다음에는 어떤 방식으로 더 과감하게 개선을 노릴 것인가?
- residual correction을 전체 row에 동일하게 적용하지 않고, row 상태별로 alpha를 다르게 주면 local/Public 개선폭을 키울 수 있는가?

가설:

- EXP-016의 전역 `alpha=1.10`은 평균적으로 좋았지만, 모든 구간에서 최적은 아닐 가능성이 높다.
- high prediction, high pressure, late time 구간은 더 큰 양의 residual correction이 필요할 수 있다.
- low prediction 또는 낮은 압력 구간은 correction을 약화하면 false positive 비용을 줄일 수 있다.
- EXP-018 booster는 매우 좁은 gate에서만 유효했으므로, segment-wise scaling 후보 위에 선택적으로 유지할 가치가 있다.

실험 구조:

- EXP-014 base prediction과 `compact_l1` residual model은 유지한다.
- row별 alpha `alpha_i`를 만든다.
- 기본 alpha는 `base_alpha`로 두고, high segment에 `high_alpha`, low segment에 `low_alpha`를 적용한다.
- high segment는 `prediction cutoff`, pressure quantile, time cutoff, residual quantile 조건의 조합으로 정의한다.
- low segment는 low prediction 또는 negative residual prediction row로 정의한다.
- 선택적으로 EXP-018 booster를 마지막에 추가한다.

채택 기준:

- 현재 기준 EXP-018 대비 scenario MAE 개선이 있어야 한다.
- layout stress가 EXP-018 대비 `+0.001`보다 많이 악화되면 보류한다.
- test p99는 `65` 이하, test max는 `105` 이하를 우선 안전선으로 둔다.
- low5 delta가 크게 악화되면 제출하지 않는다.

위험:

- 후보 공간이 커서 Public 30%에 과적합될 수 있다.
- segment 조건이 train과 test에서 다르게 작동하면 Private에서 손해가 날 수 있다.
- EXP-018보다 p99/max가 더 올라갈 가능성이 있다.

결정:

- EXP-019를 구현한다.
- 단순 beta/cap 강화보다 segment-wise alpha 탐색을 먼저 실행한다.
- 제출 후보가 local/layout/test distribution gate를 통과하면 루트 `submission.csv`를 EXP-019로 전환한다.

### EXP-019 Segment-Wise Residual Scaling 결과 판단

논의한 질문:

- row별 residual scaling이 EXP-018보다 더 큰 local 개선을 만들 수 있는가?
- 더 과감한 high segment alpha가 p99/max 안전선을 넘지 않고 이득을 줄 수 있는가?

실험 결과:

- 후보 수는 2,304개로 제한했다.
- 선택 후보는 `b1.10_low25a0.80_negq10a1.25_hi40pack_pressureq75_rq90t20a1.65_cap16_32_boost`이다.
- 조건은 기본 alpha `1.10`, low positive row alpha `0.80`, negative residual q10 이하 alpha `1.25`, high segment alpha `1.65`, cap `16/32`, EXP-018 booster 유지다.
- high segment는 EXP-016 prediction `40` 이상, `pack_pressure` q75 이상, residual prediction q90 이상, `scenario_time_idx >= 20`이다.
- EXP-018 대비 scenario MAE는 `8.749363 -> 8.747884`, `-0.001479` 개선됐다.
- EXP-018 대비 layout stress delta는 `-0.001762`이다.
- EXP-018 대비 low5 delta는 `-0.002663`이다.
- test changed rate는 `0.312080`, test p99는 `57.949697`, test max는 `95.460754`이다.

현재 판단:

- local scenario, layout stress, low5가 모두 개선되어 제출 후보로 쓸 수 있다.
- 개선폭은 EXP-018보다 크지만, 변경 row가 31.2%라 Private 리스크는 EXP-018보다 크다.
- p99/max는 사전 안전선 안에 있으므로 과감한 제출 후보로 활성화한다.

결정:

- `outputs/submissions/submission_exp019_segment_wise_residual_scaling.csv`를 루트 `submission.csv`로 활성화한다.
- Public Score가 개선되면 EXP-019를 기준 모델로 채택한다.
- Public Score가 악화되면 EXP-018로 되돌리고, residual model diversity 또는 더 좁은 segment-wise 후보로 이동한다.

### EXP-019 Public 결과 리뷰

사용자가 제출 후 공유한 점수:

- `EXP-019 segment-wise residual scaling`: `10.2056838241`
- 기존 최고 `EXP-018 selective aggressive residual booster`: `10.2060559807`

계산:

- 개선폭은 `10.2056838241 - 10.2060559807 = -0.0003721566`이다.
- EXP-016 대비 개선폭은 `-0.0009504429`다.
- EXP-009 대비 개선폭은 `-0.0454348508`다.

현재 판단:

- EXP-019는 Public에서도 개선됐다.
- local scenario, layout stress, Public 방향이 모두 일치했으므로 현재 기준 모델로 채택한다.
- 다만 EXP-018 대비 개선폭은 작고, EXP-019는 test row 31.2%를 바꾸는 후보였으므로 Private 리스크는 여전히 있다.
- 다음 개선은 더 넓은 변경보다 EXP-019 구조를 유지하면서 test max와 변경률을 낮추는 방향이 현실적이다.

결정:

- EXP-019를 현재 기준 모델로 채택한다.
- 같은 구조에서 high alpha `1.65 -> 1.45`, cap `16/32 -> 12/24`, booster on/off를 비교해 리스크를 낮춘 후보를 검토한다.
- residual model diversity는 다음 보조 방향으로 둔다.

### EXP-020 Risk-Reduced Segment Scaling 계획

논의한 질문:

- EXP-019가 Public에서 개선됐지만 test row 변경률 `31.208%`, test max `95.460754`가 부담이다.
- EXP-019 local 개선을 대부분 유지하면서 변경률과 max를 낮춘 후보가 Public/Private 안정성에 더 유리할 수 있는가?

가설:

- EXP-019의 핵심 이득은 late/high-pressure/high-residual segment를 더 강하게 보정한 데서 나왔다.
- 하지만 high alpha `1.65`, negative alpha `1.25`, booster on 조합은 test max와 변경률을 같이 올렸다.
- high alpha를 `1.45~1.55`로 낮추고, negative alpha 또는 low positive cutoff를 완화하면 local 이득은 일부 줄지만 분산 리스크가 낮아질 수 있다.

실험 구조:

- EXP-019와 같은 EXP-014 base, compact_l1 residual model, segment-wise alpha 구조를 사용한다.
- EXP-019 후보 주변부만 탐색한다.
- 비교 기준은 둘로 나눈다.
  - 성능 기준: EXP-019 대비 local 손실이 작고, EXP-018 대비로는 여전히 개선
  - 리스크 기준: EXP-019 대비 test max 또는 EXP-018 대비 changed rate 감소

채택 기준:

- EXP-018 대비 scenario MAE는 `-0.0006` 이하로 개선되어야 한다.
- EXP-019 대비 scenario MAE 손실은 `+0.00075` 이하로 제한한다.
- layout stress는 EXP-019 대비 `+0.001`보다 많이 악화되면 보류한다.
- test max는 우선 `94` 이하 후보를 선호한다.
- EXP-018 대비 changed rate는 `0.25` 이하 후보를 선호한다.

결정:

- EXP-020 risk-reduced segment-wise scaling을 구현한다.
- 통과 후보가 나오면 루트 `submission.csv`를 EXP-020으로 전환하되, Public 확인 전까지 기준 모델은 EXP-019로 유지한다.

### EXP-020 Risk-Reduced Segment Scaling 결과 판단

논의한 질문:

- EXP-019의 Public 개선을 유지하면서 changed rate와 test max를 낮춘 후보를 만들 수 있는가?
- local MAE가 아주 조금 나빠지더라도 Private 안정성 측면에서 제출할 가치가 있는가?

실험 결과:

- 후보 수는 4,608개다.
- 선택 후보는 `b1.10_low20a0.80_negq5a1.25_hi40pack_pressureq75_rq90t20a1.45_cap16_32_boost`이다.
- EXP-019와 비교하면 low cutoff를 `25 -> 20`, negative residual quantile을 `q10 -> q5`, high alpha를 `1.65 -> 1.45`로 낮춘 후보다.
- EXP-019 대비 scenario MAE는 `8.747884 -> 8.747963`, `+0.000079` 손실이다.
- EXP-018 대비 scenario MAE는 `-0.001400` 개선을 유지한다.
- EXP-019 대비 layout stress delta는 `+0.000449`다.
- EXP-018 대비 changed rate는 `0.247660`, EXP-019 대비 changed rate는 `0.072760`이다.
- test p99는 `57.949697 -> 57.569044`, test max는 `95.460754 -> 93.508280`으로 낮아졌다.

현재 판단:

- EXP-020은 순수 local 최적 후보가 아니다.
- 대신 EXP-019 대비 local 손실이 매우 작고, test max와 변경률 리스크가 확실히 줄었다.
- Public에서 EXP-019가 아주 소폭 개선에 그쳤으므로, risk-reduced 후보가 Public/Private 안정성에서 더 나을 가능성을 검증할 가치가 있다.

결정:

- `outputs/submissions/submission_exp020_risk_reduced_segment_scaling.csv`를 루트 `submission.csv`로 활성화한다.
- Public Score가 개선되면 EXP-020을 기준 모델로 채택한다.
- Public Score가 악화되면 EXP-019로 되돌린다.
