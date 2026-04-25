# EXP-015 Public Score Review

## 제출 결과

사용자가 공유한 EXP-015 Public Score:

```text
10.2106043199
```

비교 기준:

| model | Public Score |
| --- | ---: |
| EXP-009 FS-04 core15 seed ensemble | 10.2511186749 |
| EXP-012 selective tail gate | 10.2338212757 |
| EXP-015 residual stacking | 10.2106043199 |

## 개선폭

EXP-012 대비:

```math
10.2106043199 - 10.2338212757
=
-0.0232169558
```

EXP-009 대비:

```math
10.2106043199 - 10.2511186749
=
-0.0405143550
```

EXP-012 대비 개선율:

```math
\frac{-0.0232169558}{10.2338212757}
\times
100
=
-0.226865\%
```

## 판단

EXP-015는 새 기준 모델로 채택한다.

이유:

- local scenario MAE가 EXP-014 대비 `-0.021258` 개선됐다.
- layout stress MAE도 EXP-014 대비 `-0.025495` 개선됐다.
- Public Score도 기존 최고 EXP-012 대비 `-0.0232169558` 개선됐다.
- local/layout/Public 방향이 모두 일치한다.

리스크:

- residual stacking은 후처리보다 과적합 위험이 크다.
- test p99/max가 EXP-014보다 높아졌으므로, 다음 실험은 무작정 tail을 더 올리기보다 안정성 중심으로 조정해야 한다.

## 다음 실험 방향

EXP-015를 기준으로 아래를 우선 검토한다.

1. `compact_l1` 주변부 shrinkage/cap 미세 탐색
2. Public 리스크를 낮추는 보수 후보 비교: `a0.50`, `a0.75`, cap `3/6`, `5/10`, `8/16`
3. residual stacking feature set ablation: compact feature에서 어떤 pressure/time/meta feature가 기여했는지 확인
4. EXP-015 OOF residual 재진단: 여전히 남은 target band/time band 오차 확인

현재 루트 `submission.csv`는 EXP-015 후보 파일이다.
