# 허용 집합 (H 실험, 2026-12-11 작성 시점 고정)

규칙: 이 목록의 파일만 학습 상대·평가 상대로 쓴다. 이후 새로 추가·갱신된 다른 팀 제출본은 쓰지 않는다 (git fetch/pull 안 함).
다른 폴더(~/HEART-submit 등)의 다른 팀 파일은 아래 md5 와 같을 때만 같은 파일로 본다.

## 다른 팀 entry (HEART 안에 있는 것 전부 = 1개)
| 이름 | 경로 | md5 | 크기 | flops/결정 |
|---|---|---|---|---|
| hyunwoo-jung | entries/hyunwoo-jung/entry.bin | 3bc74702d9887eb7808879057fe66aa6 | 889,968 B | 4,770,362 (리더보드 1위 4.77M 과 일치) |

- ~/HEART-submit/submissions/hyunwoo-jung/entry.bin 도 md5 3bc747… 로 같은 파일 (커밋 ad122db).
- 리더보드의 cji0718, soeun2537 entry 파일은 HEART 안에 없음 → 사용하지 않음. TA 정책(RL (TA))도 목록 밖 → 사용하지 않음.

## rule bot 3종
heart.make_rule_policy / make_rule_pass_policy 의 easy, medium, hard (환경 코드, 수정 없음).

## 우리 정책
- 우리 학습 run 의 체크포인트 전부: runs/**/params_*.pkl (우리가 학습한 것만 있음).
- 우리 제출본·export 파일:

| 이름 | 경로 | md5 | 내용 |
|---|---|---|---|
| 현재 제출본 (12/08~) | entries/candidates/f1_sched_s8/calmdown-zye/entry.bin | f7380e84fd3b1e6bdf382560099a943d | f1_sched 시드 8 (~/HEART-submit 커밋 96a94c6 과 같음) |
| 과거 제출본 (11/05~12/08) | submissions/calmdown-zye/entry.bin | 1d63f2314ca91e4df8ac2af4915cc4db | w=0.4 시드 0 (marl_ruleheavy_s0) |
| 과거 제출본 (10/29~11/05) | entries/ppo_cont_pr1/entry.bin | ee7bc8b43f9039e9a6e92c092cad5f7e | PPO (HEART-submit 커밋 f33c2b8/a88c70b) |
| f1_t10k_s8 export | entries/final_stage/calmdown-zye/entry.bin | 70695da23d1e1d74f8baf9ecce212f5b | 제출 안 됨 |
| e5_add1 export | entries/final_stage_prev/e5_add1_10k/calmdown-zye/entry.bin | 229ca6110a5137f60dbed2dedb39ab2e | 제출 안 됨 |
| ppo_cont s1/s2 export | entries/ppo_cont_s1, entries/ppo_cont_s2 | c9c22670…, d1566f54… | 평가용 |

## 확인 방법
- `my_project/mock_lb.py` 는 실행할 때마다 field 파일의 md5 를 이 목록과 비교하고, 다르면 중단한다.
- 새 코드에 목록 밖 entry 경로가 없는지 grep 결과를 EXPERIMENT_LOG.md 에 기록한다.
