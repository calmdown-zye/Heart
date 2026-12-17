최종 후보는 R 최소 설정인 E5 e5_add1 (PPO + 1·multi-teacher OPD) 이며, 10,000 update 로 늘려도 3,000 update 대비 D_1·D_2 변화는 잡음 수준(−0.04, −0.02)이라 3,000 update 에서 이미 수렴했다.

## 선택 근거 (사전 기준: 확정된 R 이 가장 작은 설정, 동률이면 단순한 쪽)
- R (시드 평균, 전체 비교 집합 기준): e5_add1 0.072 (n=5) < e5_add0.1 0.097 < e5_only 0.098 < e2c_a0.03_w1 0.112 < … < w=0.4 0.277. 동률 없음.
- e5_add1 은 시드 0 을 빼도 ΔR −0.213* 로 유지 (누설 점검 통과).

## 10,000 update 학습 (`runs/dec/final_e5_add1_10k_s0`, 시드 0, 학습률 스케줄은 10k 에 맞춰 선형 감소)
| 체크포인트 | Ĵ_D1 (± SE) | Ĵ_D2 (± SE) |
|---|---|---|
| e5_add1_s0 (3,000 update 별도 run) | 4.412 ± 0.041 | 6.183 ± 0.062 |
| 10k run @3,000 | 4.374 ± 0.041 | 6.168 ± 0.057 |
| 10k run @5,000 | 4.384 ± 0.041 | 6.181 ± 0.058 |
| 10k run @7,500 | 4.385 ± 0.040 | 6.164 ± 0.058 |
| 10k run @10,000 (최종) | 4.369 ± 0.041 | 6.162 ± 0.058 |
- 10k 최종 − 3k run: ΔĴ_D1 = −0.043, ΔĴ_D2 = −0.022 ± 0.021 (D_2 는 같은 deal key 32개 짝). R = 0.059 (10k) vs 0.072 (3k, 5시드 평균).
- 학습 중 KL(T1) 0.38–0.40, KL(T2) 0.23–0.26, 엔트로피 0.45 로 10k 동안 일정 → 추가 학습의 이득은 작다.
- 10k run 은 비교 집합(Ĵ^best)에 넣지 않았다.

## 제출 파일 (과제 공식 절차, 학습 종료 후 일반 Python 에서 `heart.save_submission`)
- 위치: `entries/final_stage/calmdown-zye/` (entry.bin, entry.toml, validation.json). **`submissions/calmdown-zye/` (11/5 제출본)은 건드리지 않음.**
  제출하려면 사람이 이 폴더를 `submissions/calmdown-zye/` 로 복사한 뒤 PR (commit/push/PR 은 하지 않았음).
- entry.toml: name = "zye-mopd", description = "MARL PPO + multi-teacher on-policy distillation (rule expert + self-play expert), 10k updates".
- 검사: `heart.contest.load_submission` OK — 642,708 B, 887,655 flops/decision (예산 5,000,000), platforms (cpu, cuda), 유한 logits.
  `submissions/validate.py` 와 같은 검사 (staging 폴더 복사본) PASS.
- 동작 일치: entry.bin 과 체크포인트를 같은 테이블(rule-hard, rule-medium 과 192 match)에 앉혀 deal 당 벌점 4.916 vs 4.915 → export 그래프가 같은 정책.
- 생성 잡: 1111447 (gpu6 n036), 로그 `logs/dec/final_job.log`.
