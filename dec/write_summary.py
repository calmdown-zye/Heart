"""results/29_F_summary.md (월요일 제출 판단용 종합). python dec/write_summary.py"""
import json, re
from pathlib import Path
c = open("results/f_confirm.md").read()
main = c[c.index("시드 [5"):c.index("`*`")]
ho = c[c.index("## hold-out") + len("## hold-out (시드 5–9)"):]
sc = open("results/f_screen.md").read()
f4 = sc[sc.index("## F4"):].split("\n진단")[0] if "## F4" in sc else "(F4 결과 없음)"
f4_rows = [l for l in f4.split("\n") if l.startswith(("시드 [0", "| 실험군", "|---", "| F4"))]
sub = json.load(open("runs/dec2/f1_t10k_s8/holdout.json"))
doc = f"""제출 추천은 f1_t10k(PPO + 1·OPD, teacher = 10,000 update 로 학습한 rule 전문가와 self-play 전문가)이며, 새 시드 5–9 에서 R 이 가장 작고(0.014) hold-out 평균(5.099)이 같은 계산량 기준선보다 좋으며 현재 제출본과의 head-to-head 에서 deal당 0.50 점 낮다.

# 29. F 실험 종합 (12/3–12/7) — 후보 순위와 제출 추천

## 1. 실험군별 결론

| 실험군 | 결론 (한 문장) | 문서 |
|---|---|---|
| F0 확인 | e5_add1 은 새 시드 5–9 에서도 w=0.4(ΔR −0.236*)와 같은 계산량 w04_9k(−0.143*)보다 좋다 — 선별 누설이 아니다. | 20_F0_confirm.md |
| F1 distillation | teacher 를 10k 체크포인트로 바꾼 f1_t10k 만 e5_add1 보다 유의하게 좋고(ΔR −0.100*, 시드 5–9), 같은 23k 계산량의 w04_23k 보다도 좋다(−0.180*); λ·가중·KL 방향·teacher 추가는 차이가 없거나 나쁘다. | 21_F1_distill.md |
| F2 KL 정규화 | rule 전문가 KL + 학습 상대 w=1(e2c_a0.03_w1)은 e5_add1 과 같은 수준(−0.007, n.s.)이고, 움직이는 magnet·KL-in-reward·α schedule 은 효과가 없다. | 22_F2_kl.md |
| F3 belief | belief 보조손실·입력·사전학습 어느 것도 w=0.4 를 넘지 못했고, belief 정확도가 높을수록 D_1 이 나빠졌다. | 23_F3_belief.md |
| F4 시퀀스 | 트릭 기록 Transformer 는 같은 3,000 update 에서 w=0.4 보다 좋아지지 않았고(ΔR +0.013, n.s.) D_1 은 나빠졌다 — 선별만, 확인 실험 없음. | 24_F4_seq.md |

## 2. 후보 순위 — 새 시드 5–9 (확인 실험, 선별 시드 미사용)

{main}
`*` = 95% t 구간(n=5, 같은 학습 시드끼리 짝지음)이 0 을 포함하지 않음. 음수 = 더 좋음. 총 update = 학생 + teacher/π_ref 학습.
w04_9k·w04_23k 는 같은 계산량 비교용 기준선(Ĵ^best 계산에서는 제외).

## 3. hold-out 과 순위 일치
{ho}
- D_1/D_2 기반 순위와 hold-out 순위는 거의 같다 (위 Spearman). 상위 4개(f1_t10k, f1_sched, e2c_a0.03_w1, e5_add1)의 순서도 R 순서와 같다.
- 테이블별로 보면 easy·rulemix 에서는 e2c_a0.03(KL→rule 전문가)가 f1_t10k 와 비슷하지만, league·entries(학습 정책 상대)에서 크게 뒤진다.

그림: `fig_f_confirm_scatter.png` (Ĵ_D1, Ĵ_D2 산점도, 승격 설정 전부), `fig_f_holdout.png` (hold-out 테이블별), `fig_f_screen_scatter.png` (선별 전체).

## 4. 제출 추천 (12/3 12:45 에 고정한 규칙 그대로 적용)

규칙: 시드 5–9 에서 R 최소 ∧ hold-out 평균 ≤ w04_9k ∧ 현재 제출본과의 h2h 에서 유의하게 나쁘지 않음 (Δ 구간 하한 ≤ 0).

| 조건 | f1_t10k | 판정 |
|---|---|---|
| 시드 5–9 R 최소 | 0.014 (2위 f1_sched 0.092) | ✓ |
| hold-out 평균 ≤ w04_9k | 5.099 vs 5.236 (−0.137) | ✓ |
| h2h vs 현재 제출본 (시드 5–9, 각 1,536 match) | Δ −0.500 [−0.563, −0.437] (더 좋음) | ✓ |

**추천: f1_t10k.** 제출 파일 = 시드 5–9 중 R 최소 run `runs/dec2/f1_t10k_s8` → `entries/final_stage/calmdown-zye/`
- 이 run: Ĵ_D1 4.286, Ĵ_D2 6.030, hold-out 평균 {sub['holdout_mean']:.3f}, h2h Δ {sub['h2h']['delta']:+.3f} [{sub['h2h']['lo']:+.3f}, {sub['h2h']['hi']:+.3f}] (1,536 match).
- 규격: 642,708 B, 887,655 flops/decision (상한 5,000,000), cpu+cuda export, `check_entry` OK, `validate.py` PASS.
- entry.bin 과 체크포인트: 같은 deal 384 match 에서 벌점 5.212 = 5.212, 상호 승률 0.50 (같은 행동).
- 학습 방법: 공통 출발점(abs_deal 1k) → teacher T1 = PPO vs rule-hard 10,000 update, T2 = self-play MARL 10,000 update (같은 시드) →
  학생 = MARL PPO(w=0.4: self 0.2, pool 0.2, rule 0.6) + 1·Σ_k c_k·KL(π_θ‖T_k), c = 테이블의 rule-bot 비율 / 학습 정책 비율, 3,000 update.
- 제출·commit·push·PR 은 하지 않았다. `submissions/calmdown-zye/` (11/5 제출본)는 그대로이며, 교체는 사람이 결정한다.

## 5. 한계
- **선별·확인 시드 분리**: 선별 시드 0–2 결과는 결론에 쓰지 않았다. 승격 설정과 기준선은 모두 새 시드 5–9 로 다시 학습했고 teacher·π_ref 도 같은 시드로 새로 학습.
  단, 승격 대상을 고를 때 시드 0–2 를 봤으므로 "상위 1–2개 선택" 자체의 승자 편향은 확인 실험으로만 통제된다.
- **Π_eval 시드 0 누설**: Π_eval 에 시드 0 의 ppo_cont·marl_selfplay 가 있어 선별 시드 0 의 E5/F1/F2 teacher·π_ref 와 겹친다(선별에만 영향).
  확인 실험(시드 5–9)과 hold-out Π_hold(시드 1–4 정책)에는 누설이 없다. Ĵ^best 는 비교 집합에 따라 달라진다(선별 4.277/6.017, 확인 4.295/6.049).
- **계산량**: f1_t10k 는 teacher 포함 23,000 update. 같은 계산량 w04_23k 와 비교했다(−0.180*). 다만 같은 23k 를 e5 방식에 쓴 다른 배분(예: 학생 더 길게)과는 비교하지 않았다.
- **hold-out 의 다른 팀 entry 는 1개(hyunwoo-jung)뿐**이라 entries 테이블은 다른 팀 일반화의 약한 근거다. 리더보드 상대 구성은 알 수 없다.
- **h2h 설정 변경(결과 보기 전)**: 두 rule-hard 가 같아 서로 다른 원형 배치는 3가지 → 3 × 회전 4 × 128 key = 1,536 match. Π_hold 의 marl_s3 는 없어 marl_s1, marl_selfplay_s3 로 대체.
- **줄인 실험**: F4 시드 3–9 승격·hold-out 생략(학습이 MLP 의 ~35배 느림). F3 는 상위 1개(f3_b0)만 승격. F1 teacher 를 10k 로 바꾸는 변형은
  EMA·혼합 등 다른 계열과 조합하지 않았다. 12/3 21:40 – 12/4 06:39 GPU 0개(클러스터 대기 300여 잡)로 약 9시간 손실.
- **운영 사고(결과에 영향 없음)**: 8h 시간 제한으로 18개 작업 중단 → resume 으로 이어서 학습, resume 경로의 numpy 변환 버그 수정(12/4 06:40).

## F4 (시퀀스 모델) 선별 — 시드 0–2
{chr(10).join(f4_rows) if f4_rows else "진행 중 (결과가 나오면 갱신)"}
"""
Path("results/29_F_summary.md").write_text(doc)
print(doc[:300])
