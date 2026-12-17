결론: 12/17 기준 추천은 세대 3 self-play RL 정책 r2_w04_s7입니다(단일 정책, flops 0.89M). 처음 쓴 held-out mock_lb seed 7·8에서 현재 제출본보다 deal당 0.190 낮고, 12/15 추천 ens5_sched보다도 0.061 낮습니다(`entries/candidates/r2_w04_s7/calmdown-zye/`, 규격 검사 통과, 제출 안 함). 다만 착취 여유는 줄었습니다(ΔT ≈ 0, ens5_sched −0.19). 자세한 내용은 `48_selfplay_rl.md`.

# H 실험 요약 (12/11–12/12, 12/14–12/17 후속 반영)

## 한눈에
| 실험 | 질문 | 답 (확인 시드 5–9 기준) | 문서 |
|---|---|---|---|
| H0 | 비교 기준 | 허용 집합 = hyunwoo-jung + rule 3종 + 우리 정책. mock_lb 현재 제출본 5.781 | `40_H0_prep.md` |
| H1 | 모델을 키우면? | 이기지 못함. 512+3k teacher는 R_G를 f1_t10k 수준으로 올리지만 ΔT +0.12. 10k teacher를 쓰면 크기와 관계없이 ΔT +3 ~ +4 | `41_H1_model_size.md` |
| H2 | 학습 상대에 exploiter / 다른 팀 entry를 섞으면 moon 약점이 고쳐지나? | 아니오. 선별에서는 줄어든 듯했지만 확인 시드에서 ΔT +1.7 | `42_H2_moon_defense.md` |
| H3 | teacher를 바꾸면? | **rule 전문가를 rule bot 3종 혼합으로 학습하면 학생의 moon 약점이 사라짐**(ΔT ≤ 0). mock_lb도 최저. 대가로 D_1이 나빠짐 | `43_H3_teacher.md` |
| H4 | 세대를 반복하면? | 2세대는 R_G 개선, mock_lb 같음. 3세대는 나빠짐(리그 teacher가 희석됨) | `44_H4_generations.md` |
| H5 | 무엇을 제출 후보로? | 규칙 (1)(2)(3) 통과: h3_mix3_spx, h4_g2. mock_lb 최저 h3_mix3_spx의 시드 7을 후보로 | `45_H5_evaluation.md` |
| 12/14 후속 | 편향 없는 재평가, 앙상블, λ 스케줄과 hard 비중 | seed 1·2 기준: 앙상블 −0.110, λ 스케줄 s7 −0.096, 12/12 후보 −0.062. **앙상블 추천** | `46_followup.md` |
| 12/15 | λ 스케줄 설정 앙상블, 앙상블 증류 (held-out seed 3·4) | 앙상블 ens5_sched −0.152, 증류 단일 d_ens5sched_s9 −0.126. **ens5_sched 추천** | `47_ensemble_distill.md` |
| 12/16–17 | 증류 정책에서 시작하는 self-play RL, 세대 반복 (held-out seed 7·8) | 세대 3 r2_w04_s7 −0.190, 앙상블 ens5_r1_w04 −0.169. **r2_w04_s7 추천** | `48_selfplay_rl.md` |

## 추천
> **12/17 갱신:** 최종 추천은 `48_selfplay_rl.md`의 r2_w04_s7입니다(md5 709b92b0…, flops 0.89M). 착취 강건성을 우선하면 ens5_sched(md5 438be91c…)를 고릅니다. 12/15·12/14 추천과 아래 12/12 추천은 기록으로 남겨 둡니다.

- **12/12 규칙에 따른 추천:** 현재 제출본(f1_sched_s8)을 `entries/candidates/h3_mix3_spx_s7/calmdown-zye/entry.bin`(md5 0686de54ed517842be5f65f8a45ca02e)으로 교체합니다.

| 항목 | 후보 s7 | 현재 제출본 |
|---|---|---|
| mock_lb deal당 벌점 | 5.675 | 5.781 |
| 차이 (lineup 블록 짝) | −0.106 [−0.149, −0.063] | — |
| 설정 평균 차이 (시드 5–9) | −0.082 [−0.102, −0.063] | — |
| ΔT (exploiter 3개) | −0.068 | −0.093 |
| flops/결정 | 887,655 | 887,655 |
| validate | PASS | PASS |

- **주의할 점:**
  - 후보 run 하나의 값은 다섯 시드 중 최저를 고른 값이라 낙관적입니다. 기대 개선폭은 설정 평균 −0.08로 보는 것이 맞습니다.
  - rule-hard ×3 상대(D_1)에서는 후보가 0.06 나쁩니다.
  - mock_lb에는 cji0718, soeun2537이 빠져 있습니다.
- 제출 여부와 시점은 사람이 정합니다. commit, push, PR, submissions/와 ~/HEART-submit 수정은 하지 않았습니다.

## 배운 것
1. **moon 착취 약점은 rule-hard만 상대로 학습한 10k rule 전문가에서 왔습니다.** 학생의 학습 상대를 바꾸는 것(H2)으로는 고쳐지지 않고, teacher의 학습 상대를 바꿔야(H3) 고쳐집니다.
2. **R_G와 mock_lb는 다른 것을 잽니다.**
   - R_G는 rule-hard ×3(D_1)과 self-play 풀(D_2)만 봅니다.
   - mock_lb는 실제 리더보드처럼 다양한 상대를 봅니다.
   - R_G 최선(f1_t10k, h1_t10k_a512)과 mock_lb 최선(h3_mix3_spx)이 다릅니다.
3. **모델 용량은 지금 병목이 아닙니다.** 3k~10k update 예산에서는 256이 512·768과 같거나 낫습니다. 1위와의 격차(실제 리더보드 0.65)는 크기 말고 다른 데서 옵니다.
4. **선별 시드 3개는 착취 지표에 부족합니다.** ΔT는 시드별 차이가 커서(+0.35 ~ +4.6) 선별에서 좋아 보인 H2 변형이 확인에서 재현되지 않았습니다.

## 그림
| 파일 | 내용 |
|---|---|
| `fig_h_model_size_screen.png`, `fig_h_model_size_confirm.png` | 결정당 flops 대비 R_G, mock_lb, ΔT (방식별) |
| `fig_h_exploit_px_screen.png`, `fig_h_exploit_px_confirm.png` | exploiter 비율 p_x 대비 ΔT, R_G |
| `fig_h_generations.png` | 세대별 R_G, mock_lb, ΔT |
| `fig_h_mock_rank.png` | 설정별 mock_lb 순위와 규칙 통과 여부 |

모든 표의 원자료는 `results/h_tables.md`, `results/h_summary.json`에 있습니다(`python my_project/analyze_h.py --fig`로 다시 만들 수 있음).

## 자원
- **GPU:** 최대 10개, 12/11 저녁 ~ 12/12 15:30. 마지막 heart-dec 잡까지 scancel했습니다. grab_loop도 중지했습니다.
- rt_hold(1093869)는 건드리지 않았습니다.
- **실패한 작업:** 없음 (smoke 수정 1회 재실행 제외)
