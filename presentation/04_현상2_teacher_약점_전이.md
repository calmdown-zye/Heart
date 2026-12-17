# 4. 현상 ②: teacher의 약점이 학생에게 그대로 넘어간다

출처: `results/33_G4_exploit.md`, `results/42_H2_moon_defense.md`, `results/43_H3_teacher.md`, `results/39_G_summary.md`

## 발견 (12/7, G4)
- 12/7 기준 R이 가장 좋던 f1_t10k(10k teacher)를 exploiter로 공격했습니다. exploiter는 대상을 세 좌석에 argmax로 고정하고 3,000 update 학습한 정책입니다.
- **f1_t10k_s8은 deal당 +4.59 [+4.45, +4.73] 손해를 봤습니다.** 벌점이 7.32에서 11.88로 늘었습니다.
- exploiter는 '문 슈팅(shoot the moon)'을 배웠습니다. moon 성공률이 0.019에서 0.273으로 올랐습니다.
- 같은 조건에서 w=0.4 계열과 3k teacher 학생(e5_add1, f1_sched)은 |ΔT| ≤ 0.13이었습니다.
- **원인:** rule-hard만 상대로 10k update 학습한 rule 전문가가 moon 방어를 잃었고, distillation이 그 약점을 학생에게 물려줬습니다.
  - rule-hard는 moon을 노리지 않습니다. 그래서 오래 학습할수록 "moon을 막을 필요가 없는" 정책이 됩니다.
- 이 약점은 R과 mock_lb에는 보이지 않습니다. 평가 상대 중 moon을 노리는 정책이 없기 때문입니다.

## 시도 1: 학생의 학습 상대에 exploiter를 섞는다 (H2) — 실패
- 학생 학습 상대에 exploiter나 다른 팀 entry를 섞었습니다.
- 선별 시드 0–2에서는 ΔT가 +0.72에서 +0.09 ~ +0.41로 줄어 보였습니다.
- 확인 시드 5–9에서는 승격한 두 변형이 모두 다시 **ΔT +1.7**이었습니다.
- 해석: 학생 쪽에서 막아도 teacher가 계속 약점 쪽으로 당깁니다.

## 시도 2: teacher의 학습 상대를 바꾼다 (H3) — 성공
| rule 전문가 | 학습 상대 |
|---|---|
| hard (기존) | rule-hard만 |
| **mix3** | rule bot easy, medium, hard를 같은 비율로 |

- **mix3 전문가를 쓴 학생은 선별 18개 run과 확인 5개 run이 모두 ΔT ≤ +0.02였습니다.**
  - mix3×spx 확인(시드 5–9): ΔT −0.071 [−0.155, +0.014]
  - hard 전문가를 쓴 학생은 시드에 따라 최대 +4.5까지 착취됐습니다.
- 해석: rule-easy·medium이 섞이면 극단적으로 rule-hard에만 맞춘 정책으로 가지 않습니다.
- **대가:** rule-hard 상대 실력이 떨어졌습니다.
  - mix3 전문가의 Ĵ_D1은 4.54로, hard 전문가의 4.26보다 나쁩니다.
  - 학생 R_G도 +0.107* 나빠졌습니다.
- **그런데 mock_lb는 가장 좋았습니다.** mix3×spx는 5.698로 현재 제출본 대비 −0.082 [−0.102, −0.063]*입니다.
  - R_G와 mock_lb의 순위가 처음 갈린 사례입니다. 이 시점부터 리더보드와 같은 구조인 mock_lb를 주 지표로 삼았습니다.

## 리그 전문가 쪽 (spx)
- spx는 self-play 90%에 exploiter X0 10%를 섞어 10k update 학습한 리그 전문가입니다.
- X0는 같은 시드의 f1_t10k를 겨냥해 학습한 우리 exploiter입니다(다른 팀 모델 아님).
- 리그 전문가의 Ĵ는 거의 그대로였습니다. hard 전문가와 짝지으면 착취가 줄었지만(+2.708 → +0.245) 0.1 기준은 넘었습니다.

## 발표 메시지
"distillation은 teacher의 강점과 함께 약점도 옮긴다. 약점은 학생이 아니라 teacher에서 고쳐야 했고, rule 전문가를 다양한 rule bot과 학습시키는 것으로 고쳐졌다."
