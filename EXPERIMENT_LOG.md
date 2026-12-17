# EXPERIMENT_LOG — 중간발표 이후 실험 (2026-12-02 ~)

시간순 기록. 잡 ID, 설정, 상태, 결과 경로.

## 2026-12-02 0단계: 상황 파악

### 경로 (지시문과 다른 점)
- 지시문의 작업 폴더 `/home1/zye614/evo-nego` 는 다른 프로젝트(협상 LLM). HEART 저장소는 `/home1/zye614/HEART`.
  → 사용자 확인 후 모든 작업을 `/home1/zye614/HEART` 에서 진행 (이 로그, `results/11_*` 도 여기).
- 이전 정리본 `results/01_setup.md ~ 10_*.md` 는 홈 디렉터리 어디에도 없음 (사용자: 다른 경로에 있음).
  → 중간발표 수치(R = 0.46/0.59/0.12/0.22/0.37)는 재현 근거 파일이 없으므로, **기준선 R 을 이번 평가 프로토콜로 처음부터 다시 계산**한다.
- `make_figs.py` 없음 → `my_project/report_figures.py` 의 스타일(Paperlogy 폰트) 사용.
- 정책 공유 정확한 날짜는 저장소 문서에 없음 (`docs/leaderboard.md` "Updated 2026-10-30" 만). 공지 확인 필요.

### auto_srun.sh 요약
- sbatch 대기열이 아니라 `salloc --immediate` 로 "지금 바로" 비는 GPU 만 잡음 (선호 gpu3→gpu4→gpu5→gpu2→gpu6→gpu1).
- 1개 = GPU 1, CPU 8, MEM 64G, 시간 8h~2일 (잡히는 최대). 못 잡으면 대기열에 남지 않고 포기 (`--wait N` 재시도).
- `-n N` 으로 확보 → `srun --jobid=J --overlap <cmd>` 로 실행, 끝나면 `scancel`. 로그 위치는 자체 지정 없음.
- 인당 최대 10개 (사용자 확인). 기본 최대 2일.
- 운영 방식: `dec/launch.sh N SLOTS` = auto_srun.sh -n N 으로 확보 + 각 할당에 `dec/worker.sh` 를 nohup srun 으로 붙임.
  worker 는 `dec/queue/pending/*.sh` 를 하나씩 가져가 실행 (`logs/dec/<name>.log`), 대기열이 비고 일정 시간 지나면 종료 + scancel.
  이벤트 기록: `dec/queue/events.log`.

### 실제 코드와 요약의 대응 (파일 기준)
| 요약 표기 | sweep 이름 | 인자 |
|---|---|---|
| 고정 상대 | ppo_cont | train_ppo.py, 상대 rule-hard ×3 |
| w=0 | marl_rule100 | p = (0, 0, 1) |
| w=0.2 | marl_rule80 | (0.1, 0.1, 0.8) |
| w=0.4 | marl_ruleheavy | (0.2, 0.2, 0.6) |
| w=0.7 | marl (기본값) | (0.4, 0.3, 0.3) |
| w=1 | marl_selfplay | (1, 0, 0) |
- 공통: `--init-actor runs/abs_deal_s0/params_final.pkl --num-envs 512 --rollout-len 128 --updates 3000 --save-every 500`,
  rule 비율 0.2:0.3:0.5, pool 8, snapshot 50 update 마다, central critic, belief 0.1, ent 0.01→0.002, lr 3e-4→3e-5.
- 다른 점: 요약은 "학습 데이터는 π_θ 좌석만" — 코드도 동일 (learner mask). w=0.7 은 sweep 이름이 `marl`.
- D_2 중간발표 리그(`runs/h2h_round2`)는 **학습 시드별** 7개 리그(seed 0/1/2 각각), match 32, 평가 seed 777.
- 학습 시간 (기존 로그): MARL 3000 update ≈ 22분 (n013), ppo_cont ≈ 80분.

### 기존 체크포인트
- `runs/sweep/<설정>_s{0,1,2}` : ppo_cont, ppo_mix, marl, marl_ruleheavy, marl_rule100, marl_rule80, marl_selfplay,
  marl_localV, marl_nobelief, marl_rel — 전부 params_000500 ~ 003000 + params_final 완료.
- `runs/sweep_long/{marl_s0, marl_ruleheavy_s0}`, `runs/sweep_scratch/*` (참고용).
- E0 에 필요한 추가: ppo_cont, marl_rule100, marl_ruleheavy, marl_selfplay 의 시드 3, 4 (8 run).

## 2026-12-02 구현 (기존 기본값 불변)
- `my_project/train_marl.py` (원본 백업 `my_project/_orig/`):
  - `--opp-sampler pfsp --pfsp-self {0,0.2} --pfsp-beta 0.99 --pfsp-pmin 0.05` (E1). 후보 = pool 슬롯 8 + rule 3종.
    x_k: 학습자 좌석 vs 후보 k 좌석의 deal 승패(같으면 0.5)를 update 단위로 모아 EMA. 새 snapshot 으로 슬롯이 바뀌면 x=0.5.
    p(k) = p_min + (1 − K_valid·p_min)·(1−x_k)²/Σ  (유효 후보만). 로그 `pfsp.csv` (x_k, p_k, 표본 수, rule 비율).
    변형 (a) pfsp-self 0: anchor 좌석만 학습자, 나머지 세 좌석 PFSP. (b) 0.2: 각 좌석 0.2 확률로 학습자, 아니면 PFSP.
  - `--kl-ref {uniform,ckpt} --kl-coef α [--kl-ref-ckpt]` (E2). KL 은 합법 행동 위 정확 계산 (`exact_kl`), 학습자 결정만.
  - `--opd {only,add} --opd-coef λ --teacher-rule --teacher-league` (E5). c1 = 그 결정 좌석 기준 상대 3명 중 rule 수/3.
    only: PG 손실 제거(가치·엔트로피·belief 항은 유지), add: PPO + λ·OPD. teacher 는 확률분포 그대로(greedy 아님).
  - `--adv group --group-size G [--group-std]` (E3). 설계:
    * N env 를 G 개씩 묶음, 그룹은 같은 core key 로 reset → 손패·패스 방향·좌석 구성 동일, 행동 key 만 다름.
      core 의 다음 deal 은 `state.rng_key` 로만 섞이므로 이후 deal 도 그룹 안에서 동일.
    * deal 길이가 고정(패스 4 + 카드 52, hold 52)이라 그룹은 deal 경계에서 같이 움직임.
    * deal 단위 horizon: rollout 남은 step < 56 이면 새 deal 을 시작하지 않고 idle (잘린 deal 없음, 유효 step 비율 로그 `valid_frac`).
    * 그룹 중 하나라도 match 가 끝나면 그룹 전체를 새 match 로 reset (match 가 일부 일찍 잘림 — 관측의 점수 분포가 약간 달라짐).
    * adv = −(d − 그룹 같은 좌석 평균)/26 (Dr. GRPO) 또는 /(std+1e-6) (GRPO). deal 의 모든 결정에 공통.
      그 뒤 PPO 손실의 기존 batch 정규화는 그대로 둠(바꾸는 요인을 baseline 출처 하나로 제한). critic 은 학습되지만 사용 안 함.
    * silent_frac = 학습자 결정 중 그룹 std=0 인 비율.
  - `--clip-high 0.28` (DAPO), `--pg-loss cispo` (E4). clip_frac = 실제로 gradient 가 잘리는 (ratio, adv) 비율.
  - 공통 진단 추가 로그: clip_frac, moon_succ/moon_att(학습자 좌석 deal 당; 시도 = 성공 또는 아무도 성공 못 했고 raw 벌점 ≥ 20),
    rule_opp_frac, kl_*, silent/valid. `--resume`: save-every 마다 `state.pkl`(전체 params·opt·pool·key·x_k) 저장 후 이어서 학습.
- `my_project/eval_dec.py`: D_1 (hard×3, 2048, seed 12345) + D_2 (아래) 를 run 폴더 `eval_dec.json` 에 캐시.

### 평가 프로토콜 (결과 보기 전에 고정)
- D_2 의 Π_eval = 중간발표 7개, **학습 시드 0 체크포인트로 고정**: ppo_cont_s0, ppo_mix_s0, marl_s0, marl_ruleheavy_s0,
  marl_rule100_s0, marl_selfplay_s0, rule-hard. (중간발표는 시드별 리그였지만 시드 3·4 에는 marl, ppo_mix 가 없고,
  지시대로 Π_eval 을 하나로 고정하기 위해 seed 0 을 선택.)
- 평가 대상 1명 + Π_eval 중 3명(35 조합) × 원형 배치 6 × 회전 4 × match 32 = 26,880 match, 평가 seed 777, 모든 대상이 같은 deal.
- 알려진 한계: seed 0 의 ppo_cont/marl_rule100/marl_ruleheavy/marl_selfplay 를 평가할 때 Π_eval 안에 자기 자신의 복사본이 들어감
  (35 조합 중 15). 이 네 run 만 해당. 보고서에 명시하고, seed 0 을 뺀 민감도 분석을 함께 보고.
- Ĵ_D^best = 이번에 평가한 3,000-update 설정 전체(rule-hard, 10k 최종 후보 제외) 중 **시드 평균 Ĵ_D 의 최솟값**.
  R_s(설정) = max_D [Ĵ_D(설정, 시드 s) − Ĵ_D^best]. 주 판정: 같은 시드 s 끼리 ΔR_s = R_s(설정) − R_s(w=0.4), n=5, 95% t 구간.

## 2026-12-02 20:08–20:17 smoke run (job 1109866, gpu1 n009 RTX 3090) — `dec/smoke_all.sh`, 출력 `runs_smoke_dec/`
- 모든 새 옵션 (e1a, e1b, e2u, e2c, e5 only/add, e3 grpo G4 / dr G8, e4 dapo/cispo) 3 update 오류 없이 완료, 체크포인트·log.csv·pfsp.csv 생성.
- `--resume`: state.pkl(update 2) 에서 이어서 5 update 까지 완료 확인.
- 기본 경로 동등성: 원본(_orig) vs 수정본, 같은 seed 에서 update 1 rollout 벌점 동일(6.6308), 손실값은 ~1e-4 상대오차
  (그래프 변경에 따른 XLA 연산 순서 차이) → update 2 부터 샘플링이 갈라짐. 의미상 동일한 기본 경로로 판단.
- E3 lockstep 검사(`dec/smoke_group.py`): 그룹 안 초기 손패·deal 종료 step·다음 deal 손패 모두 동일. deal 길이 56(패스)/52(hold) 확인.
  rollout 128 에서 유효 step 비율 ≈ 0.86, silent group ≈ 0.15–0.24 (무작위 초기 네트워크 아님, abs_deal 시작점).
- 평가 1 대상(D_1 2048 + D_2 26,880 match): 53 초.
- 실측 학습 속도: MARL 3000 update ≈ 16 분 (3090, GPU 사용률 100%).

### 계산 계획 (GPU 시간 추정, 1 run = 학습 + 평가)
| 실험 | run 수 | run 당 | 합계 |
|---|---|---|---|
| E0 (marl 3설정 × 시드 3,4 + ppo_cont 시드 3,4) | 6 + 2 | 17분 / ~60분 | 3.7h |
| 기준선 평가 (6설정 × 시드 0–2) | 18 평가 | 1분 | 0.3h |
| E1 (a, b) × 5 시드 | 10 | 17분 | 2.8h |
| E2(i) α ∈ {0.01,0.03,0.1} × 5 시드 | 15 | 18분 | 4.5h |
| E5 (only, add 0.1, add 1) × 3 시드 | 9 | ~22분 | 3.3h |
| E2(ii) α × 3 시드 | 9 | ~20분 | 3.0h |
| E3 (G4/G8 × GRPO/Dr) × 3 시드 | 12 | 17분 | 3.4h |
| E4 (DAPO, CISPO) × 3 시드 | 6 | 17분 | 1.7h |
| 탐색 4개 실험 최선 변형 시드 3,4 추가 | 8 | ~19분 | 2.5h |
| E2 스냅샷 순환 검사 | ~25 | ~1분 | 0.4h |
| 최종 후보 10,000 update | 1 | ~55분 | 1h |
| 합계 | | | **≈ 27 GPU-h** |
- 제출 순서 = 파일 이름 우선순위: E0(10) → 기준선 평가(15) → E1(20) → E2(i)(30) → E5(40) → E2(ii)(50) → E3(60) → E4(70).
- 20:18 클러스터 혼잡으로 추가 GPU 즉시 확보 실패 → `dec/grab_loop.sh 9` 가 5분마다 `--short`(6–12h) 로 1개씩 확보 시도 (최대 9 + 기존 PD 1 = 10).
- 비교 집합 (Ĵ^best 계산): ppo_cont, w=0, 0.2, 0.4, 0.7, 1 + 이번 새 설정 전부. ppo_mix·localV·nobelief·rel 은 중간발표 R 비교에 없었으므로 제외.

## 2026-12-02 21:42 E0 완료
| 잡 | 할당 | 작업 | 상태 |
|---|---|---|---|
| 1109866 (gpu1 n009) | 20:08– | smoke, rule100_s3/s4, selfplay_s3/s4, ppo_cont_s3 … | done |
| 1109930 (gpu6 n037) | 20:32– | ruleheavy_s3/s4, evalbase, ppo_cont_s4 … | done |
| 1109989 (gpu6 n029), 1110090 (gpu1 n002) | 21:0x– | grab_loop 로 추가 확보 → E1 진행 중 | running |
- 결과: `runs/sweep/{ppo_cont,marl_rule100,marl_ruleheavy,marl_selfplay}_s{3,4}` + 기준선 18개 `eval_dec.json`. 실패 0.
- 새 프로토콜 기준선 R (현재 비교 집합 = 기준선만): w=0.4 0.141 (최선), w=0.2 0.232 (n=3), w=0.7 0.333, w=1 0.359,
  고정 상대 0.433, w=0 0.548. 중간발표(0.12/–/0.22/0.37/0.46/0.59)와 순서 일치, 단 w=0.7 이 0.22 → 0.33 으로 커짐
  (Π_eval 을 시드별 리그에서 seed-0 고정 집합으로 바꾼 영향으로 추정). 시드 0 제외 민감도에서도 결론 동일.
- D_1 최선 = 고정 상대 4.440, D_2 최선 = w=1 6.271. w 를 키우면 D_2 개선·D_1 악화 (see-saw) 재현.

## 2026-12-02 22:28 E1 (Approach 1, PFSP) 완료 — runs/dec/e1{a,b}_s{0-4}, 잡 1109866/1109930/1109989/1110090, 실패 0
- ΔR vs w=0.4 (n=5): e1a +0.199 [+0.132, +0.266], e1b +0.138 [+0.088, +0.188] → **개선 확인 안 됨** (오히려 악화).
  ΔĴ_D1: e1a +0.232*, e1b +0.171* (악화) / ΔĴ_D2: e1a +0.047, e1b −0.039 (유의하지 않음).
- 진단: x_k(학습 정책이 후보보다 벌점 낮을 확률) 최종값 — snapshot ≈ 0.50 (현재 정책과 거의 같음), rule easy/med/hard ≈ 0.60/0.60/0.60.
  (1−x)² 차이가 작아(0.25 vs 0.16) p(k) 가 거의 균등 (snapshot 0.095, rule 0.079 씩) → 후보 수가 snapshot 8 : rule 3 이라
  학습 상대 중 rule bot 비율이 0.75 (w=0.4) → 0.23–0.26 으로 떨어짐 (update 500 이후 일정).
  즉 PFSP 가 "어려운 상대 집중"이 아니라 사실상 w 를 크게 키운 효과 → w=0.7 과 비슷한 위치 (D_1 악화).
- rule-hard 상대 deal 승률 x≈0.60 이 easy/medium 과 거의 같음: deal 단위 승패는 rule tier 를 잘 구분하지 못하는 신호.

## 2026-12-02 23:29 E2(i) (KL→균등, α ∈ {0.01,0.03,0.1}) 완료 — runs/dec/e2u_a*_s{0-4}, 실패 0. GPU 6개 (1110254 gpu6 n019, 1110267 gpu2 n057 추가)
- ΔR vs w=0.4 (n=5): α=0.01 +0.005 [−0.077, +0.088], α=0.03 +0.025 [−0.036, +0.086], α=0.1 +0.124 [+0.022, +0.226]*
  → 세 α 모두 **개선 확인 안 됨** (α=0.1 은 유의하게 악화: D_1 +0.137*, D_2 +0.106).
- 진단 (seed 0, 마지막 100 update 평균): 엔트로피 0.42 (w=0.4) → 0.49 / 0.64 / 0.95, KL(π||균등) 0.91 / 0.75 / 0.40.
  KL→균등 = log|A| − H(π) 이므로 엔트로피 보너스를 α 만큼 키운 것과 같음 → greedy 평가에서는 이득 없이 학습만 흐려짐.
- 스냅샷 순환 검사 enqueue: 35_cycle_e2u (w=0.4 와 e2u 전부, 스냅샷 6개 리그, 조합당 16 match).

## 2026-12-03 00:3x E5 (MOPD) 3 시드 완료 + E2 순환 검사 완료
- E5 (n=3, 탐색): e5_add1 ΔR −0.174 [−0.284, −0.065]*, ΔĴ_D1 −0.159*, ΔĴ_D2 −0.230* / e5_add0.1 ΔR −0.148 [−0.321, +0.024] /
  e5_only ΔR −0.148 [−0.198, −0.098]*. 학생이 두 teacher 를 각자의 분야에서 앞섬: Ĵ_D1 4.38 (T1 고정상대 4.44), Ĵ_D2 6.18 (T2 w=1 6.27).
  → 최선 변형 e5_add1 을 시드 3,4 로 확장 enqueue (45_e5_add1_s3/s4; teacher = 같은 시드의 ppo_cont / marl_selfplay).
- 순환 검사 (스냅샷 500…3000 6개, 삼각형 20개 중 순환 수): w=0.4 = 1,1,0,0,1 / e2u α=0.01 = 0,0,0,0,1 / 0.03 = 0×5 / 0.1 = 0×5.
  나중 스냅샷이 앞선 스냅샷을 이기는 쌍 11–15/15, W[3000 vs 500] = 0.52–0.60 → 학습이 거의 추이적(transitive);
  균등 KL 정규화가 줄일 순환이 애초에 거의 없음. (결과: <run>/cycle.json)
- 참고: Ĵ^best 가 새 설정(E5, E2(ii))으로 바뀌어 모든 R 이 함께 이동(현재 best_D1 4.315, best_D2 6.172). 최종 판정은 전체 집합으로 다시 계산.

## 2026-12-03 01:3x E2(ii), E3, E4 3 시드 완료 (e4_cispo s1,s2 진행 중) → 최선 변형 확장
| 실험 | 변형별 R (3시드 평균, 현재 집합) | 선택 (시드 3,4 확장) |
|---|---|---|
| E2(ii) KL→전문가(ppo_cont) | α=0.03 0.196, 0.01 0.211, 0.1 0.227 (w=0.4 0.250) | e2c_a0.03 |
| E3 그룹 baseline | g8_dr 0.447, g4_dr 0.454, g8_grpo 0.505, g4_grpo 0.600 | e3_g8_dr |
| E4 clip 변형 | dapo 0.273, cispo 0.838 (시드 0 만) | e4_dapo (cispo s1,s2 끝나면 선택 재확인) |
- E2(ii) 는 D_1 을 유의하게 개선(ΔĴ_D1 −0.06 ~ −0.23*), D_2 는 변화 없음.
- E3 는 모든 변형이 D_1·D_2 모두 유의하게 악화.
- 보조 실험 (E2(ii) 목적 "w 를 키워도 rule bot 상대 실력 유지?"; 기본 상대 w=0.4 규칙의 예외로 명시):
  e2c_a0.03 를 w=0.7, w=1 상대로 시드 0–2 (47_e2c_a0.03_w*). 비교 대상 = 같은 w 의 기준선 (marl, marl_selfplay).
- 85_cycle_e2c: e2c 전 run 의 스냅샷 순환 검사 (마지막에 실행).

## 2026-12-03 01:3x 이후 (12/3 세션 복구 전에 기록되지 못한 부분)
- 01:3x–02:25: 확장(45_*), 보조(47_*), 85_cycle_e2c 모두 완료. 02:25:39–03:54:20 최종 후보 05_final_e5_add1_10k_s0 (job 1109930, n037) 완료 + 평가(3k/5k/7.5k/10k).
- 워커가 대기열이 빈 뒤 30분 idle 로 종료하며 각자 할당을 scancel: 1109866 02:21:53, 1110254 02:44:23, 1110090 02:48:29,
  1109989 02:50:32, 1110267 02:54:43, 1109930 04:24:22 (sacct End 와 worker 로그 "idle → 종료" 시각 일치).

## 2026-12-03 11:48 12/3 세션 복구
### 상태 점검 (GPU 미사용)
- 보고된 원인("ssh 끊김 → 모드 1 HUP trap 으로 6개 잡 취소")은 파일과 맞지 않음: 6개 잡의 종료 시각이 각 워커의 idle 종료(설계된 scancel) 시각과 같고,
  `dec/launch.sh` 는 처음부터 모드 2 (`auto_srun.sh -n`) + `setsid nohup srun --jobid --overlap` 를 썼다. sacct 의 CANCELLED 는 이 정상 반납 때문.
- 대기열: done 88 / running 0 / pending 0 / failed 0. 로그 기준 "남은 작업"(e5_add1 s3·4, e2c_a0.03 s3·4, e3_g8_dr s3·4, e4_dapo s3·4,
  e4_cispo s1·2, 47_* 6개, 85_cycle_e2c, 10k 최종)은 **모두 완료** 상태였다.
- run 별 점검 (`runs/sweep` 기준선 6설정 + `runs/dec` 전부, 101 run): 전부 params_final.pkl 있음, eval_dec.json 정상(D_2 key 32개), 끊긴 run·평가 없음 → 재실행 0.
  E2 대상 run 은 cycle.json 있음.
### 잡 제출 방식
- 앞으로도 모드 2 만 사용. 추가: `dec/launch_once.sh <script> <log>` (1개 확보 → setsid nohup srun --overlap → 끝나면 scancel).
- 분리 smoke: job 1111447 (gpu6 n036) 을 launch_once 로 띄운 뒤 실행 셸이 끝난 상태에서 squeue 로 R 확인, 작업 종료 직후 scancel 로 반납 (Elapsed 14:07). rt_hold 1093869 는 그대로.
- 이 잡에서 남은 GPU 작업 수행: E3 구현 점검(`dec/e3_check.py`), 최종 후보 export + 규격 검사 (`dec/final_job.sh`, 로그 `logs/dec/final_job.log`).
### 추가 확인
- 누설: Π_eval 에 시드 0 의 ppo_cont, marl_selfplay 가 있음 → E5 teacher 와 E2(ii) π_ref 의 시드 0 이 누설. 시드 0 제외 재계산 `results/dec_leak.md`:
  e5_add1 ΔR −0.213 [−0.265, −0.161]* (n=4, 결론 동일), e2c_a0.03 ΔR −0.065 [−0.149, +0.020] (n=4, 유의성 사라짐; D_1 개선 −0.185* 은 유지).
- E3: 손패·패스 방향·좌석 구성 불일치 0 (G=4 2,560 / G=8 1,280 그룹), match 점수는 84% 에서 다름. silent 0.21 / 0.13, adv 평균 0, GAE adv 와 상관 +0.57 / +0.63
  → 구현 문제 아님, 방법(deal 단위 공통 신용 + 표본 baseline 분산 + 유효 데이터 감소) 탓으로 판단.
- E4 CISPO: 세 시드 모두 첫 100 update 에 approx_kl 0.20–0.57 (PPO 0.003), D_1 4.8 → 6.0–6.3, 이후 엔트로피 0.07 로 붕괴 → 학습 발산. clip 비율 초반 8–10%.
### 분석 버그 정정
- `my_project/analyze_dec.py` 의 `glob(f"{sweep}_s*")` 가 w=0.7(`marl_s*`)에 `marl_selfplay_s*` 를 섞어 w=0.7 행이 n=5 로 잘못 계산됨 → `_s[0-9]` 로 수정.
  정정된 w=0.7: n=3, Ĵ_D1 4.658, Ĵ_D2 6.341. 기준선만 집합의 R: w=0.4 0.141, w=0.2 0.232, w=0.7 0.218, w=1 0.359, 고정 0.433, w=0 0.548.
  (12/2 21:42 항목의 w=0.7 값 0.333 은 이 버그 때문이며 무효.) 다른 설정은 영향 없음. 10k 최종 후보는 비교 집합에서 제외하도록 수정.
### 최종 판정 (확정, Ĵ_D1^best 4.310, Ĵ_D2^best 6.133)
- 주 판정: E1 (a) ΔR +0.192*, (b) +0.132* / E2(i) α=0.01 +0.001, 0.03 +0.022, 0.1 +0.122* → 모두 "개선 확인 안 됨".
- 탐색: E5 e5_add1 −0.205* (최선), E2(ii) α=0.03 −0.066*, E4 DAPO 0.000, E3 g8_dr +0.197*, E4 CISPO +0.608*.
- 최종 후보 e5_add1, 10k: Ĵ_D1 4.369, Ĵ_D2 6.162 (3k 대비 −0.043 / −0.022). 제출 파일 `entries/final_stage/calmdown-zye/` (validate PASS). commit/push/PR 안 함.
- 문서: results/11_E0_baseline ~ 18_final_candidate, 19_summary, dec_table/dec_diag/dec_leak, fig_dec_scatter.png.

## 2026-12-03 12:45 F 실험 (12/7 09:00 마감) — 계획과 사전 고정 기준
### 결과 보기 전 고정
- 선별: 변형마다 3,000 update, 시드 0–2. 비교 = w=0.4 (marl_ruleheavy) 와 e5_add1, 같은 D_1/D_2/Π_eval, Ĵ^best 는 비교 집합(3k 설정) 시드 평균 최솟값.
- 승격: 실험군마다 선별 R(시드 0–2 평균) 상위 1–2개 → 시드 3–4 + 새 시드 5–9. **최종 결론 = 시드 5–9 만** (선별 시드 미사용).
  시드 5–9 의 teacher/π_ref(ppo_cont, marl_selfplay 등)는 같은 시드로 새로 학습 → Π_eval(시드 0)과 겹치지 않음.
- 계산량: 총 update = 학생 + teacher/π_ref 학습 (공통 출발점 abs_deal 1,000 은 모두 같으므로 제외).
  e5_add1 = 3,000 + ppo_cont 3,000 + marl_selfplay 3,000 = 9,000 → 같은 계산량 기준선 w04_9k (w=0.4, 9,000 update, 시드 0–9).
- hold-out (`my_project/holdout_eval.py`, 평가 seed 2026): H1 easy×3, H2 medium×3, H3 easy·medium·hard, H4 Π_hold(시드 1–4 의
  ppo_cont_s1, ppo_mix_s2, marl_s3, marl_ruleheavy_s4, marl_rule100_s1, marl_selfplay_s2) 중 3명, H5 hyunwoo-jung + 현재 제출본 + rule-hard.
  hold-out 평균 = H1–H5 단순 평균. h2h = 대상 + 현재 제출본 + rule-hard ×2, 원형 배치·회전 전부, 64 key × 24 = 1,536 match, Δ 의 key 클러스터 t 구간.
- 제출 추천 규칙(변경 금지): 시드 5–9 에서 R 최소 ∧ hold-out 평균 ≤ w04_9k (시드 5–9 평균) ∧ h2h Δ 구간 하한 ≤ 0. 못 넘으면 다음 순위로.
### 구현 (기본값 = 기존 동작, smoke 후 사용)
- train_marl: `--opd-weight {table,half,maxprob} --opd-dir {reverse,forward} --opd-coef-final --teacher-easy/medium/third`,
  `--kl-ref {mix,ema,snap} --kl-ref-ckpt2 --kl-ema --kl-snap-every --kl-coef-final --kl-coef-pass --kl-in-reward`,
  `--belief-input {stopgrad,grad} --belief-pretrain N --seq --init-state`. 로그에 belief_acc_qs(Q♠ 위치 정확도) 추가.
- hearts_net: params 에 `bfuse`(belief 확률 156 → 128 잔차), `seq`(트릭 기록 52 토큰, 1층 2-head d=32 Transformer, 평균 풀링 → 128 잔차) 키가 있을 때만 사용.
- 제출 제약 확인 (heart/contest.py): 8 MiB, 5,000,000 flops/decision, cpu+현재 플랫폼 export. → 사전학습 LLM 은 크기·연산량 상한 밖이라 사용하지 않음.
- 대기열: `# DEPS:` 파일이 모두 생긴 작업만 시작 (`dec/pick.sh`). 새 코드 학습은 smoke(`runs/smoke2/OK`) 통과 후 시작.
### 제출한 작업 (12:30–12:45)
- F0: teacher ppo_cont/marl_selfplay/marl_ruleheavy 시드 5–9, w04_9k 시드 0–9, e5_add1·e2c_a0.03 시드 5–9.
- F1 teacher: ppo_easy, ppo_medium (3k), ppo_cont10k, selfplay10k (시드 0–2).
- 선별: F1 13 변형, F2 12 변형, F3 6 변형, F4 1 변형 (각 시드 0–2).
### 13:40 smoke 결과 + hold-out 설정 정정 (hold-out 결과 보기 전)
- smoke (`runs/smoke2`, 4 update): 새 옵션 16종 모두 학습·저장·eval_dec 정상. kl_ref/kl_t1/kl_t2/opd_loss/belief_acc_qs 기록 확인.
- export: F4 seq+belief 879 KB, 2,268,676 flops/decision (상한 5M 안), F3 belief 입력 970,699 flops. export_entry 가 numpy 파라미터를
  tracer 로 인덱싱하던 문제 수정(`jnp.asarray` 변환). bin 과 pkl 의 같은 관측 logit 최대 차이 1.5e-2 (GPU 행렬곱 정밀도로 추정, 기본 구조와 비교 예정).
- Π_hold 의 `marl_s3` 는 존재하지 않음(w=0.7 은 시드 0–2 만) → Π_hold = ppo_cont_s1, ppo_mix_s2, marl_s1, marl_ruleheavy_s4, marl_rule100_s1, marl_selfplay_s3.
- hold-out 평가기 재작성: 대상 params 를 인자로 받아 재컴파일 없음, 대상은 pkl(forward)로 평가. h2h = 서로 다른 원형 배치 3 × 회전 4 × 128 key = 1,536 match.
- h2h 판정(설정 단위): 시드 5–9 각각의 Δ(대상 − 현재 제출본)의 시드 수준 95% t 구간 하한 ≤ 0 이면 "유의하게 나쁘지 않음".

## 2026-12-03 18:45 F0 확인 결과 (새 시드 5–9) + F1 선별 진행
- e5_add1 (n=5, 시드 5–9): R 0.027, ΔR vs w=0.4 −0.221 [−0.260, −0.181]*, vs w04_9k −0.130 [−0.173, −0.086]* → 새 시드에서 재현.
- e2c_a0.03: ΔR vs w=0.4 −0.072 [−0.120, −0.024]*, vs w04_9k +0.019 [−0.031, +0.069] (같은 계산량 기준선과 차이 없음).
- w04_9k: ΔR vs w=0.4 −0.091*. (Ĵ^best 시드 5–9: 4.369 / 6.152)
- F1 선별 중간: f1_t10k (teacher 10k) 시드 0 R 0.000, f1_sched R 0.145, gen2 0.159, types 0.162, add0.3 0.162 ... maxprob 0.227.
- f1_t10k 승격 가능성에 대비해 10k teacher 시드 3–9 를 미리 학습 (우선순위 14). 승격되지 않으면 이 계산은 사용하지 않음.

## 2026-12-03 18:55 F1 선별 완료 → 승격
- 결과 `results/21_F1_distill.md`. f1_t10k R 0.004 (ΔR vs e5_add1 −0.156 [−0.218, −0.095]*), f1_sched 0.137 (−0.024, n.s.), 나머지 ±0.03 안 또는 악화
  (maxprob +0.066*, only3 +0.020*). 10k teacher 자체: ppo_cont10k D_1 4.308, selfplay10k D_2 6.162 → 학생 4.277 / 6.017.
- 승격: f1_t10k, f1_sched → 시드 3–9 학습 (우선순위 15), 시드 5–9 hold-out (60).

## 2026-12-03 21:55 잡 시간 제한으로 작업 중단 → 복구
- `--short` 로 잡은 9개 잡이 모두 8시간 제한(TIMEOUT)으로 20:37–21:36 에 종료. 진행 중이던 18개 작업(10k teacher, F1 승격, F2·F3 일부)이 중간에 끊김.
- 조치: running → pending 으로 되돌림. train_marl 은 `--resume` (500 update 마다 state.pkl) 으로 이어서 학습, train_ppo(ppo_cont10k)는 resume 이 없어 처음부터.
- 재발 방지: worker 가 작업을 고를 때 잡의 남은 시간(squeue %L)과 작업 예상 시간(남은 update/3000×60분 + 10분)을 비교해 들어가는 작업만 받음
  (`dec/pick.sh`), 남은 시간 25분 미만이면 새 작업을 받지 않음.
- 21:40 이후 클러스터가 붐벼 새 GPU 확보 실패 중 (grab_loop 2분 간격 재시도).

## 2026-12-04 06:40 GPU 재확보 + resume 버그 수정
- 12/3 21:40 – 12/4 06:39 동안 GPU 0개 (GPU 파티션 대기 잡 300여 개, `--immediate` 확보 실패). 06:39 에 3개 확보.
- 재개한 작업이 `pool.at` 에서 실패: state.pkl 에서 읽은 params/opt_state/pool 이 numpy 배열 → `jnp.asarray` 로 변환하도록 수정.
  (이전 복구에서는 resume 경로를 실제로 타지 않아 드러나지 않았음.) 실패한 작업은 다시 pending 으로.
- hold-out 평가(짧음)를 대기열 맨 앞(09_)으로 옮김 — 추천에 필요한 것부터.

## 2026-12-04 08:30 F0 hold-out + F2 선별 완료 → 승격
- F0 hold-out (시드 5–9): hold-out 평균 e5_add1 5.167 < e2c 5.219 < w04_9k 5.236 < w=0.4 5.322. h2h vs 현재 제출본: e5_add1 −0.243*, w=0.4 +0.042 (n.s.).
  문서 `results/20_F0_confirm.md`.
- F2 선별 (`results/22_F2_kl.md`): e2c_a0.03_w1 R 0.149 (vs e5_add1 −0.012 n.s.), f2_mix 0.224, w0.7 0.245, dec 0.246, ema 0.298, snap 0.311 …
  KL-in-reward 0.413/0.473, w=0.2 0.455. 승격: e2c_a0.03_w1, f2_mix → 시드 3–9 (16_), hold-out (09_).

## 2026-12-04 10:25 F3 선별 (5/6 변형 완료, f3_pre 시드 2 진행 중) → 승격
- R (시드 0–2): f3_b0 0.361, b0.3 0.389, in_sg 0.406, in_g 0.416, pre 0.423 (n=2), b1 0.478 (+0.088*). w=0.4 (= belief 0.1) 대비 유의한 개선 없음.
- belief 정확도(마지막 100 update): b0.3 0.456 / Q♠ 0.596, b1 0.483 / 0.641, 입력 사용(sg/g) 0.456/0.450 — 정확도가 높을수록 R 이 나빠지는 경향.
- 승격: f3_b0 → 시드 3–9 (17_). F4 결합 변형 = seq + "belief 를 쓰는 F3 변형 중 R 최선" f3_b0.3 → f4_seq_bel 시드 0–2.
### 10:30 추가 기준선 + 제출 run 선택 규칙 (결과 보기 전 고정)
- f1_t10k 의 총 계산량(23,000)과 같은 기준선 w04_23k (w=0.4, 23,000 update, 시드 5–9) 추가 — 대기열 여유분 사용. 표에는 비교용으로만, Ĵ^best 계산에서는 제외.
- 추천 설정의 제출 파일 = 그 설정의 시드 5–9 run 중 R 이 가장 작은 run 의 params_final.pkl. 그 run 의 hold-out·h2h 도 따로 보고.

## 2026-12-04 11:25 F4 학습 속도 → 범위 축소
- f4_seq (1층 Transformer, 52 토큰): update 당 약 29 초 (기본 MLP 0.83 초의 ~35배) → 3,000 update 에 ~24 시간.
  학습자와 리그 스냅샷 상대가 모두 시퀀스 인코더를 거치고, PPO 32 epoch×minibatch 마다 attention gradient 를 계산하기 때문.
- 결정: F4 선별(f4_seq, f4_seq_bel × 시드 0–2)은 계속 진행(토요일 낮 완료 예상), **F4 의 시드 3–9 승격·hold-out 은 하지 않음**
  (우선순위 최하위, 마감 전 확인 실험 불가). F4 는 선별 결과만 보고하고 제출 후보에서 제외. 결정당 연산량은 2.27M flops 로 제출 가능 범위.

## 2026-12-04 12:30 확인 결과 (시드 5–9) → 추천 규칙 적용
- 시드 5–9, Ĵ^best 4.295 / 6.049: f1_t10k R 0.014 < f1_sched 0.092 < e2c_a0.03_w1 0.107 < e5_add1 0.114 < f2_mix 0.177 < w04_9k 0.257 < e2c 0.278 < f3_b0 0.336 < w=0.4 0.350.
- 규칙(12/3 12:45 고정): R 최소 = f1_t10k; hold-out 평균 5.099 ≤ w04_9k 5.236 ✓; h2h Δ vs 현재 제출본 −0.500 [−0.563, −0.437]* (하한 ≤ 0 ✓) → **추천 f1_t10k**.
- 제출 run = 시드 5–9 중 R 최소 = f1_t10k_s8 (R −0.009, hold-out 5.127, h2h −0.544 [−0.664, −0.425]). 제출 파일은 GPU 작업 `01_submit_f1_t10k_s8`.
- 어제 만든 e5_add1 10k 제출본은 `entries/final_stage_prev/e5_add1_10k/` 로 옮겨 보존 (validate.py 가 final_stage 아래 모든 폴더를 팀으로 검사하므로).
- 남은 작업: w04_23k (f1_t10k 와 같은 계산량 기준선, 참고용), F4 선별.
- 12:45 제출 파일 `entries/final_stage/calmdown-zye/` (f1_t10k_s8, name "zye-mopd-t10k"): 642,708 B, 887,655 flops/decision, cpu+cuda,
  check_entry OK, validate.py PASS. bin 과 pkl: 같은 관측 logit 최대 차 3.2e-2, 같은 deal 384 match 에서 벌점 5.212 = 5.212, 상호 승률 0.50 (행동 동일).
  submissions/calmdown-zye (11/5) 는 건드리지 않음. commit/push/PR 안 함.

## 2026-12-04 16:40 w04_23k 완료 → 종합 문서
- w04_23k (시드 5–9): R 0.193, hold-out 5.205. f1_t10k vs w04_23k ΔR −0.180 [−0.208, −0.151]* → 이득은 계산량만으로 설명되지 않음.
  f1_t10k vs e5_add1 −0.100 [−0.135, −0.065]*, f1_sched vs e5_add1 −0.021 (n.s.), e2c_a0.03_w1 vs e5_add1 −0.007 (n.s.).
- 순위 상관 (10 설정): Ĵ_D1/Ĵ_D2/R vs hold-out = +0.85 / +0.98 / +0.99.
- 종합 `results/29_F_summary.md` (추천 f1_t10k, 제출 파일 f1_t10k_s8). 남은 것: F4 선별 (12/5 낮 완료 예상) → 24_F4_seq.md, 종합 F4 절 갱신.
- 17:30 grab_loop 가 대기열이 빈 뒤 16:22 에 종료되어 있었음 → running 작업이 남아 있으면 종료하지 않고 고아 작업(잡 종료로 끊긴 작업)을 pending 으로 되돌리도록 수정, 재시작 (새 GPU 는 1 슬롯씩: F4 는 GPU 를 혼자 쓸 때 ~2배 빠름).

## 2026-12-05 08:20 F4 선별 완료 → 전체 종료
- f4_seq R 0.403 (ΔR vs w=0.4 +0.013 n.s., ΔĴ_D1 +0.046*), f4_seq_bel 0.444 (+0.053 n.s., ΔĴ_D1 +0.087*). 문서 `results/24_F4_seq.md`. 확인 실험 생략(계획대로).
- 종합 `results/29_F_summary.md` 최종화. 추천 f1_t10k, 제출 파일 `entries/final_stage/calmdown-zye/` (f1_t10k_s8, validate PASS).
- 대기열 비어 있음, GPU 잡은 worker idle 종료 시 스스로 scancel. rt_hold(1093869) 는 건드리지 않음. commit/push/PR 안 함.

## 2026-12-07 09:50 G 실험 사전 등록 (G1–G5, "전문가를 따로 만든 뒤 합치기")
- 공통: 선별 시드 0–2 → 그룹별 R 상위 1–2개를 시드 5–9 로 승격, 결론은 시드 5–9. D_1/D_2/Π_eval/R/hold-out 은 29_F_summary 와 동일.
  Ĵ^best 는 (a) 기존 기준(F 까지의 집합) 과 (b) G 포함 재계산 두 가지로 R 을 보고. 총 update 수(teacher 포함) 열 포함.
- 출력 폴더: runs/dec3/. 제출 파일(entries/final_stage/calmdown-zye, submissions/calmdown-zye) 건드리지 않음. commit/push/PR 안 함.
- G1 teacher 하나만: 두 teacher 슬롯에 같은 체크포인트를 넣음 → 테이블 구성과 무관하게 그 teacher 에만 KL (코드 변경 없음).
  g1_rule = ppo_cont10k 만, g1_league = selfplay10k 만. 비교 = f1_t10k (시드 0–2 기존 결과).
- G2 teacher 학습량 3k / 10k / 20k: 3k = e5_add1 (teacher ppo_cont·marl_selfplay), 10k = f1_t10k, 20k = g2_t20k (ppo_cont20k·selfplay20k 새로 학습, 같은 초기점).
  그림 fig_g_teacher_scaling.png: 가로 teacher 학습량, 세로 학생·teacher 의 Ĵ_D1·Ĵ_D2.
- G3 조합: g3_sched (λ 1→0.1), g3_w1kl (학습 상대 w=1 + rule 전문가 KL α=0.03; KL 기준 = ppo_cont10k, OPD teacher 와 같은 전문가),
  g3_10k (학생 10,000 update; lr schedule 도 10k 에 맞춰 감소), g3_gen2 (f1_t10k 학생을 두 슬롯 teacher 로).
- G4 착취: exploit_test.py 는 이중차분 검정(공개 정책을 겨냥했는지)이라 '새 정책 학습' 기능은 없음 → train_marl 에 --fixed-opp/--fixed-opp-greedy 추가
  (기본값 불변, smoke 확인). 착취 정책 = 대상 T 에서 시작, T(argmax) 를 세 좌석에 고정, 3,000 update.
  지표 ΔT = T 의 deal 당 벌점({E,T,T,T}) − T 의 deal 당 벌점({T,T,T,T}), 같은 패 256 key × 좌석 회전 4, key 단위 95% t 구간.
  대상: 시드 8 (f1_t10k, w=0.4 3k, w04_9k, e5_add1) × 착취 시드 0–2, 그리고 시드 5,6,7,9 × 착취 시드 0 (R 과의 관계용).
  현재 제출본: 원본 pkl 을 export md5 로 찾는 중 (첫 후보 10개 불일치). 못 찾으면 제출본은 G4 에서 제외하고 기록.
- G5 모의 리더보드: heart.contest.run_league 그대로 (lineups 2048, rounds 8, seed 0/1). pkl 은 export → load_submission,
  rule bot 은 행동을 one-hot logits 로 내는 래퍼 (실제 standings 에는 없음). 시드 8 체크포인트. 참고용, 선택에 안 씀.
- 추천 변경 규칙 (결과 전에 고정): 29_F 와 같은 세 조건(시드 5–9 R 최소 ∧ hold-out ≤ w04_9k ∧ 현재 제출본 대비 h2h 유의하게 나쁘지 않음)에
  더해, f1_t10k 대비 시드 5–9 paired ΔR 95% 구간 상한 < 0 일 때만 추천을 바꾼다 (잡음으로 뒤집히는 것 방지). 바꾸더라도 파일은 entries/candidates/<이름>/.

## 2026-12-07 10:05 현재 제출본 원본 확인
- export md5 비교는 실패: 12월에 hearts_net.forward 에 bfuse/seq 분기를 넣어 export 그래프가 바뀜 → 같은 가중치라도 md5 가 다름 (f1_t10k_s8 은 일치 확인).
- 대신 행동 비교(my_project/match_sub.py, 무작위 진행 게임 관측 3,584개): submissions/calmdown-zye/entry.bin = runs/sweep/marl_ruleheavy_s0
  (argmax 일치 100%, logits 최대 차이 0). 다른 후보 68개는 일치율 0.63–0.75.
- 즉 현재 제출본 = w=0.4 시드 0 (Π_eval 에 들어 있는 정책). G4 에서 'g4x_sub' 로 착취 시드 0–2.

## 2026-12-07 10:25 G1 선별 완료 (시드 0–2) → 둘 다 승격
- g1_rule (ppo_cont10k 만): Ĵ_D1 4.139 (f1_t10k 대비 −0.138*), Ĵ_D2 6.419 (+0.402*), R(기존) 0.402.
- g1_league (selfplay10k 만): Ĵ_D1 4.742 (+0.466*), Ĵ_D2 6.132 (+0.114, n.s.), R(기존) 0.466.
- 예상대로 '한 teacher 의 분야만 좋아지고 다른 쪽이 나빠짐'. 둘 다 R 로는 f1_t10k 보다 나쁘지만, G1 은 합치기의 필요성을 보이는
  비교 자체가 목적이므로 두 변형 모두 시드 5–9 로 승격 (+ hold-out). G 포함 Ĵ_D1^best 는 g1_rule 이 갱신 (4.277 → 4.139).

## 2026-12-07 12:39 G3 선별 완료 (시드 0–2) → g3_gen2, g3_10k 승격
- R(기존 Ĵ^best): g3_gen2 −0.002, g3_10k 0.001, g3_sched 0.004, f1_t10k 0.004, g3_w1kl 0.460.
- f1_t10k 대비 ΔR: gen2 −0.019 [−0.056, +0.017], 10k −0.016 [−0.085, +0.053], sched +0.003 [−0.016, +0.022] — 모두 n.s.
- g3_w1kl: w=1 이면 모든 좌석이 비 rule → 표 가중상 rule teacher 몫이 0, rule 지식은 α=0.03 KL 로만 들어감 → Ĵ_D1 +0.460* (g1_league 와 같은 양상).
- gen2: 학생-teacher KL 0.005 → 사실상 f1_t10k 복제. 승격: R 상위 2개 g3_gen2, g3_10k → 시드 5–9 + hold-out.

## 2026-12-07 12:40 G1 확인 완료 (시드 5–9) → results/30_G1_single_teacher.md
- g1_rule: ΔĴ_D1 vs f1_t10k −0.197*, ΔĴ_D2 +0.412*; g1_league: ΔĴ_D1 +0.468*, ΔĴ_D2 +0.111*. 한 teacher 만 쓰면 그 분야만 좋아짐 (예상 확인).
- f1_t10k 학생은 Ĵ_D2 에서 두 teacher 보다 모두 좋음 (리그 전문가 대비 −0.129*), Ĵ_D1 은 rule 전문가보다 +0.061* 조금 나쁨.
- hold-out 평균: f1_t10k 5.099 < g1_league 5.315 < g1_rule 5.345. 순위 상관 Ĵ_D1 +0.45 / Ĵ_D2 +0.88 / R +0.89 (12 설정).

## 2026-12-07 13:45 G4 중간 결과: f1_t10k 는 '문 슈팅' 으로 크게 착취당함 → 원인 추적 추가 (G4b)
- 시드 8 대상, 착취 시드 0–2, ΔT (대상의 deal 당 벌점 증가): f1_t10k **+4.590 [+4.450, +4.729]*** (T 벌점 7.32 → 11.88),
  w=0.4 +0.038*, 현재 제출본 +0.015, w04_9k −0.005, e5_add1 −0.007 (뒤 넷은 사실상 0).
- 착취 정책 학습 로그: f1_t10k 상대일 때 moon 성공률 0.019 → 0.273 (시도 0.10 → 0.37). 다른 대상 상대로는 성공 ~0.01 유지.
  즉 f1_t10k(시드 8)는 상대의 moon 시도를 막지 못한다. 같은 구조의 e5_add1(3k teacher) 은 막는다.
- 추가(사전 계획 밖, 원인 추적용, 결론에 표시): 시드 8 의 teacher (ppo_cont10k, selfplay10k, ppo_cont 3k, marl_selfplay 3k),
  g1_rule, g1_league, g3_10k, g3_gen2, f1_sched, e2c_a0.03_w1, w04_23k 각각 착취 시드 0 하나. 시드 5,6,7,9 의 f1_t10k 착취(이미 계획)로 시드 일반성 확인.
- 이 결과는 사전 등록한 추천 규칙(R·hold-out·h2h)에는 들어 있지 않음. 추천 변경 여부와 별개로 39_G_summary 에 위험으로 명시한다.

## 2026-12-07 16:00 G3 확인 완료 → results/32_G3_combination.md;  G4 원인: rule 전문가 ppo_cont10k
- G3 시드 5–9: g3_10k R(기존) −0.019, ΔR vs f1_t10k −0.032 [−0.087, +0.024]; g3_gen2 −0.007, −0.007 [−0.032, +0.019]. 변경 규칙 불충족.
- G4 (시드 8, 착취 시드 0): teacher ppo_cont10k 자체 ΔT +0.974 (T 만 테이블 8.95 — moon 이 자주 터짐), ppo_cont 3k −0.023,
  selfplay10k −0.104, selfplay 3k −0.026. ppo_cont10k 를 teacher 로 쓴 학생 모두 약함: g1_rule +2.08, f1_t10k +4.59, g3_10k +4.66, g3_gen2 +4.29.
  ppo_cont 3k 를 쓴 e5_add1·f1_sched 와 리그 teacher 만 쓴 g1_league 는 ~0.
- f1_t10k 시드 5–9 ΔT: +4.62, +1.12, +2.87, +4.53, +0.35 (5개 모두 양수); e5_add1 시드 5–9: −0.11 … +0.03.
- 해석: rule-hard 상대로 오래(10k) 학습한 rule 전문가는 rule bot 이 moon 을 거의 시도하지 않으므로 moon 방어를 잃고, distillation 이 그대로 물려줌.
  D1/D2/hold-out 상대 중 moon 을 노리는 상대가 없어서 기존 평가로는 보이지 않았다.
- 추가 큐 (G4c): 대안 후보 f1_sched·e2c_a0.03_w1 시드 5,6,7,9 착취, 20k teacher/학생 착취.

## 2026-12-07 16:05 G5 완료 → results/34_G5_mock_leaderboard.md (참고용)
- run_league (2048×8, seed 0/1): hyunwoo-jung 5.24 > f1_t10k_s8 6.08–6.11 > e5_add1 6.20–6.25 > w=1 ≈ 현재 제출본 ≈ w=0.4 (6.37–6.51) > ppo_cont 6.74–6.81 > rule bots.

## 2026-12-07 16:15 G2 중간 (시드 1,2) → 시드 5–9 승격 (teacher 20k 10개 + 학생 5개)
- 20k rule 전문가: Ĵ_D1 3.81 (rule-hard 상대 크게 좋아짐) 이지만 Ĵ_D2 6.92 (나빠짐). 20k 리그 전문가: 4.82 / 6.07.
- g2_t20k 학생 (n=2): 4.291 / 6.011, R(기존) 0.025 — f1_t10k 와 같은 수준 (포화). G2 의 유일한 변형이고 그림에 확인 시드가 필요해 승격.
- ppo_cont20k 은 2 slot 공유 시 ~1,800 update/h 로 8–10h 잡 안에 못 끝날 수 있어, train_ppo 에 --resume 을 추가 (기본값 불변,
  smoke: 끊긴 뒤 params_*.pkl/ppo_state.pkl 에서 이어짐 확인). 승격분 ppo_cont20k 는 --resume 으로 실행.

## 2026-12-07 18:40 G4 완료 → results/33_G4_exploit.md, fig_g_exploit.png
- f1_t10k 시드 5–9 ΔT 평균 +2.695 [+0.285, +5.105]*; f1_sched −0.095*, e2c_a0.03_w1 −0.129*, e5_add1 −0.039, w04_9k −0.040, w=0.4 +0.015.
- 20k: ppo_cont20k 자체가 T만 테이블에서 10.9–11.3 (moon 방어 붕괴), g2_t20k 학생 ΔT +2.5 ~ +3.5.
- run 단위 Spearman(R, ΔT) −0.23 (n=35). 착취 여부는 rule 전문가 teacher 가 10k 이상인지로 갈림.

## 2026-12-07 21:50 G2 확인 완료 → results/31_G2_teacher_strength.md, fig_g_teacher_scaling.png
- 학생 R(기존): 3k e5_add1 0.114, 10k f1_t10k 0.014, 20k g2_t20k 0.041 (vs f1_t10k +0.036 [−0.059, +0.132]). hold-out: 5.167 / 5.099 / 5.300.
- 20k rule 전문가 Ĵ_D1 3.75 · Ĵ_D2 6.85 (rule-hard 과적합), 학생–teacher KL 0.5 → 1.2, 학생 moon 성공 0.009 → 0.034.
- ppo_cont20k 시드 5·6·7 은 잡 종료 후 --resume 으로 이어서 학습 (Adam 상태 복원).
- 규칙 적용: 시드 5–9 R 최소 = g3_10k (−0.019), 그러나 f1_t10k 대비 ΔR 상한 +0.024 ≥ 0 → 추천 유지 (f1_t10k).
- 착취 위험 때문에 규칙 밖 대안 후보 f1_sched_s8 (시드 5–9 중 R 최소 0.058, ΔT −0.089) 을 entries/candidates/f1_sched_s8/ 에 export + 규격 검사만.

## 2026-12-07 22:05 G 종료 → results/39_G_summary.md
- 추천 (사전 규칙): f1_t10k 유지 (R 최소 g3_10k 는 f1_t10k 대비 ΔR 상한 +0.024 로 변경 조건 불충족).
- 위험: f1_t10k 시드 5–9 moon 착취 ΔT +2.70*, 제출 파일 시드 8 은 +4.59*. 규칙 밖 대안 entries/candidates/f1_sched_s8/ (validate PASS).
- 제출·commit·push·PR 안 함. submissions/calmdown-zye, entries/final_stage/calmdown-zye md5 변경 없음.

---
# H 실험 (12/11~, 12/17 오전 마감)

## 2026-12-11 오후 시작: 0단계 준비
- 현재 상황 (사람 제공): 리더보드 12/11 hyunwoo-jung 4.423 > calmdown-zye 5.075 (현재 제출본 = f1_sched_s8, md5 f7380e…) > cji0718 6.574 > soeun2537 7.803.
- 허용 집합 → results/allowed_entries.md. HEART 안 다른 팀 파일은 entries/hyunwoo-jung/entry.bin (md5 3bc747…) 하나뿐.
  flops 4,770,362 = 리더보드 1위 4.77M 과 같은 파일. cji0718·soeun2537 파일은 없음 → 사용 안 함. git fetch/pull 안 함.
- 코드 추가 (기본값 불변, 백업 my_project/_orig/*_dec11.py):
  - hearts_net: init_params(hidden, embed, head, depth) + 선택 층 trunk1b/trunk1c, arch_of(). 기본값이면 키·모양·난수 동일.
  - train_ppo / train_marl: --hidden --embed --head-hidden --depth (초기점 없을 때). train_marl belief head 입력 크기 = actor 의 embed.
  - eval_dec / holdout_eval / exploit_eval / train_marl.load_actor: 추가 층 키 유지.
  - train_marl: --x-opp CKPT… --p-x (exploiter 좌석), --entry-opp BIN --p-entry (다른 팀 entry 좌석, 마스킹 후 argmax),
    --stop-at U (U 에서 state 저장 후 종료 → 주기적 exploiter 갱신용). exploiter/entry 는 비rule 좌석 → OPD 에서 리그 teacher 가중.
    export 된 entry 는 vmap batching rule 이 없어 custom_vmap 으로 '배치째 호출' (직접 호출과 차이 < 1e-5 확인, CPU).
  - my_project/flops_table.py (결정당 flops 표, CPU 컴파일만), my_project/mock_lb.py (리더보드 재현 리그), dec/make_tasks3.py, dec/smoke_h.sh.
- flops (contest 계산 그대로): 기존 256 구조 888,501. 후보: h512/e256/hh128 2층 2.73M, 3층 3.26M, h768 3층 4.20M (모두 4.5M 이하).
- 큐: smoke_h (기본값 회귀 비교 + 큰 모델 경로 + 속도), H2 고정 exploiter (f1_t10k 시드 0–2 대상). GPU 2개 (job 1132888, 1132899).

## 2026-12-11 09:25 smoke 통과 → H1 (시드 0–1) · H2 (시드 0–2) · mock_lb 기준선 큐
- 회귀: 12/11 이전 코드끼리도 두 번 돌리면 손실 통계가 다름 (GPU 비결정성); update 1 train_penalty 는 이전 코드와 같음 (marl 5.8632, ppo 5.1641) → 기본 경로 동일로 판단.
- 큰 모델 경로: train_ppo(768/3층) → train_marl OPD → exploiter → --x-opp/--stop-at/--resume/--entry-opp → eval_dec · exploit_eval · mock_lb 모두 동작.
- flops 주의: 같은 768/3층 entry 를 GPU 에서 재면 2.08M, CPU 에서 재면 4.20M (cost_analysis 가 플랫폼마다 다름). hyunwoo-jung 의 CPU 값 4.77M 이
  리더보드 표기와 같으므로, 규칙 (3) flops ≤ 5M 은 CPU 값(더 큰 값)으로 판정한다.
- 속도 (512 env × 128, GPU 1장 다른 작업과 공유 중, update/h): 256 OPD 학생 6,710 / 512·2층 3,299 / 512·3층 2,911 / 768·3층 2,604;
  entry 좌석(p_entry 0.1) 포함 256 학생 2,670 (entry 가 결정당 4.77M flops 라 2.5배 느림); train_ppo 17,000–24,000.
- 큰 모델이 2.0–2.6배 느려 규칙대로 H1 선별 시드는 0–1 (update 수는 그대로).
- H1 구조: a512 = hidden 512/embed 256/head 128/2층 (2.73M), a512d3 = 같은 3층 (3.26M), a768d3 = hidden 768 3층 (4.20M). 기존 a256 = 0.89M.
  크기마다 초기점 abs_deal_<A> (abs_deal_s0 과 같은 방식: rule-hard 상대 PPO 1,000 update, rollout 64) 를 새로 만들고, teacher(3k·10k) 도 같은 크기로 새로 학습.
  큰 teacher → 256 학생 = h1_b2s_<A> (f1_t10k 방식, teacher 만 큰 모델 10k).
- H2 고정 exploiter = 같은 시드 f1_t10k 를 겨냥한 착취 정책 (x_f1_t10k_s{0,1,2}_x0). 시드 1 ΔT +0.37 [+0.23, +0.52].
  주기적 갱신 h2_refresh: 처음 X0, 1000·2000 update 에서 그 시점 학생을 겨냥한 exploiter 를 새로 학습해 추가 (p_x 0.1).
- 선별 단계부터 run 마다 mock_lb (seed 0) 도 잰다 (추천 규칙 (1) 이 mock_lb 기준이므로). GPU 10개 목표 (grab_loop).

## 2026-12-11 10:35 0단계 완료 → results/40_H0_prep.md, results/allowed_entries.md
- mock_lb 기준선 (seed 0, 7명): 현재 제출본 f1_sched_s8 5.781 ± 0.032 (승률 0.372, 꼴찌율 0.080). pkl→export 도 5.781 (경로 확인).
  시드 5–9 설정 평균: f1_t10k 5.730 (현재 대비 −0.050*), f1_sched 5.766, e5_add1 5.799, w=0.4 5.960.
- f1_t10k 선별 시드 ΔT: s0 +0.565, s1 +0.372, s2 +1.212 (모두 *).
- 허용 목록 grep (새 코드 mock_lb.py, train_marl.py, flops_table.py, analyze_h.py, make_tasks3.py, smoke_h.sh 의 entry 경로):
  entries/hyunwoo-jung/entry.bin, entries/candidates/f1_sched_s8/calmdown-zye/entry.bin, entries/ppo_cont_pr1/entry.bin,
  submissions/calmdown-zye/entry.bin, entries/final_stage/calmdown-zye/entry.bin — 모두 허용 목록 (다른 팀 = hyunwoo-jung 하나). 목록 밖 경로 없음.
  train_marl --entry-opp 는 인자로 받은 경로만 쓰며 큐에는 hyunwoo-jung 만 넣음.

## 2026-12-11 10:10 H1 선별 시드 2 추가
- 실제 속도가 smoke 측정보다 빠름 (entry 좌석 포함 256 학생 3,000 update 가 RTX 3090 에서 29분). n=2 는 t 구간이 너무 넓어 H1 도 시드 0–2 로 되돌림.
- H3 (256 구조) 와 H2 선별 착취(H2X: H2 학생마다 exploiter 1개, 시드 0–2) 도 큐에 넣음 (우선순위는 H1·H2 뒤).
  H1 에서 큰 모델이 이기면 H3 를 큰 모델로 다시 함 (그때 큰 구조용 exploiter 필요). 256 H3 결과는 그대로 'teacher 개선' 질문의 답으로 씀.
- H3 rule 전문가: hard = 기존 ppo_cont10k (train_ppo), mix3 = train_ppo --opponents easy,medium,hard (10k),
  mix3x = train_marl (p_rule 1, rule 3종 같은 비율, p_x 0.1, X0) — mix3x 만 학습기가 train_marl 이라 학습기 차이가 섞임 (해석 시 주의).

## 2026-12-11 22:10 중간 (선별 시드 0–2) · 승격용 작업 생성기 dec/make_tasks4.py
- H1 중간: 같은 3k update 에서 큰 모델 w=0.4 학생은 256 보다 나쁘거나 같음 (R_G a512 0.453, a512d3 0.543, a768d3 0.542 vs 256 0.442).
  sched 방식(3k teacher)은 a512 가 256 보다 좋음 (R_G 0.216 vs 0.267, mock_lb −0.061 vs +0.000). t10k 방식은 a512 ≈ 256 (0.217 vs 0.179), 3층은 D2·mock 나쁨.
- H2 중간: px0.05 R_G 0.208, px0.1 0.213, entry 0.219 (f1_t10k 0.179), mock_lb 는 f1_t10k 와 비슷 (−0.06 ~ −0.08 vs 현재). ΔT 측정 중.
- make_tasks4.py: build(설정, 시드) 가 make_tasks3 과 같은 작업 이름·폴더를 만듦 (선별 시드로 dry-run → 새 작업 0개 확인).
  P (확인 시드 승격 + 시드마다 exploiter 1개), PX (후보 run exploiter x1·x2), CUR (현재 제출본 f1_sched_s8 exploiter x1·x2), H4 (세대).
- H5 용 현재 제출본 착취 3개: x0 = runs/dec3/g4x_f1_sched_s8_x0 (G4c), x1·x2 큐 추가.
- H1 선별 착취 (exploiter 1개, 시드 0–2): h1_sched/t10k × a512/a512d3/a768d3 + h1_b2s_a512 큐 추가 (승격 선택에 ΔT 도 쓰기 위해).

## 2026-12-12 00:50 H1 선별 완료 (시드 0–2) → 승격 h1_sched_a512, h1_t10k_a512 (R_G 상위 2개)
- 같은 방식끼리 짝지은 차이 (큰 구조 − 256), ΔR_G / Δmock_lb:
  sched: a512 −0.051 [−0.150, +0.048] / −0.061 [−0.097, −0.025]*;  a512d3 −0.039 / −0.034;  a768d3 −0.013 / −0.020
  t10k:  a512 +0.039 / +0.113;  a512d3 +0.049 / +0.284*;  a768d3 +0.080* / +0.332
  w=0.4: a512 +0.011 / −0.002;  a512d3 +0.102 / +0.047;  a768d3 +0.100 / +0.066
- 판단: 큰 모델은 3k teacher(sched) 방식에서만 mock_lb 가 조금 좋고, 최선 설정(f1_t10k, 256) 을 넘지 못함 → '큰 모델이 이긴다' 로 보지 않음 → H3 는 256 유지.
- 큰 teacher → 256 학생 h1_b2s_a512: ΔT +4.14 [+2.58, +5.70]* — 큰 rule 전문가(10k) 도 moon 방어를 잃고 학생에게 물려줌 (G4 와 같은 현상).
- 승격 (시드 5–9, teacher 포함 새로 학습 + 시드마다 exploiter 1개): h1_sched_a512, h1_t10k_a512.

## 2026-12-12 02:10 H2 선별 완료 → 승격 h2_refresh (R_G 최선), h2_entry_px0.1 (ΔT 최저)
- 선별 시드 0–2, ΔT 평균 (f1_t10k +0.716): refresh +0.267 (s0 0.115, s1 0.059, s2 0.626), px0.05 +0.274, px0.1 +0.410, px0.2 +0.324,
  entry +0.650, entry_px0.1 +0.085. R_G: refresh 0.205, px0.05 0.208, px0.1 0.213, entry 0.219, entry_px0.1 0.259, px0.2 0.268 (f1_t10k 0.179).
- 성공 기준 (ΔT ≤ 0.1 이면서 R 이 f1_t10k 수준) 을 선별에서 동시에 만족한 변형은 없음. 승격 1 = R 최선 refresh, 승격 2 = 유일하게 ΔT ≤ 0.1 인 entry_px0.1.
- H1 선별 ΔT: t10k_a512 +3.20 (10k 큰 rule 전문가 → moon 약점 재현), t10k_a512d3 +3.62, b2s_a512 +4.14, sched_a512 +0.287, sched_a512d3 +0.224.
  h1_t10k_a512 는 규칙 (2) 를 거의 확실히 못 넘지만 사전 선별 규칙(R 상위 2개) 대로 승격 유지 (모델 크기 결론의 확인용).
- 2026-12-12 02:20 rl-class 에 matplotlib 3.11.2 설치 (그림용, numpy 2.4.6 고정 → jax/numpy 버전 변화 없음 확인). base 는 건드리지 않음.

## 2026-12-12 06:10 H3 선별 완료 (시드 0–2) → 승격 h3_hard_spx, h3_hard_spe (R_G 상위 2개)
- 학생 R_G (f1_t10k = hard×sp 0.179): hard×spx 0.198, hard×spe 0.209, mix3×spe 0.272, mix3×sp 0.276, mix3×spx 0.293,
  mix3x×sp 0.323, mix3x×spe 0.327, mix3x×spx 0.347. mock_lb: hard×spx 5.701 (현재 대비 −0.080*), hard×spe 5.712, mix3 계열 5.706–5.711, mix3x 계열 5.766–5.782.
- rule 전문가를 rule bot 3종 혼합으로 바꾸면 rule-hard 상대 실력이 떨어져 (teacher Ĵ_D1 4.26 → 4.55) 학생 Ĵ_D1 도 나빠짐 (4.28 → 4.37–4.45).
  리그 전문가에 exploiter·entry 를 섞는 것은 R 을 거의 유지 (+0.02~0.03, n.s.).
- 착취 손해: H3 학생 8개 × 시드 0–2 와 새 teacher 4종 × 시드 0–2 에 exploiter 1개씩 큐.

## 2026-12-12 08:10 H3 착취 결과 → H4 시작 (gen1 = h3_mix3_spx, rule 전문가 = mix3)
- H3 학생 ΔT (시드 0–2): rule 전문가 mix3 (rule bot 3종 혼합, 10k) 을 쓴 학생 6개 설정 모두 ΔT ≈ 0 이하
  (mix3×sp −0.096*, mix3×spe −0.081*, mix3×spx −0.024, mix3x×sp −0.078*, mix3x×spe −0.072*, mix3x×spx −0.107) — 시드 2 도 약점 없음.
  rule-hard 만 쓴 학생: hard×spx +0.106 (s1 0.31), hard×spe +0.399 (s2 1.19). → moon 약점은 'rule-hard 만 상대한 rule 전문가' 에서 옴 (G4 해석과 일치).
  대가: mix3 학생은 rule-hard 상대 Ĵ_D1 이 나빠 R_G 0.27–0.29 (f1_t10k 0.18). mock_lb 는 5.706–5.711 로 f1_t10k(5.705) 와 같은 수준.
- H4 gen1 선택 규칙 (H4 결과 보기 전 고정): 선별 ΔT 평균 ≤ 0.1 인 H2·H3 학생 중 mock_lb 최저 → h3_mix3_spx (5.706, ΔT −0.024).
  'rule 전문가는 H3 최선 유지' 도 같은 기준 → mix3. p_x 0.1, 세대 k 학습 상대 = 이전 세대 학생들의 exploiter.
- 버그 수정: make_tasks4 H4 가 설정 이름 'spx' 의 'px' 때문에 X0 (f1_t10k exploiter) 를 pool 에 넣던 것을 고침 (대기 중 작업 파일 6개도 수정, 시작 전).
- h3_mix3_spx 도 시드 5–9 로 승격 (H4 확인 단계의 gen1 이 필요 + 규칙 (1)(2) 후보). H3 의 R 기준 승격 (hard_spx, hard_spe) 은 그대로.
- 우선순위: H4 선별 사슬을 확인 단계 작업보다 앞으로 (26/27).

## 2026-12-12 11:00 H4 선별 완료 (시드 0–2) → 승격 h4_g2
- gen1 h3_mix3_spx: Ĵ 4.391/6.051, R_G 0.293, mock_lb 5.706, ΔT −0.024
- gen2 h4_g2 (리그 teacher = gen1, 학습 상대 exploiter = gen1 의 착취 정책, p_x 0.1): 4.335/6.146, R_G 0.237, mock 5.712, ΔT +0.004 (−0.03, +0.03, 0.00)
- gen3 h4_g3: 4.317/6.243, R_G 0.264, mock 5.762, ΔT +0.094 (0.09, 0.14, 0.05)
- 세대를 반복하면 Ĵ_D1 은 조금씩 좋아지지만 Ĵ_D2 와 mock_lb 가 나빠짐 (리그 전문가 자리에 '학생' 을 넣으면 self-play 전문가보다 고정 Π_eval 상대 실력이 약함).
- 승격: R_G 최선 gen2 하나 (시드 5–9, gen1·mix3 rule 전문가·gen1 exploiter 포함). gen3 는 승격 안 함.

## 2026-12-12 13:50 확인 단계 거의 끝 · 남는 GPU 반납
- 남은 작업: h3_mix3_spx_s5 → x_h3_mix3_spx_s5 → h4_g2_s5 → x_h4_g2_s5 (+ h4_g2 s6·s7 의 exploiter). 
- grab_loop 중지, 작업 없는 잡 6개 scancel (1135947 1135978 1135820 1136242 1136264 1136318). 남은 잡 4개 (작업 수행 중).
- results/41_H1_model_size.md, results/42_H2_moon_defense.md 작성.

## 2026-12-12 15:45 확인 단계 끝 · H5 규칙 적용 · 후보 파일
- 큐 비움(실패 0). 마지막 heart-dec 잡 1135749 scancel. 남은 잡은 rt_hold 1093869 (손대지 않음).
- H5 규칙 (1)(2)(3) 통과: h3_mix3_spx (mock 5.698, −0.082 [−0.102, −0.063], ΔT −0.071), h4_g2 (5.712, −0.069, ΔT +0.001). 둘 차이 −0.013 [−0.037, +0.011].
- 규칙대로 h3_mix3_spx 의 mock 최저 run = 시드 7 → entries/candidates/h3_mix3_spx_s7/calmdown-zye/ (md5 0686de54…).
  check_entry OK, validate PASS, flops 887,655 (CPU), pkl↔bin logit 차 3.2e-2, mock_lb(bin) 5.675 (현재 제출본과 블록 짝 차 −0.106 [−0.149, −0.063]), ΔT x0–x2 = −0.07 −0.03 −0.10.
- 현재 제출본 ΔT x0–x2 = −0.10 −0.09 −0.09.
- export_entry.py 가 "→ submissions/…" 안내 문구를 찍지만 --out 으로 저장했고 submissions/ 파일 mtime 변동 없음 확인.
- 허용 경로 grep (새 코드 + 실행한 작업 스크립트): hyunwoo-jung(md5 3bc747 확인), 우리 entry들, 새 후보 폴더만. 목록 밖 경로 없음.
- results/43_H3_teacher.md, 44_H4_generations.md, 45_H5_evaluation.md, 49_H_summary.md, 그림 fig_h_generations.png, fig_h_mock_rank.png 작성. 제출·commit 없음.

## 2026-12-14 새 규칙(공개된 다른 팀 모델 학습 사용 금지) 준수 확인
- 금지 대상: 이번 업데이트에서 공개된 cji0718, soeun2537, 갱신된 calmdown-zye + 앞으로 공개되는 모든 제출물.
- cji0718 / soeun2537: 홈 전체에 파일 없음, 코드·로그에 이름 없음 → 사용한 적 없음.
- hyunwoo-jung: 사용한 파일 md5 3bc747… = HEART-submit 커밋 ad122db(11/06 공개)판. 이번 업데이트 이전 공개본. git fetch 안 함.
- 후보 h3_mix3_spx_s7 학습 사슬: abs_deal_s0(10/20, rule-hard) → h3r_mix3_s7(rule 3종) / h3l_spx_s7(self-play + g4x_f1_t10k_s7_x0) / g4x(f1_t10k_s7 대상, f1_t10k_s7 ← ppo_cont10k_s7·selfplay10k_s7). 어느 단계에도 --entry-opp 없음 → 다른 팀 entry 미사용.
- 갱신된 calmdown-zye(= 우리 f1_sched_s8, f7380e…)는 우리 모델. 후보 학습에 쓰지 않음. mock_lb 비교 기준선(규칙 (1))과 ΔT 측정 대상으로만 사용.

## 2026-12-14 후속 실험 ①②③ 시작 — 실행 전에 고정한 규칙
목적: 12/12 후보(h3_mix3_spx_s7)의 개선폭을 편향 없이 재고(①), 앙상블(②)과 레시피 개선(③)으로 더 나은 후보를 찾는다.
데이터 규칙: 12/14 새 규칙 준수. 다른 팀 entry 는 mock_lb 의 hyunwoo-jung 11/06판(3bc747)만, 학습에는 사용 안 함(③의 모든 teacher·학생 사슬에 --entry-opp 없음). git fetch 안 함.

코드 변경 (기본값 불변, 백업 my_project/_orig/*_dec14.py):
- hearts_net.forward: params 에 "ens" 키가 있으면 쌓인 K개 정책 forward 의 logit 평균 (키 없으면 기존 경로 그대로).
- eval_dec / holdout_eval / exploit_eval / train_marl.load_actor: 체크포인트에 "ens" 가 있으면 유지.
- 새 파일: my_project/make_ensemble.py, dec/make_tasks5.py, dec/smoke_ens.sh (회귀: s7 mock_lb seed 0 = 5.674763 재현, K=1 앙상블 = 단일 정책).

실험:
- ① HOLD: mock_lb seed 1, 2 (선택에 한 번도 안 쓴 lineup) 로 현재 제출본, 후보 s7, h3_mix3_spx s5–9, h4_g2 s5–9.
- ② ENS: h3_mix3_spx 시드 5–9 전부(선택 없음) logit 평균 → 결정당 ≈4.44M flops. D1/D2, mock_lb seed 0–2, ΔT exploiter 3개
  (exploiter 시작점 = 구성원 s7, 상대 = 앙상블 argmax; 단일 정책과 시작점 정의가 다름에 유의).
- ③ R (선별 시드 0–2, 리그 teacher = h3l_spx 그대로, 학생 f1 방식):
  h5_mhh_spx (rule 전문가 상대 medium,hard,hard 10k) / h5_ehh_spx (easy,hard,hard 10k) /
  h5_mix3ft_spx (h3r_mix3 → rule-hard 2k 미세조정) / h5_mix3_spx_sched (h3r_mix3, λ 1→0.1).

고정 규칙:
- ③ 승격: 선별 평균 ΔT ≤ 0.1 이고 mock_lb(seed 0)가 h3_mix3_spx 선별(시드별 짝 차이 평균 < 0)보다 낮은 것 중 mock_lb 낮은 순 최대 2개 → 시드 5–9 (+exploiter x0). 없으면 ③ 종료.
  승격 설정이 H5 규칙 (1)(2)(3)을 통과하고 mock_lb(seed 0) 설정 평균이 h3_mix3_spx(5.698)보다 낮으면, 그 설정의 seed 0 mock 최저 run 을 후보에 추가 (+exploiter x1, x2).
- 최종 선택 (held-out): 후보 = {h3_mix3_spx_s7, ens5_mix3spx, (③ 후보)}. 기준은 mock_lb seed 1·2 (선택에 쓰지 않은 lineup).
  조건: (a) seed 1·2 블록을 합친 현재 제출본 대비 짝 차이의 95% 상한 < 0, (b) exploiter 3개 평균 ΔT ≤ 0.1, (c) flops ≤ 5M(CPU)·validate 통과.
  통과한 것 중 seed 1·2 평균 mock_lb 최저를 추천. 없으면 "현재 제출본 유지".

## 2026-12-14 14:30 smoke_ens 통과
- 첫 시도 실패: s7 mock_lb seed 0 이 5.675108 (12/12 5.674763). 원인 분리(00_regress_ens): 12/12 export entry.bin(우리 코드 안 거침)도 A10 에서 5.675108 → GPU 종류(12/12 RTX3090, 오늘 A10) 차이. 코드 회귀 아님.
  같은 GPU 에서 bin = 새 코드 pkl = K=1 앙상블 (소수점 끝까지 같음). smoke 기준을 "같은 GPU 의 bin 과 일치"로 바꿔 재실행 → 통과.
  → mock_lb 값에는 GPU 종류에 따른 ±0.0003 수준 차이가 있음 (효과 크기 0.05~0.1 대비 무시 가능, 보고서에 명시).
- ens5 export: 2,914,412 B, flops/결정 4,342,504 (실행 노드 기준). 후보 작업에 JAX_PLATFORMS=cpu 측정 추가.
- 앙상블 상대 exploiter 20 update + exploit_eval 동작 확인.

## 2026-12-14 18:50 ①② 결과, ③ 선별 → 승격
- ① held-out (mock_lb seed 1·2, 블록 짝 차이 vs 현재 제출본): 후보 s7 −0.062 [−0.094, −0.031] (seed 0 에서는 −0.106 → 선택 편향 확인).
  설정 평균 h3_mix3_spx −0.072 [−0.079, −0.065], h4_g2 −0.062.
- ② ens5_mix3spx (h3_mix3_spx s5–9 logit 평균): held-out −0.110 [−0.140, −0.080], Ĵ_D1 4.343, Ĵ_D2 5.996, R_G 0.245 (구성원 평균 0.304).
  ΔT x0–x2 = −0.086, −0.100, −0.075. CPU flops 4,345,342, 2.91 MB, validate PASS, pkl↔bin logit 차 1.0e-2.
  후보 파일 entries/candidates/ens5_mix3spx/calmdown-zye/ (제출 안 함).
- ③ 선별 (시드 0–2): 네 변형 모두 ΔT ≤ 0.1 이고 mock_lb 가 h3_mix3_spx(5.706) 보다 낮음 → 규칙대로 mock_lb 낮은 순 2개 승격:
  h5_ehh_spx 5.686 (R_G 0.260), h5_mix3_spx_sched 5.688 (R_G 0.294). (h5_mhh_spx 5.688·R_G 0.246, h5_mix3ft_spx 5.692·R_G 0.239 은 승격 안 함)

## 2026-12-14 22:20 ③ 확인 — h5_mix3_spx_sched 후보 추가
- h5_mix3_spx_sched (시드 5–9): mock_lb 5.680, − 현재 제출본 −0.101 [−0.116, −0.086] (1)✓, ΔT −0.066 [−0.105, −0.026] (2)✓, flops 0.89M (3)✓.
  설정 평균 5.680 < h3_mix3_spx 5.698 → 미리 정한 규칙대로 후보 추가. seed 0 mock 최저 run = s7 (5.658).
- 큐: FX x1, x2 (40), 후보 파일 entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye (41, 규격 검사 + mock seed 0–2),
  참고용 설정 held-out mock (42, h5_mix3_spx_sched / h5_ehh_spx 시드 5–9, seed 1·2; 선택에는 쓰지 않음).
- h5_ehh_spx: mock 5.695 (< 5.698), ΔT x0 5개 중 2개만 끝남 → 끝난 뒤 판정.
- make_tasks5.py 에 CAND, HOLDC 그룹 추가 (기존 그룹 불변).
- 22:30 h5_ehh_spx ΔT x0 5개 완료: −0.044 [−0.116, +0.028] (2)✓, mock 5.695 < 5.698 → 규칙대로 후보 추가. seed 0 mock 최저 run = s8 (5.677).
  큐: FX x1, x2 + 후보 파일 entries/candidates/h5_ehh_spx_s8/calmdown-zye.
- 22:55 큐 비움(실패 0). heart-dec 잡 6개 scancel, grab_loop 중지. 남은 잡은 rt_hold 1093869 (손대지 않음).
- ③ 후보 결과:
  - h5_mix3_spx_sched_s7: seed 1·2 5.710, − 현재 −0.096 [−0.127, −0.064], ΔT −0.126 −0.106 −0.090, CPU flops 890,575, validate PASS, md5 26ed0f7e…
  - h5_ehh_spx_s8: seed 1·2 5.737, − 현재 −0.069 [−0.100, −0.037], ΔT +0.022 −0.010 −0.106, CPU flops 890,575, validate PASS, md5 f1de4f3d…
- 최종 규칙 적용: 4개 후보 모두 (a)(b)(c) 통과. seed 1·2 평균 최저 = ens5_mix3spx 5.695 → 추천.
  참고: ens5 − h5_mix3_spx_sched_s7 = −0.015 [−0.042, +0.013] (유의하지 않음), ens5 − h3_mix3_spx_s7 = −0.048 [−0.075, −0.021].
- 허용 경로 grep (12/14 작업 스크립트 80개 + 새 코드): entries/candidates/{f1_sched_s8,h3_mix3_spx_s7,ens5_mix3spx,h5_mix3_spx_sched_s7,h5_ehh_spx_s8} 만. --entry-opp 0건.
  mock_lb 내부 상대 hyunwoo-jung md5 3bc747 확인. cji0718/soeun2537 없음. submissions/ mtime 11/05 그대로.
- results/46_followup.md 작성, 49_H_summary.md 첫 줄·표·추천 갱신. 제출·commit 없음.

## 2026-12-15 미실행 두 단계 실행 — 실행 전에 고정한 규칙
요청: 46_followup.md 의 "실행하지 않은 단계" 실행. 데이터 규칙은 12/14 와 같음 (다른 팀 entry 학습 사용 없음, mock_lb 상대는 기존 7명).
- **A. ens5_sched:** h5_mix3_spx_sched 시드 5–9 logit 평균 앙상블. eval_dec, mock seed 0–4, exploiter x0–x2 (init = 구성원 s7), 후보 파일.
- **B. 증류:** 학생 = 구성원 s 에서 시작 (s = 5–9), teacher = 앙상블 (T1 = T2 = 앙상블 → 모든 좌석에서 같은 teacher),
  `--opd only --opd-coef 1` (PPO 손실 없음), 상대 혼합 W04, 3,000 update. teacher 2개: d_ens5mix3 (ens5_mix3spx), d_ens5sched (ens5_sched).
  각 run eval_dec + mock seed 0 + exploiter x0.
- **새 held-out:** seed 1·2 는 12/14 최종 선택에 썼으므로, 이번 최종 비교는 처음 쓰는 mock_lb seed 3·4 로 한다.
  기존 후보 4개(h3_mix3_spx_s7, ens5_mix3spx, h5_mix3_spx_sched_s7, h5_ehh_spx_s8)와 현재 제출본도 seed 3·4 로 다시 잰다.
- **증류 후보 규칙:** 증류 설정이 H5 규칙 (1)(2)(3) (시드 5–9, mock seed 0) 을 통과하고, mock_lb(seed 0) 설정 평균이 구성원 설정 평균
  (h3_mix3_spx 5.698 / h5_mix3_spx_sched 5.680) 보다 낮으면, seed 0 mock 최저 run 을 후보에 추가 (+exploiter x1, x2, 후보 파일).
- **최종 규칙:** 후보 = {ens5_mix3spx, h5_mix3_spx_sched_s7, h5_ehh_spx_s8, h3_mix3_spx_s7, ens5_sched, 통과한 증류 run}.
  (a) seed 3·4 블록 짝 차이 (− 현재 제출본) 95% 상한 < 0, (b) ΔT 3개 평균 ≤ 0.1, (c) CPU flops ≤ 5M + validate.
  통과한 것 중 seed 3·4 평균 mock_lb 최저를 추천. 최저 후보와 최선 단일 정책(flops < 1M)의 seed 3·4 블록 짝 차이도 함께 보고한다.
- 코드: 학습 코드 변경 없음. dec/make_tasks6.py, dec/smoke_distill.sh 새로 작성.
  smoke: K=1 앙상블 teacher 와 단일 teacher 의 kl_T1 이 같음 + K=5 teacher 로 30 update 시 kl_T1 감소.
- smoke_distill 통과: K=1 앙상블 teacher kl_T1 = 단일 teacher (0.1680, 0.1086 동일). K=5 teacher 30 update kl_T1 0.063 → 0.025. 이후 본 작업 시작 (grab_loop 10).
- 14:13 A·B 작업 완료 (실패 0).
  - A ens5_sched: D1 4.289 D2 5.996 R_G 0.191, ΔT −0.175 −0.194 −0.201, mock seed 3·4 5.675 (− 현재 −0.152 [−0.182, −0.123]).
  - B 증류 (시드 5–9): d_ens5mix3 mock 5.633 (− 현재 −0.148, − 구성원 −0.066*), ΔT −0.059; d_ens5sched mock 5.622 (− 현재 −0.159, − 구성원 −0.058*), ΔT −0.073.
    둘 다 후보 규칙 통과 → seed 0 최저 run d_ens5mix3_s7 (5.624), d_ens5sched_s9 (5.611) 후보 추가 (FX x1, x2 + 후보 파일, mock seed 0–4).
- seed 3·4 기존 후보 재측정: 12/14 순위 그대로 재현 (ens5_mix3spx −0.113, sched_s7 −0.091, h3 s7 −0.064, ehh s8 −0.062).
- 14:37 후보 작업 완료 (실패 0). grab_loop 중지, heart-dec 잡 4개 scancel (1143179 1143196 1143206 1143227). 남은 잡 rt_hold 1093869 (손대지 않음).
  - d_ens5mix3_s7: seed 3·4 5.720 (− 현재 −0.108), ΔT −0.032 −0.062 −0.020, CPU flops 890,575, validate PASS, md5 4253438a…
  - d_ens5sched_s9: seed 3·4 5.702 (− 현재 −0.126), ΔT −0.150 −0.065 −0.098, CPU flops 890,575, validate PASS, md5 dbb18ebe…
  - ens5_sched: seed 3·4 5.675 (− 현재 −0.152), CPU flops 4,345,342, validate PASS, md5 438be91c…
- 최종 규칙: 후보 7개 모두 (a)(b)(c) 통과, seed 3·4 평균 최저 = ens5_sched → 추천. 최선 단일 = d_ens5sched_s9 (ens5_sched 와 차 0.027 [0.009, 0.044]).
- 허용 경로 grep (12/15 작업 스크립트 34개 + make_tasks6.py, smoke_distill.sh, analyze_h6.py): entries/candidates/ 의 우리 후보 폴더만, --entry-opp 0건, cji0718/soeun2537 0건. submissions/ mtime 11/05 그대로.
- results/47_ensemble_distill.md 작성, 49_H_summary.md 첫 줄·표·추천 갱신. 제출·commit 없음.

## 2026-12-16 18:50 self-play RL 고도화 (내일 오전까지) — 실행 전에 고정한 규칙
요청: self-play 등으로 RL 알고리즘 고도화. 데이터 규칙 그대로 (다른 팀 entry 학습 사용 없음, --entry-opp 안 씀, mock_lb 상대 기존 7명).
**1단계 — 증류 정책에서 시작하는 RL (시드 5–9, 3,000 update):** 시작점 = d_ens5sched_s{s} (12/15 최선 단일), 모든 설정에 OPD add 로
ens5_sched 앙상블을 teacher 로 붙임 (λ 1 → 0.1, 12/14 에 유일하게 유의했던 스케줄). 상대 구성만 다름:
- r1_w04: 기준 (self 0.2, pool 0.2, rule 0.6)
- r1_sp: self-play 비중 ↑ (self 0.4, pool 0.3, rule 0.3)
- r1_league: W04 + 고정 리그 p_x 0.2 (우리 강한 정책 10개 = h3_mix3_spx·h5_mix3_spx_sched 시드 5–9, + ens5_sched exploiter 3개)
- r1_pfsp: W04 + snapshot pool 을 PFSP(승률 기반)로 추출, pfsp-self 0.2
각 run eval_dec + mock seed 0 + exploiter x0.
**1단계 판정:** H5 (1)(2)(3) 통과 + mock seed 0 설정 평균이 시작점 d_ens5sched 설정 평균(5.622)보다 낮고 시드 짝 차이 평균 < 0 인 설정 중
mock 최저 설정 = 최선 설정. 그 설정의 seed 0 mock 최저 run 을 후보에 추가 (FX x1, x2 + 후보 파일). 없으면 1단계 "개선 없음".
**2단계 — 세대 2 (최선 설정이 있을 때만):** 최선 설정 시드 5–9 앙상블 ens5_<설정> (exploiter x0–x2, 후보 파일) +
그 앙상블을 같은 시드 run 에서 증류 (d2_<설정>, --opd only, 3,000 update, exploiter x0).
d2 가 H5 (1)(2)(3) 통과 + 설정 평균이 최선 설정 평균보다 낮으면 seed 0 최저 run 을 후보에 추가.
ens5_<설정> 은 (a)(b)(c) 만 보면 후보.
**최종 (새 held-out mock seed 5·6, 처음 사용):** 후보 = {ens5_sched, d_ens5sched_s9, ens5_mix3spx, h5_mix3_spx_sched_s7} + 이번 후보.
(a) seed 5·6 블록 짝 − 현재 제출본 95% 상한 < 0, (b) ΔT 3개 평균 ≤ 0.1, (c) CPU flops ≤ 5M + validate.
통과 중 seed 5·6 평균 최저 추천, 최선 단일(flops < 1M)도 함께 보고. 이번 새 후보가 이기지 못하면 12/15 추천 유지.
- 코드: 학습 코드 변경 없음 (기존 옵션 조합). dec/make_tasks7.py, dec/smoke7.sh 새로 작성. 오전까지 못 끝나면 끝난 데까지 보고.
- 19:10 smoke7 통과: 4 설정 10 update 완료 (OPD teacher = ens5_sched, kl_T1 0.013–0.014), r1_league x-opp 13개 로드, r1_pfsp pfsp.csv 생성. 1단계 20 run 시작.
- 23:25 1단계 완료 (실패 0). 시작점 d_ens5sched 설정 mock 5.622 대비 (시드 짝):
  r1_w04 5.586 (−0.036 [−0.058, −0.013]), r1_league 5.594 (−0.027), r1_pfsp 5.603 (−0.019), r1_sp 5.611 (−0.011, 유의 아님).
  ΔT x0: w04 −0.018, sp −0.088, league −0.068, pfsp −0.109. R_G 0.177–0.191 (모두 시작점 0.210 보다 좋음).
  네 설정 모두 판정 통과 → 규칙대로 mock 최저 r1_w04 = 최선 설정, 후보 run r1_w04_s6 (5.576).
  큐: G2 (ens5_r1_w04 + d2_r1_w04 시드 5–9), FX/CAND r1_w04_s6.
- 01:20 2단계 완료 (실패 0). ens5_r1_w04: D1 4.264 D2 5.949 R_G 0.166 (구성원 0.183), ΔT −0.034 −0.048 −0.045.
  d2_r1_w04: mock 5.581 (r1_w04 대비 시드 짝 −0.006 [−0.020, +0.009]), ΔT −0.055 → 규칙 통과 (평균 낮음 + 짝 평균 < 0) → d2_r1_w04_s5 (5.571) 후보 추가.
  seed 5·6 (d2 제외): r1_w04_s6 5.624 (− 현재 −0.185), ens5_r1_w04 5.631, ens5_sched 5.665, ens5_mix3spx 5.668, d_ens5sched_s9 5.685.

## 2026-12-17 01:30 3단계 추가 — 실행 전에 고정한 규칙 (오전까지 남은 시간 활용)
- seed 5·6 은 위에서 이미 보았으므로, 3단계 판정과 최종 비교는 처음 쓰는 mock_lb seed 7·8 로 한다.
- **r2_w04 (세대 3 RL):** 시작 = r1_w04_s{s} (s = 5–9), teacher = ens5_r1_w04 (OPD add λ 1 → 0.1), W04, 3,000 update. eval_dec + mock seed 0 + exploiter x0.
  판정: H5 (1)(2)(3) + mock seed 0 설정 평균 < r1_w04 (5.586) + 시드 짝 차이 평균 < 0 이면 seed 0 최저 run 을 후보 (FX x1, x2 + 후보 파일, mock 0·7·8).
- **최종 2 (seed 7·8):** 후보 = {ens5_sched (12/15 추천), r1_w04_s6, ens5_r1_w04, d2_r1_w04_s5} + (통과 시) r2 후보.
  (a) seed 7·8 블록 짝 − 현재 제출본 95% 상한 < 0, (b) ΔT 3개 평균 ≤ 0.1, (c) CPU flops ≤ 5M + validate. 통과 중 seed 7·8 평균 최저 추천, 최선 단일 함께 보고.
- 오전(~09:00)까지 끝나지 않은 부분은 끝난 데까지만 보고.
- 04:06 3단계 완료 (실패 0). r2_w04: mock 5.557 (r1_w04 대비 시드 짝 −0.029 [−0.046, −0.012]), R_G 0.157, ΔT x0 −0.031 → 통과. 후보 r2_w04_s7 (5.552), FX x1, x2 + 후보 파일 (mock 0·7·8).
- 참고: grab_loop 가 01:18 큐가 잠깐 비었을 때 종료 → 03:20 에 재시작 (그 사이 GPU 2개로 진행).
- 04:30 모든 작업 완료 (실패 0). grab_loop 중지, heart-dec 잡 4개 scancel (1147782 1147584 1148370 1148520). 남은 잡 rt_hold 1093869 (손대지 않음).
- 최종 2 (seed 7·8): 후보 6개 모두 (a)(b)(c) 통과. 평균 최저 r2_w04_s7 5.632 (− 현재 −0.190 [−0.220, −0.160]) → 추천 (최선 단일도 같음).
  짝 차이: − ens5_r1_w04 −0.021*, − r1_w04_s6 −0.038*, − ens5_sched −0.061*. r2_w04_s7 ΔT −0.028 +0.026 −0.015, CPU flops 890,575, validate PASS, md5 709b92b0…
- 최종 1 (seed 5·6, 3단계 전): r1_w04_s6 5.624 (− 현재 −0.185) 최저, ens5_r1_w04 5.631, d2_r1_w04_s5 5.646, ens5_sched 5.665.
- 허용 경로 grep (12/16–17 작업 스크립트 78개 + make_tasks7.py, smoke7.sh, analyze_h7.py): entries/candidates/ 의 우리 후보 폴더만, --entry-opp 0건, cji0718/soeun2537 0건. submissions/ mtime 11/05 그대로.
- results/48_selfplay_rl.md 작성, 49_H_summary.md 첫 줄·표·추천 갱신. 제출·commit 없음.

## 2026-12-17 제출 브랜치 준비 (사용자 요청)
- 사용자 결정: 최종 제출 정책 = h5_mix3_spx_sched_s7 (발표 흐름 기준. 성능 최고 r2_w04_s7 대신).
- ~/HEART-submit 에서 로컬 upstream/main(ad122db, fetch 안 함)으로 브랜치 submit4-calmdown-zye 생성 → submissions/calmdown-zye/{entry.bin, entry.toml} 교체
  (entry.bin md5 26ed0f7e04169eaf0ccf88cdbef27e16, 이전 f1_sched_s8 f7380e84…). validate.py 통과 (890,575 flops). commit 053a8fc, origin 에 push.
- PR 생성은 사용자가 GitHub 에서 직접.
