"""HEART 멀티에이전트 학습: Self-Play + 상대 Pool(League) + MAPPO(CTDE) + Belief 보조학습.

사용한 방법론 (모두 잘 알려진 MARL 기법)
    1) Parameter-sharing self-play (IPPO/MAPPO 계열)
       - 4좌석 core 환경(heart.make)을 그대로 쓰고, '학습자' 좌석이 여러 개면 같은 네트워크가
         모든 좌석을 둔다. 모든 학습자 좌석의 경험이 한 정책의 업데이트에 쓰인다.
    2) Fictitious self-play 스타일 상대 Pool (PSRO / AlphaStar League 의 단순화 버전)
       - 일정 update 마다 현재 정책을 snapshot 으로 Pool 에 저장한다.
       - match 시작마다 각 좌석을 {학습자, 과거 snapshot, rule bot(easy/medium/hard)} 중에서 샘플링.
       - 자기 자신만 상대하면 생기는 전략 순환/과적합(non-stationarity)을 완화한다.
    3) MAPPO 의 CTDE (Centralized Training, Decentralized Execution)
       - Actor(제출되는 정책): 자기 관측만 사용  → 리더보드 규칙 준수
       - Critic(학습 때만 사용): 네 명의 손패 전체(privileged info)까지 입력 → value 분산 감소
    4) Belief 보조학습 (auxiliary loss)
       - Actor trunk 에서 "아직 안 나온 각 카드가 상대 3명 중 누구 손에 있는가"를 예측.
       - 정답 라벨은 학습 때만 사용, 입력에는 쓰지 않음. → 표현 학습 보조 + belief 정확도 분석 가능

좌석 코드 (seats: int32[4])
    0      = 학습자 (현재 파라미터, 경험 수집 대상)
    1,2,3  = rule bot easy / medium / hard
    4+k    = Pool 의 k 번째 snapshot

실행 예) HEART 폴더에서
    # 동작 확인 (CPU 가능, 수 분)
    python my_project/train_marl.py --num-envs 32 --rollout-len 64 --updates 6 \
        --eval-every 3 --eval-matches 32 --snapshot-every 2 --out runs/marl_smoke

    # 본 학습 (GPU, 기존 PPO 체크포인트에서 이어서 시작하면 빠름)
    python my_project/train_marl.py --init-actor runs/abs_deal_s0/params_final.pkl \
        --updates 3000 --seed 0 --out runs/marl_s0

    # ablation 예: centralized critic 끄기 / belief 끄기 / self-play 만
    python my_project/train_marl.py --critic local     --out runs/marl_localV_s0
    python my_project/train_marl.py --belief-coef 0    --out runs/marl_nobelief_s0
    python my_project/train_marl.py --p-self 1 --p-pool 0 --p-rule 0 --out runs/selfplay_only_s0

출력 (runs/<이름>/)
    log.csv          update 별 지표 (학습 곡선)
    config.json      설정 (재현용)
    params_*.pkl     actor 파라미터만 저장 → export_entry.py, watch_policy.py 에 그대로 사용 가능
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from heart.classic import observe_classic  # noqa: E402
from heart.classic_single_agent import ClassicSingleAgentObservation  # noqa: E402
import hearts_net  # noqa: E402
from hearts_net import EMBED, QS, _apply, _dense, encode_context, init_bfuse, init_seq  # noqa: E402
from hearts_net import forward as actor_forward  # noqa: E402
from hearts_net import init_params as init_actor_params  # noqa: E402
from train_ppo import NEG, log_prob_entropy, make_evaluator  # noqa: E402

RULES = ("easy", "medium", "hard")
PASS_POLICIES = tuple(heart.make_rule_pass_policy(t) for t in RULES)
PLAY_POLICIES = tuple(heart.make_rule_policy(t) for t in RULES)
CRITIC_DIM = 296 + 4 * 52  # 관측 context + 네 명 손패(나 기준 회전)
LOCAL_DIM = 296


# ================================================================ 네트워크
def init_params(key, init_actor=None, arch=None):
    """{"actor": hearts_net 과 같은 구조 + belief head, "critic": 중앙 critic}.

    actor 는 hearts_net.forward 와 호환 → 저장한 actor 를 export_entry.py 로 바로 제출 가능.
    """
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    actor = dict(init_actor) if init_actor is not None else init_actor_params(k1, **(arch or {}))
    actor["belief"] = _dense(k2, actor["trunk2"]["w"].shape[1], 52 * 3, scale=0.1)  # = EMBED (기본 구조)
    critic = {
        "c1": _dense(k3, CRITIC_DIM, 512),
        "c2": _dense(k4, 512, 256),
        "c3": _dense(k5, 256, 1, scale=0.01),
    }
    return {"actor": actor, "critic": critic}


def actor_logits(actor, obs):
    """현재 phase 의 마스킹된 logits, 길이 286 으로 통일.

    예) PLAY 단계: [0.4, NEG(불법), 1.1, ... 13칸, NEG × 273]
    """
    pass_logits, play_logits, _ = actor_forward(actor, obs)
    is_pass = obs.match.phase == heart.PASS
    pass_l = jnp.where(obs.pass_action_mask, pass_logits, NEG)
    play_l = jnp.where(obs.play_action_mask, play_logits, NEG)
    play_l = jnp.concatenate([play_l, jnp.full(286 - 13, NEG)])
    return jnp.where(is_pass, pass_l, play_l)


def belief_logits(actor, obs, stop_trunk=0.0):
    """공개 관측만으로 카드 위치 예측 → [52, 3] (상대 1=왼쪽, 2=맞은편, 3=오른쪽).

    예) 출력 softmax 의 Q♠ 행 = [0.10, 0.70, 0.20] → "맞은편이 Q♠를 가졌을 확률 70%"
    """
    ctx = encode_context(obs)
    h = jax.nn.relu(_apply(actor["trunk1"], ctx))
    h = jax.nn.relu(_apply(actor["trunk2"], h))
    h = jnp.where(stop_trunk > 0, jax.lax.stop_gradient(h), h)
    return _apply(actor["belief"], h).reshape(52, 3)


def critic_value(critic, x, mode):
    """mode='central': [context, 네 명 손패] 사용 / 'local': context 만 (나머지 0)."""
    if mode == "local":
        x = x.at[LOCAL_DIM:].set(0.0)
    h = jax.nn.relu(_apply(critic["c1"], x))
    h = jax.nn.relu(_apply(critic["c2"], h))
    return _apply(critic["c3"], h)[0]


# ================================================================ 관측 / 라벨
def seat_obs(state, p):
    """core 상태에서 좌석 p 가 보는 관측 (제출 계약과 같은 형식).

    손패 슬롯 = 현재 들고 있는 카드 오름차순, 빈 칸 -1.
    예) hands[p] 에 2♣(0), 7♦(18), Q♠(36) ... → play_hand_cards = [0, 18, 36, ..., -1]
    """
    hand = jnp.nonzero(state.game.hands[p], size=13, fill_value=-1)[0].astype(jnp.int8)
    match = observe_classic(state, p)
    safe = jnp.clip(hand.astype(jnp.int32), 0, 51)
    return ClassicSingleAgentObservation(
        match=match,
        pass_hand_cards=hand,
        play_hand_cards=hand,
        pass_action_mask=match.pass_action_mask,
        play_action_mask=(hand >= 0) & match.play_action_mask[safe],
    )


def critic_input(state, obs, p):
    """중앙 critic 입력: 관측 context [296] + 나 기준으로 회전한 네 명 손패 [4×52]."""
    hands = jnp.roll(state.game.hands.astype(jnp.float32), -p, axis=0).reshape(-1)
    return jnp.concatenate([encode_context(obs), hands])


def belief_target(state, p):
    """카드별 정답 위치 (나 기준 상대 번호 0/1/2), 예측 대상이 아니면 -1.

    예) Q♠가 왼쪽 사람(p+1) 손에 있으면 target[36] = 0
        내 손에 있거나 이미 나온 카드면 -1 (loss 에서 제외)
    """
    hands = state.game.hands  # [4, 52] bool
    owner = jnp.argmax(hands, axis=0)
    held = hands.any(axis=0)
    rel = (owner - p) % 4
    return jnp.where(held & (rel != 0), rel - 1, -1).astype(jnp.int32)


def slot_to_core(obs, a):
    """정책의 슬롯 행동 → core 환경 행동. PASS 는 조합 ID 그대로, PLAY 는 카드 ID."""
    card = obs.play_hand_cards[jnp.minimum(a, 12)].astype(jnp.int32)
    return jnp.where(obs.match.phase == heart.PASS, a, card)


def rule_action(state, p, key, tier):
    """rule bot (tier 0/1/2 = easy/medium/hard) 의 core 행동."""
    ob = observe_classic(state, p)
    pass_b = tuple((lambda _, f=f: f(ob, key)) for f in PASS_POLICIES)
    play_b = tuple((lambda _, f=f: f(ob.game, key)) for f in PLAY_POLICIES)
    return jax.lax.cond(
        ob.phase == heart.PASS,
        lambda _: jax.lax.switch(tier, pass_b, None),
        lambda _: jax.lax.switch(tier, play_b, None),
        None,
    ).astype(jnp.int32)


# ================================================================ 좌석 샘플링 (League)
def sample_seats(key, n_pool, cfg, opp_probs=None):
    """match 시작 때 4좌석 구성 샘플링. 최소 1좌석은 학습자.

    예) p_self=0.4, p_pool=0.3, p_rule=0.3 → seats = [0, 5, 3, 0]
        (P0 학습자, P1 snapshot#1, P2 rule-hard, P3 학습자)
    --opp-sampler pfsp (E1): 학습자 아닌 좌석은 확률 pfsp_self 로 학습자, 나머지는 후보 분포 opp_probs
        후보 k: 0..pool_size-1 = snapshot 슬롯, pool_size+0/1/2 = rule easy/medium/hard
    """
    k1, k2, k3, k4 = jax.random.split(key, 4)
    anchor = jax.random.randint(k1, (), 0, 4)
    if getattr(cfg, "opp_sampler", "mix") == "pfsp":
        is_self = jax.random.uniform(k2, (4,)) < cfg.pfsp_self
        cand = jax.random.categorical(k3, jnp.log(opp_probs + 1e-30), shape=(4,))
        code = jnp.where(cand < cfg.pool_size, 4 + cand, 1 + cand - cfg.pool_size)
        code = jnp.where(is_self, 0, code)
        return code.at[anchor].set(0).astype(jnp.int32)
    p_x, p_e = getattr(cfg, "p_x", 0.0), getattr(cfg, "p_entry", 0.0)
    if p_x > 0 or p_e > 0:   # H2/H3: 좌석마다 확률 p_x 로 exploiter, p_entry 로 다른 팀 entry, 나머지는 기존 비율
        base = jnp.array([cfg.p_self, cfg.p_pool, cfg.p_rule])
        base = base / base.sum() * (1.0 - p_x - p_e)
        probs = jnp.concatenate([base, jnp.array([p_x, p_e])])
        kind = jax.random.choice(k2, 5, (4,), p=probs)
        tier = jax.random.categorical(k3, jnp.log(jnp.array(cfg.rule_weights)), shape=(4,))
        snap = jax.random.randint(k4, (4,), 0, n_pool)
        xi = jax.random.randint(jax.random.fold_in(k4, 1), (4,), 0, max(cfg.n_x, 1))
        code = jnp.where(kind == 0, 0, jnp.where(kind == 1, 4 + snap, 1 + tier))
        code = jnp.where(kind == 3, 4 + cfg.pool_size + xi, code)
        code = jnp.where(kind == 4, 4 + cfg.pool_size + cfg.n_x, code)
        return code.at[anchor].set(0).astype(jnp.int32)
    probs = jnp.array([cfg.p_self, cfg.p_pool, cfg.p_rule])
    kind = jax.random.choice(k2, 3, (4,), p=probs / probs.sum())
    tier = jax.random.categorical(k3, jnp.log(jnp.array(cfg.rule_weights)), shape=(4,))
    snap = jax.random.randint(k4, (4,), 0, n_pool)
    code = jnp.where(kind == 0, 0, jnp.where(kind == 1, 4 + snap, 1 + tier))
    return code.at[anchor].set(0).astype(jnp.int32)


# ================================================================ 보상
def shape_rewards(kind, deal_scores, completed):
    """deal 종료 step 에서 4좌석 각각의 보상 [4] (나머지 step 은 0).

    예) deal_scores = [3, 0, 0, 23]
        abs  → [-0.115, 0, 0, -0.885]
        rel  → 각자 (상대 평균 - 내 벌점)/26
        pair → 각자 상대 3명과의 1:1 승패 합 / 3
    """
    d = deal_scores.astype(jnp.float32)
    if kind == "abs":
        r = -d / 26.0
    elif kind == "rel":
        r = -(d - (d.sum() - d) / 3.0) / 26.0
    elif kind == "pair":
        r = jnp.sign(d[None, :] - d[:, None]).sum(-1) / 3.0
    else:
        raise ValueError(kind)
    return jnp.where(completed, r, 0.0)


# ================================================================ Rollout
def legal_logp(logits):
    legal = logits > NEG / 2
    return jnp.where(legal, jax.nn.log_softmax(logits), NEG), legal


def ref_logprobs(aux, obs, logits):
    """F2 기준 정책 π_ref 의 log 확률 [286] (합법 행동 위). logits = 학습 정책의 마스킹된 logits (합법 여부용).
    aux 에 'ref' 가 없으면 균등, 'ref2' 가 있으면 0.5·π_ref + 0.5·π_ref2 혼합."""
    legal = logits > NEG / 2
    if "ref" not in aux:
        return jnp.where(legal, -jnp.log(legal.sum().astype(jnp.float32)), NEG)
    l1 = jax.nn.log_softmax(jnp.where(legal, actor_logits(aux["ref"], obs), NEG))
    if "ref2" in aux:
        l2 = jax.nn.log_softmax(jnp.where(legal, actor_logits(aux["ref2"], obs), NEG))
        l1 = jnp.logaddexp(l1, l2) - jnp.log(2.0)
    return jnp.where(legal, l1, NEG)


def kl_to(logits, logq):
    """KL(π || q), q 는 log 확률 [286] (합법 행동 위 정확 계산)."""
    legal = logits > NEG / 2
    logp = jax.nn.log_softmax(logits)
    p = jnp.where(legal, jnp.exp(logp), 0.0)
    return jnp.where(legal, p * (logp - logq), 0.0).sum()


DEAL_MAX_STEPS = 56  # 한 deal 의 core step 수: 패스 4 + 카드 52 (hold deal 은 52)


def tree_where(c, a, b):
    """배치 bool c [N] 에 따라 pytree a/b 선택 (각 leaf 의 뒤쪽 축으로 broadcast)."""
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(c.reshape(c.shape + (1,) * (x.ndim - c.ndim)), x, y), a, b)


ENTRY_CALL = None   # H2/H3: --entry-opp 가 있으면 main 에서 설정 (관측 1개 → pass[286], play[13])


def make_entry_call(path):
    """entry.bin → vmap 안에서 부를 수 있는 함수. export 된 graph 는 batching rule 이 없으므로
    custom_vmap 으로 '배치째 한 번 호출' 하게 한다 (직접 호출과 출력 차이 < 1e-5 확인)."""
    import heart.contest as contest
    from jax.custom_batching import custom_vmap
    sub_ = contest.load_submission(open(path, "rb").read(), os.path.basename(os.path.dirname(path)))

    @custom_vmap
    def f(ob):
        return jax.tree_util.tree_map(lambda x: x[0], sub_.call(jax.tree_util.tree_map(lambda x: x[None], ob)))

    @f.def_vmap
    def fv(axis_size, in_batched, ob):
        ob = jax.tree_util.tree_map(lambda x, b: x if b else jnp.broadcast_to(x, (axis_size,) + x.shape), ob, in_batched[0])
        return sub_.call(ob), (True, True)
    return f


def make_rollout(cfg):
    core = heart.make("classic-v0")
    K = cfg.pool_size + 3  # E1 후보 수 (snapshot 슬롯 + rule 3종)

    def act_and_step(params, pool, n_pool, aux, beta, state, seats, key):
        """한 env 에서 현재 차례 좌석이 행동하고 core.step. (reset 은 호출한 쪽에서)"""
        key, k_learn, k_snap, k_rule, k_seat, k_reset = jax.random.split(key, 6)
        p = state.active_player.astype(jnp.int32)
        code = seats[p]
        obs = seat_obs(state, p)

        # 학습자 행동
        logits = actor_logits(params["actor"], obs)
        a_learn = jax.random.categorical(k_learn, logits)
        logp, _ = log_prob_entropy(logits, a_learn)
        cx = critic_input(state, obs, p)
        value = critic_value(params["critic"], cx, cfg.critic)

        # snapshot 상대 행동 (Pool 에서 해당 파라미터를 꺼내 샘플링)
        snap_params = jax.tree_util.tree_map(lambda P: P[jnp.maximum(code - 4, 0)], pool)
        snap_logits = actor_logits(snap_params, obs)
        a_snap = jax.random.categorical(k_snap, snap_logits)
        if cfg.fixed_opp_greedy:  # G4: 리더보드처럼 argmax 로 두는 고정 상대
            a_snap = jnp.argmax(snap_logits)

        is_learner = code == 0
        is_rule = (code >= 1) & (code <= 3)
        slot = jnp.where(is_learner, a_learn, a_snap)
        if ENTRY_CALL is not None:   # H2/H3: 다른 팀 entry 좌석 (리더보드처럼 마스킹 후 argmax)
            e_pass, e_play = ENTRY_CALL(obs)
            e_l = jnp.where(obs.match.phase == heart.PASS, jnp.where(obs.pass_action_mask, e_pass, NEG),
                            jnp.concatenate([jnp.where(obs.play_action_mask, e_play, NEG), jnp.full(286 - 13, NEG)]))
            slot = jnp.where(code == 4 + cfg.pool_size + cfg.n_x, jnp.argmax(e_l), slot)
        a_rule = rule_action(state, p, k_rule, jnp.clip(code - 1, 0, 2))
        action = jnp.where(is_rule, a_rule, slot_to_core(obs, slot))

        next_state, _, _, terminated, info = core.step(state, action)
        completed = info.deal_completed
        rewards = shape_rewards(cfg.reward, info.deal_scores, completed)  # [4]
        kl_tok = jnp.float32(0.0)
        if cfg.kl_in_reward:  # F2: r ← r − β·(log π(a|o) − log π_ref(a|o)), 학습자 결정만
            logq = ref_logprobs(aux, obs, logits)
            kl_tok = jnp.where(is_learner, logp - logq[a_learn], 0.0)
            rewards = rewards.at[p].add(-beta * kl_tok)
        done = (completed | terminated) if cfg.horizon == "deal" else terminated

        # 학습자 좌석들의 실제 벌점 기록 (모니터링용)
        learner_seats = (seats == 0).astype(jnp.float32)
        learner_pen = jnp.where(completed, (info.deal_scores * learner_seats).sum(), 0.0)
        learner_cnt = jnp.where(completed, learner_seats.sum(), 0.0)

        # ---- 진단/새 기능용 기록 (기본 학습에는 영향 없음)
        d = info.deal_scores.astype(jnp.float32)
        rule_seat = (seats >= 1) & (seats <= 3)
        opp_seat = seats != 0
        # E1: 학습자 좌석 i vs 비학습자 좌석 j 의 deal 승패 (낮은 벌점이 승, 같으면 0.5)
        cand = jnp.where(seats >= 4, seats - 4, cfg.pool_size + seats - 1)
        out_ij = jnp.where(d[:, None] < d[None, :], 1.0, jnp.where(d[:, None] == d[None, :], 0.5, 0.0))
        pair = ((seats == 0)[:, None] & opp_seat[None, :]).astype(jnp.float32)
        if cfg.n_x or ENTRY_CALL is not None:   # H2: exploiter/entry 좌석은 PFSP 진단 후보에서 제외
            oh = jax.nn.one_hot(jnp.clip(cand, 0, K - 1), K) * (opp_seat & (seats < 4 + cfg.pool_size))[:, None]
        else:
            oh = jax.nn.one_hot(jnp.clip(cand, 0, K - 1), K) * opp_seat[:, None]
        win_k = jnp.where(completed, ((out_ij * pair).sum(0)[:, None] * oh).sum(0), 0.0)
        cnt_k = jnp.where(completed, (pair.sum(0)[:, None] * oh).sum(0), 0.0)
        # E5: 이 결정을 내린 좌석 기준 상대 3명 중 rule bot 비율
        c1 = (rule_seat.sum() - rule_seat[p]).astype(jnp.float32) / 3.0
        others = jnp.arange(4) != p
        mix4 = jnp.stack([((seats == 1) & others).sum(), ((seats == 2) & others).sum(),
                          ((seats == 3) & others).sum(), ((~rule_seat) & others).sum()]).astype(jnp.float32) / 3.0
        # moon: 성공 = 학습자 좌석이 shooter, 시도 = 성공 또는 (아무도 성공 안 했고 raw 벌점 ≥ 20)
        moon = info.moon_shooter.astype(jnp.int32)
        ls = seats == 0
        succ = ls & (jnp.arange(4) == moon)
        att = succ | (ls & (moon < 0) & (info.deal_scores >= 20))
        moon_succ = jnp.where(completed, succ.sum(), 0).astype(jnp.float32)
        moon_att = jnp.where(completed, att.sum(), 0).astype(jnp.float32)

        tr = dict(
            obs=obs, cx=cx, action=a_learn, logp=logp, value=value,
            seat=p, learner=is_learner.astype(jnp.float32), rewards=rewards, done=done,
            belief=belief_target(state, p),
            learner_pen=learner_pen.astype(jnp.float32), learner_cnt=learner_cnt,
            win_k=win_k, cnt_k=cnt_k, c1=c1, mix4=mix4, kl_tok=kl_tok,
            n_rule=rule_seat.sum().astype(jnp.float32), n_opp=opp_seat.sum().astype(jnp.float32),
            moon_succ=moon_succ, moon_att=moon_att,
            completed=completed, deal_scores=d, valid=jnp.float32(1.0),
        )
        return next_state, terminated, tr, key, k_seat, k_reset

    def env_step(params, pool, n_pool, opp_probs, aux, beta, carry, _):
        """기본 모드: env 마다 독립. match 종료 → 새 match + 새 좌석 구성 (기존과 같은 RNG 순서)."""
        state, seats, key = carry
        next_state, terminated, tr, key, k_seat, k_reset = act_and_step(
            params, pool, n_pool, aux, beta, state, seats, key)
        reset_state, _ = core.reset(k_reset)
        next_state = jax.tree_util.tree_map(
            lambda a, b: jnp.where(terminated, a, b), reset_state, next_state
        )
        seats = jnp.where(terminated, sample_seats(k_seat, n_pool, cfg, opp_probs), seats)
        return (next_state, seats, key), tr

    def last_values_fn(params, states):
        # 마지막 상태에서 4좌석 각각의 bootstrap value [N, 4]
        def last_values(state):
            def one(p):
                obs = seat_obs(state, p)
                return critic_value(params["critic"], critic_input(state, obs, p), cfg.critic)
            return jax.vmap(one)(jnp.arange(4))
        return jax.vmap(last_values)(states)

    def rollout(params, pool, n_pool, opp_probs, carry, aux, beta):
        step = jax.vmap(partial(env_step, params, pool, n_pool, opp_probs, aux, beta), in_axes=(0, None))
        carry, traj = jax.lax.scan(lambda c, x: step(c, x), carry, None, length=cfg.rollout_len)
        return carry, traj, last_values_fn(params, carry[0])

    def rollout_group(params, pool, n_pool, opp_probs, carry, aux, beta):
        """E3 그룹 모드: env 를 G 개씩 묶어 같은 deal(같은 key·좌석 구성)을 독립적으로 진행.

        - 그룹 구성원은 같은 core key 로 시작 → 손패·패스 방향·이후 deal 의 손패까지 동일
          (core 의 다음 deal 은 state.rng_key 로만 섞임 → 행동과 무관). 행동 key 는 env 마다 다름.
        - 한 deal 의 step 수가 고정(56/52)이라 그룹은 deal 경계에서 항상 같이 움직인다.
        - rollout 안에서 deal 이 끝나지 못하면 시작하지 않고 idle (deal 단위 horizon, 잘린 deal 없음)
        - 그룹 중 한 env 라도 match 가 끝나면 그룹 전체를 새 match 로 reset (같은 key, 같은 좌석)
        """
        G, L = cfg.group_size, cfg.rollout_len
        astep = jax.vmap(partial(act_and_step, params, pool, n_pool, aux, beta))

        def rep(x):
            return jnp.repeat(x, G, axis=0)

        def body(c, t):
            state, seats, keys, fresh, idle = c
            idle = idle | (fresh & (L - t < DEAL_MAX_STEPS))
            nstate, term, tr, nkeys, k_seat, k_reset = astep(state, seats, keys)
            nstate = tree_where(idle, state, nstate)
            completed = tr["completed"] & ~idle
            term = term & ~idle
            gterm = rep(term.reshape(-1, G).any(1))
            rs, _ = jax.vmap(core.reset)(k_reset[::G])
            rseats = jax.vmap(lambda k: sample_seats(k, n_pool, cfg, opp_probs))(k_seat[::G])
            nstate = tree_where(gterm, jax.tree_util.tree_map(rep, rs), nstate)
            nseats = jnp.where(gterm[:, None], rep(rseats), seats)
            fresh = jnp.where(idle, fresh, completed)
            live = (~idle).astype(jnp.float32)
            tr = dict(tr)
            for k_ in ("learner", "rewards", "learner_pen", "learner_cnt", "win_k", "cnt_k",
                       "moon_succ", "moon_att", "n_rule", "n_opp"):
                v = tr[k_]
                tr[k_] = v * live.reshape(live.shape + (1,) * (v.ndim - 1))
            tr["done"] = tr["done"] & ~idle
            tr["completed"] = completed
            tr["valid"] = live
            return (nstate, nseats, nkeys, fresh, jnp.zeros_like(idle) | idle), tr

        state, seats, keys, fresh = carry
        c0 = (state, seats, keys, fresh, jnp.zeros_like(fresh))
        (state, seats, keys, fresh, _), traj = jax.lax.scan(body, c0, jnp.arange(L))
        carry = (state, seats, keys, fresh)
        return carry, traj, last_values_fn(params, state)

    def init_carry(key_env, key_seat, n_pool, opp_probs):
        N = cfg.num_envs
        env_keys = jax.random.split(jax.random.key(cfg.seed + 10_000), N)
        if cfg.adv == "group":
            G = cfg.group_size
            assert N % G == 0, "num_envs 는 group_size 의 배수여야 함"
            states, _ = jax.vmap(core.reset)(jax.random.split(key_env, N // G))
            states = jax.tree_util.tree_map(lambda x: jnp.repeat(x, G, axis=0), states)
            seats = jax.vmap(lambda k: sample_seats(k, n_pool, cfg, opp_probs))(
                jax.random.split(key_seat, N // G))
            seats = jnp.repeat(seats, G, axis=0)
            return (states, seats, env_keys, jnp.ones(N, bool))
        states, _ = jax.vmap(core.reset)(jax.random.split(key_env, N))
        seats = jax.vmap(lambda k: sample_seats(k, n_pool, cfg, opp_probs))(
            jax.random.split(key_seat, N))
        return (states, seats, env_keys)

    return core, (rollout_group if cfg.adv == "group" else rollout), init_carry


def group_advantage(traj, cfg):
    """E3: 그 deal 의 내 최종 벌점 d 를 같은 그룹(G 개 복제)의 같은 좌석 평균과 비교.

    adv = -(d - mean_G d)/26  (Dr. GRPO)   또는   -(d - mean_G d)/(std_G d + 1e-6)  (GRPO, --group-std)
    deal 의 모든 결정에 같은 값. → (adv [T,N], silent [T,N] = 그룹 결과가 모두 같았는지)
    """
    G = cfg.group_size

    def back(carry, x):
        ds, c = x
        carry = jnp.where(c[:, None], ds, carry)
        return carry, carry

    T, N = traj["completed"].shape
    _, ds_t = jax.lax.scan(back, jnp.zeros((N, 4)), (traj["deal_scores"], traj["completed"]),
                           reverse=True)                      # [T, N, 4] 이 step 이 속한 deal 의 벌점
    g = ds_t.reshape(T, N // G, G, 4)
    mu = jnp.repeat(g.mean(2), G, axis=1)                     # [T, N, 4]
    sd = jnp.repeat(g.std(2), G, axis=1)
    pick = lambda x: jnp.take_along_axis(x, traj["seat"][..., None], -1)[..., 0]
    d_me, mu_me, sd_me = pick(ds_t), pick(mu), pick(sd)
    if cfg.group_std:
        adv = -(d_me - mu_me) / (sd_me + 1e-6)
    else:
        adv = -(d_me - mu_me) / 26.0
    silent = (sd_me == 0).astype(jnp.float32)
    return adv, silent


def multi_seat_gae(traj, last_v, lam):
    """좌석별 GAE (γ=1). 한 env 에서 4좌석이 번갈아 두므로 좌석마다 자기 결정 사이의 보상을 누적.

    역방향 scan 의 carry (좌석별): 다음 결정의 gae, 다음 결정의 value, 그 사이 누적 보상
    예) 좌석 2 가 t=10 에 두고, 다음 결정이 t=14, t=12 에 deal 이 끝나 보상 -0.5
        → t=12 에서 done 이므로 t=14 쪽과 연결을 끊고, adv_10 = -0.5 + 0 - V_10
    """
    acted = jax.nn.one_hot(traj["seat"], 4) * traj["learner"][..., None]  # [T, N, 4]

    def back(carry, x):
        gae_n, v_n, r_acc = carry
        r, done, act, v = x
        reset = done[:, None]
        gae_n = jnp.where(reset, 0.0, gae_n)
        v_n = jnp.where(reset, 0.0, v_n)
        r_acc = jnp.where(reset, 0.0, r_acc) + r
        vt = v[:, None]
        g = r_acc + v_n - vt + lam * gae_n
        adv = (g * act).sum(-1)
        hit = act > 0
        return (jnp.where(hit, g, gae_n), jnp.where(hit, vt, v_n), jnp.where(hit, 0.0, r_acc)), adv

    init = (jnp.zeros_like(last_v), last_v, jnp.zeros_like(last_v))
    _, adv = jax.lax.scan(
        back, init, (traj["rewards"], traj["done"], acted, traj["value"]), reverse=True
    )
    return adv, adv + traj["value"]


# ================================================================ 업데이트
def exact_kl(logits, ref_logits):
    """합법 행동 위에서 정확히 계산한 KL(π || π_ref). logits 는 불법 행동이 NEG 로 마스킹된 길이 286.

    ref_logits=None → π_ref = 합법 행동 균등 분포: KL = log|A| - H(π)
    """
    legal = logits > NEG / 2
    logp = jax.nn.log_softmax(logits)
    p = jnp.where(legal, jnp.exp(logp), 0.0)
    if ref_logits is None:
        logq = -jnp.log(legal.sum().astype(jnp.float32))
    else:
        logq = jax.nn.log_softmax(jnp.where(legal, ref_logits, NEG))
    return jnp.where(legal, p * (logp - logq), 0.0).sum()


def make_update(cfg, tx):
    """aux (update 인자, 고정 또는 host 에서 갱신):
        E2/F2: "ref" (π_ref actor), "ref2" (혼합 시 두 번째)
        E5/F1: "t1" (rule 전문가, rule-hard 또는 전체 rule), "t2" (리그 전문가), 선택 "te"/"tm" (easy/medium 전문가), "t3" (세 번째)
    coefs (update 마다 host 에서 계산한 스칼라): ent, kl, kl_pass, opd, pg_w, pre(belief 사전학습 단계 1/0), beta(KL-in-reward)
    """
    _, rollout, _ = make_rollout(cfg)
    clip_lo, clip_hi = 1 - cfg.clip, 1 + (cfg.clip_high if cfg.clip_high is not None else cfg.clip)

    def masked_mean(x, m):
        return (x * m).sum() / jnp.maximum(m.sum(), 1.0)

    def teacher_kl(logits, tl):
        """reverse: KL(π_θ || π_T) / forward: KL(π_T || π_θ). 합법 행동 위 정확 계산."""
        if cfg.opd_dir == "forward":
            return exact_kl(tl, logits)
        return exact_kl(logits, tl)

    def opd_terms(params_logits, b, aux):
        obs, mix4 = b["obs"], b["mix4"]                       # mix4 = [easy, medium, hard, 비rule]/3
        names = ["t1", "t2"] + [k for k in ("te", "tm", "t3") if k in aux]
        tl = {k: jax.vmap(partial(actor_logits, aux[k]))(obs) for k in names}
        kl = {k: jax.vmap(teacher_kl)(params_logits, tl[k]) for k in names}
        if cfg.opd_weight == "table":
            if "te" in aux:   # rule bot 종류별 전문가
                w = {"te": mix4[:, 0], "tm": mix4[:, 1], "t1": mix4[:, 2]}
            else:
                w = {"t1": mix4[:, 0] + mix4[:, 1] + mix4[:, 2]}
            nonrule = mix4[:, 3]
            if "t3" in aux:
                w.update(t2=0.5 * nonrule, t3=0.5 * nonrule)
            else:
                w["t2"] = nonrule
        elif cfg.opd_weight == "half":
            w = {k: jnp.full(mix4.shape[0], 1.0 / len(names)) for k in names}
        else:  # maxprob: 그 상태에서 가장 확신하는(최대 행동 확률이 가장 큰) teacher 하나
            conf = jnp.stack([jax.nn.softmax(tl[k]).max(-1) for k in names], -1)
            pick = jax.nn.one_hot(conf.argmax(-1), len(names))
            w = {k: pick[:, i] for i, k in enumerate(names)}
        opd = sum(w[k] * kl[k] for k in w)
        return opd, kl

    def loss_fn(params, b, coefs, aux):
        m = b["learner"]
        logits = jax.vmap(partial(actor_logits, params["actor"]))(b["obs"])
        logp, ent = jax.vmap(log_prob_entropy)(logits, b["action"])
        ratio = jnp.exp(logp - b["logp"])
        adv = b["adv"]
        mu = masked_mean(adv, m)
        sd = jnp.sqrt(masked_mean((adv - mu) ** 2, m)) + 1e-8
        adv = (adv - mu) / sd
        if cfg.pg_loss == "cispo":
            w = jax.lax.stop_gradient(jnp.clip(ratio, clip_lo, clip_hi))
            pg = -masked_mean(w * adv * logp, m)
        else:
            pg = -masked_mean(jnp.minimum(ratio * adv, jnp.clip(ratio, clip_lo, clip_hi) * adv), m)
        clipped = ((ratio < clip_lo) & (adv < 0)) | ((ratio > clip_hi) & (adv > 0))
        clip_frac = masked_mean(clipped.astype(jnp.float32), m)
        value = jax.vmap(lambda x: critic_value(params["critic"], x, cfg.critic))(b["cx"])
        v_loss = 0.5 * masked_mean((value - b["ret"]) ** 2, m)
        entropy = masked_mean(ent, m)
        approx_kl = masked_mean((ratio - 1) - jnp.log(ratio), m)

        # belief 보조 loss (사전학습 단계에서는 계수 1, trunk 로 gradient 차단)
        bcoef = jnp.where(coefs["pre"] > 0, 1.0, cfg.belief_coef)
        if cfg.belief_coef > 0 or cfg.belief_pretrain > 0:
            bl = jax.vmap(lambda o: belief_logits(params["actor"], o, coefs["pre"]))(b["obs"])  # [B, 52, 3]
            tgt = b["belief"]
            valid = (tgt >= 0).astype(jnp.float32)
            logp_b = jax.nn.log_softmax(bl)
            ce = -jnp.take_along_axis(logp_b, jnp.maximum(tgt, 0)[..., None], -1)[..., 0]
            b_loss = (ce * valid).sum() / jnp.maximum(valid.sum(), 1.0)
            hit = (bl.argmax(-1) == tgt) * valid
            b_acc = hit.sum() / jnp.maximum(valid.sum(), 1.0)
            b_acc_qs = hit[:, QS].sum() / jnp.maximum(valid[:, QS].sum(), 1.0)   # Q♠ 위치 정확도
        else:
            b_loss = b_acc = b_acc_qs = jnp.float32(0.0)
            bcoef = 0.0

        loss = coefs["pg_w"] * pg + cfg.vf_coef * v_loss - coefs["ent"] * entropy + bcoef * b_loss

        kl_ref = jnp.float32(0.0)
        if cfg.kl_ref != "none" and not cfg.kl_in_reward:
            logq = jax.vmap(partial(ref_logprobs, aux))(b["obs"], logits)
            kls = jax.vmap(kl_to)(logits, logq)
            is_pass = (b["obs"].match.phase == heart.PASS)
            a_coef = jnp.where(is_pass, coefs["kl_pass"], coefs["kl"])
            kl_ref = masked_mean(kls, m)
            loss = loss + masked_mean(a_coef * kls, m)

        kl_t1 = kl_t2 = opd = jnp.float32(0.0)
        if cfg.opd != "none":
            opd_v, kl = opd_terms(logits, b, aux)
            opd = masked_mean(opd_v, m)
            kl_t1, kl_t2 = masked_mean(kl["t1"], m), masked_mean(kl["t2"], m)
            loss = loss + coefs["opd"] * opd
        return loss, (pg, v_loss, entropy, approx_kl, b_loss, b_acc, b_acc_qs, clip_frac, kl_ref, kl_t1, kl_t2, opd)

    @jax.jit
    def update(params, opt_state, pool, n_pool, opp_probs, carry, key, coefs, aux):
        carry, traj, last_v = rollout(params, pool, n_pool, opp_probs, carry, aux, coefs["beta"])
        adv, ret = multi_seat_gae(traj, last_v, cfg.gae_lambda)
        silent = jnp.zeros_like(adv)
        if cfg.adv == "group":
            adv, silent = group_advantage(traj, cfg)

        keys = ("obs", "cx", "action", "logp", "learner", "belief", "c1", "mix4")
        data = {k: traj[k] for k in keys}
        data.update(adv=adv, ret=ret)
        data = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)
        n = cfg.rollout_len * cfg.num_envs
        mb = n // cfg.minibatches

        def epoch(state, k):
            perm = jax.random.permutation(k, n)

            def minibatch(state, idx):
                params, opt_state = state
                batch = jax.tree_util.tree_map(lambda x: x[idx], data)
                (_, aux_out), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, coefs, aux)
                updates, opt_state = tx.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), aux_out

            idxs = perm[: mb * cfg.minibatches].reshape(cfg.minibatches, mb)
            return jax.lax.scan(minibatch, state, idxs)

        (params, opt_state), out = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, cfg.epochs)
        )
        (pg, v_loss, ent, kl, b_loss, b_acc, b_acc_qs, clip_frac, kl_ref, kl_t1, kl_t2, opd) = \
            jax.tree_util.tree_map(lambda x: x.mean(), out)
        if cfg.kl_in_reward:
            kl_ref = (traj["kl_tok"] * traj["learner"]).sum() / jnp.maximum(traj["learner"].sum(), 1.0)
        lc = jnp.maximum(traj["learner_cnt"].sum(), 1.0)
        lm = traj["learner"]
        metrics = dict(
            train_penalty=traj["learner_pen"].sum() / lc,
            learner_frac=traj["learner"].mean(),
            pg_loss=pg, v_loss=v_loss, entropy=ent, approx_kl=kl,
            belief_loss=b_loss, belief_acc=b_acc, belief_acc_qs=b_acc_qs,
            clip_frac=clip_frac, kl_ref=kl_ref, kl_t1=kl_t1, kl_t2=kl_t2, opd_loss=opd,
            moon_succ=traj["moon_succ"].sum() / lc, moon_att=traj["moon_att"].sum() / lc,
            rule_opp_frac=traj["n_rule"].sum() / jnp.maximum(traj["n_opp"].sum(), 1.0),
            silent_frac=(silent * lm).sum() / jnp.maximum(lm.sum(), 1.0),
            valid_frac=traj["valid"].mean(),
            win_k=traj["win_k"].sum((0, 1)), cnt_k=traj["cnt_k"].sum((0, 1)),
        )
        return params, opt_state, carry, metrics

    return update


def pfsp_probs(x, valid, pmin):
    """E1: p(k) ∝ (1 - x_k)^2 (유효 후보만), 모든 유효 후보에 최소 pmin 보장.

    예) x = [0.5, 0.8, 0.3(rule-easy?)] → (1-x)^2 = [0.25, 0.04, 0.49] → 정규화 후 pmin 바닥
    """
    w = np.where(valid, (1.0 - x) ** 2, 0.0)
    nv = valid.sum()
    base = w / w.sum() if w.sum() > 0 else valid / nv
    floor = min(pmin, 1.0 / nv)
    return np.where(valid, floor + (1.0 - nv * floor) * base, 0.0).astype(np.float32)


def load_actor(path):
    with open(path, "rb") as f:
        p = pickle.load(f)
    keys = tuple(init_actor_params(jax.random.key(0)).keys()) + tuple(k for k in hearts_net.EXTRA_TRUNK if k in p) + (("ens",) if "ens" in p else ())
    return {k: jax.tree_util.tree_map(jnp.asarray, p[k]) for k in keys}


# ================================================================ main
def main():
    p = argparse.ArgumentParser()
    # 방법론 옵션
    p.add_argument("--critic", default="central", choices=["central", "local"],
                   help="central = MAPPO(CTDE, 손패 전체 사용) / local = 일반 PPO critic")
    p.add_argument("--belief-coef", type=float, default=0.1, help="0 이면 belief 보조학습 끔")
    p.add_argument("--p-self", type=float, default=0.4, help="좌석이 학습자(self-play)일 확률")
    p.add_argument("--p-pool", type=float, default=0.3, help="좌석이 과거 snapshot 일 확률")
    p.add_argument("--p-rule", type=float, default=0.3, help="좌석이 rule bot 일 확률")
    p.add_argument("--rule-weights", type=float, nargs=3, default=[0.2, 0.3, 0.5],
                   help="rule bot easy/medium/hard 샘플링 비율")
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--snapshot-every", type=int, default=50)
    p.add_argument("--reward", default="abs", choices=["abs", "rel", "pair"])
    p.add_argument("--horizon", default="deal", choices=["deal", "match"])
    # ---- 12월 실험 옵션 (기본값 = 기존 동작)
    p.add_argument("--opp-sampler", default="mix", choices=["mix", "pfsp"],
                   help="E1: pfsp = 승률 기반 상대 추출 p(k) ∝ (1-x_k)^2")
    p.add_argument("--pfsp-self", type=float, default=0.0, help="E1: 상대 좌석이 현재 정책일 확률 (변형 b = 0.2)")
    p.add_argument("--pfsp-beta", type=float, default=0.99, help="E1: x_k EMA 계수 (update 당)")
    p.add_argument("--pfsp-pmin", type=float, default=0.05, help="E1: 후보별 최소 확률")
    p.add_argument("--kl-ref", default="none", choices=["none", "uniform", "ckpt", "mix", "ema", "snap"],
                   help="E2: KL(π||π_ref) 정규화의 기준 정책")
    p.add_argument("--kl-coef", type=float, default=0.0, help="E2: α")
    p.add_argument("--kl-ref-ckpt", default=None, help="E2(ii): π_ref 체크포인트")
    p.add_argument("--opd", default="none", choices=["none", "only", "add"],
                   help="E5: multi-teacher on-policy distillation (only = PPO 손실 없이)")
    p.add_argument("--opd-coef", type=float, default=1.0, help="E5: λ")
    p.add_argument("--teacher-rule", default=None, help="E5: T1 (rule bot 전문가) 체크포인트")
    p.add_argument("--teacher-league", default=None, help="E5: T2 (학습 정책 전문가) 체크포인트")
    p.add_argument("--adv", default="gae", choices=["gae", "group"], help="E3: group = 같은 deal 복제 baseline")
    p.add_argument("--group-size", type=int, default=4, help="E3: G")
    p.add_argument("--group-std", action="store_true", help="E3: 그룹 표준편차로 나눔 (GRPO), 없으면 Dr. GRPO")
    p.add_argument("--clip-high", type=float, default=None, help="E4: ratio 상한 = 1 + clip_high (DAPO 0.28)")
    p.add_argument("--pg-loss", default="ppo", choices=["ppo", "cispo"], help="E4")
    p.add_argument("--resume", action="store_true", help="out/state.pkl 이 있으면 이어서 학습")
    # ---- F 실험 옵션 (기본값 = 기존 동작)
    p.add_argument("--kl-ref-ckpt2", default=None, help="F2 mix: 두 번째 기준 정책 (0.5·0.5 혼합)")
    p.add_argument("--kl-ema", type=float, default=0.995, help="F2 ema: π_ref 파라미터 = EMA(현재 정책), update 당 계수")
    p.add_argument("--kl-snap-every", type=int, default=250, help="F2 snap: π_ref 를 이 간격마다 현재 정책으로 교체")
    p.add_argument("--kl-coef-final", type=float, default=None, help="F2: α 를 학습 끝까지 선형으로 이 값까지 변화")
    p.add_argument("--kl-coef-pass", type=float, default=None, help="F2: 패스 결정에만 쓰는 α (없으면 kl-coef)")
    p.add_argument("--kl-in-reward", action="store_true", help="F2: KL 을 손실 대신 보상에 (r − β·log π/π_ref)")
    p.add_argument("--opd-coef-final", type=float, default=None, help="F1: λ schedule (선형)")
    p.add_argument("--opd-weight", default="table", choices=["table", "half", "maxprob"], help="F1 teacher 가중")
    p.add_argument("--opd-dir", default="reverse", choices=["reverse", "forward"], help="F1 KL 방향")
    p.add_argument("--teacher-easy", default=None, help="F1: rule-easy 전문가 (있으면 rule 종류별 teacher)")
    p.add_argument("--teacher-medium", default=None, help="F1: rule-medium 전문가")
    p.add_argument("--teacher-third", default=None, help="F1: 세 번째 teacher (비 rule 좌석 몫을 T2 와 반씩)")
    p.add_argument("--fixed-opp", default=None,
                   help="G4 착취 실험: Pool 을 이 체크포인트 하나로 고정하고 snapshot 을 끈다 (--p-self 0 --p-pool 1 --p-rule 0 과 함께)")
    p.add_argument("--fixed-opp-greedy", action="store_true", help="G4: Pool 상대를 argmax(결정적)로 행동")
    p.add_argument("--x-opp", nargs="*", default=[], help="H2: exploiter 체크포인트들 (상대 좌석 후보에 추가)")
    p.add_argument("--p-x", type=float, default=0.0, help="H2: 좌석이 exploiter 일 확률 (나머지 p_self/p_pool/p_rule 비율 유지)")
    p.add_argument("--entry-opp", default=None, help="H2/H3: 다른 팀 entry.bin (허용 목록만) 을 상대 좌석 후보에 추가")
    p.add_argument("--p-entry", type=float, default=0.0, help="H2/H3: 좌석이 --entry-opp 일 확률")
    p.add_argument("--stop-at", type=int, default=0, help="H2: 이 update 에서 state 저장 후 종료 (주기적 exploiter 갱신용, --resume 과 함께)")
    p.add_argument("--init-state", default=None, help="state.pkl 의 전체 params(actor+critic)로 시작 (F1 distill→PPO)")
    p.add_argument("--belief-input", default="none", choices=["none", "stopgrad", "grad"], help="F3: belief 확률을 정책 입력으로")
    p.add_argument("--belief-pretrain", type=int, default=0, help="F3: RL 전 belief head 지도학습 update 수 (updates 에 포함)")
    p.add_argument("--seq", action="store_true", help="F4: 트릭 기록 Transformer 인코더 추가")
    # PPO 하이퍼파라미터
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-len", type=int, default=128)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=3e-5)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-final", type=float, default=0.002)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--init-actor", default=None, help="train_ppo.py 체크포인트에서 시작")
    # H1 모델 크기 (--init-actor 가 없을 때만 사용; 기본값 = 기존 구조)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--head-hidden", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    # 평가/저장
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-matches", type=int, default=512)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--out", default=None)
    cfg = p.parse_args()

    out = cfg.out or f"runs/marl_{cfg.critic}_b{cfg.belief_coef}_s{cfg.seed}"
    os.makedirs(out, exist_ok=True)
    state_path = os.path.join(out, "state.pkl")
    resuming = cfg.resume and os.path.exists(state_path)
    with open(os.path.join(out, "config.json" if not resuming else "config_resume.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)
    print(f"[config] {vars(cfg)}\n[device] {jax.devices()}\n[out] {out}", flush=True)

    key = jax.random.key(cfg.seed)
    key, k_init, k_env, k_seat = jax.random.split(key, 4)
    init_actor = None
    if cfg.init_actor:
        with open(cfg.init_actor, "rb") as f:
            init_actor = pickle.load(f)
        print(f"[init] actor ← {cfg.init_actor}")
    params = init_params(k_init, init_actor, dict(hidden=cfg.hidden, embed=cfg.embed, head=cfg.head_hidden, depth=cfg.depth))
    if cfg.belief_input != "none":
        hearts_net.BELIEF_STOPGRAD = cfg.belief_input == "stopgrad"
        if "bfuse" not in params["actor"]:
            params["actor"]["bfuse"] = init_bfuse(jax.random.fold_in(k_init, 11))
    if cfg.seq and "seq" not in params["actor"]:
        params["actor"]["seq"] = init_seq(jax.random.fold_in(k_init, 12))
    if cfg.init_state:
        with open(cfg.init_state, "rb") as f:
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(f)["params"])
        print(f"[init] 전체 params ← {cfg.init_state}")

    aux = {}
    if cfg.kl_ref in ("ckpt", "mix"):
        aux["ref"] = load_actor(cfg.kl_ref_ckpt)
        print(f"[kl-ref] π_ref ← {cfg.kl_ref_ckpt}")
    if cfg.kl_ref == "mix":
        aux["ref2"] = load_actor(cfg.kl_ref_ckpt2)
        print(f"[kl-ref] π_ref2 ← {cfg.kl_ref_ckpt2} (0.5·0.5 혼합)")
    if cfg.kl_ref in ("ema", "snap"):
        aux["ref"] = jax.tree_util.tree_map(jnp.array, params["actor"])  # 시작 = 현재 정책
    if cfg.opd != "none":
        aux["t1"] = load_actor(cfg.teacher_rule)
        aux["t2"] = load_actor(cfg.teacher_league)
        print(f"[opd] T1 ← {cfg.teacher_rule}\n[opd] T2 ← {cfg.teacher_league}")
        for k, pth in (("te", cfg.teacher_easy), ("tm", cfg.teacher_medium), ("t3", cfg.teacher_third)):
            if pth:
                aux[k] = load_actor(pth)
                print(f"[opd] {k} ← {pth}")

    total_steps = cfg.updates * cfg.epochs * cfg.minibatches
    lr = optax.linear_schedule(cfg.lr, cfg.lr_final, total_steps)
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr))
    opt_state = tx.init(params)

    # 상대 Pool: 처음엔 초기 actor 로 채움, snapshot 마다 순환 덮어쓰기
    pool = jax.tree_util.tree_map(lambda x: jnp.stack([x] * cfg.pool_size), params["actor"])
    n_pool, snap_count = 1, 0
    if cfg.fixed_opp:
        fixed = load_actor(cfg.fixed_opp)
        pool = jax.tree_util.tree_map(lambda x: jnp.stack([x] * cfg.pool_size), fixed)
        print(f"[fixed-opp] Pool ← {cfg.fixed_opp} (snapshot 없음)")
    cfg.n_x = len(cfg.x_opp)
    assert not (cfg.p_x > 0 and cfg.n_x == 0), "--p-x 에는 --x-opp 필요"
    assert not (cfg.p_entry > 0 and not cfg.entry_opp), "--p-entry 에는 --entry-opp 필요"
    xstack = None
    if cfg.n_x:   # exploiter 들을 Pool 뒤에 붙임: 좌석 코드 4+pool_size+j
        xs = [load_actor(x) for x in cfg.x_opp]
        for x in xs:
            x["belief"] = params["actor"]["belief"]   # 행동에는 안 쓰임 (pytree 모양 맞춤)
        xstack = jax.tree_util.tree_map(lambda *v: jnp.stack(v), *xs)
        print(f"[x-opp] exploiter {cfg.n_x}개, p_x={cfg.p_x}: {cfg.x_opp}")
    if cfg.entry_opp:
        global ENTRY_CALL
        ENTRY_CALL = make_entry_call(cfg.entry_opp)
        print(f"[entry-opp] {cfg.entry_opp}, p_entry={cfg.p_entry}")

    def pool_all(pool):
        return pool if xstack is None else jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), pool, xstack)
    K = cfg.pool_size + 3
    pfsp_x = np.full(K, 0.5, np.float32)  # E1: 학습 정책이 후보 k 보다 벌점이 낮을 확률 (EMA)

    def cand_valid(n_pool):
        v = np.zeros(K, bool)
        v[:n_pool] = True
        v[cfg.pool_size:] = True
        return v

    def opp_probs_now():
        return jnp.asarray(pfsp_probs(pfsp_x, cand_valid(n_pool), cfg.pfsp_pmin))

    start_u = 1
    if resuming:
        with open(state_path, "rb") as f:
            st = pickle.load(f)
        params, opt_state, pool = jax.tree_util.tree_map(jnp.asarray, (st["params"], st["opt_state"], st["pool"]))
        n_pool, snap_count, pfsp_x = st["n_pool"], st["snap_count"], st["pfsp_x"]
        key = jax.random.wrap_key_data(st["key"])
        start_u = st["u"] + 1
        if "aux_ref" in st:
            aux["ref"] = jax.tree_util.tree_map(jnp.asarray, st["aux_ref"])
        # env 상태는 저장하지 않음 → 새로 시작 (seed+u 로 결정)
        k_env, k_seat = jax.random.split(jax.random.key(cfg.seed * 7919 + st["u"]), 2)
        print(f"[resume] update {st['u']} 부터 이어서", flush=True)

    core, _, init_carry = make_rollout(cfg)
    carry = init_carry(k_env, k_seat, n_pool, opp_probs_now())

    update = make_update(cfg, tx)
    eval_hard = make_evaluator("hard", cfg.eval_matches)
    eval_medium = make_evaluator("medium", cfg.eval_matches)

    fields = ["update", "decisions", "train_penalty", "eval_hard", "eval_hard_se", "eval_medium",
              "eval_medium_se", "entropy", "pg_loss", "v_loss", "approx_kl", "belief_loss",
              "belief_acc", "learner_frac", "pool_size", "seconds",
              "clip_frac", "kl_ref", "kl_t1", "kl_t2", "opd_loss", "moon_succ", "moon_att",
              "rule_opp_frac", "silent_frac", "valid_frac", "belief_acc_qs"]
    log_path = os.path.join(out, "log.csv")
    pfsp_path = os.path.join(out, "pfsp.csv")
    if not resuming:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)
        if cfg.opp_sampler == "pfsp":
            with open(pfsp_path, "w", newline="") as f:
                csv.writer(f).writerow(["update", "rule_opp_frac"] + [f"x{k}" for k in range(K)]
                                       + [f"p{k}" for k in range(K)] + [f"n{k}" for k in range(K)])

        h, hs = eval_hard(params["actor"])
        print(f"[eval] update 0 | vs hard×3 = {h:.3f} ± {hs:.3f}", flush=True)
    start = time.time()
    for u in range(start_u, cfg.updates + 1):
        frac = (u - 1) / max(cfg.updates - 1, 1)
        ent_coef = cfg.ent_coef + frac * (cfg.ent_coef_final - cfg.ent_coef)
        key, k = jax.random.split(key)
        probs = opp_probs_now()
        pre = u <= cfg.belief_pretrain
        kl_c = cfg.kl_coef if cfg.kl_coef_final is None else cfg.kl_coef + frac * (cfg.kl_coef_final - cfg.kl_coef)
        opd_c = cfg.opd_coef if cfg.opd_coef_final is None else cfg.opd_coef + frac * (cfg.opd_coef_final - cfg.opd_coef)
        coefs = dict(
            ent=jnp.float32(0.0 if pre else ent_coef),
            kl=jnp.float32(0.0 if pre else kl_c),
            kl_pass=jnp.float32(0.0 if pre else (cfg.kl_coef_pass if cfg.kl_coef_pass is not None else kl_c)),
            opd=jnp.float32(0.0 if pre else opd_c),
            pg_w=jnp.float32(0.0 if (pre or cfg.opd == "only") else 1.0),
            pre=jnp.float32(1.0 if pre else 0.0),
            beta=jnp.float32(kl_c if cfg.kl_in_reward else 0.0),
        )
        params, opt_state, carry, m = update(
            params, opt_state, pool_all(pool), jnp.int32(n_pool), probs, carry, k, coefs, aux
        )
        if cfg.kl_ref == "ema":
            aux["ref"] = jax.tree_util.tree_map(lambda r, x: cfg.kl_ema * r + (1 - cfg.kl_ema) * x,
                                                aux["ref"], params["actor"])
        elif cfg.kl_ref == "snap" and u % cfg.kl_snap_every == 0:
            aux["ref"] = jax.tree_util.tree_map(jnp.array, params["actor"])
        win_k, cnt_k = np.asarray(m.pop("win_k")), np.asarray(m.pop("cnt_k"))
        m = {k_: float(v) for k_, v in m.items()}

        if cfg.opp_sampler == "pfsp":
            seen = cnt_k > 0
            rate = np.where(seen, win_k / np.maximum(cnt_k, 1e-9), 0.0)
            pfsp_x = np.where(seen, cfg.pfsp_beta * pfsp_x + (1 - cfg.pfsp_beta) * rate, pfsp_x)
            pfsp_x = pfsp_x.astype(np.float32)
            if u % 10 == 0 or u == 1:
                with open(pfsp_path, "a", newline="") as f:
                    csv.writer(f).writerow([u, f"{m['rule_opp_frac']:.4f}"]
                                           + [f"{v:.4f}" for v in pfsp_x]
                                           + [f"{v:.4f}" for v in np.asarray(probs)]
                                           + [int(v) for v in cnt_k])

        if u % cfg.snapshot_every == 0 and not cfg.fixed_opp:
            slot = snap_count % cfg.pool_size
            pool = jax.tree_util.tree_map(lambda P, x: P.at[slot].set(x), pool, params["actor"])
            snap_count += 1
            n_pool = min(snap_count, cfg.pool_size)
            pfsp_x[slot] = 0.5  # 새 snapshot 은 현재 정책과 같음 → 승률 0.5 에서 다시 시작

        h = hs = md = mds = ""
        if u % cfg.eval_every == 0 or u == cfg.updates:
            h, hs = eval_hard(params["actor"])
            md, mds = eval_medium(params["actor"])
        row = [u, u * cfg.num_envs * cfg.rollout_len, m["train_penalty"], h, hs, md, mds,
               m["entropy"], m["pg_loss"], m["v_loss"], m["approx_kl"], m["belief_loss"],
               m["belief_acc"], m["learner_frac"], n_pool, time.time() - start,
               m["clip_frac"], m["kl_ref"], m["kl_t1"], m["kl_t2"], m["opd_loss"],
               m["moon_succ"], m["moon_att"], m["rule_opp_frac"], m["silent_frac"], m["valid_frac"],
               m["belief_acc_qs"]]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        if u % 10 == 0 or h != "" or u == start_u:
            msg = (f"[upd {u:5d}] pen={m['train_penalty']:.3f} ent={m['entropy']:.3f} "
                   f"kl={m['approx_kl']:.4f} v={m['v_loss']:.4f} "
                   f"belief_acc={m['belief_acc']:.3f} learner={m['learner_frac']:.2f} "
                   f"pool={n_pool} clip={m['clip_frac']:.3f} rule_opp={m['rule_opp_frac']:.2f} "
                   f"t={time.time()-start:.0f}s")
            if cfg.kl_ref != "none":
                msg += f" kl_ref={m['kl_ref']:.4f}"
            if cfg.opd != "none":
                msg += f" kl_T1={m['kl_t1']:.4f} kl_T2={m['kl_t2']:.4f}"
            if cfg.adv == "group":
                msg += f" silent={m['silent_frac']:.3f} valid={m['valid_frac']:.3f}"
            if h != "":
                msg += f" | EVAL hard {h:.3f}±{hs:.3f}, medium {md:.3f}±{mds:.3f}"
            print(msg, flush=True)

        if u % cfg.save_every == 0 or u == cfg.updates or u == cfg.stop_at:
            with open(os.path.join(out, f"params_{u:06d}.pkl"), "wb") as f:
                pickle.dump(jax.device_get(params["actor"]), f)
            st = dict(u=u, params=jax.device_get(params), opt_state=jax.device_get(opt_state),
                      pool=jax.device_get(pool), n_pool=n_pool, snap_count=snap_count,
                      pfsp_x=pfsp_x, key=np.asarray(jax.random.key_data(key)))
            if cfg.kl_ref in ("ema", "snap"):
                st["aux_ref"] = jax.device_get(aux["ref"])
            with open(state_path + ".tmp", "wb") as f:
                pickle.dump(st, f)
            os.replace(state_path + ".tmp", state_path)
        if cfg.stop_at and u == cfg.stop_at and u < cfg.updates:
            print(f"[stop-at] update {u} 에서 state 저장 후 종료 (--resume 으로 이어서)", flush=True)
            return
    with open(os.path.join(out, "params_final.pkl"), "wb") as f:
        pickle.dump(jax.device_get(params["actor"]), f)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
