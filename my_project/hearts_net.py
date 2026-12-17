"""HEART 정책 네트워크: 관측 → 특징 벡터 → (pass_logits[286], play_logits[13], value).

모든 함수는 "배치 없는 관측 1개"를 받는다. 배치는 바깥에서 jax.vmap 으로 처리한다.

구조 요약
    context = encode_context(obs)            # [296]  손패·공개 이력·점수 등
    h       = trunk(context)                 # [128]
    play    = 슬롯별 점수 head(h, 슬롯 카드특징)  # [13]   내 손패 13칸 각각의 점수
    pass    = 슬롯별 점수 head 를 3장씩 합산      # [286]  13C3 조합 점수 = 세 장 점수의 합
    value   = value head(h)                  # 스칼라

입력에는 상대 손패(omniscient state)를 쓰지 않는다. 관측(ClassicSingleAgentObservation)만 사용.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import heart
from heart.classic import PASS_COMBINATIONS

N_CARDS = 52
COMBOS = jnp.asarray(PASS_COMBINATIONS)  # [286, 3] 슬롯 인덱스 조합
QS = heart.QUEEN_OF_SPADES  # 36 (♠=2, Q=10 → 2*13+10)
HEARTS = 3

CONTEXT_DIM = 296
SLOT_DIM = 63
HIDDEN = 256
EMBED = 128
HEAD_HIDDEN = 64


# ---------------------------------------------------------------- 카드 유틸
def multi_hot(cards):
    """카드 ID 배열 → 52차원 0/1 벡터. -1(빈 칸)은 무시.

    예) multi_hot([0, 36, -1]) → 2♣(0)와 Q♠(36) 위치만 1.0 인 [52] 벡터
    """
    cards = jnp.asarray(cards).reshape(-1).astype(jnp.int32)
    idx = jnp.where(cards >= 0, cards, N_CARDS)  # -1 → 범위 밖 → drop
    return jnp.zeros(N_CARDS, jnp.float32).at[idx].set(1.0, mode="drop")


def one_hot_or_zero(x, n):
    """x 가 0..n-1 이면 one-hot, 음수면 전부 0.

    예) one_hot_or_zero(2, 4) → [0,0,1,0],  one_hot_or_zero(-1, 4) → [0,0,0,0]
    """
    return jnp.where(x >= 0, jax.nn.one_hot(jnp.maximum(x, 0), n), 0.0)


def suit_of(c):
    return c // 13  # ♣0 ♦1 ♠2 ♥3


def rank_of(c):
    return c % 13  # 2=0 ... A=12


# ---------------------------------------------------------------- void 추론
def infer_voids(game):
    """공개 이력에서 '어떤 좌석이 어떤 무늬가 없는지'를 추론한다. → [4 좌석, 4 무늬] (절대 좌석)

    규칙: 선 카드의 무늬를 따르지 않은 플레이어는 그 무늬가 없다(void).
    좌석 복원: 완료된 trick 은 승자가 '선 무늬 중 최고 랭크'를 낸 사람이므로
              leader = (winner - 승자의 플레이 순서) % 4 로 거꾸로 계산한다.

    예) trick 3 이 ♦ 리드인데 2번째로 낸 사람이 ♣를 냈다 → 그 좌석의 ♦ void = 1
    """
    hist = game.trick_history.astype(jnp.int32)  # [13, 4] 플레이 순서, -1 = 미진행
    winners = game.trick_winners.astype(jnp.int32)  # [13]

    def per_trick(cards, winner):
        valid = (cards[0] >= 0) & (winner >= 0)
        suits = suit_of(cards)
        lead = suits[0]
        eff = jnp.where(suits == lead, rank_of(cards), -1)
        win_pos = jnp.argmax(eff)
        leader = (winner - win_pos) % 4
        seats = (leader + jnp.arange(4)) % 4
        off = valid & (cards >= 0) & (suits != lead)
        return seats, lead, off

    seats, leads, off = jax.vmap(per_trick)(hist, winners)  # [13,4], [13], [13,4]
    voids = jnp.zeros((4, 4), jnp.float32)
    voids = voids.at[seats, jnp.broadcast_to(leads[:, None], seats.shape)].max(
        off.astype(jnp.float32)
    )

    # 진행 중인 trick (leader 는 관측에 직접 있음)
    cur = game.current_trick.astype(jnp.int32)
    cur_suits = suit_of(cur)
    cur_lead = cur_suits[0]
    cur_seats = (game.leader + jnp.arange(4)) % 4
    cur_off = (cur[0] >= 0) & (cur >= 0) & (cur_suits != cur_lead)
    voids = voids.at[cur_seats, jnp.full(4, cur_lead)].max(cur_off.astype(jnp.float32))
    return voids


# ---------------------------------------------------------------- 특징
def encode_context(obs):
    """관측 → 테이블 전체 상황 벡터 [296]. 좌석 정보는 '나=0' 기준으로 회전한다.

    예) 내가 좌석 2 이고 match_scores=[10, 40, 5, 70] 이면
        회전 후 [5, 70, 10, 40] (나, 왼쪽, 맞은편, 오른쪽) → /100
    """
    m = obs.match
    g = m.game
    me = g.player

    hand = g.hand.astype(jnp.float32)  # [52]
    played = jnp.clip(multi_hot(g.trick_history) + multi_hot(g.current_trick), 0, 1)
    trick = multi_hot(g.current_trick)  # [52]
    passed = multi_hot(m.cards_passed)  # [52]
    received = multi_hot(m.cards_received)  # [52]

    lead_card = g.current_trick[0].astype(jnp.int32)
    lead_suit = one_hot_or_zero(jnp.where(lead_card >= 0, suit_of(lead_card), -1), 4)
    position = jax.nn.one_hot(g.trick_position, 4)
    trick_points = (trick * jnp.where(jnp.arange(52) // 13 == HEARTS, 1.0, 0.0)).sum()
    trick_points = (trick_points + 13.0 * trick[QS]) / 26.0

    voids = jnp.roll(infer_voids(g), -me, axis=0)[1:].reshape(-1)  # 상대 3명 × 4무늬 = 12
    penalties = jnp.roll(g.penalties.astype(jnp.float32), -me) / 26.0
    match_scores = jnp.roll(m.match_scores.astype(jnp.float32), -me) / 100.0
    pass_dir = jax.nn.one_hot(m.pass_direction, 4)
    is_pass = (m.phase == heart.PASS).astype(jnp.float32)[None]
    trick_idx = (g.trick_index.astype(jnp.float32) / 13.0)[None]
    broken = g.hearts_broken.astype(jnp.float32)[None]

    ctx = jnp.concatenate(
        [
            hand, played, trick, passed, received,  # 260
            lead_suit, position, trick_points[None], voids,  # 4+4+1+12
            penalties, match_scores, pass_dir,  # 12
            is_pass, trick_idx, broken,  # 3
        ]
    )
    return ctx


def slot_features(slot_cards, hand, played, lead_suit_idx):
    """손패 13칸 각각의 카드 특징 [13, 63].

    예) 슬롯 카드가 ♠K(37)이고 ♠A가 아직 안 나왔으면
        higher_out = 1/12 → "이 카드보다 높은 ♠가 아직 1장 남았다" (Q♠ 받을 위험 판단에 유용)
    """
    cards = slot_cards.astype(jnp.int32)
    valid = cards >= 0
    safe = jnp.maximum(cards, 0)
    suits, ranks = suit_of(safe), rank_of(safe)

    onehot = jax.vmap(lambda c: multi_hot(c[None]))(cards)  # [13, 52]
    suit_oh = jax.nn.one_hot(suits, 4)
    unseen = (1.0 - hand) * (1.0 - played)  # 내 손에도 없고 아직 안 나온 카드

    def count_out(s, r):
        same = jnp.arange(52) // 13 == s
        higher = same & (jnp.arange(52) % 13 > r)
        lower = same & (jnp.arange(52) % 13 < r)
        mine = (hand * same).sum()
        return (unseen * higher).sum() / 12.0, (unseen * lower).sum() / 12.0, mine / 13.0

    higher_out, lower_out, mine_in_suit = jax.vmap(count_out)(suits, ranks)
    feats = jnp.concatenate(
        [
            onehot, suit_oh,
            (ranks / 12.0)[:, None],
            (suits == HEARTS)[:, None].astype(jnp.float32),
            (safe == QS)[:, None].astype(jnp.float32),
            (suits == lead_suit_idx)[:, None].astype(jnp.float32),
            higher_out[:, None], lower_out[:, None], mine_in_suit[:, None],
        ],
        axis=-1,
    )
    return feats * valid[:, None]


# ---------------------------------------------------------------- 네트워크
def _dense(key, n_in, n_out, scale=1.0):
    w = jax.random.normal(key, (n_in, n_out)) * scale * jnp.sqrt(2.0 / n_in)
    return {"w": w, "b": jnp.zeros(n_out)}


EXTRA_TRUNK = ("trunk1b", "trunk1c")  # H1: 3층/4층 trunk 의 추가 hidden→hidden 층 (없으면 기존 2층)


def init_params(key, hidden=HIDDEN, embed=EMBED, head=HEAD_HIDDEN, depth=2):
    """기본값(hidden 256, embed 128, head 64, depth 2) = 기존 구조와 완전히 같은 키·모양·난수.
    depth 3 → trunk1b (hidden→hidden) 추가, depth 4 → trunk1c 도 추가 (H1 모델 크기 실험)."""
    k = jax.random.split(key, 9)
    p = {
        "trunk1": _dense(k[0], CONTEXT_DIM, hidden),
        "trunk2": _dense(k[1], hidden, embed),
        "play1": _dense(k[2], embed + SLOT_DIM, head),
        "play2": _dense(k[3], head, 1, scale=0.01),
        "pass1": _dense(k[4], embed + SLOT_DIM, head),
        "pass2": _dense(k[5], head, 1, scale=0.01),
        "v1": _dense(k[6], embed, head),
        "v2": _dense(k[7], head, 1, scale=0.01),
    }
    for i, name in enumerate(EXTRA_TRUNK[: max(0, depth - 2)]):
        p[name] = _dense(jax.random.fold_in(k[8], i), hidden, hidden)
    return p


def arch_of(params):
    """params → (hidden, embed, head, depth). 예) 기존 구조 → (256, 128, 64, 2)"""
    return (int(params["trunk1"]["w"].shape[1]), int(params["trunk2"]["w"].shape[1]),
            int(params["play1"]["w"].shape[1]), 2 + sum(n in params for n in EXTRA_TRUNK))


def _apply(layer, x):
    return x @ layer["w"] + layer["b"]


def forward(params, obs):
    """배치 없는 관측 1개 → (pass_logits[286], play_logits[13], value).

    마스킹은 하지 않은 raw logits 를 반환한다 (마스킹은 호출하는 쪽 책임).
    예) play_logits = [0.3, -1.2, ..., 0.8]  →  play_action_mask 와 함께 써야 함
    """
    if "ens" in params:   # 12/14 앙상블: params["ens"] = 같은 구조 정책 K개를 쌓은 것 → logit 평균 (키가 없으면 기존 경로)
        pl, ql, v = jax.vmap(lambda q: forward(q, obs))(params["ens"])
        return pl.mean(0), ql.mean(0), v.mean(0)
    ctx = encode_context(obs)
    h = jax.nn.relu(_apply(params["trunk1"], ctx))
    for name in EXTRA_TRUNK:   # H1: 3층 이상일 때만 (키가 없으면 기존과 같은 경로)
        if name in params:
            h = jax.nn.relu(_apply(params[name], h))
    h = jax.nn.relu(_apply(params["trunk2"], h))
    # ---- 선택 모듈 (키가 없으면 기존과 완전히 같은 경로)
    if "bfuse" in params:   # F3: 예측한 상대 손패 확률 [3×52] 을 특징에 더함 (잔차, 작은 초기값)
        h = h + _apply(params["bfuse"], belief_features(params, h, obs))
    if "seq" in params:     # F4: 트릭 기록 토큰 시퀀스를 작은 Transformer 로 인코딩해 더함
        h = h + seq_encode(params["seq"], obs)

    hand = obs.match.game.hand.astype(jnp.float32)
    g = obs.match.game
    played = jnp.clip(multi_hot(g.trick_history) + multi_hot(g.current_trick), 0, 1)
    lead_card = g.current_trick[0].astype(jnp.int32)
    lead_suit_idx = jnp.where(lead_card >= 0, suit_of(lead_card), -1)

    def slot_scores(prefix, slot_cards):
        feats = slot_features(slot_cards, hand, played, lead_suit_idx)  # [13, 63]
        x = jnp.concatenate([jnp.broadcast_to(h, (13, h.shape[-1])), feats], axis=-1)
        x = jax.nn.relu(_apply(params[prefix + "1"], x))
        return _apply(params[prefix + "2"], x)[:, 0]  # [13]

    play_logits = slot_scores("play", obs.play_hand_cards)
    pass_scores = slot_scores("pass", obs.pass_hand_cards)
    pass_logits = pass_scores[COMBOS].sum(-1)  # [286] = 세 슬롯 점수의 합

    v = jax.nn.relu(_apply(params["v1"], h))
    value = _apply(params["v2"], v)[0]
    return pass_logits, play_logits, value


# ---------------------------------------------------------------- F3: belief 를 정책 입력으로
BELIEF_STOPGRAD = True  # 학습 때만 의미 (train_marl 이 설정). 추론 결과에는 영향 없음


def belief_features(params, h, obs):
    """trunk 출력 h 로 belief head 를 돌려 '아직 안 보인 카드'의 상대 3명 위치 확률 [156].
    내 손패·이미 나온 카드 칸은 0. 예) Q♠ 행 = [0.1, 0.7, 0.2] (왼쪽/맞은편/오른쪽)"""
    g = obs.match.game
    played = jnp.clip(multi_hot(g.trick_history) + multi_hot(g.current_trick), 0, 1)
    unseen = (1.0 - g.hand.astype(jnp.float32)) * (1.0 - played)
    hb = jax.lax.stop_gradient(h) if BELIEF_STOPGRAD else h
    p = jax.nn.softmax(_apply(params["belief"], hb).reshape(52, 3), -1) * unseen[:, None]
    p = jax.lax.stop_gradient(p) if BELIEF_STOPGRAD else p
    return p.reshape(-1)


def init_bfuse(key):
    return _dense(key, 52 * 3, EMBED, scale=0.01)


# ---------------------------------------------------------------- F4: 트릭 기록 Transformer
SEQ_D, SEQ_FF, SEQ_HEADS = 32, 64, 2


def seq_tokens(obs):
    """공개된 카드 → 토큰 [52] (카드 id, 나 기준 상대 좌석 0..3, 유효 여부). 위치 = trick*4 + 낸 순서.
    완료된 trick 은 승자와 낸 순서로 좌석 복원(infer_voids 와 같은 규칙), 진행 중 trick 은 leader 사용."""
    g = obs.match.game
    me = g.player
    hist = g.trick_history.astype(jnp.int32)  # [13, 4]
    winners = g.trick_winners.astype(jnp.int32)

    def per_trick(cards, winner):
        suits = suit_of(cards)
        eff = jnp.where(suits == suits[0], rank_of(cards), -1)
        leader = (winner - jnp.argmax(eff)) % 4
        return (leader + jnp.arange(4)) % 4

    seats = jax.vmap(per_trick)(hist, winners)                     # [13, 4]
    done = (winners >= 0)[:, None] & (hist >= 0)
    cur = g.current_trick.astype(jnp.int32)
    cur_seats = (g.leader + jnp.arange(4)) % 4
    ti = jnp.clip(g.trick_index.astype(jnp.int32), 0, 12)
    is_cur = (jnp.arange(13) == ti)[:, None] & ~(winners >= 0)[:, None]
    cards = jnp.where(is_cur, cur[None, :], hist)
    seats = jnp.where(is_cur, cur_seats[None, :], seats)
    valid = (cards >= 0) & (done | is_cur)
    rel = (seats - me) % 4
    return cards.reshape(-1), rel.reshape(-1), valid.reshape(-1)


def init_seq(key):
    k = jax.random.split(key, 8)
    n = lambda kk, shape, s=0.1: jax.random.normal(kk, shape) * s
    return {
        "card": n(k[0], (52, SEQ_D)), "seat": n(k[1], (4, SEQ_D)), "pos": n(k[2], (52, SEQ_D)),
        "qkv": _dense(k[3], SEQ_D, 3 * SEQ_D), "o": _dense(k[4], SEQ_D, SEQ_D),
        "f1": _dense(k[5], SEQ_D, SEQ_FF), "f2": _dense(k[6], SEQ_FF, SEQ_D),
        "out": _dense(k[7], SEQ_D, EMBED, scale=0.01),
    }


def _ln(x):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + 1e-5)


def seq_encode(p, obs):
    """1층 Transformer (2 head, d=32, pre-LN) + 유효 토큰 평균 풀링 → [EMBED]. 토큰이 없으면 0."""
    cards, rel, valid = seq_tokens(obs)
    x = p["card"][jnp.maximum(cards, 0)] + p["seat"][rel] + p["pos"]
    x = x * valid[:, None]
    q, k, v = jnp.split(_apply(p["qkv"], _ln(x)), 3, -1)
    hd = SEQ_D // SEQ_HEADS
    q, k, v = (t.reshape(52, SEQ_HEADS, hd).transpose(1, 0, 2) for t in (q, k, v))
    att = (q @ k.transpose(0, 2, 1)) / jnp.sqrt(hd)
    att = jnp.where(valid[None, None, :], att, -1e9)
    a = jax.nn.softmax(att, -1) @ v                                   # [H, 52, hd]
    x = x + _apply(p["o"], a.transpose(1, 0, 2).reshape(52, SEQ_D))
    x = x + _apply(p["f2"], jax.nn.relu(_apply(p["f1"], _ln(x))))
    pooled = (x * valid[:, None]).sum(0) / jnp.maximum(valid.sum(), 1)
    return _apply(p["out"], pooled)


def greedy_action(params, obs):
    """리더보드와 같은 방식: 마스크 적용 후 argmax (결정적 정책)."""
    pass_logits, play_logits, _ = forward(params, obs)
    is_pass = obs.match.phase == heart.PASS
    pa = jnp.argmax(jnp.where(obs.pass_action_mask, pass_logits, -jnp.inf))
    pl = jnp.argmax(jnp.where(obs.play_action_mask, play_logits, -jnp.inf))
    return jnp.where(is_pass, pa, pl)
