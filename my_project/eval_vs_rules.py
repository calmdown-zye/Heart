"""내 정책을 rule bot 3명과 붙여 deal당 평균 벌점을 재는 로컬 평가 스크립트.

사용 예)
    python eval_vs_rules.py --opponents hard --matches 256
    # 출력 예) baseline vs hard x3 | 256 matches, 2871 deals | penalty/deal = 9.41 ± 0.11

리더보드의 run_league는 entry가 4개 이상 필요하고 rule bot을 entry로 제공하지 않으므로,
"rule bot 상대로 얼마나 잘하나"는 이 스크립트로 직접 잰다.
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

import heart
from heart.classic import PASS_COMBINATIONS

COMBOS = jnp.asarray(PASS_COMBINATIONS)


def baseline_policy(obs):
    # 입력: ClassicSingleAgentObservation (배치 없는 한 개)
    #   play_hand_cards 예) [0, 5, 13, 24, ..., -1]  (카드 ID, -1은 이미 낸 빈 칸)
    # 출력: pass_logits [286], play_logits [13]
    #   play: 숫자가 작은 카드일수록 높은 점수 → "가장 낮은 카드 내기"
    #   pass: 세 장 rank 합이 큰 조합일수록 높은 점수 → "가장 높은 3장 넘기기"
    play = -(obs.play_hand_cards % 13).astype(jnp.float32)
    triple = (obs.pass_hand_cards % 13)[COMBOS].sum(-1).astype(jnp.float32)
    return triple, play


def masked_argmax(logits, mask):
    # 예) logits=[0.2, 3.0, 1.0], mask=[True, False, True] → 2 (불법인 1번은 제외)
    return jnp.argmax(jnp.where(mask, logits, -jnp.inf))


def evaluate(policy, opponents, matches, seed, seat=0):
    env = heart.make_classic_single_agent(
        controlled_player=seat, pass_opponents=opponents, play_opponents=opponents
    )

    def act(obs):
        pass_logits, play_logits = policy(obs)
        return jnp.where(
            obs.match.phase == heart.PASS,
            masked_argmax(pass_logits, obs.pass_action_mask),
            masked_argmax(play_logits, obs.play_action_mask),
        )

    def run_one(key):
        state, obs = env.reset(key)

        def body(carry):
            state, obs, total, deals, done = carry
            state, obs, reward, terminated, info = env.step(state, act(obs))
            total = total + jnp.where(done, 0.0, -reward)  # reward = -벌점
            deals = deals + jnp.where(done, 0, info.deal_completed.astype(jnp.int32))
            return state, obs, total, deals, done | terminated

        init = (state, obs, jnp.float32(0), jnp.int32(0), jnp.bool_(False))
        _, _, total, deals, _ = jax.lax.while_loop(lambda c: ~c[4], body, init)
        return total, deals

    keys = jax.random.split(jax.random.key(seed), matches)
    totals, deals = jax.jit(jax.vmap(run_one))(keys)
    totals, deals = np.asarray(totals), np.asarray(deals)
    per_match = totals / deals
    # match를 독립 표본으로 보고 ratio estimator의 표준오차 계산
    mean = totals.sum() / deals.sum()
    se = per_match.std(ddof=1) / np.sqrt(matches)
    return mean, se, int(deals.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--opponents", default="hard", choices=["easy", "medium", "hard"])
    p.add_argument("--matches", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    mean, se, n = evaluate(baseline_policy, a.opponents, a.matches, a.seed)
    print(
        f"baseline vs {a.opponents} x3 | {a.matches} matches, {n} deals"
        f" | penalty/deal = {mean:.2f} ± {se:.2f}"
    )
