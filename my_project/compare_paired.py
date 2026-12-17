"""두 정책을 '같은 deal 들'로 평가하고 paired 차이의 신뢰구간을 계산한다.

실행 예) HEART 폴더에서
    python my_project/compare_paired.py runs/abs_deal_s0/params_final.pkl runs/marl_s0/params_final.pkl
    # 출력 예)
    # opp    | A (ppo)        | B (marl)       | B - A   paired SE   95% CI             p
    # hard   | 4.814 ± 0.084  | 4.672 ± 0.081  | -0.142  0.031       [-0.203, -0.081]   <0.001
    #   → B 가 A 보다 deal 당 0.142 점 덜 먹음 (음수 = B 가 더 좋음)

왜 paired 인가
    같은 seed 의 match 를 두 정책에 똑같이 주면, 카드 운(좋은 패/나쁜 패)이 두 정책에 공통으로 작용한다.
    match 별 차이 d_i = (B 의 penalty/deal) - (A 의 penalty/deal) 를 보면 운이 상쇄되어
    SE(d) 가 각 정책의 SE 보다 훨씬 작아진다. (common random numbers)

주의: 두 정책이 다르게 두면 그 뒤로 전개되는 게임(카드가 나오는 순서, deal 수)이 달라지므로
     완벽한 쌍은 아니지만, 첫 배분과 rule bot 의 random key 는 공유된다.
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from hearts_net import greedy_action  # noqa: E402


def make_per_match(opponents, matches, seed):
    """정책 파라미터 → match 별 (총 벌점, deal 수) 배열."""
    env = heart.make_classic_single_agent(pass_opponents=opponents, play_opponents=opponents)

    def run_one(params, key):
        state, obs = env.reset(key)

        def body(c):
            state, obs, total, deals, done = c
            state, obs, reward, terminated, info = env.step(state, greedy_action(params, obs))
            total = total + jnp.where(done, 0.0, -reward)
            deals = deals + jnp.where(done, 0, info.deal_completed.astype(jnp.int32))
            return state, obs, total, deals, done | terminated

        init = (state, obs, jnp.float32(0), jnp.int32(0), jnp.bool_(False))
        _, _, total, deals, _ = jax.lax.while_loop(lambda c: ~c[4], body, init)
        return total, deals

    batched = jax.jit(jax.vmap(run_one, in_axes=(None, 0)))
    keys = jax.random.split(jax.random.key(seed), matches)

    def evaluate(params):
        totals, deals = map(np.asarray, batched(params, keys))
        return totals, deals

    return evaluate


def summarize(totals, deals):
    """ratio estimator: 전체 벌점 / 전체 deal, SE 는 match 단위 delta method."""
    mean = totals.sum() / deals.sum()
    resid = totals - mean * deals
    se = math.sqrt((resid ** 2).sum() / (len(totals) * (len(totals) - 1))) / deals.mean()
    return mean, se, resid / deals.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a", help="기준 정책 체크포인트 (A)")
    p.add_argument("b", help="비교 정책 체크포인트 (B)")
    p.add_argument("--opponents", nargs="+", default=["hard", "medium", "easy"])
    p.add_argument("--matches", type=int, default=2048)
    p.add_argument("--seed", type=int, default=12345)
    a = p.parse_args()

    pa = pickle.load(open(a.a, "rb"))
    pb = pickle.load(open(a.b, "rb"))
    na, nb = Path(a.a).parent.name, Path(a.b).parent.name
    print(f"A = {a.a}\nB = {a.b}\nmatches = {a.matches}, seed = {a.seed}\n")
    print(f"{'opp':6} | {'A ('+na+')':22} | {'B ('+nb+')':22} | {'B - A':>7} {'paired SE':>10}"
          f"   {'95% CI':18} {'p':>7}")
    for opp in a.opponents:
        ev = make_per_match(opp, a.matches, a.seed)
        ta, da = ev(pa)
        tb, db = ev(pb)
        ma, sa, ra = summarize(ta, da)
        mb, sb, rb = summarize(tb, db)
        # paired: match 별 기여도(선형화 잔차)의 차이로 SE 계산
        diff = rb - ra
        se_d = diff.std(ddof=1) / math.sqrt(len(diff))
        d = mb - ma
        z = d / se_d if se_d > 0 else 0.0
        pval = math.erfc(abs(z) / math.sqrt(2))
        ptxt = "<0.001" if pval < 1e-3 else f"{pval:.3f}"
        print(f"{opp:6} | {ma:.3f} ± {sa:.3f}{'':8} | {mb:.3f} ± {sb:.3f}{'':8} | {d:+7.3f} {se_d:10.3f}"
              f"   [{d - 1.96*se_d:+.3f}, {d + 1.96*se_d:+.3f}]  {ptxt:>7}", flush=True)
    print("\nB - A < 0 이면 B 가 deal 당 벌점을 덜 먹는다 (B 가 더 좋음).")


if __name__ == "__main__":
    main()
