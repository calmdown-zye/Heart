"""승격 설정의 hold-out 평가 + 현재 제출본과의 head-to-head (12/3 F 실험, 결과 보기 전 고정).

테이블 (평가 대상 1명 + 상대 3명, 모든 대상이 같은 match key 공유):
    H1 easy   : rule-easy ×3                                   M=256 key × 4 회전 = 1,024 match
    H2 medium : rule-medium ×3                                 1,024 match
    H3 rulemix: rule-easy, medium, hard 1명씩 (원형 배치 6 × 회전 4) M=32 → 768 match
    H4 league : Π_hold (Π_eval 에 없는 시드 1–4 정책 6개) 중 3명, C(6,3)=20 × 6 × 4 × M=8 → 3,840 match
    H5 entries: 다른 팀 entry(hyunwoo-jung) + 현재 제출본(submissions/calmdown-zye) + rule-hard,
                원형 배치 6 × 회전 4 × M=32 → 768 match
    hold-out 평균 = H1..H5 의 deal 당 벌점 단순 평균
head-to-head (h2h): 대상, 현재 제출본, rule-hard, rule-hard — 서로 다른 원형 배치 3 × 회전 4 × M=128 → 1,536 match.
    Δ = 대상 deal당 벌점 − 제출본 deal당 벌점 (같은 match), match key 클러스터 SE, 95% 구간.
    "유의하게 나쁘지 않음" = 구간 하한 ≤ 0.

평가 대상은 params_final.pkl 을 hearts_net.forward 로 (F3/F4 구조 포함). 상대 bin 은 리더보드와 같은 호출 방식.
실행) python my_project/holdout_eval.py runs/dec/e5_add1_s5 ...   → <run>/holdout.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from h2h_eval import ACTOR_KEYS  # noqa: E402
from hearts_net import EXTRA_TRUNK  # noqa: E402
from hearts_net import greedy_action  # noqa: E402
from train_marl import rule_action, seat_obs, slot_to_core  # noqa: E402

PI_HOLD = [f"runs/sweep/{n}/params_final.pkl" for n in
           ("ppo_cont_s1", "ppo_mix_s2", "marl_s1", "marl_ruleheavy_s4", "marl_rule100_s1", "marl_selfplay_s3")]
BINS = ["entries/hyunwoo-jung/entry.bin", "submissions/calmdown-zye/entry.bin"]   # 0 = 다른 팀, 1 = 현재 제출본
SEED = 2026
TIERS = {"easy": 0, "medium": 1, "hard": 2}


def tables():
    """이름 → (상대 spec 목록, 상대 trio(인덱스) 목록, M). spec: rule:<tier> / hold:<i> / bin:<i>."""
    hold = [f"hold:{i}" for i in range(len(PI_HOLD))]
    return {
        "easy": (["rule:easy"], [(0, 0, 0)], 256),
        "medium": (["rule:medium"], [(0, 0, 0)], 256),
        "rulemix": (["rule:easy", "rule:medium", "rule:hard"], [(0, 1, 2)], 32),
        "league": (hold, list(itertools.combinations(range(6), 3)), 8),
        "entries": (["bin:0", "bin:1", "rule:hard"], [(0, 1, 2)], 32),
        "h2h": (["bin:1", "rule:hard"], [(0, 1, 1)], 128),
    }


def sched(trios, M):
    """대상 = 엔트리 0, 상대 = 1.. → seats [G,4], key_id [G]. 같은 trio 의 서로 다른 배치만."""
    rows = []
    for trio in trios:
        for perm in sorted(set(itertools.permutations(trio))):
            order = (0, *[t + 1 for t in perm])
            for r in range(4):
                seat = [order[(j - r) % 4] for j in range(4)]
                for m in range(M):
                    rows.append((*seat, m))
    a = np.array(rows, np.int32)
    return a[:, :4], a[:, 4]


def entry_arrays(opp):
    """엔트리 0 = 대상, 1.. = opp → 엔트리별 (kind, arg) 배열. kind 0 대상 / 1 rule / 2 hold pkl / 3 bin."""
    kind, arg = [0], [0]
    for o in opp:
        t, v = o.split(":")
        kind.append({"rule": 1, "hold": 2, "bin": 3}[t])
        arg.append(TIERS[v] if t == "rule" else int(v))
    return jnp.asarray(kind, jnp.int32), jnp.asarray(arg, jnp.int32)


def load_target(path):
    p = pickle.load(open(path, "rb"))
    keep = set(ACTOR_KEYS) | ({"belief", "bfuse"} if "bfuse" in p else set()) | ({"seq"} if "seq" in p else set()) | {k for k in EXTRA_TRUNK if k in p} | ({"ens"} if "ens" in p else set())
    return jax.tree_util.tree_map(jnp.asarray, {k: p[k] for k in keep})


class Runner:
    """대상 params·hold params·엔트리 배열을 인자로 받는 실행기 (대상이 바뀌어도 재컴파일 없음, 구조가 바뀔 때만).
    bin 이 없는 테이블: vmap + while_loop (빠름). bin 이 있는 테이블: h2h_eval 과 같은 배치 Python step 루프."""

    def __init__(self):
        import heart.contest as contest
        self.contest = contest
        self.core = heart.make("classic-v0")
        self.bins = [contest.load_submission(Path(b).read_bytes(), Path(b).parent.name) for b in BINS]
        self.hold = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[
            jax.tree_util.tree_map(jnp.asarray, {k: v for k, v in pickle.load(open(p, "rb")).items() if k in ACTOR_KEYS})
            for p in PI_HOLD])
        core = self.core

        def inner(tp, hold, kind, arg, key, t, state, seats):
            p = state.active_player.astype(jnp.int32)
            e = seats[p]
            obs = seat_obs(state, p)
            a_t = slot_to_core(obs, greedy_action(tp, obs))
            hp = jax.tree_util.tree_map(lambda P: P[arg[e]], hold)
            a_h = slot_to_core(obs, greedy_action(hp, obs))
            a_r = rule_action(state, p, jax.random.fold_in(key, t), arg[e])
            k = kind[e]
            return jnp.where(k == 0, a_t, jnp.where(k == 1, a_r, a_h)), e, p

        def run_one(tp, hold, kind, arg, key, seats):
            state, _ = core.reset(key)

            def body(c):
                state, pen, deals, t = c
                a, _, _ = inner(tp, hold, kind, arg, key, t, state, seats)
                state, _, _, _, info = core.step(state, a)
                pen = pen + jnp.where(info.deal_completed, info.deal_scores.astype(jnp.float32), 0.0)
                return state, pen, deals + info.deal_completed.astype(jnp.int32), t + 1

            init = (state, jnp.zeros(4), jnp.int32(0), jnp.int32(0))
            _, pen, deals, _ = jax.lax.while_loop(lambda c: ~c[0].terminated, body, init)
            return pen, deals

        self.fast = jax.jit(jax.vmap(run_one, in_axes=(None, None, None, None, 0, 0)))
        bins = self.bins
        advance = jax.vmap(core.step)

        @jax.jit
        def step(tp, hold, kind, arg, keys, t, state, seats, pass_l, play_l, pen, deals):
            B = seats.shape[0]
            rows = jnp.arange(B)
            a_in, e, p = jax.vmap(inner, in_axes=(None, None, None, None, 0, None, 0, 0))(
                tp, hold, kind, arg, keys, t, state, seats)
            mine_pass, mine_play = pass_l[rows, p], play_l[rows, p]
            obs_l = jax.vmap(contest._seat_observation)(state, p, mine_pass, mine_play)
            outs = [b.call(obs_l) for b in bins]
            bi = arg[e]
            pass_lg = jnp.stack([o[0] for o in outs])[bi, rows]
            play_lg = jnp.stack([o[1] for o in outs])[bi, rows]
            pass_a = jnp.argmax(jnp.where(obs_l.pass_action_mask, pass_lg, -jnp.inf), -1)
            slot = jnp.argmax(jnp.where(obs_l.play_action_mask, play_lg, -jnp.inf), -1)
            a_bin = jnp.where(state.phase == heart.PASS, pass_a, mine_play[rows, slot].astype(jnp.int32))
            action = jnp.where(kind[e] == 3, a_bin, a_in)
            done = state.terminated
            nxt, _, _, _, info = advance(state, action)
            nxt = jax.tree_util.tree_map(
                lambda n, o: jnp.where(done.reshape(done.shape + (1,) * (n.ndim - 1)), o, n), nxt, state)
            pass_l, play_l = contest._carry_layouts(state, nxt, pass_l, play_l)
            dd = info.deal_completed & ~done
            pen = pen + jnp.where(dd[:, None], info.deal_scores.astype(jnp.float32), 0.0)
            return nxt, pass_l, play_l, pen, deals + dd.astype(jnp.int32)

        self.step = step

    def __call__(self, tp, opp, keys, seats):
        kind, arg = entry_arrays(opp)
        seats = jnp.asarray(seats)
        if not any(o.startswith("bin:") for o in opp):
            return self.fast(tp, self.hold, kind, arg, keys, seats)
        from heart.classic import MAX_CLASSIC_CORE_STEPS
        B = seats.shape[0]
        state, _ = jax.vmap(self.core.reset)(keys)
        pass_l = play_l = jax.vmap(self.contest._slots)(state)
        pen, deals = jnp.zeros((B, 4)), jnp.zeros(B, jnp.int32)
        for t in range(MAX_CLASSIC_CORE_STEPS):
            state, pass_l, play_l, pen, deals = self.step(tp, self.hold, kind, arg, keys, jnp.int32(t), state, seats,
                                                          pass_l, play_l, pen, deals)
            if t % 50 == 49 and bool(jnp.all(state.terminated)):
                break
        return pen, deals


def play(runner, tp, opp, trios, M, chunk):
    seats, key_id = sched(trios, M)
    keys = jax.random.split(jax.random.key(SEED), M)
    G = len(seats)
    pen, deals = [], []
    for s in range(0, G, chunk):
        idx = np.minimum(np.arange(s, s + chunk), G - 1)    # 같은 chunk 크기 → 재컴파일 없음
        p_, d_ = runner(tp, opp, keys[key_id[idx]], seats[idx])
        n = min(chunk, G - s)
        pen.append(np.asarray(p_)[:n]), deals.append(np.asarray(d_)[:n])
    return seats, key_id, np.concatenate(pen), np.concatenate(deals)


def per_key(seats, key_id, pen, deals, who, M):
    """엔트리 who 의 key 별 (벌점 합 Y, deal 수 N)."""
    Y, N = np.zeros(M), np.zeros(M)
    for e in range(4):
        sel = seats[:, e] == who
        np.add.at(Y, key_id[sel], pen[sel, e])
        np.add.at(N, key_id[sel], deals[sel])
    return Y, N


def ratio_se(Y, N):
    mu = Y.sum() / N.sum()
    M = len(Y)
    return float(mu), float(math.sqrt(((Y - mu * N) ** 2).sum() / (M * (M - 1))) / N.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run 폴더 (params_final.pkl)")
    ap.add_argument("--chunk", type=int, default=1536)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runner = None
    for r in map(Path, a.runs):
        out = r / "holdout.json"
        if out.exists() and not a.force:
            continue
        runner = runner or Runner()
        t0 = time.time()
        tp = load_target(r / "params_final.pkl")
        res = {}
        for name, (opp, trios, M) in tables().items():
            if a.only and name not in a.only:
                continue
            seats, key_id, pen, deals = play(runner, tp, opp, trios, M, a.chunk)
            Y, N = per_key(seats, key_id, pen, deals, 0, M)
            mu, se = ratio_se(Y, N)
            res[name] = dict(mean=mu, se=se, Y=Y.tolist(), N=N.tolist(), matches=int(len(seats)))
            if name == "h2h":
                # 현재 제출본(엔트리 1)과 같은 match 에서의 차이: key 별 (Y_t/N_t − Y_c/N_c) 의 t 구간
                Yc, Nc = per_key(seats, key_id, pen, deals, 1, M)
                d = Y / N - Yc / Nc
                h = 1.979 * d.std(ddof=1) / math.sqrt(M)   # t_{0.975, 127}
                res[name].update(current=float(Yc.sum() / Nc.sum()), delta=float(d.mean()),
                                 lo=float(d.mean() - h), hi=float(d.mean() + h), not_worse=bool(d.mean() - h <= 0))
            print(f"[{r.name}] {name}: {mu:.3f}±{se:.3f} ({len(seats)} match, {time.time()-t0:.0f}s)", flush=True)
        res["holdout_mean"] = float(np.mean([res[k]["mean"] for k in ("easy", "medium", "rulemix", "league", "entries")
                                             if k in res]))
        res.update(pi_hold=PI_HOLD, bins=BINS, seed=SEED)
        out.write_text(json.dumps(res, indent=1))
        print(f"[{r.name}] hold-out 평균 {res['holdout_mean']:.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
