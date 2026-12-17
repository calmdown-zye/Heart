"""12월 실험 공통 평가: 모든 정책을 같은 D_1, D_2 로 평가하고 run 폴더에 캐시한다.

D_1: 상대 rule-hard ×3, 2,048 match, 평가 seed 12345, greedy  → Ĵ_D1 (deal 당 평균 벌점)
D_2: 고정 Π_eval (중간발표 7개 = seed 0 의 ppo_cont, ppo_mix, marl, marl_ruleheavy, marl_rule100,
     marl_selfplay + rule-hard) 에서 중복 없이 상대 3명 (C(7,3)=35) × 원형 배치 6 × 좌석 회전 4 × match 32.
     모든 평가 대상이 같은 match key(평가 seed 777)를 공유 (common random numbers). → Ĵ_D2
     평가 대상끼리는 같은 테이블에 앉지 않으므로 새 정책이 늘어나도 Π_eval 은 바뀌지 않는다.

실행 예) HEART 폴더에서
    python my_project/eval_dec.py runs/sweep/marl_ruleheavy_s3 runs/dec/e1a_s0 ...
    # 출력: <run>/eval_dec.json = {"D1": {"mean", "se"}, "D2": {"mean", "se", "Y", "N"}, "ckpt": ...}
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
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
from train_ppo import make_evaluator  # noqa: E402

PI_EVAL = [f"runs/sweep/{n}_s0/params_final.pkl" for n in
           ("ppo_cont", "ppo_mix", "marl", "marl_ruleheavy", "marl_rule100", "marl_selfplay")] + ["rule:hard"]
D1_MATCHES, D1_SEED = 2048, 12345
D2_M, D2_SEED = 32, 777
TARGET = 7  # 평가 대상의 엔트리 번호


def load_full(path):
    """평가 대상: 저장된 actor 전체 (F3 bfuse·belief, F4 seq 포함). 기본 구조면 ACTOR_KEYS 만."""
    p = pickle.load(open(path, "rb"))
    keep = set(ACTOR_KEYS) | ({"belief", "bfuse"} if "bfuse" in p else set()) | ({"seq"} if "seq" in p else set()) | {k for k in EXTRA_TRUNK if k in p} | ({"ens"} if "ens" in p else set())
    return {k: p[k] for k in keep}


def load(path):
    p = pickle.load(open(path, "rb"))
    return {k: p[k] for k in ACTOR_KEYS}


def make_runner(is_rule, tier, lidx):
    """h2h_eval.make_runner 와 같은 match 진행, 단 params 를 인자로 받아 한 번만 컴파일."""
    core = heart.make("classic-v0")
    is_rule, tier, lidx = map(jnp.asarray, (is_rule, tier, lidx))

    def run_one(stacked, tparams, key, seats):
        state, _ = core.reset(key)

        def body(c):
            state, pen, deals, t = c
            p = state.active_player.astype(jnp.int32)
            e = seats[p]
            obs = seat_obs(state, p)
            ph = jnp.where(obs.match.phase == heart.PASS, 0, 1)
            params = jax.tree_util.tree_map(lambda P: P[lidx[e, ph]], stacked)
            a_learn = slot_to_core(obs, greedy_action(params, obs))
            a_tgt = slot_to_core(obs, greedy_action(tparams, obs))   # 평가 대상 (구조가 달라도 됨)
            a_learn = jnp.where(e == TARGET, a_tgt, a_learn)
            a_rule = rule_action(state, p, jax.random.fold_in(key, t), tier[e, ph])
            action = jnp.where(is_rule[e, ph], a_rule, a_learn)
            state, _, _, _, info = core.step(state, action)
            pen = pen + jnp.where(info.deal_completed, info.deal_scores.astype(jnp.float32), 0.0)
            deals = deals + info.deal_completed.astype(jnp.int32)
            return state, pen, deals, t + 1

        init = (state, jnp.zeros(4), jnp.int32(0), jnp.int32(0))
        _, pen, deals, _ = jax.lax.while_loop(lambda c: ~c[0].terminated, body, init)
        return pen, deals

    return jax.jit(jax.vmap(run_one, in_axes=(None, None, 0, 0)))


def d2_schedule(target_idx, M):
    """평가 대상 t + Π_eval(0..6) 중 3명. → seats [G,4], key_id [G]."""
    rows = []
    for trio in itertools.combinations(range(7), 3):
        for perm in itertools.permutations(trio):            # t 고정 → 원형 배치 3! = 6
            order = (target_idx, *perm)
            for r in range(4):                               # 좌석 회전
                seat = [order[(j - r) % 4] for j in range(4)]
                for m in range(M):
                    rows.append((*seat, m))
    a = np.array(rows, np.int32)
    return a[:, :4], a[:, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run 폴더 (params_final.pkl) 또는 .pkl 경로")
    ap.add_argument("--ckpt", default="params_final.pkl")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache-name", default="eval_dec.json")
    a = ap.parse_args()

    todo = []
    for r in a.runs:
        ck = Path(r) if r.endswith(".pkl") else Path(r) / a.ckpt
        cache = ck.parent / (a.cache_name if ck.name == "params_final.pkl"
                             else f"{Path(a.cache_name).stem}_{ck.stem}.json")
        if not ck.exists():
            print(f"[skip] 없음: {ck}")
            continue
        if cache.exists() and not a.force and cache.stat().st_mtime > ck.stat().st_mtime:
            continue
        todo.append((ck, cache))
    print(f"[eval_dec] {len(todo)} 개 평가", flush=True)
    if not todo:
        return

    # ---- runner: 엔트리 = Π_eval 7 + 평가 대상 1 (대상마다 params 만 교체 → 재컴파일 없음)
    pe_params = [load(s) for s in PI_EVAL if s.endswith(".pkl")]
    is_rule = np.array([[False, False]] * 6 + [[True, True]] + [[False, False]])
    tier = np.array([[0, 0]] * 6 + [[2, 2]] + [[0, 0]])
    lidx = np.array([[i, i] for i in range(6)] + [[0, 0]] + [[6, 6]])
    seats, key_id = d2_schedule(7, D2_M)
    keys_all = jax.random.split(jax.random.key(D2_SEED), D2_M)
    G = len(seats)
    pad = (-G) % a.chunk
    seats_p = np.concatenate([seats, seats[:pad]]) if pad else seats
    key_p = np.concatenate([key_id, key_id[:pad]]) if pad else key_id

    runner = make_runner(is_rule, tier, lidx)
    eval_d1 = make_evaluator("hard", D1_MATCHES)
    for ck, cache in todo:
        t0 = time.time()
        tp = load_full(str(ck))
        d1, d1se = eval_d1(tp, seed=D1_SEED)
        stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *pe_params, pe_params[0])  # 8번째 칸은 자리만
        pen, deals = [], []
        for s in range(0, len(seats_p), a.chunk):
            p_, d_ = runner(stacked, tp, keys_all[key_p[s:s + a.chunk]], jnp.asarray(seats_p[s:s + a.chunk]))
            pen.append(np.asarray(p_)), deals.append(np.asarray(d_))
        pen, deals = np.concatenate(pen)[:G], np.concatenate(deals)[:G]
        mine = (seats == 7)
        Y = np.array([pen[key_id == m][mine[key_id == m]].sum() for m in range(D2_M)])
        N = np.array([deals[key_id == m].sum() for m in range(D2_M)], float)  # 대상은 match 당 1 좌석
        mu = Y.sum() / N.sum()
        se = math.sqrt(((Y - mu * N) ** 2).sum() / (D2_M * (D2_M - 1))) / N.mean()
        res = dict(ckpt=str(ck), D1=dict(mean=d1, se=d1se),
                   D2=dict(mean=float(mu), se=float(se), Y=Y.tolist(), N=N.tolist()),
                   pi_eval=PI_EVAL, d2_matches=int(G))
        cache.write_text(json.dumps(res, indent=1))
        print(f"[{ck}] D1 {d1:.3f}±{d1se:.3f} | D2 {mu:.3f}±{se:.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
