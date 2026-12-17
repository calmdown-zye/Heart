"""정책끼리 직접 붙이는 head-to-head 평가 (D₂) + 이웃(원형 배치) 효과 검정 (D₃).

설계 (완전 요인설계, 모든 정책이 같은 deal 들을 공유)
    - 참가 정책 E 개 중 4개를 고르는 모든 라인업: C(E, 4)
    - 라인업마다 서로 다른 원형 배치 3! = 6 가지 (누가 누구의 왼쪽인가)
    - 배치마다 좌석 회전 4 번 (같은 카드로 모든 정책이 모든 좌석에)
    - 그 각각을 match M 개 (match key 는 모든 라인업·배치·회전에서 공통 → common random numbers)
    → 총 match 수 = C(E,4) × 6 × 4 × M.  예) E=5, M=64 → 5 × 24 × 64 = 7,680 match

실행 예) HEART 폴더에서
    python my_project/h2h_eval.py \
        runs/sweep/ppo_cont_s0/params_final.pkl runs/sweep/marl_s0/params_final.pkl \
        runs/sweep/marl_ruleheavy_s0/params_final.pkl runs/sweep/marl_selfplay_s0/params_final.pkl \
        rule:hard --matches 64 --out runs/h2h/s0
    # 같은 설정의 seed 0,1,2 를 한 번에:  --seed-glob 으로 _s{seed} 를 바꿔 끼움
    python my_project/h2h_eval.py ppo_cont marl marl_ruleheavy marl_selfplay rule:hard \
        --sweep-root runs/sweep --seeds 0 1 2 --matches 64 --out runs/h2h

출력 (runs/h2h/...)
    1. 정책별 penalty/deal (± deal-key 클러스터 SE), match 승률, 꼴찌율, Bradley–Terry Elo
    2. 쌍별 승률 행렬: 같은 테이블에서 i 의 최종 점수가 j 보다 낮았던 비율
    3. 이웃 효과: "상대 j 가 내 왼쪽/맞은편/오른쪽에 앉을 때" 내 벌점 변화 + Wald 검정 (H0: 위치 무관)
    summary.md 와 raw.npz 저장. seed 여러 개면 seed 별 결과 + seed 평균 표.

정책 표기
    - 체크포인트 경로 (*.pkl): greedy(argmax) 정책 — 리더보드와 같은 방식
    - rule:easy / rule:medium / rule:hard: 저장소의 rule bot
    - bin:<경로>/entry.bin: 리더보드에 제출된 export 그래프 (리더보드와 같은 방식으로 호출)
      예) bin:entries/hyunwoo-jung/entry.bin → 이름 'hyunwoo-jung'
      bin 이 하나라도 있으면 배치 실행기(Python step 루프)를 쓴다. export 그래프는 vmap 이 안 되기 때문.
    - --sweep-root 를 주면 설정 이름(marl 등)을 <root>/<name>_s<seed>/params_final.pkl 로 해석
"""

from __future__ import annotations

import argparse
import itertools
import math
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from hearts_net import greedy_action, init_params  # noqa: E402
from train_marl import rule_action, seat_obs, slot_to_core  # noqa: E402

TIERS = {"easy": 0, "medium": 1, "hard": 2}
MAX_DEALS = 32  # match 하나의 최대 deal 수 (실제로는 ~10, 최악도 15 이하)
# deal 번호 k 의 패스 방향 = k % 4 → 왼쪽, 오른쪽, 맞은편, 패스 없음 (classic-v0 규칙)
DIRECTIONS = ("left-pass", "right-pass", "across-pass", "hold")
ACTOR_KEYS = tuple(init_params(jax.random.key(0)).keys())  # PPO/MARL 공통 actor 키 (belief head 제외)


# ================================================================ 정책 로딩
def resolve(spec, root, seed):
    """설정 이름을 체크포인트 경로로 바꾼다.

    예) 'marl'                  → runs/sweep/marl_s0/params_final.pkl
        'rule:hard'             → 그대로
        'hybrid:marl+ppo_cont'  → 'hybrid:runs/sweep/marl_s0/...pkl+runs/sweep/ppo_cont_s0/...pkl'
                                   (+ 앞 = 패스를 맡는 정책, + 뒤 = 플레이를 맡는 정책)
    """
    if spec.startswith("hybrid:"):
        pass_spec, play_spec = spec[len("hybrid:"):].split("+")
        return f"hybrid:{resolve(pass_spec, root, seed)}+{resolve(play_spec, root, seed)}"
    if spec.startswith(("rule:", "bin:")) or spec.endswith(".pkl") or root is None:
        return spec
    return str(Path(root) / f"{spec}_s{seed}" / "params_final.pkl")


def _short(spec):
    """'rule:hard' → 'rule-hard',  'runs/sweep/marl_s0/params_final.pkl' → 'marl_s0',
    'bin:entries/hyunwoo-jung/entry.bin' → 'hyunwoo-jung'."""
    if spec.startswith("rule:"):
        return f"rule-{spec.split(':', 1)[1]}"
    if spec.startswith("bin:"):
        return Path(spec[4:]).parent.name
    return Path(spec).parent.name


def load_entries(specs):
    """정책마다 [패스 담당, 플레이 담당] 두 칸을 갖는다 (일반 정책은 두 칸이 같음).

    → names, is_rule[E,2], tier[E,2], learned_idx[E,2], stacked learned params [K, ...],
      is_bin[E,2], bin_idx[E,2], bins (heart.contest.Submission 목록)
    예) 'hybrid:marl...+ppo_cont...' → 패스 칸 = marl 의 params, 플레이 칸 = ppo_cont 의 params
        'hybrid:rule:hard+marl...'   → 패스 칸 = rule-hard, 플레이 칸 = marl
    """
    names, is_rule, tier, lidx, is_bin, bidx = [], [], [], [], [], []
    learned, cache, bins, bin_cache = [], {}, [], {}

    def source(s):
        """하나의 정책 표기 → (is_rule, tier, learned_idx, is_bin, bin_idx)."""
        if s.startswith("rule:"):
            return True, TIERS[s.split(":", 1)[1]], 0, False, 0
        if s.startswith("bin:"):
            if s not in bin_cache:
                import heart.contest as contest
                path = Path(s[4:])
                # 리더보드와 같은 검사 (크기·형태·플랫폼·flops). 실패하면 이유와 함께 SubmissionError
                bins.append(contest.load_submission(path.read_bytes(), path.parent.name))
                bin_cache[s] = len(bins) - 1
            return False, 0, 0, True, bin_cache[s]
        if s not in cache:
            p = pickle.load(open(s, "rb"))
            learned.append({k: p[k] for k in ACTOR_KEYS})
            cache[s] = len(learned) - 1
        return False, 0, cache[s], False, 0

    for s in specs:
        if s.startswith("hybrid:"):
            ps, ys = s[len("hybrid:"):].split("+")
            parts = [source(ps), source(ys)]
            names.append(f"pass[{_short(ps)}]+play[{_short(ys)}]")
        else:
            parts = [source(s)] * 2
            names.append(_short(s))
        if s.startswith("hybrid:") and any(x[3] for x in parts):
            sys.exit("bin: 정책은 hybrid 에 쓸 수 없습니다 (패스·플레이를 따로 떼어 낼 수 없음)")
        is_rule.append([x[0] for x in parts])
        tier.append([x[1] for x in parts])
        lidx.append([x[2] for x in parts])
        is_bin.append([x[3] for x in parts])
        bidx.append([x[4] for x in parts])
    if not learned:  # rule 만 있을 때도 모양을 맞추기 위한 더미
        learned.append(init_params(jax.random.key(0)))
    stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *learned)
    names = _dedupe(names, specs)
    return (names, np.array(is_rule), np.array(tier), np.array(lidx), stacked,
            np.array(is_bin), np.array(bidx), bins)


def _dedupe(names, specs):
    """이름이 겹치면 상위 폴더 이름을 붙여 구분한다 (겹치지 않으면 그대로).

    예) runs/sweep/marl_s0/params_final.pkl, runs/sweep_long/marl_s0/params_final.pkl
        → ['marl_s0', 'marl_s0']  →  ['sweep/marl_s0', 'sweep_long/marl_s0']
    """
    out = list(names)
    for i, n in enumerate(names):
        if names.count(n) > 1 and specs[i].endswith(".pkl"):
            p = Path(specs[i])
            out[i] = f"{p.parent.parent.name}/{p.parent.name}"
    for i, n in enumerate(out):  # 그래도 겹치면 순번
        if out.count(n) > 1:
            out[i] = f"{n}#{i}"
    return out


# ================================================================ 일정 (라인업 × 원형 배치 × 회전 × match)
def schedule(E, M):
    """→ seats [G, 4] (좌석별 정책 번호), lineup_id [G], order_id [G], key_id [G].

    예) 라인업 (0,1,2,3), 원형 배치 [0,2,1,3], 회전 1 → 좌석 = [3,0,2,1]
        (회전은 원형 순서를 유지하므로 '누가 누구의 왼쪽'은 배치가 정함)
    """
    rows = []
    for li, lineup in enumerate(itertools.combinations(range(E), 4)):
        first, rest = lineup[0], lineup[1:]
        for oi, perm in enumerate(itertools.permutations(rest)):  # 첫 정책 고정 → 3! = 6 배치
            order = (first, *perm)
            for r in range(4):
                seat = [order[(j - r) % 4] for j in range(4)]
                for m in range(M):
                    rows.append((*seat, li, oi, m))
    a = np.array(rows, dtype=np.int32)
    return a[:, :4], a[:, 4], a[:, 5], a[:, 6]


# ================================================================ match 실행
def make_runner(is_rule, tier, lidx, stacked):
    core = heart.make("classic-v0")
    is_rule, tier, lidx = map(jnp.asarray, (is_rule, tier, lidx))

    def run_one(key, seats):
        state, _ = core.reset(key)

        def body(c):
            state, pen, deals, t, by_deal = c
            p = state.active_player.astype(jnp.int32)
            e = seats[p]
            obs = seat_obs(state, p)
            ph = jnp.where(obs.match.phase == heart.PASS, 0, 1)  # 0 = 패스 칸, 1 = 플레이 칸
            params = jax.tree_util.tree_map(lambda P: P[lidx[e, ph]], stacked)
            a_learn = slot_to_core(obs, greedy_action(params, obs))
            a_rule = rule_action(state, p, jax.random.fold_in(key, t), tier[e, ph])
            action = jnp.where(is_rule[e, ph], a_rule, a_learn)
            state, _, _, _, info = core.step(state, action)
            done_deal = info.deal_completed
            ds = info.deal_scores.astype(jnp.float32)
            pen = pen + jnp.where(done_deal, ds, 0.0)
            # deal 별 기록: by_deal[k] = k 번째 deal 의 좌석별 벌점 (패스 방향 = k % 4)
            by_deal = jnp.where(done_deal, by_deal.at[jnp.minimum(deals, MAX_DEALS - 1)].set(ds), by_deal)
            deals = deals + done_deal.astype(jnp.int32)
            return state, pen, deals, t + 1, by_deal

        init = (state, jnp.zeros(4), jnp.int32(0), jnp.int32(0), jnp.full((MAX_DEALS, 4), jnp.nan))
        state, pen, deals, _, by_deal = jax.lax.while_loop(lambda c: ~c[0].terminated, body, init)
        return pen, deals, state.match_scores.astype(jnp.float32), by_deal

    return jax.jit(jax.vmap(run_one))


def make_batched_runner(is_rule, tier, lidx, stacked, is_bin, bidx, bins):
    """bin(export 그래프) 정책이 있을 때 쓰는 실행기. make_runner 와 같은 입출력.

    리더보드(heart.contest._league_step)와 같은 방식:
      - 배치 전체를 한 step 씩 진행하는 Python 루프 (export 그래프는 vmap 이 안 됨)
      - bin 정책에게는 리더보드와 같은 손패 슬롯 배치(deal 시작·패스 직후에만 갱신,
        낸 카드 자리는 mask 로 막음)를 보여 준다
      - pkl·rule 정책은 make_runner 와 똑같이 행동한다 (기존 결과와 비교 가능)
    예) runner(keys[G], seats[G,4]) → pen[G,4], deals[G], match_scores[G,4], by_deal[G,MAX_DEALS,4]
    """
    import heart.contest as contest
    from heart.classic import MAX_CLASSIC_CORE_STEPS

    core = heart.make("classic-v0")
    reset, advance = jax.vmap(core.reset), jax.vmap(core.step)
    is_rule, tier, lidx, is_bin, bidx = map(jnp.asarray, (is_rule, tier, lidx, is_bin, bidx))

    def inner(key, t, state, seats):
        """pkl·rule 정책의 행동 (make_runner 의 body 와 동일)."""
        p = state.active_player.astype(jnp.int32)
        e = seats[p]
        obs = seat_obs(state, p)
        ph = jnp.where(obs.match.phase == heart.PASS, 0, 1)
        params = jax.tree_util.tree_map(lambda P: P[lidx[e, ph]], stacked)
        a_learn = slot_to_core(obs, greedy_action(params, obs))
        a_rule = rule_action(state, p, jax.random.fold_in(key, t), tier[e, ph])
        return jnp.where(is_rule[e, ph], a_rule, a_learn), e, ph, p

    @jax.jit
    def step(keys, t, state, seats, pass_l, play_l, pen, deals, by_deal):
        B = seats.shape[0]
        rows = jnp.arange(B)
        a_inner, e, ph, p = jax.vmap(inner, in_axes=(0, None, 0, 0))(keys, t, state, seats)
        mine_pass, mine_play = pass_l[rows, p], play_l[rows, p]
        obs_l = jax.vmap(contest._seat_observation)(state, p, mine_pass, mine_play)
        outs = [b.call(obs_l) for b in bins]
        pass_lg = jnp.stack([o[0] for o in outs])[bidx[e, ph], rows]  # [B, 286]
        play_lg = jnp.stack([o[1] for o in outs])[bidx[e, ph], rows]  # [B, 13]
        pass_a = jnp.argmax(jnp.where(obs_l.pass_action_mask, pass_lg, -jnp.inf), -1)
        slot = jnp.argmax(jnp.where(obs_l.play_action_mask, play_lg, -jnp.inf), -1)
        card = mine_play[rows, slot].astype(jnp.int32)
        a_bin = jnp.where(state.phase == heart.PASS, pass_a, card)
        action = jnp.where(is_bin[e, ph], a_bin, a_inner)

        done = state.terminated
        following, _, _, _, info = advance(state, action)
        # 이미 끝난 match 는 그대로 둔다 (리더보드는 끝난 match 를 빼고 진행)
        following = jax.tree_util.tree_map(
            lambda n, o: jnp.where(done.reshape(done.shape + (1,) * (n.ndim - 1)), o, n), following, state)
        pass_l, play_l = contest._carry_layouts(state, following, pass_l, play_l)

        dd = info.deal_completed & ~done
        ds = info.deal_scores.astype(jnp.float32)
        pen = pen + jnp.where(dd[:, None], ds, 0.0)
        k = jnp.minimum(deals, MAX_DEALS - 1)
        by_deal = by_deal.at[rows, k].set(jnp.where(dd[:, None], ds, by_deal[rows, k]))
        deals = deals + dd.astype(jnp.int32)
        return following, pass_l, play_l, pen, deals, by_deal

    def runner(keys, seats):
        B = seats.shape[0]
        state, _ = reset(keys)
        pass_l = play_l = jax.vmap(contest._slots)(state)
        pen, deals = jnp.zeros((B, 4)), jnp.zeros(B, jnp.int32)
        by_deal = jnp.full((B, MAX_DEALS, 4), jnp.nan)
        for t in range(MAX_CLASSIC_CORE_STEPS):
            state, pass_l, play_l, pen, deals, by_deal = step(
                keys, jnp.int32(t), state, seats, pass_l, play_l, pen, deals, by_deal)
            if t % 50 == 49 and bool(jnp.all(state.terminated)):
                break
        return pen, deals, state.match_scores.astype(jnp.float32), by_deal

    return runner


# ================================================================ 통계
def bradley_terry(wins, iters=500):
    """wins[i,j] = i 가 j 를 이긴 횟수(무승부 0.5). → Elo 척도 (평균 1500)."""
    E = wins.shape[0]
    games = wins + wins.T
    s = np.ones(E)
    for _ in range(iters):
        denom = np.array([sum(games[i, j] / (s[i] + s[j]) for j in range(E) if j != i) for i in range(E)])
        s = np.maximum(wins.sum(1), 1e-9) / np.maximum(denom, 1e-12)
        s /= np.exp(np.log(s).mean())
    return 1500 + 400 * np.log10(s)


def gammq(a, x):
    """정규화 상부 불완전 감마 Q(a,x) — χ² p 값용 (scipy 없이)."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-12:
                break
        return 1 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def neighbor_model(seats, per_deal, cluster, E):
    """y = 자기 정책 효과 + (왼쪽/맞은편/오른쪽에 앉은 상대) 위치별 효과 + ε, cluster-robust Wald 검정.

    입력: seats [G,4], per_deal [G,4] (match 의 좌석별 deal 당 벌점), cluster [G] (공유 deal key)
    H0: 모든 상대 e 에 대해 left_e = across_e = right_e (상대가 어느 위치에 앉든 효과가 같다)
    기준 상대(ref) = 정책 0 → 위치별 계수는 "정책 0 이 그 자리에 있을 때 대비" 차이
    """
    G = seats.shape[0]
    rows_X, rows_y, rows_g = [], [], []
    for j in range(4):
        me = seats[:, j]
        X = [np.eye(E)[me]]  # 자기 정책 고정효과 (절편 대신)
        for off in (1, 2, 3):  # 1 = 왼쪽(다음 차례, 왼쪽 패스 받는 사람), 2 = 맞은편, 3 = 오른쪽
            nb = seats[:, (j + off) % 4]
            X.append(np.eye(E)[nb][:, 1:])  # 정책 0 을 기준으로 제외
        rows_X.append(np.concatenate(X, 1))
        rows_y.append(per_deal[:, j])
        rows_g.append(cluster)
    X, y, g = np.concatenate(rows_X), np.concatenate(rows_y), np.concatenate(rows_g)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(g):
        s = X[g == c].T @ u[g == c]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    k = E - 1
    L, A, Rr = E, E + k, E + 2 * k  # left / across / right 블록 시작 위치
    R = []
    for e in range(k):
        r1 = np.zeros(X.shape[1]); r1[L + e] = 1; r1[A + e] = -1; R.append(r1)
        r2 = np.zeros(X.shape[1]); r2[L + e] = 1; r2[Rr + e] = -1; R.append(r2)
    R = np.array(R)
    rb = R @ beta
    W = float(rb @ np.linalg.pinv(R @ V @ R.T) @ rb)
    df = R.shape[0]
    p = gammq(df / 2, W / 2)
    se = np.sqrt(np.diag(V))
    pos = {name: (beta[s:s + k], se[s:s + k]) for name, s in (("left", L), ("across", A), ("right", Rr))}
    return pos, W, df, p


def summarize(names, seats, pen, deals, scores, key_id, M, by_deal=None):
    E = len(names)
    lines = []
    # 1. 정책별 penalty/deal, 승률, 꼴찌율
    lo = scores.min(1, keepdims=True)
    hi = scores.max(1, keepdims=True)
    lines.append("| policy | penalty/deal | win % | last % | Elo (BT) | matches |")
    lines.append("|---|---|---|---|---|---|")
    wins = np.zeros((E, E))
    for a, b in itertools.combinations(range(4), 2):
        ea, eb = seats[:, a], seats[:, b]
        res = np.sign(scores[:, b] - scores[:, a])  # +1 = a 가 이김
        np.add.at(wins, (ea, eb), (res > 0) + 0.5 * (res == 0))
        np.add.at(wins, (eb, ea), (res < 0) + 0.5 * (res == 0))
    elo = bradley_terry(wins)
    stats = {}
    for e in range(E):
        mask = seats == e
        Y = np.array([pen[(key_id == m)][mask[key_id == m]].sum() for m in range(M)])
        N = np.array([deals[(key_id == m)][:, None].repeat(4, 1)[mask[key_id == m]].sum() for m in range(M)])
        mu = Y.sum() / N.sum()
        se = math.sqrt(((Y - mu * N) ** 2).sum() / (M * (M - 1))) / N.mean()
        win = (scores[mask] == np.broadcast_to(lo, scores.shape)[mask]).mean() * 100
        last = (scores[mask] == np.broadcast_to(hi, scores.shape)[mask]).mean() * 100
        stats[names[e]] = dict(pen=mu, se=se, win=win, last=last, elo=elo[e])
    for e in sorted(range(E), key=lambda e: stats[names[e]]["pen"]):
        s = stats[names[e]]
        lines.append(f"| {names[e]} | {s['pen']:.3f} ± {s['se']:.3f} | {s['win']:.1f} | {s['last']:.1f} "
                     f"| {s['elo']:.0f} | {int((seats == e).any(1).sum())} |")
    # 2. 쌍별 승률
    lines.append("\n쌍별 승률 (행이 열을 이긴 비율, 같은 테이블 최종 점수 비교):\n")
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * E)
    for i in range(E):
        cells = [f"{wins[i, j] / max(wins[i, j] + wins[j, i], 1e-9):.2f}" if i != j else "—" for j in range(E)]
        lines.append(f"| {names[i]} | " + " | ".join(cells) + " |")
    # 3. 이웃 효과
    per_deal = pen / np.maximum(deals[:, None], 1)
    pos, W, df, p = neighbor_model(seats, per_deal, key_id, E)
    lines.append(f"\n이웃 효과 (기준 상대 = {names[0]}; 값 = 그 상대가 해당 위치에 앉을 때 내 deal 당 벌점 변화):\n")
    lines.append("| 상대 | 왼쪽 (다음 차례) | 맞은편 | 오른쪽 (이전 차례) |")
    lines.append("|---|---|---|---|")
    for e in range(1, E):
        cells = [f"{pos[k][0][e - 1]:+.3f} ± {pos[k][1][e - 1]:.3f}" for k in ("left", "across", "right")]
        lines.append(f"| {names[e]} | " + " | ".join(cells) + " |")
    lines.append(f"\nWald 검정 H0: 위치 무관 — W = {W:.2f}, df = {df}, p = {p:.4f} (deal key 클러스터 robust SE)")
    if by_deal is not None:
        lines.append(by_direction(names, seats, by_deal, key_id))
    return "\n".join(lines), stats, (W, df, p)


def by_direction(names, seats, by_deal, key_id):
    """패스 방향별로 이웃 효과를 따로 추정 → '패스 효과' vs '카드 내는 순서 효과' 구분.

    왼쪽 패스 deal: 내 오른쪽 사람이 나에게 3장을 넘김 / hold deal: 패스 없음 (순서 효과만 남음)
    예) MARL-오른쪽 효과가 left-pass 에서 +0.5, hold 에서 0 → 패스로 떠넘기는 능력의 차이
    """
    E = len(names)
    G, K, _ = by_deal.shape
    lines = ["\n### 패스 방향별 이웃 효과 (deal 단위; 값 = 그 상대가 해당 위치일 때 내 deal 벌점 변화, "
             f"기준 상대 = {names[0]})\n",
             "| 패스 방향 | 상대 | 왼쪽 (다음 차례) | 맞은편 | 오른쪽 (이전 차례) | Wald p | deals |",
             "|---|---|---|---|---|---|---|"]
    for d, dname in enumerate(DIRECTIONS):
        ks = [k for k in range(K) if k % 4 == d]
        rows = by_deal[:, ks, :]                      # [G, len(ks), 4]
        valid = ~np.isnan(rows[..., 0])               # 실제로 진행된 deal 만
        g_idx, k_idx = np.nonzero(valid)
        if len(g_idx) < 50:
            continue
        pos, W, df, p = neighbor_model(seats[g_idx], rows[g_idx, k_idx], key_id[g_idx], E)
        for e in range(1, E):
            cells = [f"{pos[k][0][e - 1]:+.3f} ± {pos[k][1][e - 1]:.3f}" for k in ("left", "across", "right")]
            first = (dname, f"{p:.4f}", str(len(g_idx))) if e == 1 else ("", "", "")
            lines.append(f"| {first[0]} | {names[e]} | " + " | ".join(cells) + f" | {first[1]} | {first[2]} |")
    lines.append("\n해석: left-pass 에서 '오른쪽' 사람은 나에게 카드를 넘긴다. right-pass 에서는 '왼쪽' 사람이 넘긴다. "
                 "hold 에서는 패스가 없어 카드 내는 순서 효과만 남는다.")
    return "\n".join(lines)


# ================================================================ main
def run(specs, a, out: Path):
    names, is_rule, tier, lidx, stacked, is_bin, bidx, bins = load_entries(specs)
    E = len(names)
    if E < 4:
        sys.exit("정책이 4개 이상 필요합니다")
    seats, lineup_id, order_id, key_id = schedule(E, a.matches)
    keys = jax.random.split(jax.random.key(a.seed), a.matches)
    if bins:
        runner = make_batched_runner(is_rule, tier, lidx, stacked, is_bin, bidx, bins)
    else:
        runner = make_runner(is_rule, tier, lidx, stacked)
    G = len(seats)
    print(f"[h2h] {E} policies {names}: {G} matches "
          f"({math.comb(E, 4)} lineups × 6 orders × 4 rotations × {a.matches})", flush=True)
    pen, deals, scores, by_deal = [], [], [], []
    for s in range(0, G, a.chunk):
        e = min(s + a.chunk, G)
        idx = np.arange(s, s + a.chunk) if bins else np.arange(s, e)
        idx = np.minimum(idx, G - 1)  # bin 실행기: 마지막 chunk 를 같은 크기로 채워 재컴파일 방지
        p_, d_, sc_, bd_ = runner(keys[key_id[idx]], jnp.asarray(seats[idx]))
        n = e - s
        pen.append(np.asarray(p_)[:n]), deals.append(np.asarray(d_)[:n])
        scores.append(np.asarray(sc_)[:n]), by_deal.append(np.asarray(bd_)[:n])
        print(f"  {e}/{G} matches", flush=True)
    pen, deals, scores, by_deal = map(np.concatenate, (pen, deals, scores, by_deal))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "raw.npz", seats=seats, lineup=lineup_id, order=order_id, key=key_id,
             pen=pen, deals=deals, scores=scores, by_deal=by_deal, names=np.array(names))
    text, stats, test = summarize(names, seats, pen, deals, scores, key_id, a.matches, by_deal)
    (out / "summary.md").write_text(text + "\n")
    print("\n" + text + f"\n→ {out / 'summary.md'}", flush=True)
    return names, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policies", nargs="+", help="체크포인트 경로, 설정 이름(--sweep-root 와 함께), rule:<tier>")
    p.add_argument("--sweep-root", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--matches", type=int, default=64, help="(라인업, 배치, 회전) 조합당 match 수")
    p.add_argument("--seed", type=int, default=777, help="평가 deal 용 seed")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--out", default="runs/h2h")
    a = p.parse_args()

    all_stats = {}
    for s in a.seeds:
        specs = [resolve(x, a.sweep_root, s) for x in a.policies]
        out = Path(a.out) / f"s{s}" if len(a.seeds) > 1 or a.sweep_root else Path(a.out)
        print(f"\n===== training seed {s} =====", flush=True)
        names, stats = run(specs, a, out)
        for x, n in zip(a.policies, names):
            all_stats.setdefault(x, []).append(stats[n])

    if len(a.seeds) > 1:
        lines = [f"## seed 평균 (seeds {a.seeds}, ± = seed 간 SE)\n",
                 "| policy | penalty/deal | win % | Elo |", "|---|---|---|---|"]
        for x, lst in sorted(all_stats.items(), key=lambda kv: np.mean([s["pen"] for s in kv[1]])):
            def ms(k):
                v = np.array([s[k] for s in lst])
                return v.mean(), v.std(ddof=1) / math.sqrt(len(v))
            (pm, ps), (wm, ws), (em, es) = ms("pen"), ms("win"), ms("elo")
            lines.append(f"| {x} | {pm:.3f} ± {ps:.3f} | {wm:.1f} ± {ws:.1f} | {em:.0f} ± {es:.0f} |")
        text = "\n".join(lines)
        (Path(a.out) / "summary_seeds.md").write_text(text + "\n")
        print("\n" + text + f"\n→ {Path(a.out) / 'summary_seeds.md'}")


if __name__ == "__main__":
    main()