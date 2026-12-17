"""HEART PPO 학습 스크립트 (single-agent: 나 1명 vs rule bot 3명).

실행 예)
    # 빠른 동작 확인 (CPU 가능, 1~2분)
    python my_project/train_ppo.py --num-envs 64 --updates 20 --eval-every 10 --eval-matches 64

    # 본 학습 (GPU)
    python my_project/train_ppo.py --reward abs --seed 0 --out runs/abs_s0

출력
    runs/<이름>/log.csv        update 별 학습/평가 지표 (학습 곡선용)
    runs/<이름>/config.json    실행 설정 (재현용)
    runs/<이름>/params_*.pkl   체크포인트

보상 옵션 (--reward)
    abs  : -내 벌점 / 26                       (환경 기본 보상과 같은 방향, 스케일만 조정)
    rel  : -(내 벌점 - 상대 3명 평균) / 26      (테이블 대비 상대 성과)
    pair : 상대 3명과의 1:1 승패 합 / 3          (Elo/Bradley–Terry 와 같은 구조)
    예) 이번 deal 벌점 [나=3, 0, 0, 23] → abs=-0.115, rel=+0.179, pair=-0.333

horizon 옵션 (--horizon)
    deal  : 가치 추정을 deal 끝에서 끊음 (γ=1, deal 내부에서만 return 누적; 분산 작음)
    match : 100점 match 끝까지 return 누적 (γ=1, 환경 권장 설정 그대로)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

import heart
from hearts_net import COMBOS, EXTRA_TRUNK, forward, greedy_action, init_params

NEG = -1e9


# ---------------------------------------------------------------- 정책 분포
def policy_dist(params, obs):
    """현재 phase 에 맞는 head 의 마스킹된 logits 와 value.

    PASS 단계면 286개, PLAY 단계면 13개 중 앞쪽만 쓰고 나머지는 NEG 로 채워
    길이를 286 으로 통일한다 (배치 처리용).
    예) PLAY 단계: logits = [0.4, NEG(불법), 1.1, ..., (13번째 이후는 전부 NEG)]
    """
    pass_logits, play_logits, value = forward(params, obs)
    is_pass = obs.match.phase == heart.PASS
    pass_l = jnp.where(obs.pass_action_mask, pass_logits, NEG)
    play_l = jnp.where(obs.play_action_mask, play_logits, NEG)
    play_l = jnp.concatenate([play_l, jnp.full(286 - 13, NEG)])
    return jnp.where(is_pass, pass_l, play_l), value


def log_prob_entropy(logits, action):
    logp_all = jax.nn.log_softmax(logits)
    p = jnp.exp(logp_all)
    entropy = -(p * jnp.where(p > 0, logp_all, 0.0)).sum()
    return logp_all[action], entropy


# ---------------------------------------------------------------- 보상 변형
def shaped_reward(kind, deal_scores, me, completed):
    """deal 이 끝난 step 에서만 0 이 아닌 보상.

    deal_scores: [4] 절대 좌석 기준 유효 벌점 (moon 반영)
    예) deal_scores=[3, 0, 0, 23], me=0
        abs  → -3/26 = -0.115
        rel  → -(3 - 7.67)/26 = +0.179
        pair → (sign(0-3) + sign(0-3) + sign(23-3)) / 3 = (-1 -1 +1)/3 = -0.333
    """
    d = deal_scores.astype(jnp.float32)
    mine = d[me]
    others = jnp.roll(d, -me)[1:]
    if kind == "abs":
        r = -mine / 26.0
    elif kind == "rel":
        r = -(mine - others.mean()) / 26.0
    elif kind == "pair":
        r = jnp.sign(others - mine).sum() / 3.0
    else:
        raise ValueError(kind)
    return jnp.where(completed, r, 0.0)


# ---------------------------------------------------------------- 환경 래퍼
def make_env(opponents):
    opp = tuple(opponents.split(",")) if "," in opponents else opponents
    return heart.make_classic_single_agent(pass_opponents=opp, play_opponents=opp)


def make_rollout(env, cfg):
    me = 0  # make_classic_single_agent 기본 controlled_player

    def env_step(params, carry, _):
        state, obs, key = carry
        key, k_act, k_reset = jax.random.split(key, 3)
        logits, value = policy_dist(params, obs)
        action = jax.random.categorical(k_act, logits)
        logp, _ = log_prob_entropy(logits, action)

        env_action = jnp.where(obs.match.phase == heart.PASS, action, jnp.minimum(action, 12))
        next_state, next_obs, _, terminated, info = env.step(state, env_action)

        completed = info.deal_completed
        reward = shaped_reward(cfg.reward, info.core.deal_scores, me, completed)
        if cfg.horizon == "deal":
            done = completed | terminated
        else:
            done = terminated

        # match 가 끝나면 새 match 로 자동 리셋
        reset_state, reset_obs = env.reset(k_reset)
        next_state = jax.tree_util.tree_map(
            lambda a, b: jnp.where(terminated, a, b), reset_state, next_state
        )
        next_obs = jax.tree_util.tree_map(
            lambda a, b: jnp.where(terminated, a, b), reset_obs, next_obs
        )

        transition = dict(
            obs=obs, action=action, logp=logp, value=value, reward=reward, done=done,
            deal_score=jnp.where(completed, info.core.deal_scores[me], 0).astype(jnp.float32),
            deal_done=completed.astype(jnp.float32),
        )
        return (next_state, next_obs, key), transition

    def rollout(params, carry):
        # carry 의 각 원소는 [num_envs, ...] 배치
        step = jax.vmap(partial(env_step, params), in_axes=(0, None))

        def scan_fn(c, x):
            return step(c, x)

        carry, traj = jax.lax.scan(scan_fn, carry, None, length=cfg.rollout_len)
        _, last_value = jax.vmap(partial(policy_dist, params))(carry[1])
        return carry, traj, last_value

    return rollout


def compute_gae(traj, last_value, lam):
    """γ=1 GAE. done 이면 다음 가치로 bootstrap 하지 않는다.

    예) 한 deal 의 마지막 step: reward=-0.5, done=1 → delta = -0.5 - V(s)
    """
    def back(carry, x):
        gae, next_v = carry
        r, v, d = x
        delta = r + next_v * (1.0 - d) - v
        gae = delta + lam * (1.0 - d) * gae
        return (gae, v), gae

    _, adv = jax.lax.scan(
        back,
        (jnp.zeros_like(last_value), last_value),
        (traj["reward"], traj["value"], traj["done"].astype(jnp.float32)),
        reverse=True,
    )
    return adv, adv + traj["value"]


# ---------------------------------------------------------------- PPO 업데이트
def make_update(env, cfg, tx):
    rollout = make_rollout(env, cfg)

    def loss_fn(params, batch):
        logits, value = jax.vmap(partial(policy_dist, params))(batch["obs"])
        logp, ent = jax.vmap(log_prob_entropy)(logits, batch["action"])
        ratio = jnp.exp(logp - batch["logp"])
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        v_loss = 0.5 * ((value - batch["ret"]) ** 2).mean()
        entropy = ent.mean()
        loss = pg + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
        approx_kl = ((ratio - 1) - jnp.log(ratio)).mean()
        return loss, (pg, v_loss, entropy, approx_kl)

    @jax.jit
    def update(params, opt_state, carry, key):
        carry, traj, last_value = rollout(params, carry)
        adv, ret = compute_gae(traj, last_value, cfg.gae_lambda)

        # [T, N, ...] → [T*N, ...]
        data = dict(obs=traj["obs"], action=traj["action"], logp=traj["logp"], adv=adv, ret=ret)
        data = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)
        n = cfg.rollout_len * cfg.num_envs
        mb = n // cfg.minibatches

        def epoch(state, k):
            params, opt_state = state
            perm = jax.random.permutation(k, n)

            def minibatch(state, idx):
                params, opt_state = state
                batch = jax.tree_util.tree_map(lambda x: x[idx], data)
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
                updates, opt_state = tx.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), aux

            idxs = perm[: mb * cfg.minibatches].reshape(cfg.minibatches, mb)
            return jax.lax.scan(minibatch, (params, opt_state), idxs)

        keys = jax.random.split(key, cfg.epochs)
        (params, opt_state), aux = jax.lax.scan(epoch, (params, opt_state), keys)
        pg, v_loss, entropy, kl = jax.tree_util.tree_map(lambda x: x.mean(), aux)

        metrics = dict(
            train_penalty=traj["deal_score"].sum() / jnp.maximum(traj["deal_done"].sum(), 1.0),
            deals=traj["deal_done"].sum(),
            pg_loss=pg, v_loss=v_loss, entropy=entropy, approx_kl=kl,
        )
        return params, opt_state, carry, metrics

    return update


# ---------------------------------------------------------------- 평가 (greedy)
def make_evaluator(opponents, matches):
    """greedy(argmax) 정책으로 rule bot 상대 deal 당 평균 벌점.

    params 를 인자로 받아 한 번만 컴파일된다.
    반환 예) (6.82, 0.09) → penalty/deal = 6.82 ± 0.09
    """
    env = make_env(opponents)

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

    def evaluate(params, seed=12345):
        # 평가 seed 고정 → 모든 체크포인트가 '같은 deal 들'로 평가됨 (paired 비교 가능)
        keys = jax.random.split(jax.random.key(seed), matches)
        totals, deals = map(np.asarray, batched(params, keys))
        mean = totals.sum() / deals.sum()
        se = (totals / deals).std(ddof=1) / np.sqrt(matches)
        return float(mean), float(se)

    return evaluate


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reward", default="abs", choices=["abs", "rel", "pair"])
    p.add_argument("--horizon", default="deal", choices=["deal", "match"])
    p.add_argument("--opponents", default="hard", help="easy|medium|hard 또는 'easy,medium,hard'")
    p.add_argument("--eval-opponents", default="hard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-matches", type=int, default=512)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--out", default=None)
    p.add_argument("--init", default=None,
                   help="이어서 학습할 체크포인트 (예: runs/abs_deal_s0/params_final.pkl)")
    p.add_argument("--resume", action="store_true",
                   help="G2: out 의 마지막 params_*.pkl (또는 ppo_state.pkl) 에서 이어서 학습. ppo_state.pkl 이 없으면 Adam 모멘트는 새로 시작")
    # H1 모델 크기 (--init 이 없을 때만 사용; 기본값 = 기존 구조)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--head-hidden", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    cfg = p.parse_args()

    out = cfg.out or f"runs/{cfg.reward}_{cfg.horizon}_s{cfg.seed}"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)
    print(f"[config] {vars(cfg)}\n[device] {jax.devices()}\n[out] {out}")

    env = make_env(cfg.opponents)
    key = jax.random.key(cfg.seed)
    key, k_init, k_env = jax.random.split(key, 3)
    params = init_params(k_init, hidden=cfg.hidden, embed=cfg.embed, head=cfg.head_hidden, depth=cfg.depth)
    if cfg.init:
        with open(cfg.init, "rb") as f:
            loaded = pickle.load(f)
        # train_marl.py 체크포인트에는 belief head 가 더 있으므로 PPO 에 필요한 키만 사용
        params = {k: loaded[k] for k in loaded if k in params or k in EXTRA_TRUNK}
        print(f"[init] ← {cfg.init}")
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    opt_state = tx.init(params)

    states, observations = jax.vmap(env.reset)(jax.random.split(k_env, cfg.num_envs))
    env_keys = jax.random.split(jax.random.key(cfg.seed + 10_000), cfg.num_envs)
    carry = (states, observations, env_keys)

    update = make_update(env, cfg, tx)
    evaluate = make_evaluator(cfg.eval_opponents, cfg.eval_matches)

    log_path = os.path.join(out, "log.csv")
    fields = ["update", "decisions", "deals_seen", "train_penalty", "eval_penalty", "eval_se",
              "entropy", "pg_loss", "v_loss", "approx_kl", "seconds"]
    u0, deals_seen = 0, 0.0
    state_path = os.path.join(out, "ppo_state.pkl")
    if cfg.resume:
        import glob
        if os.path.exists(state_path):
            with open(state_path, "rb") as f:
                st = pickle.load(f)
            params, opt_state, u0 = jax.tree_util.tree_map(jnp.asarray, (st["params"], st["opt_state"])) + (st["u"],)
            deals_seen = st["deals_seen"]
        else:
            ck = sorted(glob.glob(os.path.join(out, "params_0*.pkl")))
            if ck:
                with open(ck[-1], "rb") as f:
                    params = jax.tree_util.tree_map(jnp.asarray, pickle.load(f))
                opt_state = tx.init(params)
                u0 = int(os.path.basename(ck[-1])[7:13])
        if u0:
            key = jax.random.fold_in(key, u0)
            print(f"[resume] update {u0} 부터 (Adam 상태 {'복원' if os.path.exists(state_path) else '새로 시작'})")
    if not (cfg.resume and u0 and os.path.exists(log_path)):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    if u0 == 0:
        ev, se = evaluate(params)
        print(f"[eval] update 0 | penalty/deal vs {cfg.eval_opponents} = {ev:.3f} ± {se:.3f}")
    start = time.time()
    for u in range(u0 + 1, cfg.updates + 1):
        key, k = jax.random.split(key)
        params, opt_state, carry, m = update(params, opt_state, carry, k)
        m = {k_: float(v) for k_, v in m.items()}
        deals_seen += m["deals"]

        ev = se = ""
        if u % cfg.eval_every == 0 or u == cfg.updates:
            ev, se = evaluate(params)
        row = [u, u * cfg.num_envs * cfg.rollout_len, int(deals_seen), m["train_penalty"], ev, se,
               m["entropy"], m["pg_loss"], m["v_loss"], m["approx_kl"], time.time() - start]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        if u % 10 == 0 or ev != "":
            msg = (f"[upd {u:5d}] train_pen={m['train_penalty']:.3f} ent={m['entropy']:.3f} "
                   f"kl={m['approx_kl']:.4f} v_loss={m['v_loss']:.4f} t={time.time()-start:.0f}s")
            if ev != "":
                msg += f" | EVAL vs {cfg.eval_opponents}: {ev:.3f} ± {se:.3f}"
            print(msg, flush=True)

        if u % cfg.save_every == 0 or u == cfg.updates:
            with open(os.path.join(out, f"params_{u:06d}.pkl"), "wb") as f:
                pickle.dump(jax.device_get(params), f)
            if cfg.resume:
                with open(state_path + ".tmp", "wb") as f:
                    pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), u=u,
                                     deals_seen=deals_seen), f)
                os.replace(state_path + ".tmp", state_path)
    with open(os.path.join(out, "params_final.pkl"), "wb") as f:
        pickle.dump(jax.device_get(params), f)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()