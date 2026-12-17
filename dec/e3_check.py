"""E3 구현 점검 (실제 학습 설정, 학습된 e3_g8_dr_s0 정책):
1) 그룹 복제가 같은 손패·패스 방향·좌석 구성·match 점수로 시작하는지 (deal 시작마다)
2) silent group 비율, 3) advantage 부호·스케일 (같은 rollout 의 GAE advantage 와 비교)"""
import sys, types, pickle
sys.path.insert(0, "my_project")
import jax, jax.numpy as jnp, numpy as np
import train_marl as tm
for G in (4, 8):
    cfg = types.SimpleNamespace(pool_size=8, critic="central", reward="abs", horizon="deal", adv="group",
        group_size=G, num_envs=512, rollout_len=128, seed=0, opp_sampler="mix", p_self=0.2, p_pool=0.2,
        p_rule=0.6, rule_weights=[0.2, 0.3, 0.5], pfsp_self=0.0, group_std=False, gae_lambda=0.95)
    actor = pickle.load(open(f"runs/dec/e3_g{G}_dr_s0/params_final.pkl", "rb"))
    params = tm.init_params(jax.random.key(0), actor)
    pool = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 8), params["actor"])
    core, rollout, init_carry = tm.make_rollout(cfg)
    probs = jnp.ones(11) / 11
    carry = init_carry(jax.random.key(1), jax.random.key(2), 8, probs)
    ro = jax.jit(rollout)
    bad = dict(hands=0, passdir=0, seats=0, scores=0); n_starts = 0
    sil, advs, gaes, dme, dmu = [], [], [], [], []
    for it in range(20):
        st, seats = carry[0], carry[1]
        fresh = np.asarray(carry[3]).reshape(-1, G)[:, 0]
        h = np.asarray(st.game.hands).reshape(-1, G, 4, 52)[fresh]
        pdir = np.asarray(st.pass_direction).reshape(-1, G)[fresh]
        sc = np.asarray(st.match_scores).reshape(-1, G, 4)[fresh]
        se = np.asarray(seats).reshape(-1, G, 4)[fresh]
        n_starts += fresh.sum()
        bad["hands"] += int((h != h[:, :1]).any((1, 2, 3)).sum()); bad["passdir"] += int((pdir != pdir[:, :1]).any(1).sum())
        bad["seats"] += int((se != se[:, :1]).any((1, 2)).sum()); bad["scores"] += int((sc != sc[:, :1]).any((1, 2)).sum())
        carry, traj, last_v = ro(params, pool, jnp.int32(8), probs, carry)
        adv, silent = tm.group_advantage(traj, cfg)
        gae, _ = tm.multi_seat_gae(traj, last_v, 0.95)
        m = np.asarray(traj["learner"]) > 0
        sil.append(np.asarray(silent)[m]); advs.append(np.asarray(adv)[m]); gaes.append(np.asarray(gae)[m])
    sil, advs, gaes = map(np.concatenate, (sil, advs, gaes))
    print(f"== G={G} (Dr. GRPO, 학습된 e3_g{G}_dr_s0 정책, rollout 20회)")
    print(f"  deal 시작 {n_starts} 그룹 중 불일치: {bad}")
    print(f"  silent 결정 비율 {sil.mean():.3f}")
    print(f"  group adv: mean {advs.mean():+.4f} sd {advs.std():.4f} |adv|>0 비율 {(advs!=0).mean():.3f}")
    print(f"  GAE  adv: mean {gaes.mean():+.4f} sd {gaes.std():.4f}")
    print(f"  corr(group adv, GAE adv) = {np.corrcoef(advs, gaes)[0,1]:+.3f}  (부호가 맞으면 양수)")
    nz = advs != 0
    print(f"  부호 일치율(둘 다 0 아님) = {(np.sign(advs[nz]) == np.sign(gaes[nz])).mean():.3f}")
