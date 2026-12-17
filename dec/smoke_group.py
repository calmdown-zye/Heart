"""E3 그룹 모드 검사: 그룹 구성원의 deal 경계·손패가 같은지, deal step 수 분포."""
import sys, types
sys.path.insert(0, "my_project")
import jax, jax.numpy as jnp, numpy as np
import train_marl as tm
cfg = types.SimpleNamespace(pool_size=8, critic="central", reward="abs", horizon="deal", adv="group",
    group_size=4, num_envs=32, rollout_len=128, seed=0, opp_sampler="mix", p_self=0.2, p_pool=0.2,
    p_rule=0.6, rule_weights=[0.2, 0.3, 0.5], pfsp_self=0.0, group_std=False)
params = tm.init_params(jax.random.key(0))
pool = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 8), params["actor"])
core, rollout, init_carry = tm.make_rollout(cfg)
probs = jnp.ones(11) / 11
carry = init_carry(jax.random.key(1), jax.random.key(2), 1, probs)
h0 = np.asarray(carry[0].game.hands).reshape(8, 4, 4, 52)
assert (h0 == h0[:, :1]).all(), "초기 손패가 그룹 안에서 다름"
ro = jax.jit(rollout)
for it in range(6):
    carry, traj, _ = ro(params, pool, jnp.int32(1), probs, carry)
    comp = np.asarray(traj["completed"]).reshape(128, 8, 4)
    valid = np.asarray(traj["valid"]).reshape(128, 8, 4)
    assert (comp == comp[..., :1]).all(), "deal 종료 시점이 그룹 안에서 다름"
    assert (valid == valid[..., :1]).all()
    h = np.asarray(carry[0].game.hands).reshape(8, 4, 4, 52)
    fresh = np.asarray(carry[3]).reshape(8, 4)
    assert (h[fresh[:, 0]] == h[fresh[:, 0]][:, :1]).all(), "다음 deal 손패가 그룹 안에서 다름"
    adv, silent = tm.group_advantage(traj, cfg)
    t_comp = [np.nonzero(comp[:, g, 0])[0].tolist() for g in range(8)]
    print(f"rollout {it}: deal 종료 step {t_comp[:3]} valid={valid.mean():.3f} silent={float(silent.mean()):.3f}")
print("GROUP OK")
