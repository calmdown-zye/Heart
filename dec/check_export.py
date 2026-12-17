"""export 된 entry.bin 이 같은 관측에서 hearts_net.forward(pkl) 와 같은 logits 를 내는지 (F3/F4 구조 포함)."""
import pickle, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, "my_project")
import heart, heart.contest as contest
from hearts_net import forward
pkl, binp = sys.argv[1], sys.argv[2]
params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pkl, "rb")))
sub = contest.load_submission(Path(binp).read_bytes(), "chk")
core = heart.make("classic-v0")
keys = jax.random.split(jax.random.key(3), 256)
state, _ = jax.vmap(core.reset)(keys)
lay = jax.vmap(contest._slots)(state)
maxd = 0.0
for t in range(60):
    p = state.active_player.astype(jnp.int32)
    obs = jax.vmap(contest._seat_observation)(state, p, lay[jnp.arange(256), p], lay[jnp.arange(256), p])
    bp, bl = sub.call(obs)
    fp, fl, _ = jax.vmap(lambda o: forward(params, o))(obs)
    is_pass = state.phase == heart.PASS
    d = jnp.where(is_pass, jnp.abs(bp - fp).max(-1), jnp.abs(bl - fl).max(-1))
    maxd = max(maxd, float(d.max()))
    a = jnp.where(is_pass, jnp.argmax(jnp.where(obs.pass_action_mask, bp, -jnp.inf), -1),
                  lay[jnp.arange(256), p][jnp.arange(256), jnp.argmax(jnp.where(obs.play_action_mask, bl, -jnp.inf), -1)])
    new, *_ = jax.vmap(core.step)(state, a.astype(jnp.int32))
    lay = contest._carry_layouts(state, new, lay, lay)[0] if False else jax.vmap(contest._slots)(new)
    state = new
print(f"[check_export] {binp}: max |logit diff| = {maxd:.2e}, flops/decision={sub.flops_per_decision if hasattr(sub,'flops_per_decision') else 'n/a'}")
