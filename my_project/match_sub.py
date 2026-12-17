"""entry.bin 의 원본 체크포인트를 '같은 관측 → 같은 행동' 으로 찾는다 (export 그래프는 코드가 바뀌면 md5 가 달라지므로).

무작위 합법 행동으로 진행한 게임에서 관측 배치를 모아, bin 과 각 후보 pkl 의 (마스크된) argmax 행동 일치율과 logits 최대 차이를 잰다.
실행) python my_project/match_sub.py submissions/calmdown-zye/entry.bin runs/dec3/subid/cands.txt
"""
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
import heart.contest as contest  # noqa: E402
from hearts_net import forward  # noqa: E402


def observations(B=512, steps=(0, 3, 10, 25, 40, 60, 80)):
    core = heart.make("classic-v0")
    keys = jax.random.split(jax.random.key(11), B)
    state, _ = jax.vmap(core.reset)(keys)
    pl = pa = jax.vmap(contest._slots)(state)
    step = jax.jit(jax.vmap(core.step))
    obs_all = []
    k = jax.random.key(5)
    for t in range(max(steps) + 1):
        p = state.active_player.astype(jnp.int32)
        rows = jnp.arange(B)
        ob = jax.vmap(contest._seat_observation)(state, p, pa[rows, p], pl[rows, p])
        if t in steps:
            obs_all.append(ob)
        k, k1 = jax.random.split(k)
        g = jax.random.gumbel(k1, (B, 286))
        pass_a = jnp.argmax(jnp.where(ob.pass_action_mask, g, -jnp.inf), -1)
        slot = jnp.argmax(jnp.where(ob.play_action_mask, g[:, :13], -jnp.inf), -1)
        a = jnp.where(state.phase == heart.PASS, pass_a, pl[rows, p][rows, slot].astype(jnp.int32))
        nxt, *_ = step(state, a)
        pa, pl = contest._carry_layouts(state, nxt, pa, pl)
        state = nxt
    return obs_all


def acts(out, ob):
    pa = jnp.argmax(jnp.where(ob.pass_action_mask, out[0], -jnp.inf), -1)
    pl = jnp.argmax(jnp.where(ob.play_action_mask, out[1], -jnp.inf), -1)
    return jnp.where(ob.match.phase == heart.PASS, pa, pl)


def main():
    binp, cands = sys.argv[1], Path(sys.argv[2]).read_text().split()
    sub = contest.load_submission(Path(binp).read_bytes(), "sub")
    obs = observations()
    ref = [(acts(sub.call(o), o), sub.call(o)) for o in obs]
    res = []
    for c in cands:
        try:
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(c, "rb")))
            f = jax.jit(jax.vmap(lambda o: forward(params, o)[:2]))
            agree, diff = [], 0.0
            for o, (ra, rl) in zip(obs, ref):
                out = f(o)
                agree.append(np.asarray(acts(out, o) == ra))
                d = jnp.where(o.match.phase[:, None] == heart.PASS, jnp.abs(out[0] - rl[0]).max(-1, keepdims=True),
                              jnp.abs(jnp.where(o.play_action_mask, out[1] - rl[1], 0)).max(-1, keepdims=True))
                diff = max(diff, float(d.max()))
            r = (c, float(np.concatenate(agree).mean()), diff)
        except Exception as e:  # noqa: BLE001
            r = (c, -1.0, float("nan"))
            print("ERR", c, e)
        res.append(r)
        print(f"{r[0]} agree={r[1]:.4f} maxdiff={r[2]:.2e}", flush=True)
    best = max(res, key=lambda r: r[1])
    print("BEST", best[0], best[1], best[2])
    Path("runs/dec3/subid/behav.txt").write_text("\n".join(f"{a} {b:.4f} {c:.3e}" for a, b, c in res) + f"\nBEST {best[0]} {best[1]:.4f} {best[2]:.3e}\n")


if __name__ == "__main__":
    main()
