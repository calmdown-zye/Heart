"""같은 구조 정책 K개를 logit 평균 앙상블 체크포인트 하나로 묶는다 (12/14).

    python my_project/make_ensemble.py --out runs/h5/ens5_mix3spx \
        runs/h/h3_mix3_spx_s5/params_final.pkl ... runs/h/h3_mix3_spx_s9/params_final.pkl

저장 형식: {구성원 0 의 actor 키들, "ens": 구성원 K개의 actor 키를 앞 축으로 쌓은 것}.
hearts_net.forward 는 "ens" 키가 있으면 K개 forward 의 logit 평균을 돌려준다.
구성원 0 의 키를 함께 넣는 것은 ACTOR_KEYS 를 꺼내는 기존 로더(eval_dec 등)가 그대로 동작하게 하기 위함이며, 행동에는 쓰이지 않는다.
결정당 flops ≈ K × 단일 정책 (256 구조 0.89M → K=5 이면 4.44M, 상한 5M).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from h2h_eval import ACTOR_KEYS  # noqa: E402
from hearts_net import EXTRA_TRUNK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = []
    for m in a.members:
        p = pickle.load(open(m, "rb"))
        assert "ens" not in p, f"{m}: 이미 앙상블"
        ms.append({k: p[k] for k in list(ACTOR_KEYS) + [k for k in EXTRA_TRUNK if k in p]})
    keys = set(ms[0])
    assert all(set(m) == keys for m in ms), "구성원 구조가 다름"
    ens = {k: jax.tree_util.tree_map(lambda *x: np.stack([np.asarray(v) for v in x]), *[m[k] for m in ms]) for k in keys}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump({**ms[0], "ens": ens}, open(out / "params_final.pkl", "wb"))
    json.dump({"members": a.members}, open(out / "members.json", "w"), indent=1)
    print(f"[ensemble] K={len(ms)} → {out}/params_final.pkl")


if __name__ == "__main__":
    main()
