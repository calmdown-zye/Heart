"""학습된 체크포인트를 리더보드 제출 폴더로 내보낸다.

실행 예) HEART 폴더에서
    python my_project/export_entry.py runs/abs_deal_s0/params_final.pkl \
        --handle <github-handle> --name my-ppo --description "PPO vs rule-hard, abs reward"
    # 출력 예) size=181,234 bytes, flops/decision=1,050,112
    #          → submissions/<github-handle>/entry.bin, entry.toml, validation.json
    # 제출용이 아니라 평가용으로만 export 할 때는 --out 으로 다른 폴더에 (submissions/ 를 건드리지 않음)
    python my_project/export_entry.py runs/sweep/ppo_cont_s1/params_final.pkl \
        --handle x --name ppo-s1 --description eval --out entries/ppo_cont_s1
    # → entries/ppo_cont_s1/entry.bin
"""

import argparse
import pickle
import sys
from pathlib import Path

import jax

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
from hearts_net import forward  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--handle", required=True, help="GitHub 아이디 (소문자)")
    p.add_argument("--name", required=True)
    p.add_argument("--description", required=True)
    p.add_argument("--out", default=None, help="저장 폴더 (기본: submissions/<handle>)")
    a = p.parse_args()

    with open(a.checkpoint, "rb") as f:
        params = pickle.load(f)
    params = jax.tree_util.tree_map(jax.numpy.asarray, params)  # numpy 배열을 tracer 로 인덱싱하지 않도록 (F4 seq)

    def single(obs):
        # 입력: 배치 없는 관측 1개 → 출력: pass_logits[286], play_logits[13]
        pass_logits, play_logits, _ = forward(params, obs)
        return pass_logits, play_logits

    policy = jax.vmap(single)  # 제출 계약은 [batch, ...] 입출력
    entry = heart.save_submission(
        policy, a.out or f"submissions/{a.handle}", name=a.name, description=a.description
    )
    print(f"size={entry.size_bytes:,} bytes, flops/decision={entry.flops_per_decision:,.0f}")
    print(f"→ submissions/{a.handle}/ (entry.bin, entry.toml, validation.json)")


if __name__ == "__main__":
    main()