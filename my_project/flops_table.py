"""H1 준비: 모델 크기별 결정당 flops (heart.contest 의 리더보드 계산 그대로: export → load_submission → cost_analysis).
GPU 불필요 (CPU 로 컴파일만). 결과 → results/40_flops_table.md 용 표 출력, runs/h/flops.json 저장.

실행 예) JAX_PLATFORMS=cpu python my_project/flops_table.py
"""
import itertools
import json
import sys
from pathlib import Path

import jax

sys.path.insert(0, str(Path(__file__).parent))
import heart.contest as contest  # noqa: E402
from hearts_net import forward, init_params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LIMIT = contest.MAX_FLOPS_PER_DECISION


def measure(params):
    def single(obs):
        a, b, _ = forward(params, obs)
        return a, b
    blob = contest.export_policy(jax.vmap(single), platforms=("cpu",))
    sub = contest.load_submission(blob, "probe", max_flops=1e12)
    return sub.flops_per_decision, len(blob)


def main():
    rows = []
    grid = list(itertools.product((256, 512, 768, 1024), (2, 3), (128, 256), (64, 128)))
    for h, d, e, hh in grid:
        p = init_params(jax.random.key(0), hidden=h, embed=e, head=hh, depth=d)
        n = sum(x.size for x in jax.tree_util.tree_leaves(p))
        f, size = measure(p)
        rows.append(dict(hidden=h, depth=d, embed=e, head=hh, params=int(n), flops=f, bytes=size,
                         ok90=f <= 0.9 * LIMIT))
        print(f"h={h:4d} d={d} e={e:3d} hh={hh:3d} params={n:9,d} flops={f:12,.0f} bytes={size:10,d} {'OK' if f <= 0.9*LIMIT else '--'}", flush=True)
    out = ROOT / "runs/h"; out.mkdir(parents=True, exist_ok=True)
    (out / "flops.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
