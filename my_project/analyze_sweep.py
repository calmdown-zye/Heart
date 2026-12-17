"""sweep 결과를 seed 단위로 비교하는 표를 만든다.

실행 예) HEART 폴더에서
    python my_project/analyze_sweep.py --ref ppo_cont
    # 출력 예)
    # == 1. 설정별 penalty/deal (seed 평균 ± seed 간 SE) ==
    # config          n  hard            medium          easy
    # ppo_cont        3  4.470 ± 0.012   4.430 ± 0.010   4.441 ± 0.015
    # marl            3  4.661 ± 0.008   ...
    # == 2. ref = ppo_cont 대비 차이 (seed 별 paired Δ 의 평균, 95% t 구간, df = n-1) ==
    # config          hard                        medium                      easy
    # marl            +0.191 [+0.150, +0.232]     ...
    # → 결과 표는 runs/sweep/summary.md 에도 저장

계산 방법
    - 각 run 의 params_final.pkl 을 같은 평가 seed 의 match M 개로 rule bot ×3 상대 평가 (compare_paired.py 와 동일)
    - match 별 결과는 runs/sweep/<run>/eval_<opp>_<M>_<seed>.npz 로 캐시 → 다시 실행하면 평가 생략
    - 비교는 같은 학습 seed 끼리 짝지어 Δ_s = μ̂(config, s) - μ̂(ref, s) 를 구하고,
      seed 가 분석 단위이므로 Δ_s 들의 평균과 t 분포 구간을 보고한다 (학습 seed 변동까지 반영).
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_paired import make_per_match, summarize  # noqa: E402

# df 1~30 의 97.5% t 분위수 (scipy 없이)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return T975[df - 1] if 1 <= df <= 30 else 1.96


def evaluate_run(run: Path, opp: str, matches: int, seed: int, evaluators: dict):
    cache = run / f"eval_{opp}_{matches}_{seed}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["totals"], z["deals"]
    if opp not in evaluators:
        evaluators[opp] = make_per_match(opp, matches, seed)
    params = pickle.load(open(run / "params_final.pkl", "rb"))
    totals, deals = evaluators[opp](params)
    np.savez(cache, totals=totals, deals=deals)
    return totals, deals


def fmt(m, se):
    return f"{m:.3f} ± {se:.3f}" if not math.isnan(se) else f"{m:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/sweep")
    p.add_argument("--ref", default="ppo_cont", help="비교 기준 설정 이름")
    p.add_argument("--opponents", nargs="+", default=["hard", "medium", "easy"])
    p.add_argument("--matches", type=int, default=2048)
    p.add_argument("--seed", type=int, default=12345, help="평가용 seed (학습 seed 와 별개)")
    a = p.parse_args()

    root = Path(a.root)
    runs = defaultdict(dict)  # config -> {train_seed: path}
    for d in sorted(root.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if m and (d / "params_final.pkl").exists():
            runs[m.group(1)][int(m.group(2))] = d
    if not runs:
        sys.exit(f"{root} 에 끝난 run 이 없습니다")
    print(f"[found] " + ", ".join(f"{c}(seeds {sorted(s)})" for c, s in runs.items()), flush=True)

    # mu[config][opp][seed] = penalty/deal
    mu = defaultdict(lambda: defaultdict(dict))
    evaluators = {}
    for opp in a.opponents:
        for config, seeds in runs.items():
            for s, path in seeds.items():
                totals, deals = evaluate_run(path, opp, a.matches, a.seed, evaluators)
                mu[config][opp][s] = summarize(totals, deals)[0]
                print(f"  eval {config}_s{s} vs {opp}: {mu[config][opp][s]:.3f}", flush=True)

    lines = []
    lines.append(f"## 1. 설정별 penalty/deal (seed 평균 ± seed 간 SE, {a.matches} matches, 평가 seed {a.seed})\n")
    lines.append("| config | n seeds | " + " | ".join(f"vs {o}" for o in a.opponents) + " |")
    lines.append("|---|---|" + "---|" * len(a.opponents))
    order = sorted(runs, key=lambda c: (c != a.ref, c))
    for c in order:
        cells = []
        for o in a.opponents:
            v = np.array(list(mu[c][o].values()))
            se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
            cells.append(fmt(v.mean(), se))
        lines.append(f"| {c} | {len(runs[c])} | " + " | ".join(cells) + " |")

    if a.ref in runs:
        lines.append(f"\n## 2. ref = {a.ref} 대비 Δ = config − ref (같은 학습 seed 끼리 짝, 95% t 구간)\n")
        lines.append("음수 = config 가 벌점을 덜 먹음 (더 좋음). * = 구간이 0 을 포함하지 않음.\n")
        lines.append("| config | paired seeds | " + " | ".join(f"vs {o}" for o in a.opponents) + " |")
        lines.append("|---|---|" + "---|" * len(a.opponents))
        for c in order:
            if c == a.ref:
                continue
            common = sorted(set(runs[c]) & set(runs[a.ref]))
            cells = []
            for o in a.opponents:
                d = np.array([mu[c][o][s] - mu[a.ref][o][s] for s in common])
                if len(d) >= 2:
                    se = d.std(ddof=1) / math.sqrt(len(d))
                    lo, hi = d.mean() - t975(len(d) - 1) * se, d.mean() + t975(len(d) - 1) * se
                    star = "*" if lo > 0 or hi < 0 else ""
                    cells.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
                elif len(d) == 1:
                    cells.append(f"{d[0]:+.3f} (seed 1개)")
                else:
                    cells.append("—")
            lines.append(f"| {c} | {common} | " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print("\n" + text)
    (root / "summary.md").write_text(text + "\n")
    print(f"\n→ {root / 'summary.md'}")


if __name__ == "__main__":
    main()
