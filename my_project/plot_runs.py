"""여러 실행(runs/*)의 학습 곡선을 한 그림으로 비교.

실행 예)
    python my_project/plot_runs.py runs/marl_s0 runs/marl_localV_s0 runs/marl_nobelief_s0 \
        --out curves.png
    # 출력: curves.png (좌: rule-hard 상대 평가 벌점, 중: 학습 중 벌점, 우: belief 정확도)

같은 설정의 seed 여러 개는 이름에서 '_s숫자'를 떼어 묶고 평균 ± 표준오차 띠로 그린다.
    예) runs/marl_s0, runs/marl_s1, runs/marl_s2 → "marl" 한 줄
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read(run):
    with open(Path(run) / "log.csv") as f:
        rows = list(csv.DictReader(f))
    return rows


def series(rows, key):
    xs, ys = [], []
    for r in rows:
        if r.get(key, "") not in ("", None):
            xs.append(int(r["update"]))
            ys.append(float(r[key]))
    return np.array(xs), np.array(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="curves.png")
    a = p.parse_args()

    groups = defaultdict(list)
    for run in a.runs:
        groups[re.sub(r"_s\d+$", "", Path(run).name)].append(read(run))

    panels = [("eval_hard", "vs rule-hard×3 penalty/deal (greedy)"),
              ("train_penalty", "learner penalty/deal (training)"),
              ("belief_acc", "belief accuracy (chance = 0.33)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, title) in zip(axes, panels):
        for name, runs in groups.items():
            data = [series(r, key) for r in runs]
            data = [d for d in data if len(d[0])]
            if not data:
                continue
            n = min(len(d[0]) for d in data)
            x = data[0][0][:n]
            ys = np.stack([d[1][:n] for d in data])
            mean = ys.mean(0)
            ax.plot(x, mean, label=f"{name} (n={len(data)})")
            if len(data) > 1:
                se = ys.std(0, ddof=1) / np.sqrt(len(data))
                ax.fill_between(x, mean - se, mean + se, alpha=0.2)
        if key == "eval_hard":
            ax.axhline(6.5, ls="--", c="gray", lw=1, label="equal share 6.5")
        ax.set_title(title)
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(a.out)


if __name__ == "__main__":
    main()
