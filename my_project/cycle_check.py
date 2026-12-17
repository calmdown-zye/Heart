"""E2: 한 run 의 학습 중 스냅샷(params_000500 … 003000)끼리 리그 → 쌍별 승률 행렬과 순환(A>B>C>A) 검사.

실행) python my_project/cycle_check.py runs/dec/e2u_a0.03_s0 runs/sweep/marl_ruleheavy_s0 --matches 16
출력) <run>/cycle.json = {"names", "winrate" [6,6], "cycles": [[a,b,c], ...], "n_cycles", "intransitivity"}
    winrate[i,j] = 같은 테이블에서 i 의 최종 점수가 j 보다 낮았던 비율 (무승부 0.5)
    intransitivity = 순환 삼각형 수 / 전체 삼각형 수 (C(6,3)=20)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import h2h_eval  # noqa: E402

SNAPS = [f"params_{u:06d}.pkl" for u in (500, 1000, 1500, 2000, 2500, 3000)]


def winrate(seats, scores, E):
    wins = np.zeros((E, E))
    for a, b in itertools.combinations(range(4), 2):
        ea, eb = seats[:, a], seats[:, b]
        res = np.sign(scores[:, b] - scores[:, a])
        np.add.at(wins, (ea, eb), (res > 0) + 0.5 * (res == 0))
        np.add.at(wins, (eb, ea), (res < 0) + 0.5 * (res == 0))
    tot = wins + wins.T
    return np.where(tot > 0, wins / np.maximum(tot, 1e-9), 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--matches", type=int, default=16)
    a = ap.parse_args()
    for r in a.runs:
        r = Path(r)
        if (r / "cycle.json").exists():
            continue
        specs = [str(r / s) for s in SNAPS]
        out = r / "cycle_h2h"
        h2h_eval.run(specs, SimpleNamespace(matches=a.matches, seed=777, chunk=4096), out)
        z = np.load(out / "raw.npz")
        W = winrate(z["seats"], z["scores"], len(specs))
        cyc = []
        for i, j, k in itertools.combinations(range(len(specs)), 3):
            for x, y, w in ((i, j, k), (i, k, j)):
                if W[x, y] > 0.5 and W[y, w] > 0.5 and W[w, x] > 0.5:
                    cyc.append([SNAPS[x][7:13], SNAPS[y][7:13], SNAPS[w][7:13]])
        res = dict(names=[s[7:13] for s in SNAPS], winrate=W.round(4).tolist(), cycles=cyc,
                   n_cycles=len(cyc), intransitivity=len(cyc) / 20)
        (r / "cycle.json").write_text(json.dumps(res, indent=1))
        print(f"[cycle] {r}: {len(cyc)} cycles", flush=True)


if __name__ == "__main__":
    main()
