"""H 실험 리더보드 재현 리그 (mock_lb).

docs/leaderboard.md 와 같은 방식: heart.contest 의 _league_schedule (lineup 고정 + 좌석 회전 + deal 공유) 과
_play_matches (100점까지 완전한 match) 를 그대로 쓴다. run_league 와 다른 점은 두 가지뿐:
  (1) '우리 자리' (후보) 가 앉은 테이블만 실제로 돌린다 (후보가 없는 테이블은 후보 수치에 영향이 없음).
  (2) 후보의 cluster(=lineup 블록) 별 값을 저장 → 같은 seed 의 다른 후보와 cluster 단위로 짝지은 차이와 95% 구간을 낼 수 있음.
참가자 (results/allowed_entries.md 의 허용 집합만):
  다른 팀: hyunwoo-jung / rule bot 3종 / 우리 과거 제출본 2개 (ee7bc8 PPO, 1d63f2 w=0.4) / 후보 1개 (= 7명).
  현재 제출본 f1_sched_s8 (f7380e) 은 '후보' 자리에 넣어 기준선으로 잰다.
후보: .pkl (export_policy → load_submission, 실제 제출과 같은 경로·argmax) 또는 entry.bin.

실행 예) python my_project/mock_lb.py --cand current=entries/candidates/f1_sched_s8/calmdown-zye/entry.bin \
             --cand f1_t10k_s8=runs/dec2/f1_t10k_s8/params_final.pkl --out runs/h/mock_lb --seed 0
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart.contest as contest  # noqa: E402
from hearts_net import forward  # noqa: E402
from lb_mock import rule_submission  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIELD_BINS = {   # 이름 → (경로, md5)   허용 목록 (results/allowed_entries.md) 과 md5 가 다르면 중단
    "hyunwoo-jung": ("entries/hyunwoo-jung/entry.bin", "3bc74702d9887eb7808879057fe66aa6"),
    "past_ppo_1030": ("entries/ppo_cont_pr1/entry.bin", "ee7bc8b43f9039e9a6e92c092cad5f7e"),
    "past_w04_1105": ("submissions/calmdown-zye/entry.bin", "1d63f2314ca91e4df8ac2af4915cc4db"),
}
RULES = ("easy", "medium", "hard")
CAND = 6   # 후보의 엔트리 번호 (field 6명 뒤)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_field():
    ents = []
    for n, (p, m) in FIELD_BINS.items():
        assert md5(ROOT / p) == m, f"{p} md5 불일치 → 허용 목록 밖"
        ents.append(contest.load_submission((ROOT / p).read_bytes(), n))
    ents += [rule_submission(t) for t in RULES]
    return ents


def load_cand(name, path):
    path = ROOT / path if not Path(path).is_absolute() else Path(path)
    if path.suffix == ".bin":
        return contest.load_submission(path.read_bytes(), name)
    params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(open(path, "rb")))

    def single(obs):
        a, b, _ = forward(params, obs)
        return a, b
    blob = contest.export_policy(jax.vmap(single))
    return contest.load_submission(blob, name)   # 실제 리더보드와 같은 검사 (flops ≤ 5M 등)


def run(entries, lineups, rounds, seed, chunk):
    sched = contest._league_schedule(len(entries), lineups, rounds, seed)
    vals, won, last, deals_n, matches = {}, 0, 0, 0, 0
    for r, (seating, keys) in enumerate(sched):
        rows = np.flatnonzero((seating == CAND).any(1))
        for s in range(0, len(rows), chunk):
            idx = rows[s:s + chunk]
            scores, deals, winners, over, refused, nonfinite = contest._play_matches(
                entries, keys[idx], seating[idx], contest.MAX_CLASSIC_CORE_STEPS)
            assert not refused and not nonfinite and over.all()
            per_deal = scores / np.maximum(deals, 1)[:, None]
            losers = scores == scores.max(1, keepdims=True)
            seat = np.argmax(seating[idx] == CAND, 1)
            ar = np.arange(len(idx))
            g = (r // 4) * lineups + idx
            for gi, v in zip(g, per_deal[ar, seat]):
                vals.setdefault(int(gi), []).append(float(v))
            won += int(winners[ar, seat].sum()); last += int(losers[ar, seat].sum())
            deals_n += int(deals.sum()); matches += len(idx)
    groups = np.array(sorted(vals)); cv = np.array([np.mean(vals[g]) for g in groups])
    return dict(points=float(cv.mean()), stderr=float(cv.std(ddof=1) / np.sqrt(len(cv))), win=won / matches,
                last=last / matches, matches=matches, deals=deals_n), groups, cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="이름=경로(.pkl|.bin)")
    ap.add_argument("--out", default="runs/h/mock_lb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lineups", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    field = load_field()
    for c in a.cand:
        name, path = c.split("=", 1)
        f = out / f"{name}_seed{a.seed}.json"
        if f.exists():
            print("skip", f); continue
        cand = load_cand(name, path)
        res, groups, cv = run(field + [cand], a.lineups, a.rounds, a.seed, a.chunk)
        res.update(name=name, path=path, seed=a.seed, lineups=a.lineups, rounds=a.rounds,
                   flops=cand.flops_per_decision, field=[e.name for e in field])
        np.savez(out / f"{name}_seed{a.seed}.npz", groups=groups, values=cv)
        f.write_text(json.dumps(res, indent=1))
        print(f"{name:<30} {res['points']:.3f} ± {res['stderr']:.3f}  win {res['win']:.3f}  last {res['last']:.3f}  "
              f"matches {res['matches']}  flops {res['flops']:,.0f}", flush=True)


if __name__ == "__main__":
    main()
