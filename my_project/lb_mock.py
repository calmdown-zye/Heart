"""G5 리더보드식 모의 평가: heart.contest.run_league 를 그대로 호출한다 (docs/leaderboard.md 의 예: lineups=2048, rounds=8).

참가자
    - 학습 정책(.pkl): export_entry.py 로 entry.bin 을 만든 뒤 contest.load_submission 으로 읽음 (실제 제출과 같은 경로, argmax)
    - 제출 파일(entry.bin): 그대로 load_submission
    - rule bot: run_league 는 Submission(call=관측 배치 → (pass logits[286], play logits[13])) 만 받으므로,
      rule bot 의 행동을 one-hot logits 로 내보내는 얇은 래퍼를 만든다 (리더보드 규칙상 rule bot 은 실제 standings 에 없음 → 참고용).
      rule bot 의 난수 key 는 관측(손패·trick) 에서 결정적으로 만든다.
결과는 참고용이며 설정 선택에 쓰지 않는다.

실행 예)
    python my_project/lb_mock.py --out runs/dec3/g5 --seed 0
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import heart  # noqa: E402
import heart.contest as contest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PKLS = {   # 이름 → 체크포인트 (모두 시드 8: 최종 후보 f1_t10k_s8 과 같은 시드)
    "e5_add1_s8": "runs/dec/e5_add1_s8/params_final.pkl",
    "w0.4_s8": "runs/sweep/marl_ruleheavy_s8/params_final.pkl",
    "w1_selfplay_s8": "runs/sweep/marl_selfplay_s8/params_final.pkl",
    "fixed_ppo_cont_s8": "runs/sweep/ppo_cont_s8/params_final.pkl",
}
BINS = {
    "f1_t10k_s8(final_stage)": "entries/final_stage/calmdown-zye/entry.bin",
    "current_submission": "submissions/calmdown-zye/entry.bin",
    "hyunwoo-jung": "entries/hyunwoo-jung/entry.bin",
}
RULES = ("easy", "medium", "hard")


def rule_submission(tier):
    t = RULES.index(tier)
    pass_f = heart.make_rule_pass_policy(RULES[t])
    play_f = heart.make_rule_policy(RULES[t])

    def single(obs):
        h = obs.pass_hand_cards.astype(jnp.int32)
        p = obs.play_hand_cards.astype(jnp.int32)
        salt = (jnp.arange(1, 14) * (h + 2)).sum() * 131 + (jnp.arange(1, 14) * (p + 2)).sum()
        key = jax.random.fold_in(jax.random.key(7 + t), salt)
        ob = obs.match
        pa = pass_f(ob, key).astype(jnp.int32)
        card = play_f(ob.game, key).astype(jnp.int32)
        pass_l = jax.nn.one_hot(pa, 286) * 10.0
        play_l = jnp.where(p == card, 10.0, 0.0)
        return pass_l, play_l

    return contest.Submission(f"rule-{tier}", jax.jit(jax.vmap(single)), 0.0, 0)


def export(name, pkl, out):
    d = out / "entries" / name
    if not (d / "entry.bin").exists():
        subprocess.run([sys.executable, str(ROOT / "my_project/export_entry.py"), pkl, "--handle", "x", "--name", name,
                        "--description", "g5 mock", "--out", str(d)], check=True, cwd=ROOT)
    return d / "entry.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/dec3/g5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lineups", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for n, p in PKLS.items():
        b = export(n, p, out)
        entries.append(contest.load_submission(b.read_bytes(), n))
    for n, b in BINS.items():
        entries.append(contest.load_submission((ROOT / b).read_bytes(), n))
    for t in RULES:
        entries.append(rule_submission(t))
    st = contest.run_league(entries, lineups=a.lineups, rounds=a.rounds, seed=a.seed, chunk=a.chunk)
    rows = [dict(rank=s.rank, name=s.name, points=s.points, stderr=s.stderr, win=s.win_rate, last=s.last_rate,
                 elo=s.elo, elo_se=s.elo_stderr, matches=s.matches, deals=s.deals) for s in st]
    (out / f"league_seed{a.seed}.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['rank']:>2} {r['name']:<28} {r['points']:.3f} ± {r['stderr']:.3f}  win {r['win']:.3f}  "
              f"last {r['last']:.3f}  elo {r['elo']:.0f}±{r['elo_se']:.0f}  matches {r['matches']}")


if __name__ == "__main__":
    main()
