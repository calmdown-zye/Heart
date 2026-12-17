"""H 실험 승격·H4 작업 생성 (12/11 밤~). make_tasks3 의 작업 이름·출력 폴더를 그대로 쓰는 설정 단위 build(c, s).

    python dec/make_tasks4.py P --runs h2_px0.1 h1_sched_a512 [--seeds 5 6 7 8 9]   # 확인 시드 승격 (+ 시드마다 exploiter 1개)
    python dec/make_tasks4.py PX --runs h2_px0.1_s7                                  # 제출 후보 run 의 exploiter 2개 추가 (x1, x2)
    python dec/make_tasks4.py CUR                                                    # 현재 제출본 f1_sched_s8 exploiter x1, x2
    python dec/make_tasks4.py H4 --runs <gen1 설정> --rule <H3 rule 전문가 이름> [--px 0.1] [--seeds 0 1 2]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_tasks2 import ROOT, INIT, W04, task, fin  # noqa: E402
from make_tasks3 import H, D2, HJ, arch_args, marl, ppo, exploiter  # noqa: E402

MOCK = "runs/h/mock_lb"


def mock(name, s):
    return f" && python my_project/mock_lb.py --cand {name}_s{s}={H}/{name}_s{s}/params_final.pkl --out {MOCK}"


def stud(prio, name, s, extra, **kw):
    return marl(prio, name, s, extra, post=mock(name, s), **kw)


def X0(s):
    """H2 고정 exploiter: 같은 시드 f1_t10k 를 겨냥 (시드 0–2 = H0 에서 새로, 5–9 = G4 의 g4x)."""
    if s in (0, 1, 2):
        return fin(f"{H}/x_f1_t10k_s{s}_x0")
    return fin(f"runs/dec3/g4x_f1_t10k_s{s}_x0")


def t10(s):
    return fin(f"{D2}/ppo_cont10k_s{s}"), fin(f"{D2}/selfplay10k_s{s}")


def rule_expert(n, s, prio="30"):
    if n == "hard":
        return t10(s)[0]
    if n == "mix3":
        return ppo(prio, "h3r_mix3", s, f"--init {INIT} --opponents easy,medium,hard", updates=10000)
    if n == "mix3x":
        return marl(prio, "h3r_mix3x", s, f"--p-self 0 --p-pool 0 --p-rule 1 --rule-weights 1 1 1 --p-x 0.1 --x-opp {X0(s)}",
                    updates=10000, deps=[X0(s)])
    raise ValueError(n)


def league_expert(n, s, prio="30"):
    if n == "sp":
        return t10(s)[1]
    if n == "spx":
        return marl(prio, "h3l_spx", s, f"--p-self 1 --p-pool 0 --p-rule 0 --p-x 0.1 --x-opp {X0(s)}", updates=10000, deps=[X0(s)])
    if n == "spe":
        return marl(prio, "h3l_spe", s, f"--p-self 1 --p-pool 0 --p-rule 0 --entry-opp {HJ} --p-entry 0.1", updates=10000)
    raise ValueError(n)


def build(c, s, prio="40"):
    """설정 c 를 시드 s 로 (선행 학습 포함) 큐에 넣고 학생 체크포인트 경로를 돌려준다."""
    m = re.match(r"h1_(w04|sched|t10k|b2s)_(a\w+)$", c)
    if m:
        k, A = m.groups()
        ini = ppo(prio, f"abs_deal_{A}", 0, f"--opponents hard {arch_args(A)}", updates=1000, rollout=64, ev=False)
        if k == "w04":
            return stud(prio, c, s, W04, init=ini, deps=[ini])
        big = k in ("t10k", "b2s")
        r = ppo(prio, f"ppo_cont{'10k' if big else ''}_{A}", s, f"--init {ini} --opponents hard", updates=10000 if big else 3000, deps=[ini])
        l = marl(prio, f"selfplay{'10k' if big else ''}_{A}", s, "--p-self 1 --p-pool 0 --p-rule 0", updates=10000 if big else 3000,
                 init=ini, deps=[ini])
        sch = " --opd-coef-final 0.1" if k == "sched" else ""
        if k == "b2s":
            return stud(prio, c, s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {l}", deps=[r, l])
        return stud(prio, c, s, f"{W04} --opd add --opd-coef 1{sch} --teacher-rule {r} --teacher-league {l}", init=ini, deps=[ini, r, l])
    if c.startswith("h2_"):
        r, l = t10(s)
        base = f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {l}"
        x = X0(s)
        m = re.match(r"h2_px([\d.]+)$", c)
        if m:
            return stud(prio, c, s, f"{base} --p-x {m.group(1)} --x-opp {x}", deps=[r, l, x])
        if c == "h2_entry":
            return stud(prio, c, s, f"{base} --entry-opp {HJ} --p-entry 0.1", deps=[r, l])
        if c == "h2_entry_px0.1":
            return stud(prio, c, s, f"{base} --p-x 0.1 --x-opp {x} --entry-opp {HJ} --p-entry 0.1", deps=[r, l, x])
        if c == "h2_refresh":
            out, xs = f"{H}/h2_refresh_s{s}", [x]
            for k in (1000, 2000):
                task(prio, f"h2_refresh_s{s}_u{k}",
                     f"python my_project/train_marl.py --init-actor {INIT} --seed {s} --num-envs 512 --rollout-len 128 --save-every 500 "
                     f"--updates 3000 {base} --p-x 0.1 --x-opp {' '.join(xs)} --stop-at {k} --resume --out {out}",
                     ["runs/h/smoke/OK", r, l, *xs])
                xs = xs + [exploiter(prio, f"h2_refresh_s{s}_u{k}", f"{out}/params_{k:06d}.pkl", 0)]
            return stud(prio, c, s, f"{base} --p-x 0.1 --x-opp {' '.join(xs)}", deps=[r, l, *xs])
    m = re.match(r"h3_(hard|mix3x|mix3)_(spx|spe|sp)$", c)
    if m:
        r, l = rule_expert(m.group(1), s, prio), league_expert(m.group(2), s, prio)
        return stud(prio, c, s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {l}", deps=[r, l])
    raise ValueError(f"build: 모르는 설정 {c}")


def gen_args(c):
    """H4: gen1 설정 c 에서 세대마다 유지할 추가 상대 (다른 팀 entry). p_x 는 --px 로 따로."""
    return f" --entry-opp {HJ} --p-entry 0.1" if "entry" in c else ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--rule", default="hard")
    ap.add_argument("--px", type=float, default=0.1)
    a = ap.parse_args()
    g = a.group
    if g == "P":
        for c in a.runs:
            for s in (a.seeds or [5, 6, 7, 8, 9]):
                T = build(c, s, "40")
                exploiter("41", f"{c}_s{s}", T, 0, deps=[f"{H}/{c}_s{s}/eval_dec.json"])
    if g == "PX":
        for r in a.runs:
            m = re.match(r"(.+)_s(\d+)$", r)
            T = fin(f"{H}/{r}") if not r.startswith(("f1_", "w04")) else fin(f"{D2}/{r}")
            for x in (1, 2):
                exploiter("42", r, T, x)
    if g == "CUR":
        T = fin(f"{D2}/f1_sched_s8")
        for x in (1, 2):
            exploiter("42", "f1_sched_s8", T, x)   # → runs/h/x_f1_sched_s8_x{1,2} (x0 = runs/dec3/g4x_f1_sched_s8_x0)
    if g == "H4":
        # 세대 k 학생: rule teacher = H3 최선 rule 전문가, 리그 teacher = 세대 k−1 학생, 학습 상대 = 이전 세대들 학생의 exploiter (p_x)
        c1 = a.runs[0]
        for s in (a.seeds or [0, 1, 2]):
            r = rule_expert(a.rule, s, "50")
            prev = build(c1, s, "50")
            xs = [X0(s)] if (c1.startswith("h2_px") or c1 in ("h2_refresh", "h2_entry_px0.1")) else []   # gen1 이 X0 를 썼을 때만 유지
            name1 = c1
            for k in (2, 3):
                xs = xs + [exploiter("50", f"{name1}_s{s}", prev, 0, deps=[str(Path(prev).parent / "eval_dec.json")])]
                name = f"h4_g{k}"
                extra = gen_args(c1)
                prev = stud("51", name, s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {prev} "
                            f"--p-x {a.px} --x-opp {' '.join(xs)}{extra}", deps=[r, prev, *xs])
                name1 = name
