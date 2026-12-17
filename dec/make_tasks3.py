"""H 실험(12/11~) 작업 생성. python dec/make_tasks3.py <group> [--seeds ...] [--runs ...]
make_tasks2 의 task/marl 규칙 그대로 ('# DEPS:' 파일이 모두 생겨야 시작, --resume)."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from make_tasks2 import ROOT, Q, INIT, COM, W04, task, fin  # noqa: E402

H = "runs/h"
SMOKE = "runs/h/smoke/OK"
D2 = "runs/dec2"
ARCH = {   # 이름 → (hidden, depth, embed, head_hidden), flops 는 results/40_H0_prep.md
    "a256": (256, 2, 128, 64),
    "a512": (512, 2, 256, 128),
    "a512d3": (512, 3, 256, 128),
    "a768d3": (768, 3, 256, 128),
}
CUR = "entries/candidates/f1_sched_s8/calmdown-zye/entry.bin"   # 현재 제출본
HJ = "entries/hyunwoo-jung/entry.bin"


def arch_args(a):
    h, d, e, hh = ARCH[a]
    return f"--hidden {h} --depth {d} --embed {e} --head-hidden {hh}"


def marl(prio, name, seed, extra, updates=3000, root=H, deps=(), init=INIT, post="", ev=True):
    out = f"{root}/{name}_s{seed}"
    init_arg = f"--init-actor {init}" if init else ""
    body = f"python my_project/train_marl.py {init_arg} --seed {seed} {COM} --updates {updates} {extra} --resume --out {out}"
    if ev:
        body += f"\npython my_project/eval_dec.py {out}{post}"
    task(prio, f"{name}_s{seed}", body, [SMOKE, *deps], out if ev else None)
    return fin(out)


def ppo(prio, name, seed, extra, updates=3000, root=H, deps=(), rollout=128, ev=True):
    out = f"{root}/{name}_s{seed}"
    body = (f"python my_project/train_ppo.py --seed {seed} --num-envs 512 --rollout-len {rollout} --updates {updates} "
            f"--save-every 500 {extra} --resume --out {out}")
    if ev:
        body += f"\npython my_project/eval_dec.py {out}"
    task(prio, f"{name}_s{seed}", body, [SMOKE, *deps], out if ev else None)
    return fin(out)


def exploiter(prio, tag, target, x, deps=(), root=H):
    """G4 와 같은 착취 정책: T 에서 시작, T(argmax) 3좌석 고정, 3,000 update → exploit.json"""
    out = f"{root}/x_{tag}_x{x}"
    if (ROOT / out / "exploit.json").exists():
        return fin(out)
    task(prio, f"x_{tag}_x{x}",
         f"python my_project/train_marl.py --init-actor {target} --fixed-opp {target} --fixed-opp-greedy --p-self 0 --p-pool 1 "
         f"--p-rule 0 --seed {x} {COM} --updates 3000 --resume --out {out}\n"
         f"python my_project/exploit_eval.py {out} --target {target}", [target, *deps])
    return fin(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("group"); ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args(); g = a.group
    seeds = a.seeds or [0, 1, 2]
    if g == "H0":
        task("00", "smoke_h", "bash dec/smoke_h.sh")
        for s in (0, 1, 2):   # H2 의 고정 exploiter: f1_t10k (같은 시드) 를 겨냥
            exploiter("02", f"f1_t10k_s{s}", fin(f"{D2}/f1_t10k_s{s}"), 0)
    MOCK = "runs/h/mock_lb"

    def mock(name, s):   # 학습 끝난 run 의 mock_lb (seed 0) — eval_dec 뒤에 붙임
        return f" && python my_project/mock_lb.py --cand {name}_s{s}={H}/{name}_s{s}/params_final.pkl --out {MOCK}"

    def stud(prio, name, s, extra, **kw):
        return marl(prio, name, s, extra, post=mock(name, s), **kw)

    def t10(s):
        r, l = fin(f"{D2}/ppo_cont10k_s{s}"), fin(f"{D2}/selfplay10k_s{s}")
        return f"--teacher-rule {r} --teacher-league {l}", [r, l]

    if g == "H1":   # 모델 크기: 크기마다 초기점(abs_deal 과 같은 방식) → teacher 3k/10k → 학생 (a) w=0.4 (b) f1_sched (c) f1_t10k + 큰 teacher→256 학생
        for A in (a.runs or ["a512", "a512d3", "a768d3"]):
            ini = ppo("10", f"abs_deal_{A}", 0, f"--opponents hard {arch_args(A)}", updates=1000, rollout=64, ev=False)
            for s in seeds:
                r10 = ppo("11", f"ppo_cont10k_{A}", s, f"--init {ini} --opponents hard", updates=10000, deps=[ini])
                l10 = marl("11", f"selfplay10k_{A}", s, "--p-self 1 --p-pool 0 --p-rule 0", updates=10000, init=ini, deps=[ini])
                r3 = ppo("12", f"ppo_cont_{A}", s, f"--init {ini} --opponents hard", deps=[ini])
                l3 = marl("12", f"selfplay_{A}", s, "--p-self 1 --p-pool 0 --p-rule 0", init=ini, deps=[ini])
                stud("13", f"h1_w04_{A}", s, W04, init=ini, deps=[ini])
                stud("14", f"h1_sched_{A}", s, f"{W04} --opd add --opd-coef 1 --opd-coef-final 0.1 --teacher-rule {r3} --teacher-league {l3}",
                     init=ini, deps=[ini, r3, l3])
                stud("15", f"h1_t10k_{A}", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r10} --teacher-league {l10}", init=ini, deps=[ini, r10, l10])
                stud("16", f"h1_b2s_{A}", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r10} --teacher-league {l10}", deps=[r10, l10])

    if g == "H2":   # exploiter / 다른 팀 entry 를 학습 상대에 (기본 레시피 f1_t10k)
        for s in seeds:
            tg, dg = t10(s)
            base = f"{W04} --opd add --opd-coef 1 {tg}"
            X0 = fin(f"{H}/x_f1_t10k_s{s}_x0")
            for px in (0.05, 0.1, 0.2):
                stud("20", f"h2_px{px}", s, f"{base} --p-x {px} --x-opp {X0}", deps=[*dg, X0])
            stud("20", "h2_entry", s, f"{base} --entry-opp {HJ} --p-entry 0.1", deps=dg)
            stud("20", "h2_entry_px0.1", s, f"{base} --p-x 0.1 --x-opp {X0} --entry-opp {HJ} --p-entry 0.1", deps=[*dg, X0])
            # 주기적 갱신: 0 → 1000 → 2000 → 3000. 1000 update 마다 그 시점 학생을 겨냥한 exploiter 를 새로 학습해 추가 (처음엔 X0)
            name, out, xs = "h2_refresh", f"{H}/h2_refresh_s{s}", [X0]
            for k in (1000, 2000):
                task("21", f"{name}_s{s}_u{k}",
                     f"python my_project/train_marl.py --init-actor {INIT} --seed {s} {COM} --updates 3000 {base} --p-x 0.1 "
                     f"--x-opp {' '.join(xs)} --stop-at {k} --resume --out {out}", [SMOKE, *dg, *xs])
                xs = xs + [exploiter("21", f"{name}_s{s}_u{k}", f"{out}/params_{k:06d}.pkl", 0)]
            stud("21", name, s, f"{base} --p-x 0.1 --x-opp {' '.join(xs)}", deps=[*dg, *xs])

    if g == "H2X":   # 선별 단계 착취 손해: 학생마다 exploiter 1개 (시드 0–2)
        for n in a.runs:
            for s in seeds:
                T = fin(f"{H}/{n}_s{s}")
                exploiter("22", f"{n}_s{s}", T, 0, deps=[f"{H}/{n}_s{s}/eval_dec.json"])

    if g == "H3":   # teacher 개선 (256 구조; H1 에서 큰 모델이 이기면 별도 그룹으로)
        for s in seeds:
            X0 = fin(f"{H}/x_f1_t10k_s{s}_x0")
            rules = {"hard": fin(f"{D2}/ppo_cont10k_s{s}"),
                     "mix3": ppo("30", "h3r_mix3", s, f"--init {INIT} --opponents easy,medium,hard", updates=10000),
                     "mix3x": marl("30", "h3r_mix3x", s, f"--p-self 0 --p-pool 0 --p-rule 1 --rule-weights 1 1 1 --p-x 0.1 --x-opp {X0}",
                                   updates=10000, deps=[X0])}
            leagues = {"sp": fin(f"{D2}/selfplay10k_s{s}"),
                       "spx": marl("30", "h3l_spx", s, f"--p-self 1 --p-pool 0 --p-rule 0 --p-x 0.1 --x-opp {X0}", updates=10000, deps=[X0]),
                       "spe": marl("30", "h3l_spe", s, f"--p-self 1 --p-pool 0 --p-rule 0 --entry-opp {HJ} --p-entry 0.1", updates=10000)}
            for rn, r in rules.items():
                for ln, l in leagues.items():
                    if (rn, ln) != ("hard", "sp"):
                        stud("31", f"h3_{rn}_{ln}", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {l}", deps=[r, l])

    if g == "MOCK":   # 기준선·기존 정책 mock_lb (seed 0)
        c = [f"current_f1_sched_s8={CUR}", "f1_t10k_s8_bin=entries/final_stage/calmdown-zye/entry.bin"]
        for s in (0, 1, 2, 5, 6, 7, 8, 9):
            for n, p in (("f1_t10k", f"{D2}/f1_t10k"), ("f1_sched", f"{D2}/f1_sched"), ("w04", "runs/sweep/marl_ruleheavy"),
                         ("e5_add1", "runs/dec/e5_add1")):
                if (ROOT / p).parent.exists() and (ROOT / f"{p}_s{s}/params_final.pkl").exists():
                    c.append(f"{n}_s{s}={p}_s{s}/params_final.pkl")
        for i in range(0, len(c), 6):
            task("01", f"mock_base{i // 6}", f"python my_project/mock_lb.py {' '.join('--cand ' + x for x in c[i:i + 6])} --out {MOCK}",
                 [SMOKE])
