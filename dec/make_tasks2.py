"""F 실험(12/3~) 작업 생성. python dec/make_tasks2.py <group> [--seeds ...] [--only name ...]
각 작업 = 학습(--resume) + eval_dec. '# DEPS:' 줄의 파일이 모두 생겨야 worker 가 시작한다."""
import argparse
from pathlib import Path
ROOT = Path("/home1/zye614/HEART"); Q = ROOT / "dec/queue"
INIT = "runs/abs_deal_s0/params_final.pkl"
COM = "--num-envs 512 --rollout-len 128 --save-every 500"
W04 = "--p-self 0.2 --p-pool 0.2 --p-rule 0.6"
D2 = "runs/dec2"

def queued(name):
    return any(any((Q / d).glob(f"*_{name}.sh")) for d in ("pending", "running", "done"))

def task(prio, name, body, deps=(), out=None):
    if queued(name) or (out and (ROOT / out / "eval_dec.json").exists()):
        return
    alldeps = " ".join(["runs/smoke2/OK", *deps]) if "train_marl" in body else " ".join(deps)
    head = "set -e\ncd /home1/zye614/HEART\n" + (f"# DEPS: {alldeps}\n" if alldeps else "")
    (Q / "pending" / f"{prio}_{name}.sh").write_text(head + body + "\n")
    print("enqueue", prio, name)

def marl(prio, name, seed, extra, updates=3000, root=D2, deps=(), init=INIT, post=""):
    out = f"{root}/{name}_s{seed}"
    init_arg = f"--init-actor {init}" if init else ""
    task(prio, f"{name}_s{seed}",
         f"python my_project/train_marl.py {init_arg} --seed {seed} {COM} --updates {updates} {extra} --resume --out {out}\n"
         f"python my_project/eval_dec.py {out}{post}", deps, out)

def ppo(prio, name, seed, opp="hard", updates=3000, root="runs/sweep"):
    out = f"{root}/{name}_s{seed}"
    task(prio, f"{name}_s{seed}",
         f"python my_project/train_ppo.py --init {INIT} --seed {seed} --num-envs 512 --rollout-len 128 --updates {updates} "
         f"--save-every 500 --opponents {opp} --out {out}\npython my_project/eval_dec.py {out}", (), out)

def fin(p):
    return f"{p}/params_final.pkl"

def teachers(s, t1="runs/sweep/ppo_cont", t2="runs/sweep/marl_selfplay"):
    return f"--teacher-rule {fin(f'{t1}_s{s}')} --teacher-league {fin(f'{t2}_s{s}')}", [fin(f"{t1}_s{s}"), fin(f"{t2}_s{s}")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("group"); ap.add_argument("--seeds", type=int, nargs="+"); ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args(); g = a.group
    if g == "F0":
        for s in range(5, 10):
            ppo("10", "ppo_cont", s)
            marl("10", "marl_selfplay", s, "--p-self 1 --p-pool 0 --p-rule 0", root="runs/sweep")
            marl("10", "marl_ruleheavy", s, W04, root="runs/sweep")
        for s in range(0, 10):
            marl("11", "w04_9k", s, W04, updates=9000)
        for s in range(5, 10):
            targ, deps = teachers(s)
            marl("12", "e5_add1", s, f"{W04} --opd add --opd-coef 1 {targ}", root="runs/dec", deps=deps)
            marl("12", "e2c_a0.03", s, f"{W04} --kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt {fin(f'runs/sweep/ppo_cont_s{s}')}",
                 root="runs/dec", deps=[fin(f"runs/sweep/ppo_cont_s{s}")])
    if g == "F1teach":
        for s in range(3):
            ppo("13", "ppo_easy", s, opp="easy")
            ppo("13", "ppo_medium", s, opp="medium")
            ppo("13", "ppo_cont10k", s, updates=10000, root="runs/dec2")
            marl("13", "selfplay10k", s, "--p-self 1 --p-pool 0 --p-rule 0", updates=10000)
    E5 = lambda s: f"{W04} --opd add --opd-coef 1 " + teachers(s)[0]
    seeds = a.seeds or [0, 1, 2]
    if g == "F1":
        for s in seeds:
            targ, deps = teachers(s)
            P = "20"
            for mode, lam in (("add", 0.3), ("add", 3), ("only", 0.3), ("only", 3)):
                marl(P, f"f1_{mode}{lam}", s, f"{W04} --opd {mode} --opd-coef {lam} {targ}", deps=deps)
            marl(P, "f1_sched", s, f"{W04} --opd add --opd-coef 1 --opd-coef-final 0.1 {targ}", deps=deps)
            marl(P, "f1_half", s, f"{E5(s)} --opd-weight half", deps=deps)
            marl(P, "f1_maxprob", s, f"{E5(s)} --opd-weight maxprob", deps=deps)
            marl(P, "f1_fwd", s, f"{E5(s)} --opd-dir forward", deps=deps)
            te, tm = fin(f"runs/sweep/ppo_easy_s{s}"), fin(f"runs/sweep/ppo_medium_s{s}")
            marl(P, "f1_types", s, f"{E5(s)} --teacher-easy {te} --teacher-medium {tm}", deps=deps + [te, tm])
            t3 = fin(f"runs/sweep/marl_ruleheavy_s{s}")
            marl(P, "f1_third", s, f"{E5(s)} --teacher-third {t3}", deps=deps + [t3])
            tg, dg = teachers(s, f"{D2}/ppo_cont10k", f"{D2}/selfplay10k")
            marl(P, "f1_t10k", s, f"{W04} --opd add --opd-coef 1 {tg}", deps=dg)
            st = fin(f"runs/dec/e5_add1_s{s}")
            marl(P, "f1_gen2", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {st} --teacher-league {st}", deps=[st])
            marl(P, "f1_ppo1k", s, W04, updates=1000, init=st, deps=[st])
    if g == "F2":
        for s in seeds:
            P = "30"
            rule, league = fin(f"runs/sweep/ppo_cont_s{s}"), fin(f"runs/sweep/marl_selfplay_s{s}")
            C = f"{W04} --kl-ref ckpt --kl-ref-ckpt {rule}"
            marl(P, "f2_league", s, f"{W04} --kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt {league}", deps=[league])
            marl(P, "f2_mix", s, f"{W04} --kl-ref mix --kl-coef 0.03 --kl-ref-ckpt {rule} --kl-ref-ckpt2 {league}", deps=[rule, league])
            marl(P, "f2_ema", s, f"{W04} --kl-ref ema --kl-coef 0.03 --kl-ema 0.995")
            marl(P, "f2_snap", s, f"{W04} --kl-ref snap --kl-coef 0.03 --kl-snap-every 250")
            marl(P, "f2_a0.003", s, f"{C} --kl-coef 0.003", deps=[rule])
            marl(P, "f2_dec", s, f"{C} --kl-coef 0.1 --kl-coef-final 0.003", deps=[rule])
            marl(P, "f2_inc", s, f"{C} --kl-coef 0.003 --kl-coef-final 0.1", deps=[rule])
            marl(P, "f2_pass.1_play.01", s, f"{C} --kl-coef 0.01 --kl-coef-pass 0.1", deps=[rule])
            marl(P, "f2_pass.01_play.1", s, f"{C} --kl-coef 0.1 --kl-coef-pass 0.01", deps=[rule])
            marl(P, "f2_rew0.03", s, f"{C} --kl-coef 0.03 --kl-in-reward", deps=[rule])
            marl(P, "f2_rew0.01", s, f"{C} --kl-coef 0.01 --kl-in-reward", deps=[rule])
            marl(P, "f2_w0.2", s, f"--p-self 0.1 --p-pool 0.1 --p-rule 0.8 --kl-ref ckpt --kl-ref-ckpt {rule} --kl-coef 0.03", deps=[rule])
    if g == "F3":
        for s in seeds:
            P = "40"
            for c in (0, 0.3, 1):
                marl(P, f"f3_b{c}", s, f"{W04} --belief-coef {c}")
            marl(P, "f3_in_sg", s, f"{W04} --belief-coef 0.3 --belief-input stopgrad")
            marl(P, "f3_in_g", s, f"{W04} --belief-coef 0.3 --belief-input grad")
            marl(P, "f3_pre", s, f"{W04} --belief-coef 0.1 --belief-pretrain 300")
    if g == "F4":
        for s in seeds:
            marl("50", "f4_seq", s, f"{W04} --seq")
    if g == "HO":   # python dec/make_tasks2.py HO --runs runs/dec/e5_add1 ... --seeds 5 6 7 8 9
        for r in a.runs:
            for s in seeds:
                out = f"{r}_s{s}"
                if (ROOT / out / "holdout.json").exists():
                    continue
                task("09", f"ho_{Path(r).name}_s{s}", f"python my_project/holdout_eval.py {out}", [f"{out}/eval_dec.json"])
    if g == "T10k":
        for s in seeds:
            ppo("14", "ppo_cont10k", s, updates=10000, root="runs/dec2")
            marl("14", "selfplay10k", s, "--p-self 1 --p-pool 0 --p-rule 0", updates=10000)
    if g == "P1":   # F1 승격: f1_t10k, f1_sched → 시드 3–9
        for s in seeds:
            targ, deps = teachers(s)
            marl("15", "f1_sched", s, f"{W04} --opd add --opd-coef 1 --opd-coef-final 0.1 {targ}", deps=deps)
            tg, dg = teachers(s, f"{D2}/ppo_cont10k", f"{D2}/selfplay10k")
            marl("15", "f1_t10k", s, f"{W04} --opd add --opd-coef 1 {tg}", deps=dg)
    if g == "P2":   # F2 승격: e2c_a0.03_w1, f2_mix → 시드 3–9
        for s in seeds:
            rule, league = fin(f"runs/sweep/ppo_cont_s{s}"), fin(f"runs/sweep/marl_selfplay_s{s}")
            marl("16", "e2c_a0.03_w1", s, f"--p-self 1 --p-pool 0 --p-rule 0 --kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt {rule}",
                 root="runs/dec", deps=[rule])
            marl("16", "f2_mix", s, f"{W04} --kl-ref mix --kl-coef 0.03 --kl-ref-ckpt {rule} --kl-ref-ckpt2 {league}", deps=[rule, league])
    if g == "P3":   # F3 승격: f3_b0 → 시드 3–9.  F4 결합: seq + F3 의 belief 사용 최선(f3_b0.3) → 선별 시드 0–2
        for s in (a.seeds or [3, 4, 5, 6, 7, 8, 9]):
            marl("17", "f3_b0", s, f"{W04} --belief-coef 0")
        for s in (0, 1, 2):
            marl("50", "f4_seq_bel", s, f"{W04} --seq --belief-coef 0.3")
    if g == "B23k":
        for s in (a.seeds or [5, 6, 7, 8, 9]):
            marl("18", "w04_23k", s, W04, updates=23000, post="")
    # ---------------- G 실험 (12/7~) ----------------
    T10 = lambda s: teachers(s, f"{D2}/ppo_cont10k", f"{D2}/selfplay10k")
    D3 = "runs/dec3"
    if g == "G1":   # teacher 하나만: 두 슬롯에 같은 teacher → 테이블 구성과 무관하게 그 teacher 에만 KL
        for s in seeds:
            r, l = fin(f"{D2}/ppo_cont10k_s{s}"), fin(f"{D2}/selfplay10k_s{s}")
            marl("60", "g1_rule", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {r} --teacher-league {r}", root=D3, deps=[r])
            marl("60", "g1_league", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {l} --teacher-league {l}", root=D3, deps=[l])
    if g == "G2":   # teacher 20k
        for s in seeds:
            ppo("61", "ppo_cont20k", s, updates=20000, root=D3)
            if s >= 5:   # 승격분은 resume 가능하게 (G2 중 추가한 train_ppo --resume)
                f = Q / "pending" / f"61_ppo_cont20k_s{s}.sh"
                if f.exists():
                    f.write_text(f.read_text().replace("--updates 20000 ", "--updates 20000 --resume ").replace(
                        "set -e\ncd /home1/zye614/HEART\n", "set -e\ncd /home1/zye614/HEART\n# DEPS: runs/dec3/smoke_ppo/OK\n"))
            marl("61", "selfplay20k", s, "--p-self 1 --p-pool 0 --p-rule 0", updates=20000, root=D3)
            tg, dg = teachers(s, f"{D3}/ppo_cont20k", f"{D3}/selfplay20k")
            marl("62", "g2_t20k", s, f"{W04} --opd add --opd-coef 1 {tg}", root=D3, deps=dg)
    if g == "G3":
        only = set(a.runs) or None   # --runs g3_gen2 g3_10k 로 승격분만
        for s in seeds:
            tg, dg = T10(s)
            r10 = fin(f"{D2}/ppo_cont10k_s{s}")
            if not only or "g3_sched" in only: marl("63", "g3_sched", s, f"{W04} --opd add --opd-coef 1 --opd-coef-final 0.1 {tg}", root=D3, deps=dg)
            if not only or "g3_w1kl" in only: marl("63", "g3_w1kl", s, f"--p-self 1 --p-pool 0 --p-rule 0 --opd add --opd-coef 1 {tg} "
                 f"--kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt {r10}", root=D3, deps=dg)
            if not only or "g3_10k" in only: marl("63", "g3_10k", s, f"{W04} --opd add --opd-coef 1 {tg}", updates=10000, root=D3, deps=dg)
            st = fin(f"{D2}/f1_t10k_s{s}")
            if not only or "g3_gen2" in only: marl("63", "g3_gen2", s, f"{W04} --opd add --opd-coef 1 --teacher-rule {st} --teacher-league {st}", root=D3, deps=[st])
    if g == "G4":   # 착취 정책: 대상 T 를 세 좌석에 고정(argmax), T 에서 시작해 3,000 update
        sub = None
        rf = ROOT / "runs/dec3/subid/result.txt"
        if rf.exists():
            m = [l.split()[0] for l in rf.read_text().splitlines() if l.endswith("MATCH")]
            sub = m[0] if m else None
        tg = {"f1_t10k": f"{D2}/f1_t10k_s{{s}}", "w04": "runs/sweep/marl_ruleheavy_s{s}", "w04_9k": f"{D2}/w04_9k_s{{s}}",
              "e5_add1": "runs/dec/e5_add1_s{s}"}
        jobs = [(n, 8, x) for n in tg for x in (0, 1, 2)] + [(n, s, 0) for n in tg for s in (5, 6, 7, 9)]
        for n, s, x in jobs:
            T = fin(tg[n].format(s=s))
            out = f"{D3}/g4x_{n}_s{s}_x{x}"
            pr = "64" if s == 8 else "66"
            if not (ROOT / out / "exploit.json").exists():
                task(pr, f"g4x_{n}_s{s}_x{x}",
                     f"python my_project/train_marl.py --init-actor {T} --fixed-opp {T} --fixed-opp-greedy --p-self 0 --p-pool 1 "
                     f"--p-rule 0 --seed {x} {COM} --updates 3000 --resume --out {out}\n"
                     f"python my_project/exploit_eval.py {out} --target {T}", [T, "runs/dec3/smoke_g/OK"])
        if sub:
            for x in (0, 1, 2):
                out = f"{D3}/g4x_sub_x{x}"
                if not (ROOT / out / "exploit.json").exists():
                    task("64", f"g4x_sub_x{x}",
                         f"python my_project/train_marl.py --init-actor {sub} --fixed-opp {sub} --fixed-opp-greedy --p-self 0 "
                         f"--p-pool 1 --p-rule 0 --seed {x} {COM} --updates 3000 --resume --out {out}\n"
                         f"python my_project/exploit_eval.py {out} --target {sub}", [sub, "runs/dec3/smoke_g/OK"])
        else:
            print("현재 제출본 원본 체크포인트 미확인 → sub 대상 생략")
    if g == "G5":
        for sd in (0, 1):
            task("68", f"g5_league_seed{sd}", f"python my_project/lb_mock.py --out {D3}/g5 --seed {sd}",
                 ["runs/dec3/smoke_g/OK"] + ([f"{D3}/g5/league_seed0.json"] if sd else []))
    if g == "G4b":  # 착취 원인 추적: teacher·변형들 (시드 8, 착취 시드 0)
        tg = {"ppo_cont10k": f"{D2}/ppo_cont10k_s8", "selfplay10k": f"{D2}/selfplay10k_s8", "ppo_cont3k": "runs/sweep/ppo_cont_s8",
              "selfplay3k": "runs/sweep/marl_selfplay_s8", "g1_rule": f"{D3}/g1_rule_s8", "g1_league": f"{D3}/g1_league_s8",
              "g3_10k": f"{D3}/g3_10k_s8", "g3_gen2": f"{D3}/g3_gen2_s8", "f1_sched": f"{D2}/f1_sched_s8",
              "e2c_a0.03_w1": "runs/dec/e2c_a0.03_w1_s8", "w04_23k": f"{D2}/w04_23k_s8"}
        items = [(n, p, 8) for n, p in tg.items()]
        if "c" in a.runs:   # G4c: 대안 후보 f1_sched, e2c_a0.03_w1 의 시드 5–9 + 20k 학생/teacher
            items = [(n, p.replace("_s8", f"_s{s}"), s) for s in (5, 6, 7, 9)
                     for n, p in (("f1_sched", f"{D2}/f1_sched_s8"), ("e2c_a0.03_w1", "runs/dec/e2c_a0.03_w1_s8"))]
            items += [(n, f"{D3}/{n}_s{s}", s) for s in (0, 1, 2) for n in ("ppo_cont20k", "g2_t20k")]
        for n, p, s8 in items:
            T, out = fin(p), f"{D3}/g4x_{n}_s{s8}_x0"
            if not (ROOT / out / "exploit.json").exists():
                task("65", f"g4x_{n}_s{s8}_x0",
                     f"python my_project/train_marl.py --init-actor {T} --fixed-opp {T} --fixed-opp-greedy --p-self 0 --p-pool 1 "
                     f"--p-rule 0 --seed 0 {COM} --updates 3000 --resume --out {out}\n"
                     f"python my_project/exploit_eval.py {out} --target {T}", [T, "runs/dec3/smoke_g/OK"])
