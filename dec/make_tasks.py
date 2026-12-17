"""dec/queue/pending 에 학습+평가 작업 스크립트를 만든다. 이미 끝난 run(params_final.pkl + eval_dec.json)은 건너뜀.
사용: python dec/make_tasks.py <group> [--seeds ...]   group ∈ E0 E1 E2u E5 E2c E3 E4 evalbase
"""
import argparse, os
from pathlib import Path
ROOT = Path("/home1/zye614/HEART"); Q = ROOT / "dec/queue"
INIT = "runs/abs_deal_s0/params_final.pkl"
COMMON = "--num-envs 512 --rollout-len 128 --updates 3000 --save-every 500"
W04 = "--p-self 0.2 --p-pool 0.2 --p-rule 0.6"
PRIO = dict(E0="10", E1="20", E2u="30", E5="40", E2c="50", E3="60", E4="70", final="05", evalbase="15", ext="45")

def exists(name):
    return any((Q / d / f"{name}.sh").exists() for d in ("pending", "running", "done"))

def write(prio, name, body):
    if exists(f"{prio}_{name}"):
        return
    (Q / "pending" / f"{prio}_{name}.sh").write_text("set -e\ncd /home1/zye614/HEART\n" + body + "\n")
    print("enqueue", prio, name)

def marl(prio, name, seed, extra, out_root="runs/dec", updates=None):
    out = f"{out_root}/{name}_s{seed}"
    if (ROOT / out / "params_final.pkl").exists() and (ROOT / out / "eval_dec.json").exists():
        return
    common = COMMON if updates is None else COMMON.replace("--updates 3000", f"--updates {updates}")
    write(prio, f"{name}_s{seed}",
          f"python my_project/train_marl.py --init-actor {INIT} --seed {seed} {common} {extra} --resume --out {out}\n"
          f"python my_project/eval_dec.py {out}")

def teachers(s):
    return (f"--teacher-rule runs/sweep/ppo_cont_s{s}/params_final.pkl "
            f"--teacher-league runs/sweep/marl_selfplay_s{s}/params_final.pkl")

ap = argparse.ArgumentParser(); ap.add_argument("group"); ap.add_argument("--seeds", type=int, nargs="+")
ap.add_argument("--variant", default=None)
a = ap.parse_args(); g = a.group; P = PRIO.get(g, "90")
if g == "E0":
    for s in a.seeds or [3, 4]:
        for name, extra in [("marl_rule100", "--p-self 0 --p-pool 0 --p-rule 1"), ("marl_ruleheavy", W04),
                            ("marl_selfplay", "--p-self 1 --p-pool 0 --p-rule 0")]:
            marl(P, name, s, extra, out_root="runs/sweep")
        out = f"runs/sweep/ppo_cont_s{s}"
        if not (ROOT / out / "eval_dec.json").exists():
            write(P, f"ppo_cont_s{s}", f"python my_project/train_ppo.py --init {INIT} --seed {s} {COMMON} --out {out}\n"
                  f"python my_project/eval_dec.py {out}")
elif g == "E1":
    for s in a.seeds or range(5):
        marl(P, "e1a", s, "--opp-sampler pfsp --pfsp-self 0")
        marl(P, "e1b", s, "--opp-sampler pfsp --pfsp-self 0.2")
elif g == "E2u":
    for s in a.seeds or range(5):
        for al in ("0.01", "0.03", "0.1"):
            marl(P, f"e2u_a{al}", s, f"{W04} --kl-ref uniform --kl-coef {al}")
elif g == "E2c":
    for s in a.seeds or range(3):
        for al in ("0.01", "0.03", "0.1"):
            marl(P, f"e2c_a{al}", s, f"{W04} --kl-ref ckpt --kl-coef {al} --kl-ref-ckpt runs/sweep/ppo_cont_s{s}/params_final.pkl")
elif g == "E5":
    for s in a.seeds or range(3):
        marl(P, "e5_only", s, f"{W04} --opd only {teachers(s)}")
        marl(P, "e5_add0.1", s, f"{W04} --opd add --opd-coef 0.1 {teachers(s)}")
        marl(P, "e5_add1", s, f"{W04} --opd add --opd-coef 1 {teachers(s)}")
elif g == "E3":
    for s in a.seeds or range(3):
        for G in (4, 8):
            marl(P, f"e3_g{G}_grpo", s, f"{W04} --adv group --group-size {G} --group-std")
            marl(P, f"e3_g{G}_dr", s, f"{W04} --adv group --group-size {G}")
elif g == "E4":
    for s in a.seeds or range(3):
        marl(P, "e4_dapo", s, f"{W04} --clip-high 0.28")
        marl(P, "e4_cispo", s, f"{W04} --pg-loss cispo")
elif g == "evalbase":
    runs = [f"runs/sweep/{c}_s{s}" for c in ("ppo_cont", "marl_rule100", "marl_rule80", "marl_ruleheavy", "marl", "marl_selfplay")
            for s in range(3)]
    write(P, "evalbase", "python my_project/eval_dec.py " + " ".join(runs))
if g == "ext":   # 탐색 실험의 최선 변형을 시드 3,4 로 확장: python dec/make_tasks.py ext --variant e5_add1
    v = a.variant
    for s in a.seeds or [3, 4]:
        extra = {"e5_add1": f"{W04} --opd add --opd-coef 1 {teachers(s)}",
                 "e5_add0.1": f"{W04} --opd add --opd-coef 0.1 {teachers(s)}",
                 "e5_only": f"{W04} --opd only {teachers(s)}"}
        for al in ("0.01", "0.03", "0.1"):
            extra[f"e2c_a{al}"] = f"{W04} --kl-ref ckpt --kl-coef {al} --kl-ref-ckpt runs/sweep/ppo_cont_s{s}/params_final.pkl"
        for G in (4, 8):
            extra[f"e3_g{G}_grpo"] = f"{W04} --adv group --group-size {G} --group-std"
            extra[f"e3_g{G}_dr"] = f"{W04} --adv group --group-size {G}"
        extra["e4_dapo"] = f"{W04} --clip-high 0.28"
        extra["e4_cispo"] = f"{W04} --pg-loss cispo"
        marl(P, v, s, extra[v])
