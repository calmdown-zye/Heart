"""12/14 후속 실험 작업 생성. make_tasks3 의 task/ppo/marl/exploiter 규칙 그대로.

    python dec/make_tasks5.py HOLD          # ① held-out mock_lb (seed 1, 2)
    python dec/make_tasks5.py ENS           # ② h3_mix3_spx 시드 5–9 logit 평균 앙상블
    python dec/make_tasks5.py R             # ③ rule 전문가 hard 비중·λ 스케줄 선별 (시드 0–2)
    python dec/make_tasks5.py RP --runs <설정> ...   # ③ 승격 (시드 5–9 + exploiter x0)
    python dec/make_tasks5.py FX --runs <run 폴더 이름> ...  # 최종 후보 run 의 exploiter x1, x2
    python dec/make_tasks5.py CAND --runs <run 폴더 이름> ...  # ③ 후보 파일 (규격 검사 + mock seed 0–2)
    python dec/make_tasks5.py HOLDC --runs <설정> ...  # 설정 시드 5–9 의 held-out mock (seed 1, 2; 참고용)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_tasks2 import ROOT, COM, W04, task, fin  # noqa: E402
from make_tasks3 import H, CUR, ppo, marl, exploiter  # noqa: E402

H5 = "runs/h5"
SMOKE5 = "runs/h5/smoke/OK"
MOCK = "runs/h/mock_lb"          # seed 0 결과와 같은 폴더 (파일 이름에 seed 가 붙음)
CAND = "entries/candidates/h3_mix3_spx_s7/calmdown-zye/entry.bin"
CONF = [5, 6, 7, 8, 9]


def mock(cands, seed, prio, name, deps=()):
    args = " ".join(f"--cand {n}={p}" for n, p in cands)
    task(prio, name, f"python my_project/mock_lb.py {args} --out {MOCK} --seed {seed}", [SMOKE5, *deps])


def hold_cands():
    c = [("current_f1_sched_s8", CUR), ("cand_h3_mix3_spx_s7_bin", CAND)]
    c += [(f"h3_mix3_spx_s{s}", fin(f"{H}/h3_mix3_spx_s{s}")) for s in CONF]
    c += [(f"h4_g2_s{s}", fin(f"{H}/h4_g2_s{s}")) for s in CONF]
    return c


def x_on(prio, tag, target, init, x, deps=()):
    """exploiter: init 에서 시작, target(argmax) 3좌석 고정, 3,000 update (앙상블은 init = 구성원 s7)."""
    out = f"{H5}/x_{tag}_x{x}"
    task(prio, f"x_{tag}_x{x}",
         f"python my_project/train_marl.py --init-actor {init} --fixed-opp {target} --fixed-opp-greedy --p-self 0 --p-pool 1 "
         f"--p-rule 0 --seed {x} {COM} --updates 3000 --resume --out {out}\n"
         f"python my_project/exploit_eval.py {out} --target {target}", [SMOKE5, target, *deps])


def rule_expert(n, s, prio):
    if n == "mix3":
        return fin(f"{H}/h3r_mix3_s{s}")
    if n in ("mhh", "ehh"):
        opp = {"mhh": "medium,hard,hard", "ehh": "easy,hard,hard"}[n]
        return ppo(prio, f"h5r_{n}", s, f"--init runs/abs_deal_s0/params_final.pkl --opponents {opp}", updates=10000,
                   root=H5, deps=[SMOKE5])
    if n == "mix3ft":   # mix3 10k 뒤 rule-hard 로 2,000 update 더
        r = fin(f"{H}/h3r_mix3_s{s}")
        return ppo(prio, "h5r_mix3ft", s, f"--init {r} --opponents hard", updates=2000, root=H5, deps=[SMOKE5, r])
    raise ValueError(n)


def student(c, s, prio):
    """c = h5_<rule>_spx[_sched]. 리그 teacher 는 H3 의 h3l_spx, 학생은 f1 방식(w=0.4, OPD λ=1, 3,000 update)."""
    parts = c.split("_")
    r = rule_expert(parts[1], s, prio)
    l = fin(f"{H}/h3l_spx_s{s}")
    sch = " --opd-coef-final 0.1" if c.endswith("_sched") else ""
    out = f"{H5}/{c}_s{s}"
    post = f" && python my_project/mock_lb.py --cand {c}_s{s}={fin(out)} --out {MOCK}"
    T = marl(prio, c, s, f"{W04} --opd add --opd-coef 1{sch} --teacher-rule {r} --teacher-league {l}",
             root=H5, deps=[SMOKE5, r, l], post=post)
    exploiter(str(int(prio) + 1), f"{c}_s{s}", T, 0, deps=[f"{out}/eval_dec.json"], root=H5)
    return T


R_CONFIGS = ["h5_mhh_spx", "h5_ehh_spx", "h5_mix3ft_spx", "h5_mix3_spx_sched"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    g = a.group
    if g == "HOLD":
        for sd in (1, 2):
            mock(hold_cands(), sd, "10", f"mock_hold_seed{sd}")
    if g == "ENS":
        E = f"{H5}/ens5_mix3spx"
        members = " ".join(fin(f"{H}/h3_mix3_spx_s{s}") for s in CONF)
        task("10", "ens5_mix3spx",
             f"python my_project/make_ensemble.py --out {E} {members}\n"
             f"python my_project/eval_dec.py {E}\n"
             f"for sd in 0 1 2; do python my_project/mock_lb.py --cand ens5_mix3spx={fin(E)} --out {MOCK} --seed $sd; done",
             [SMOKE5])
        for x in (0, 1, 2):
            x_on("11", "ens5_mix3spx", fin(E), fin(f"{H}/h3_mix3_spx_s7"), x, deps=[f"{E}/eval_dec.json"])
        C = "entries/candidates/ens5_mix3spx"
        task("12", "cand_ens5_mix3spx",
             f"# 앙상블 후보 파일. 규격 검사까지만, 제출·commit 안 함.\n"
             f"mkdir -p {C} && cp entries/candidates/f1_sched_s8/validate.py {C}/\n"
             f"python my_project/export_entry.py {fin(E)} --handle calmdown-zye --name zye-mopd-mix3-ens5 "
             f"--description \"Logit-average ensemble of 5 MARL PPO policies distilled from a 3-rule-bot expert and a self-play expert\" "
             f"--out {C}/calmdown-zye\n"
             f"python my_project/check_entry.py {C}/calmdown-zye/entry.bin\n"
             f"cd {C} && python validate.py && echo \"[validate] PASS\" && cd /home1/zye614/HEART\n"
             f"python dec/check_export.py {fin(E)} {C}/calmdown-zye/entry.bin\n"
             f"for sd in 0 1 2; do python my_project/mock_lb.py --cand cand_ens5_mix3spx_bin={C}/calmdown-zye/entry.bin --out {MOCK} --seed $sd; done",
             [f"{E}/eval_dec.json"])
    if g == "R":
        for c in R_CONFIGS:
            for s in (a.seeds or [0, 1, 2]):
                student(c, s, "20")
    if g == "RP":
        for c in a.runs:
            for s in (a.seeds or CONF):
                student(c, s, "30")
    if g == "FX":
        for r in a.runs:
            for x in (1, 2):
                exploiter("40", r, fin(f"{H5}/{r}"), x, root=H5)
    if g == "CAND":
        for r in a.runs:
            C = f"entries/candidates/{r}"
            nm = "zye-mopd-" + r.replace("h5_", "").replace("_spx", "").replace("_s", "-s").replace("_", "-")
            task("41", f"cand_{r}",
                 f"# ③ 후보 파일. 규격 검사까지만, 제출·commit 안 함.\n"
                 f"mkdir -p {C} && cp entries/candidates/f1_sched_s8/validate.py {C}/\n"
                 f"python my_project/export_entry.py {fin(f'{H5}/{r}')} --handle calmdown-zye --name {nm} "
                 f"--description \"MARL PPO policy distilled from a rule-bot expert and a self-play expert\" "
                 f"--out {C}/calmdown-zye\n"
                 f"python my_project/check_entry.py {C}/calmdown-zye/entry.bin\n"
                 f"JAX_PLATFORMS=cpu python my_project/check_entry.py {C}/calmdown-zye/entry.bin\n"
                 f"cd {C} && python validate.py && echo \"[validate] PASS\" && cd /home1/zye614/HEART\n"
                 f"python dec/check_export.py {fin(f'{H5}/{r}')} {C}/calmdown-zye/entry.bin\n"
                 f"for sd in 0 1 2; do python my_project/mock_lb.py --cand cand_{r}_bin={C}/calmdown-zye/entry.bin --out {MOCK} --seed $sd; done",
                 [SMOKE5, fin(f"{H5}/{r}")])
    if g == "HOLDC":
        for c in a.runs:
            for sd in (1, 2):
                mock([(f"{c}_s{s}", fin(f"{H5}/{c}_s{s}")) for s in CONF], sd, "42", f"mock_hold_{c}_seed{sd}",
                     deps=[fin(f"{H5}/{c}_s{s}") for s in CONF])
