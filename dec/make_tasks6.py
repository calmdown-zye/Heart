"""12/15 실행하지 않았던 두 단계 + 새 held-out.

    python dec/make_tasks6.py SMOKE
    python dec/make_tasks6.py HOLD34        # 기존 후보·현재 제출본 mock_lb seed 3, 4 (새 held-out)
    python dec/make_tasks6.py ENS           # A: h5_mix3_spx_sched 시드 5–9 앙상블 (ens5_sched)
    python dec/make_tasks6.py DIST          # B: 앙상블 teacher 증류 (teacher 2개 × 시드 5–9)
    python dec/make_tasks6.py FX --runs <run> ...   # 증류 후보 run 의 exploiter x1, x2
    python dec/make_tasks6.py CAND --runs <run> ... # 증류 후보 파일 (규격 검사 + mock seed 0–4)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_tasks2 import COM, W04, task, fin  # noqa: E402
from make_tasks3 import H, CUR, marl, exploiter  # noqa: E402
from make_tasks5 import H5, MOCK, CONF, x_on  # noqa: E402

H6 = "runs/h6"
SMOKE6 = "runs/h6/smoke/OK"
SEEDS = "0 1 2 3 4"
TEACH = {"ens5mix3": (f"{H5}/ens5_mix3spx", "h/h3_mix3_spx"), "ens5sched": (f"{H6}/ens5_sched", "h5/h5_mix3_spx_sched")}


def mock(cands, seed, prio, name, deps=()):
    args = " ".join(f"--cand {n}={p}" for n, p in cands)
    task(prio, name, f"python my_project/mock_lb.py {args} --out {MOCK} --seed {seed}", [SMOKE6, *deps])


def cand_file(prio, tag, pkl, nm, desc, deps):
    C = f"entries/candidates/{tag}"
    task(prio, f"cand_{tag}",
         f"# 후보 파일. 규격 검사까지만, 제출·commit 안 함.\n"
         f"mkdir -p {C} && cp entries/candidates/f1_sched_s8/validate.py {C}/\n"
         f"python my_project/export_entry.py {pkl} --handle calmdown-zye --name {nm} --description \"{desc}\" --out {C}/calmdown-zye\n"
         f"python my_project/check_entry.py {C}/calmdown-zye/entry.bin\n"
         f"JAX_PLATFORMS=cpu python my_project/check_entry.py {C}/calmdown-zye/entry.bin\n"
         f"cd {C} && python validate.py && echo \"[validate] PASS\" && cd /home1/zye614/HEART\n"
         f"python dec/check_export.py {pkl} {C}/calmdown-zye/entry.bin\n"
         f"for sd in {SEEDS}; do python my_project/mock_lb.py --cand cand_{tag}_bin={C}/calmdown-zye/entry.bin --out {MOCK} --seed $sd; done",
         [SMOKE6, *deps])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    g = a.group
    if g == "SMOKE":
        task("00", "smoke_distill", "bash dec/smoke_distill.sh", ["runs/h5/ens5_mix3spx/params_final.pkl"])
    if g == "HOLD34":
        c = [("current_f1_sched_s8", CUR)] + [(f"cand_{t}_bin", f"entries/candidates/{t}/calmdown-zye/entry.bin") for t in
             ("h3_mix3_spx_s7", "ens5_mix3spx", "h5_mix3_spx_sched_s7", "h5_ehh_spx_s8")]
        for sd in (3, 4):
            mock(c, sd, "10", f"mock_hold34_seed{sd}")
    if g == "ENS":
        E = f"{H6}/ens5_sched"
        members = " ".join(fin(f"{H5}/h5_mix3_spx_sched_s{s}") for s in CONF)
        task("11", "ens5_sched",
             f"python my_project/make_ensemble.py --out {E} {members}\n"
             f"python my_project/eval_dec.py {E}\n"
             f"for sd in {SEEDS}; do python my_project/mock_lb.py --cand ens5_sched={fin(E)} --out {MOCK} --seed $sd; done",
             [SMOKE6])
        for x in (0, 1, 2):
            x_on("12", "ens5_sched", fin(E), fin(f"{H5}/h5_mix3_spx_sched_s7"), x, deps=[f"{E}/eval_dec.json"])
        cand_file("13", "ens5_sched", fin(E), "zye-mopd-mix3-sched-ens5",
                  "Logit-average ensemble of 5 MARL PPO policies distilled from a 3-rule-bot expert and a self-play expert",
                  [f"{E}/eval_dec.json"])
    if g == "DIST":
        # 학생 = 구성원 s 에서 시작, teacher = 앙상블 (T1 = T2 이므로 모든 좌석에서 같은 teacher), PPO 손실 없이 증류
        for t, (E, mem) in TEACH.items():
            for s in CONF:
                c = f"d_{t}"
                out = f"{H6}/{c}_s{s}"
                post = f" && python my_project/mock_lb.py --cand {c}_s{s}={fin(out)} --out {MOCK}"
                T = marl("20", c, s, f"{W04} --opd only --opd-coef 1 --teacher-rule {fin(E)} --teacher-league {fin(E)}",
                         root=H6, deps=[SMOKE6, fin(E)], init=fin(f"runs/{mem}_s{s}"), post=post)
                exploiter("21", f"{c}_s{s}", T, 0, deps=[f"{out}/eval_dec.json"], root=H6)
    if g == "FX":
        for r in a.runs:
            for x in (1, 2):
                exploiter("40", r, fin(f"{H6}/{r}"), x, root=H6)
    if g == "CAND":
        for r in a.runs:
            cand_file("41", r, fin(f"{H6}/{r}"), "zye-mopd-" + r.replace("_", "-"),
                      "MARL PPO policy distilled from an ensemble of MARL PPO policies", [fin(f"{H6}/{r}")])
