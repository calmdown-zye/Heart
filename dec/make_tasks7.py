"""12/16 밤: 증류 정책에서 시작하는 self-play RL 고도화 (세대 반복).

    python dec/make_tasks7.py SMOKE
    python dec/make_tasks7.py S                     # 1단계: RL 변형 4개 × 시드 5–9
    python dec/make_tasks7.py G2 --cfg <설정>        # 2단계: 최선 설정 앙상블 + 그 앙상블 증류 (세대 2)
    python dec/make_tasks7.py FX --runs <run> ...   # 후보 run 의 exploiter x1, x2
    python dec/make_tasks7.py CAND --runs <run> ... # 후보 파일 (규격 검사 + mock seed 0, 5, 6)
    python dec/make_tasks7.py FINAL                 # 기존 후보·현재 제출본 mock seed 5, 6 (새 held-out)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_tasks2 import W04, task, fin  # noqa: E402
from make_tasks3 import CUR, marl, exploiter  # noqa: E402
from make_tasks5 import H5, MOCK, CONF, x_on  # noqa: E402

H7 = "runs/h7"
SMOKE7 = "runs/h7/smoke/OK"
SEEDS = "0 5 6"
ENS = f"runs/h6/ens5_sched/params_final.pkl"
OPD = f"--opd add --opd-coef 1 --opd-coef-final 0.1 --teacher-rule {ENS} --teacher-league {ENS}"
LEAGUE = [fin(f"runs/h/h3_mix3_spx_s{s}") for s in CONF] + [fin(f"{H5}/h5_mix3_spx_sched_s{s}") for s in CONF] + \
         [fin(f"{H5}/x_ens5_sched_x{x}") for x in (0, 1, 2)]
CFG = {
    "r1_w04": W04,                                                     # 기준: 증류 → PPO (self 0.2, pool 0.2, rule 0.6)
    "r1_sp": "--p-self 0.4 --p-pool 0.3 --p-rule 0.3",                 # self-play 비중 ↑
    "r1_league": f"{W04} --x-opp {' '.join(LEAGUE)} --p-x 0.2",         # 고정 리그 (우리 강한 정책 10 + 앙상블 exploiter 3)
    "r1_pfsp": f"{W04} --opp-sampler pfsp --pfsp-self 0.2",            # snapshot pool 을 승률 기반(PFSP)으로 추출
}


def init_of(s):
    return fin(f"runs/h6/d_ens5sched_s{s}")


def rl_run(c, s, extra, init, prio="20", teacher_opd=OPD):
    out = f"{H7}/{c}_s{s}"
    post = f" && python my_project/mock_lb.py --cand {c}_s{s}={fin(out)} --out {MOCK}"
    T = marl(prio, c, s, f"{extra} {teacher_opd}", root=H7, deps=[SMOKE7, init], init=init, post=post)
    exploiter(str(int(prio) + 1), f"{c}_s{s}", T, 0, deps=[f"{out}/eval_dec.json"], root=H7)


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
         [SMOKE7, *deps])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--cfg")
    a = ap.parse_args()
    g = a.group
    if g == "SMOKE":
        task("00", "smoke7", "bash dec/smoke7.sh", [])
    if g == "S":
        for c, extra in CFG.items():
            for s in CONF:
                rl_run(c, s, extra, init_of(s))
    if g == "G2":
        c = a.cfg
        E = f"{H7}/ens5_{c}"
        members = " ".join(fin(f"{H7}/{c}_s{s}") for s in CONF)
        task("30", f"ens5_{c}",
             f"python my_project/make_ensemble.py --out {E} {members}\n"
             f"python my_project/eval_dec.py {E}\n"
             f"for sd in {SEEDS}; do python my_project/mock_lb.py --cand ens5_{c}={fin(E)} --out {MOCK} --seed $sd; done",
             [SMOKE7, *[fin(f"{H7}/{c}_s{s}") for s in CONF]])
        for x in (0, 1, 2):
            x_on("31", f"ens5_{c}", fin(E), fin(f"{H7}/{c}_s7"), x, deps=[f"{E}/eval_dec.json"])
        cand_file("32", f"ens5_{c}", fin(E), f"zye-mopd-{c.replace('_', '-')}-ens5",
                  "Logit-average ensemble of 5 MARL PPO self-play policies", [f"{E}/eval_dec.json"])
        for s in CONF:   # 세대 2 증류: 학생 = 같은 시드 run, teacher = 새 앙상블
            d = f"d2_{c}"
            out = f"{H7}/{d}_s{s}"
            post = f" && python my_project/mock_lb.py --cand {d}_s{s}={fin(out)} --out {MOCK}"
            T = marl("33", d, s, f"{W04} --opd only --opd-coef 1 --teacher-rule {fin(E)} --teacher-league {fin(E)}",
                     root=H7, deps=[SMOKE7, fin(E)], init=fin(f"{H7}/{c}_s{s}"), post=post)
            exploiter("34", f"{d}_s{s}", T, 0, deps=[f"{out}/eval_dec.json"], root=H7)
    if g == "FX":
        for r in a.runs:
            for x in (1, 2):
                exploiter("40", r, fin(f"{H7}/{r}"), x, root=H7)
    if g == "CAND":
        for r in a.runs:
            cand_file("41", r, fin(f"{H7}/{r}"), "zye-mopd-" + r.replace("_", "-"),
                      "MARL PPO self-play policy distilled from and regularized toward an ensemble of MARL PPO policies",
                      [fin(f"{H7}/{r}")])
    if g == "FINAL":
        c = [("current_f1_sched_s8", CUR)] + [(f"cand_{t}_bin", f"entries/candidates/{t}/calmdown-zye/entry.bin") for t in
             ("ens5_sched", "d_ens5sched_s9", "ens5_mix3spx", "h5_mix3_spx_sched_s7")]
        for sd in (5, 6):
            task("10", f"mock_final_seed{sd}",
                 f"python my_project/mock_lb.py {' '.join(f'--cand {n}={p}' for n, p in c)} --out {MOCK} --seed {sd}", [SMOKE7])
    if g == "R2":   # 3단계: 세대 3 RL — r1_w04_s{s} 에서 시작, teacher = ens5_r1_w04 (OPD λ 1 → 0.1), W04
        E2 = fin(f"{H7}/ens5_r1_w04")
        opd2 = f"--opd add --opd-coef 1 --opd-coef-final 0.1 --teacher-rule {E2} --teacher-league {E2}"
        for s in CONF:
            rl_run("r2_w04", s, W04, fin(f"{H7}/r1_w04_s{s}"), prio="50", teacher_opd=opd2)
    if g == "FINAL2":   # 새 held-out seed 7, 8
        c = [("current_f1_sched_s8", CUR)] + [(f"cand_{t}_bin", f"entries/candidates/{t}/calmdown-zye/entry.bin") for t in
             ("ens5_sched", "r1_w04_s6", "ens5_r1_w04", "d2_r1_w04_s5")]
        for sd in (7, 8):
            task("45", f"mock_final2_seed{sd}",
                 f"python my_project/mock_lb.py {' '.join(f'--cand {n}={p}' for n, p in c)} --out {MOCK} --seed {sd}",
                 [SMOKE7, "entries/candidates/d2_r1_w04_s5/calmdown-zye/entry.bin"])
    if g == "CAND3":   # 3단계 후보: mock seed 0, 7, 8
        for r in a.runs:
            SEEDS = "0 7 8"
            cand_file("52", r, fin(f"{H7}/{r}"), "zye-mopd-" + r.replace("_", "-"),
                      "MARL PPO self-play policy regularized toward an ensemble of MARL PPO policies", [fin(f"{H7}/{r}")])
