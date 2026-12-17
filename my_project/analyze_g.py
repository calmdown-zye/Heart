"""G 실험 (12/7~) 분석. analyze_f 의 정의(D1/D2/R/hold-out/구간)를 그대로 재사용한다.

실행) HEART 폴더에서  python my_project/analyze_g.py [--fig]
출력) results/g_screen.md, results/g_confirm.md, results/g_summary.json, (--fig) results/fig_g_*.png

R 은 두 기준으로 보고 (EXPERIMENT_LOG 12/7 09:50):
  R_old = 기존 Ĵ^best (F 까지의 설정 집합, w04_9k·w04_23k 제외)
  R_new = G 설정을 포함해 다시 계산한 Ĵ^best
ΔR 은 R_new 기준, 같은 학습 시드끼리 짝지은 차이.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_f as F

G_GROUP = {"G1": ["g1_rule", "g1_league"], "G2": ["g2_t20k"], "G3": ["g3_sched", "g3_w1kl", "g3_10k", "g3_gen2"]}
GSET = {c for v in G_GROUP.values() for c in v}
F.GROUP.update(G_GROUP)
F.COLORS.update({"G1": "#d68a1b", "G2": "#c2307a", "G3": "#0f8f9a"})
_tu = F.total_updates


def total_updates(c):
    return {"g1_rule": 3000 + 10000, "g1_league": 3000 + 10000, "g2_t20k": 3000 + 40000,
            "g3_sched": 23000, "g3_w1kl": 23000, "g3_10k": 10000 + 20000, "g3_gen2": 3000 + 23000}.get(c) or _tu(c)


F.total_updates = total_updates
_rd = F.run_dir


def run_dir(c, s):
    p = Path(f"runs/dec3/{c}_s{s}")
    return p if c in GSET and p.exists() else _rd(c, s)


F.run_dir = run_dir
REFS_S = ("f1_t10k", "w=0.4", "e5_add1")
REFS_C = ("f1_t10k", "w04_23k", "w=0.4", "e5_add1")


def collect():
    data = F.collect()
    for f in Path("runs/dec3").glob("*_s[0-9]/eval_dec.json"):
        m = re.match(r"(.+)_s(\d+)$", f.parent.name)
        if m and m.group(1) in GSET:
            j = json.loads(f.read_text())
            data[m.group(1)][int(m.group(2))] = (j["D1"]["mean"], j["D2"]["mean"])
    return data


def analyze2(data, seeds, refs):
    new = F.analyze(data, seeds, refs=refs)
    old = F.analyze({c: v for c, v in data.items() if c not in GSET}, seeds, refs=refs)
    b1, b2 = old["best_D1"], old["best_D2"]
    for c, r in new["rows"].items():
        vals = [data[c][s] for s in r["seeds"]]
        r["R_old"] = F.ci([max(v[0] - b1, v[1] - b2) for v in vals])
    new["best_old"] = (b1, b2)
    return new


def table(res, refs, configs=None, title=""):
    rows = res["rows"]
    head = ("| 실험군 | 설정 | n | 총 update | Ĵ_D1 | Ĵ_D2 | R (G 포함 Ĵ^best) | R (기존 Ĵ^best) | "
            + " | ".join(f"ΔR vs {r} [95%]" for r in refs) + f" | ΔĴ_D1 vs {refs[0]} | ΔĴ_D2 vs {refs[0]} |")
    out = [title, f"시드 {res['seeds']}. G 포함 Ĵ^best = ({res['best_D1']:.3f}, {res['best_D2']:.3f}), "
                  f"기존 Ĵ^best = ({res['best_old'][0]:.3f}, {res['best_old'][1]:.3f})\n", head,
           "|" + "---|" * (head.count("|") - 1)]
    cs = configs or sorted(rows, key=lambda c: rows[c]["R"][0])
    for c in cs:
        if c not in rows:
            continue
        r = rows[c]
        dr = " | ".join(F.fmt(r[f"dR_{x}"]) if f"dR_{x}" in r else "—" for x in refs)
        d1 = F.fmt(r[f"dD1_{refs[0]}"]) if f"dD1_{refs[0]}" in r else "—"
        d2 = F.fmt(r[f"dD2_{refs[0]}"]) if f"dD2_{refs[0]}" in r else "—"
        out.append(f"| {F.group_of(c)} | {c} | {r['n']} | {r['updates']:,} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | "
                   f"{r['R'][0]:.3f} | {r['R_old'][0]:.3f} | {dr} | {d1} | {d2} |")
    out.append("\n`*` = 95% t 구간이 0 을 포함하지 않음. Δ 는 같은 학습 시드끼리 짝지은 차이 (음수 = 더 좋음).")
    return "\n".join(out)


# ---------------------------------------------------------------- G2 teacher 학습량
TEACH = {3000: ("runs/sweep/ppo_cont", "runs/sweep/marl_selfplay", "e5_add1"),
         10000: ("runs/dec2/ppo_cont10k", "runs/dec2/selfplay10k", "f1_t10k"),
         20000: ("runs/dec3/ppo_cont20k", "runs/dec3/selfplay20k", "g2_t20k")}


def teacher_scaling(data, seeds):
    out = {}
    for u, (tr, tl, st) in TEACH.items():
        row = {}
        for nm, base in (("rule teacher", tr), ("league teacher", tl)):
            v = [json.loads(Path(f"{base}_s{s}/eval_dec.json").read_text()) for s in seeds
                 if Path(f"{base}_s{s}/eval_dec.json").exists()]
            row[nm] = dict(n=len(v), D1=F.ci([j["D1"]["mean"] for j in v]), D2=F.ci([j["D2"]["mean"] for j in v]))
        v = [data[st][s] for s in seeds if s in data.get(st, {})]
        row["student"] = dict(n=len(v), D1=F.ci([x[0] for x in v]), D2=F.ci([x[1] for x in v]))
        for nm, base in (("rule teacher", tr), ("league teacher", tl)):   # 학생 − teacher, 같은 시드 짝
            pr = [(data[st][s], json.loads(Path(f"{base}_s{s}/eval_dec.json").read_text())) for s in seeds
                  if s in data.get(st, {}) and Path(f"{base}_s{s}/eval_dec.json").exists()]
            row["student"][f"vs {nm}"] = dict(n=len(pr), D1=F.ci([a[0] - b["D1"]["mean"] for a, b in pr]),
                                              D2=F.ci([a[1] - b["D2"]["mean"] for a, b in pr]))
        out[u] = row
    return out


def _p(t):
    m, lo, hi = t
    return f"{m:.3f}" if math.isnan(lo) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def teacher_table(ts):
    out = ["| teacher 학습량 | 정책 | n | Ĵ_D1 [95%] | Ĵ_D2 [95%] | 학생 − rule teacher (D1 / D2) | 학생 − 리그 teacher (D1 / D2) |",
           "|---|---|---|---|---|---|---|"]
    for u, row in ts.items():
        for nm, r in row.items():
            if r["n"]:
                ex = " | — | —"
                if nm == "student":
                    ex = "".join(f" | {F.fmt(r[k]['D1'])} / {F.fmt(r[k]['D2'])}" if r[k]["n"] else " | —"
                                 for k in ("vs rule teacher", "vs league teacher"))
                out.append(f"| {u:,} | {nm} | {r['n']} | {_p(r['D1'])} | {_p(r['D2'])}{ex} |")
    return "\n".join(out)


def teacher_fig(ts_by_seedset, path):
    plt = F._style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    col = {"student": "#257de0", "rule teacher": "#f47230", "league teacher": "#00b894"}   # 검증된 참조 팔레트 1–3번
    lab = {"student": "학생 (두 teacher 합침)", "rule teacher": "rule 전문가 teacher", "league teacher": "리그 전문가 teacher"}
    for ax, k, name in zip(axes, ("D1", "D2"), ("Ĵ_D1 (rule-hard ×3)", "Ĵ_D2 (고정 Π_eval)")):
        for label, ts in ts_by_seedset.items():
            for nm in ("student", "rule teacher", "league teacher"):
                xs, ys, es = [], [], []
                for u, row in ts.items():
                    r = row[nm]
                    if r["n"]:
                        m, lo, hi = r[k]
                        xs.append(u), ys.append(m), es.append(0 if math.isnan(hi) else hi - m)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, fmt="-o" if label.startswith("선별") else "--s", ms=4, lw=1.2,
                                color=col[nm], alpha=1.0 if label.startswith("선별") else 0.6,
                                label=f"{lab[nm]} · {label}")
        ax.set_xticks(list(TEACH), [f"{u // 1000}k" for u in TEACH])
        ax.set_xlabel("teacher 학습량 (update)")
        ax.set_ylabel(name + " — deal당 벌점 (낮을수록 좋음)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    fig.suptitle("teacher 가 강해지면 학생도 좋아지는가 (학생은 항상 3,000 update, 막대 = 시드 95% 구간)", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------- G4 착취
G4T = {"f1_t10k": "f1_t10k", "w04": "w=0.4", "w04_9k": "w04_9k", "e5_add1": "e5_add1"}


def exploit(con):
    runs = []
    for f in sorted(Path("runs/dec3").glob("g4x_*/exploit.json")):
        j = json.loads(f.read_text())
        m = re.match(r"g4x_(.+)_s(\d+)_x(\d+)$", f.parent.name)
        if m:
            c, s, x = G4T.get(m.group(1), m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            m = re.match(r"g4x_sub_x(\d+)$", f.parent.name)
            c, s, x = "현재 제출본", None, int(m.group(1))
        R = None
        if s in F.CONFIRM and c in con["rows"]:
            b1, b2 = con["best_D1"], con["best_D2"]
            dd = F.collect_cache[c].get(s)
            R = max(dd[0] - b1, dd[1] - b2) if dd else None
        runs.append(dict(config=c, seed=s, x=x, R=R, **{k: j[k] for k in ("dT", "dT_lo", "dT_hi", "gain", "E_A", "T_A", "T_B")}))
    return runs


def exploit_tables(runs):
    out = ["### 시드 8 대상 × 착취 시드 0–2 (그리고 현재 제출본)\n",
           "| 대상 | 착취 run 수 | ΔT 평균 [95%, 착취 시드] | 각 run 의 ΔT [key 95%] | 착취 정책 E 벌점 | T 벌점 (E 있음) | T 벌점 (T만) |",
           "|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in runs:
        if r["seed"] in (8, None):
            by[r["config"]].append(r)
    for c, rs in sorted(by.items(), key=lambda kv: np.mean([r["dT"] for r in kv[1]])):
        each = "; ".join(f"{r['dT']:+.3f} [{r['dT_lo']:+.3f}, {r['dT_hi']:+.3f}]" for r in rs)
        out.append(f"| {c} | {len(rs)} | {F.fmt(F.ci([r['dT'] for r in rs]))} | {each} | "
                   f"{np.mean([r['E_A'] for r in rs]):.3f} | {np.mean([r['T_A'] for r in rs]):.3f} | {np.mean([r['T_B'] for r in rs]):.3f} |")
    out += ["\n### 대상 학습 시드 5–9 (착취 시드 0) — R 과의 관계\n",
            "| 대상 | n | 대상 R (시드 5–9 기준) | ΔT 평균 [95%, 대상 시드] |", "|---|---|---|---|"]
    xs, ys = [], []
    by = defaultdict(list)
    for r in runs:
        if r["seed"] is not None and r["x"] == 0 and r["R"] is not None:
            by[r["config"]].append(r)
            xs.append(r["R"]), ys.append(r["dT"])
    for c, rs in sorted(by.items(), key=lambda kv: np.mean([r["R"] for r in kv[1]])):
        out.append(f"| {c} | {len(rs)} | {np.mean([r['R'] for r in rs]):.3f} | {F.fmt(F.ci([r['dT'] for r in rs]))} |")
    corr = None
    if len(xs) >= 4:
        corr = dict(n=len(xs), spearman=F.rank_corr(xs, ys), pearson=float(np.corrcoef(xs, ys)[0, 1]))
        out.append(f"\nrun 단위 상관 (n={len(xs)}): Spearman(R, ΔT) = {corr['spearman']:+.2f}, Pearson = {corr['pearson']:+.2f}")
    return "\n".join(out), corr


def exploit_fig(runs, path):
    plt = F._style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    seen = set()
    for r in runs:
        if r["R"] is None or r["x"] != 0:
            continue
        main = r["config"] in ("f1_t10k", "e5_add1", "w=0.4", "w04_9k")
        lab = r["config"] if main else "기타 설정 (각 1 run)"
        if not main and r["dT"] > 1:
            ax.annotate(r["config"], (r["R"], r["dT"]), textcoords="offset points",
                        xytext=(-18, 9) if r["config"] == "g3_10k" else (6, -3), fontsize=7.5, color="#52514e")
        ax.errorbar(r["R"], r["dT"], yerr=[[r["dT"] - r["dT_lo"]], [r["dT_hi"] - r["dT"]]],
                    fmt={"f1_t10k": "o", "e5_add1": "s", "w=0.4": "^", "w04_9k": "D"}.get(r["config"], "x"), ms=6,
                    color={"f1_t10k": "#257de0", "e5_add1": "#f47230", "w=0.4": "#00b894", "w04_9k": "#f2a600"}.get(r["config"], "#8a8a86"),
                    elinewidth=0.7, label=None if lab in seen else lab)
        seen.add(lab)
    ax.axhline(0, color="#c9c8c3", lw=0.8)
    ax.set_xlabel("대상 정책의 R (시드 5–9 기준, 낮을수록 좋음)")
    ax.set_ylabel("ΔT: 착취 정책 1명이 앉을 때 대상의 deal당 벌점 증가")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("착취당하는 정도 vs R (점 = 대상 run 하나, 막대 = key 95% 구간)", fontsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------- G5 모의 리더보드
def league_table():
    out = []
    for f in sorted(Path("runs/dec3/g5").glob("league_seed*.json")):
        rows = json.loads(f.read_text())
        out += [f"\n### run_league seed {f.stem[-1]} (lineups 2048, rounds 8)\n",
                "| 순위 | 참가자 | deal당 벌점 ± SE | 승률 | 꼴찌율 | Elo ± | match |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['rank']} | {r['name']} | {r['points']:.3f} ± {r['stderr']:.3f} | {r['win']:.3f} | {r['last']:.3f} | "
                       f"{r['elo']:.0f} ± {r['elo_se']:.0f} | {r['matches']} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    data = collect()
    F.collect_cache = data
    scr = analyze2(data, F.SCREEN, REFS_S)
    con = analyze2(data, F.CONFIRM, REFS_C)
    base = ["w=0.4", "w04_9k", "e5_add1", "f1_t10k", "f1_sched", "e2c_a0.03_w1", "f2_mix"]
    gcs = [c for v in G_GROUP.values() for c in v]
    txt = ["# G 선별 (시드 0–2)\n"]
    for g, cs in G_GROUP.items():
        txt += [f"\n## {g}\n", table(scr, REFS_S, configs=sorted([c for c in cs + base if c in scr["rows"]],
                                                                    key=lambda c: scr["rows"][c]["R"][0]))]
        txt += ["\n진단 (마지막 100 update 평균, 시드 0–2)\n", F.diag_table(cs + ["f1_t10k"], F.SCREEN)]
    ts = {"선별 시드 0–2": teacher_scaling(data, sorted(F.SCREEN)), "확인 시드 5–9": teacher_scaling(data, sorted(F.CONFIRM))}
    txt += ["\n## G2 teacher 학습량 (선별 시드 0–2)\n", teacher_table(ts["선별 시드 0–2"]),
            "\n## G2 teacher 학습량 (확인 시드 5–9)\n", teacher_table(ts["확인 시드 5–9"])]
    Path("results/g_screen.md").write_text("\n".join(txt) + "\n")
    confirmed = [c for c in con["rows"] if con["rows"][c]["n"] >= 2]
    ctx = ["# G 확인 (새 시드 5–9)\n", table(con, REFS_C, configs=sorted(confirmed, key=lambda c: con["rows"][c]["R"][0])),
           "\n진단 (마지막 100 update 평균, 시드 5–9)\n", F.diag_table([c for c in confirmed if c in GSET] + ["f1_t10k"], F.CONFIRM)]
    ho = F.holdout(confirmed, F.CONFIRM)
    ref9 = np.mean(ho["w04_9k"]["mean"]) if "w04_9k" in ho else None
    if ho:
        ctx += ["\n## hold-out (시드 5–9)\n", F.holdout_table(ho, ref9)]
        both = [c for c in ho if c in con["rows"]]
        if len(both) >= 3:
            hm = [np.mean(ho[c]["mean"]) for c in both]
            ctx.append(f"\n순위 상관 (Spearman, {len(both)} 설정): Ĵ_D1 {F.rank_corr([con['rows'][c]['D1'][0] for c in both], hm):+.2f}, "
                       f"Ĵ_D2 {F.rank_corr([con['rows'][c]['D2'][0] for c in both], hm):+.2f}, "
                       f"R {F.rank_corr([con['rows'][c]['R'][0] for c in both], hm):+.2f}")
    runs = exploit(con)
    ex_txt, corr = exploit_tables(runs) if runs else ("(아직 없음)", None)
    ctx += ["\n## G4 착취 가능성\n", ex_txt, "\n## G5 모의 리더보드 (참고용)\n", league_table()]
    Path("results/g_confirm.md").write_text("\n".join(ctx) + "\n")
    Path("results/g_summary.json").write_text(json.dumps(dict(screen=scr, confirm=con, holdout=ho, teacher=ts, exploit=runs,
                                                              exploit_corr=corr), indent=1, default=float))
    print("\n".join(txt))
    print("\n".join(ctx))
    if a.fig:
        teacher_fig(ts, "results/fig_g_teacher_scaling.png")
        F.scatter(scr, base + gcs, "results/fig_g_screen_scatter.png", "G 선별 (시드 0–2)")
        if len([c for c in confirmed if c in GSET]):
            F.scatter(con, confirmed, "results/fig_g_confirm_scatter.png", "G 확인 (새 시드 5–9)")
        if runs:
            exploit_fig(runs, "results/fig_g_exploit.png")


if __name__ == "__main__":
    main()
