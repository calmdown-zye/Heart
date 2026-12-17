"""F 실험 (12/3~) 분석: 선별(시드 0–2) 표, 확인(시드 5–9) 표, hold-out·h2h, 진단, 그림.

실행) HEART 폴더에서  python my_project/analyze_f.py [--fig]
출력) results/f_screen.md, results/f_confirm.md, results/f_summary.json, (--fig) results/fig_f_*.png

정의 (EXPERIMENT_LOG 12/3 12:45 에 고정)
  선별:  시드 {0,1,2} 만. Ĵ_D^best = 그 집합 3k 설정(+w04_9k 제외) 의 시드 평균 최솟값. ΔR 은 w=0.4 와 짝지은 차이.
  확인:  시드 {5..9} 만. Ĵ_D^best = 확인 집합 설정들의 시드 평균 최솟값. ΔR 은 w=0.4 와, 그리고 w04_9k 와 짝지은 차이.
  총 update = 학생 + teacher / π_ref 학습 (공통 출발점 abs_deal 제외)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

T975 = {n: t for n, t in zip(range(2, 12), [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228])}
SWEEP = {"w=0.4": "marl_ruleheavy", "fixed (ppo_cont)": "ppo_cont", "w=1": "marl_selfplay"}
REF, REF9 = "w=0.4", "w04_9k"
SCREEN, CONFIRM = {0, 1, 2}, {5, 6, 7, 8, 9}

GROUP = {
    "기준": ["w=0.4", "w04_9k", "w04_23k", "e5_add1", "e2c_a0.03"],
    "F1": ["f1_add0.3", "f1_add3", "f1_only0.3", "f1_only3", "e5_only", "f1_sched", "f1_half", "f1_maxprob", "f1_fwd",
           "f1_types", "f1_third", "f1_t10k", "f1_gen2", "f1_ppo1k"],
    "F2": ["f2_league", "f2_mix", "f2_ema", "f2_snap", "f2_a0.003", "e2c_a0.01", "e2c_a0.1", "f2_dec", "f2_inc",
           "f2_pass.1_play.01", "f2_pass.01_play.1", "f2_rew0.03", "f2_rew0.01", "f2_w0.2", "e2c_a0.03_w0.7", "e2c_a0.03_w1"],
    "F3": ["f3_b0", "f3_b0.3", "f3_b1", "f3_in_sg", "f3_in_g", "f3_pre"],
    "F4": ["f4_seq", "f4_seq_bel"],
}


def total_updates(c):
    """학생 + teacher/π_ref 학습 update 수."""
    T = 3000
    if c in ("w=0.4", "w=1", "fixed (ppo_cont)") or c.startswith(("f3_", "f4_", "f2_ema", "f2_snap")):
        return T
    if c == REF9:
        return 9000
    if c == "w04_23k":
        return 23000
    if c.startswith("f1_t10k"):
        return T + 20000
    if c == "f1_types":
        return T + 4 * 3000
    if c == "f1_third":
        return T + 3 * 3000
    if c == "f1_gen2":
        return T + 9000            # teacher = e5_add1 (자신이 9,000)
    if c == "f1_ppo1k":
        return 9000 + 1000
    if c.startswith(("e5_", "f1_", "f2_mix")):
        return T + 6000
    if c.startswith(("e2c", "f2_")):
        return T + 3000            # π_ref 하나 (ppo_cont 또는 marl_selfplay)
    return T


def collect():
    data = defaultdict(dict)
    for label, sw in SWEEP.items():
        for f in Path("runs/sweep").glob(f"{sw}_s[0-9]/eval_dec.json"):
            s = int(re.search(r"_s(\d+)$", f.parent.name).group(1))
            j = json.loads(f.read_text())
            data[label][s] = (j["D1"]["mean"], j["D2"]["mean"])
    for root in ("runs/dec", "runs/dec2"):
        for f in Path(root).glob("*_s[0-9]/eval_dec.json"):
            m = re.match(r"(.+)_s(\d+)$", f.parent.name)
            c = m.group(1)
            if c.startswith(("final", "ppo_", "selfplay10k")) or c in ("ppo_cont10k",):
                continue
            j = json.loads(f.read_text())
            data[c][int(m.group(2))] = (j["D1"]["mean"], j["D2"]["mean"])
    return data


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan"), float("nan"), float("nan"))
    h = T975[n] * x.std(ddof=1) / math.sqrt(n)
    return (float(x.mean()), float(x.mean() - h), float(x.mean() + h))


def analyze(data, seeds, refs=(REF,), exclude_best=(REF9, "w04_23k")):
    d = {c: {s: v for s, v in dd.items() if s in seeds} for c, dd in data.items()}
    d = {c: v for c, v in d.items() if v}
    mean = {c: np.mean(list(v.values()), 0) for c, v in d.items()}
    pool = [m for c, m in mean.items() if c not in exclude_best]
    b1, b2 = min(m[0] for m in pool), min(m[1] for m in pool)
    R = {c: {s: max(v[0] - b1, v[1] - b2) for s, v in dd.items()} for c, dd in d.items()}
    rows = {}
    for c, dd in d.items():
        ss = sorted(dd)
        r = dict(n=len(ss), seeds=ss, D1=ci([dd[s][0] for s in ss]), D2=ci([dd[s][1] for s in ss]),
                 R=ci([R[c][s] for s in ss]), updates=total_updates(c))
        for ref in refs:
            if c != ref and ref in d:
                com = [s for s in ss if s in d[ref]]
                r[f"dR_{ref}"] = ci([R[c][s] - R[ref][s] for s in com])
                r[f"dD1_{ref}"] = ci([dd[s][0] - d[ref][s][0] for s in com])
                r[f"dD2_{ref}"] = ci([dd[s][1] - d[ref][s][1] for s in com])
                r[f"n_{ref}"] = len(com)
        rows[c] = r
    return dict(best_D1=b1, best_D2=b2, rows=rows, seeds=sorted(seeds))


def fmt(t, d=3):
    m, lo, hi = t
    if math.isnan(lo):
        return f"{m:+.{d}f}"
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]" + ("*" if lo > 0 or hi < 0 else "")


def group_of(c):
    for g, cs in GROUP.items():
        if c in cs:
            return g
    return "기타"


def table(res, refs=(REF,), configs=None, title=""):
    rows = res["rows"]
    head = "| 실험군 | 설정 | n | 총 update | Ĵ_D1 | Ĵ_D2 | R | " + " | ".join(f"ΔR vs {r} [95%]" for r in refs) + \
           f" | ΔĴ_D1 vs {refs[0]} | ΔĴ_D2 vs {refs[0]} |"
    out = [title, f"시드 {res['seeds']}, Ĵ_D1^best = {res['best_D1']:.3f}, Ĵ_D2^best = {res['best_D2']:.3f}\n", head,
           "|" + "---|" * (head.count("|") - 1)]
    cs = configs or sorted(rows, key=lambda c: rows[c]["R"][0])
    for c in cs:
        if c not in rows:
            continue
        r = rows[c]
        dr = " | ".join(fmt(r[f"dR_{x}"]) if f"dR_{x}" in r else "—" for x in refs)
        d1 = fmt(r[f"dD1_{refs[0]}"]) if f"dD1_{refs[0]}" in r else "—"
        d2 = fmt(r[f"dD2_{refs[0]}"]) if f"dD2_{refs[0]}" in r else "—"
        out.append(f"| {group_of(c)} | {c} | {r['n']} | {r['updates']:,} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | "
                   f"{r['R'][0]:.3f} | {dr} | {d1} | {d2} |")
    out.append("\n`*` = 95% t 구간이 0 을 포함하지 않음. Δ 는 같은 학습 시드끼리 짝지은 차이 (음수 = 더 좋음).")
    return "\n".join(out)


# ---------------------------------------------------------------- 진단 (마지막 100 update 평균)
DIAG = ["entropy", "approx_kl", "clip_frac", "kl_ref", "kl_t1", "kl_t2", "opd_loss", "moon_att", "moon_succ",
        "belief_acc", "belief_acc_qs"]


def run_dir(c, s):
    if c in SWEEP:
        return Path(f"runs/sweep/{SWEEP[c]}_s{s}")
    for root in ("runs/dec2", "runs/dec"):
        p = Path(f"{root}/{c}_s{s}")
        if p.exists():
            return p
    return None


def diag(c, seeds):
    vals = defaultdict(list)
    for s in seeds:
        p = run_dir(c, s)
        if p is None or not (p / "log.csv").exists():
            continue
        rows = list(csv.DictReader(open(p / "log.csv")))[-100:]
        for k in DIAG:
            v = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
            if v:
                vals[k].append(np.mean(v))
    return {k: float(np.mean(v)) for k, v in vals.items()}


def diag_table(configs, seeds):
    out = ["| 설정 | " + " | ".join(DIAG) + " |", "|---|" + "---|" * len(DIAG)]
    for c in configs:
        d = diag(c, seeds)
        if d:
            out.append(f"| {c} | " + " | ".join(f"{d[k]:.3f}" if k in d else "—" for k in DIAG) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- hold-out
HO = ["easy", "medium", "rulemix", "league", "entries"]


def holdout(configs, seeds):
    res = {}
    for c in configs:
        per = defaultdict(list)
        for s in seeds:
            p = run_dir(c, s)
            if p is None or not (p / "holdout.json").exists():
                continue
            j = json.loads((p / "holdout.json").read_text())
            for k in HO:
                per[k].append(j[k]["mean"])
            per["mean"].append(j["holdout_mean"])
            if "h2h" in j:
                per["h2h_delta"].append(j["h2h"]["delta"])
                per["h2h_Y"].append(j["h2h"]["Y"])
                per["h2h_N"].append(j["h2h"]["N"])
                per["h2h_cur"].append(j["h2h"]["current"])
                per["seed"].append(s)
        if per:
            res[c] = per
    return res


def h2h_pooled(per):
    """시드별 h2h Δ (key 클러스터) 를 모아 시드 수준 t 구간 + 시드별 구간."""
    d = np.array(per["h2h_delta"])
    return ci(d) if len(d) >= 2 else (float(d.mean()), float("nan"), float("nan"))


def holdout_table(ho, ref9_mean):
    out = ["| 설정 | n | " + " | ".join(HO) + " | hold-out 평균 | vs w04_9k | h2h Δ vs 현재 제출본 [95%, 시드] |",
           "|---|---|" + "---|" * (len(HO) + 3)]
    for c, per in sorted(ho.items(), key=lambda kv: np.mean(kv[1]["mean"])):
        m = np.mean(per["mean"])
        cmp = f"{m - ref9_mean:+.3f}" if ref9_mean is not None else "—"
        h = fmt(h2h_pooled(per)) if per.get("h2h_delta") else "—"
        out.append(f"| {c} | {len(per['mean'])} | " + " | ".join(f"{np.mean(per[k]):.3f}" for k in HO) +
                   f" | {m:.3f} | {cmp} | {h} |")
    return "\n".join(out)


def rank_corr(a, b):
    """Spearman 순위 상관."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- 그림
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    files = fm.findSystemFonts() + [str(p) for p in Path("my_project").glob("fonts/*.ttf")]
    name = "DejaVu Sans"
    for key in ["Paperlogy", "NotoSansCJK", "NotoSansKR", "NanumGothic"]:
        hit = [f for f in files if key.lower() in Path(f).name.lower()]
        if hit:
            for f in hit:
                fm.fontManager.addfont(f)
            name = fm.FontProperties(fname=sorted(hit)[0]).get_name()
            break
    plt.rcParams.update({"font.family": [name, "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a86",
                         "axes.labelcolor": "#2b2b29", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    return plt


COLORS = {"기준": "#3d3d3a", "F1": "#7b4fd6", "F2": "#e34948", "F3": "#1baf7a", "F4": "#2a78d6", "기타": "#8a8a86"}


def scatter(res, configs, path, title):
    plt = _style()
    rows = res["rows"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    seen = set()
    for c in configs:
        if c not in rows:
            continue
        g = group_of(c)
        r = rows[c]
        x, y = r["D1"][0], r["D2"][0]
        sx = (r["D1"][2] - r["D1"][0]) if not math.isnan(r["D1"][2]) else 0
        sy = (r["D2"][2] - r["D2"][0]) if not math.isnan(r["D2"][2]) else 0
        ax.errorbar(x, y, xerr=sx, yerr=sy, fmt="s" if g == "기준" else "o", ms=5, color=COLORS[g], ecolor=COLORS[g],
                    elinewidth=0.7, alpha=0.9, label=None if g in seen else g, zorder=3)
        seen.add(g)
        ax.annotate(c, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7, color="#52514e")
    ax.axvline(res["best_D1"], color="#c9c8c3", lw=0.8, ls="--")
    ax.axhline(res["best_D2"], color="#c9c8c3", lw=0.8, ls="--")
    ax.set_xlabel("Ĵ_D1 (rule-hard ×3 상대) — deal당 벌점")
    ax.set_ylabel("Ĵ_D2 (고정 Π_eval 상대) — deal당 벌점")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title + " — 왼쪽 아래가 좋음, 막대 = 시드 95% 구간", fontsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def holdout_fig(ho, path):
    plt = _style()
    cs = sorted(ho, key=lambda c: np.mean(ho[c]["mean"]))
    fig, axes = plt.subplots(1, len(HO) + 1, figsize=(2.1 * (len(HO) + 1), 0.42 * len(cs) + 1.4), sharey=True)
    for ax, k in zip(axes, HO + ["mean"]):
        for i, c in enumerate(cs):
            v = np.array(ho[c][k])
            m = v.mean()
            h = T975[len(v)] * v.std(ddof=1) / math.sqrt(len(v)) if len(v) >= 2 else 0
            ax.errorbar(m, i, xerr=h, fmt="o", ms=4, color=COLORS[group_of(c)], elinewidth=0.8)
        ax.set_title({"mean": "hold-out 평균"}.get(k, k), fontsize=9)
        ax.set_xlabel("deal당 벌점", fontsize=8)
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    axes[0].set_yticks(range(len(cs)), cs, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("hold-out 테이블별 deal당 벌점 (시드 5–9 평균 ± 95% 구간, 왼쪽이 좋음)", fontsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    data = collect()
    scr = analyze(data, SCREEN, refs=(REF, "e5_add1"))
    con = analyze(data, CONFIRM, refs=(REF, REF9, "e5_add1", "w04_23k"))
    allc = [c for g in GROUP.values() for c in g]
    txt = ["# F 선별 (시드 0–2)\n", table(scr, refs=(REF, "e5_add1"))]
    for g, cs in GROUP.items():
        txt += [f"\n## {g}\n", table(scr, refs=(REF, "e5_add1"), configs=sorted(
            [c for c in cs if c in scr["rows"]], key=lambda c: scr["rows"][c]["R"][0]))]
        txt += ["\n진단 (마지막 100 update 평균, 시드 0–2)\n", diag_table(cs, SCREEN)]
    Path("results/f_screen.md").write_text("\n".join(txt) + "\n")
    ctx = ["# F 확인 (새 시드 5–9)\n", table(con, refs=(REF, REF9, "e5_add1", "w04_23k"))]
    confirmed = [c for c in con["rows"] if con["rows"][c]["n"] >= 2]
    ctx += ["\n진단 (마지막 100 update 평균, 시드 5–9)\n", diag_table(confirmed, CONFIRM)]
    ho = holdout(confirmed, CONFIRM)
    ref9 = np.mean(ho[REF9]["mean"]) if REF9 in ho else None
    if ho:
        ctx += ["\n## hold-out (시드 5–9)\n", holdout_table(ho, ref9)]
        both = [c for c in ho if c in con["rows"]]
        if len(both) >= 3:
            rD1 = rank_corr([con["rows"][c]["D1"][0] for c in both], [np.mean(ho[c]["mean"]) for c in both])
            rD2 = rank_corr([con["rows"][c]["D2"][0] for c in both], [np.mean(ho[c]["mean"]) for c in both])
            rR = rank_corr([con["rows"][c]["R"][0] for c in both], [np.mean(ho[c]["mean"]) for c in both])
            ctx.append(f"\n순위 상관 (Spearman, {len(both)} 설정): Ĵ_D1 vs hold-out {rD1:+.2f}, Ĵ_D2 vs hold-out {rD2:+.2f}, "
                       f"R vs hold-out {rR:+.2f}")
    Path("results/f_confirm.md").write_text("\n".join(ctx) + "\n")
    Path("results/f_summary.json").write_text(json.dumps(dict(screen=scr, confirm=con, holdout=ho,
                                                              raw={c: d for c, d in data.items()}), indent=1, default=float))
    print("\n".join(txt[:2]))
    print("\n".join(ctx))
    if a.fig:
        scatter(scr, allc, "results/fig_f_screen_scatter.png", "선별 (시드 0–2)")
        scatter(con, confirmed, "results/fig_f_confirm_scatter.png", "확인 (새 시드 5–9)")
        if ho:
            holdout_fig(ho, "results/fig_f_holdout.png")


if __name__ == "__main__":
    main()
