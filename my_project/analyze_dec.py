"""12월 실험 분석: eval_dec.json 을 모아 Ĵ_D1, Ĵ_D2, R, w=0.4 대비 짝지은 Δ 와 95% t 구간.

실행) HEART 폴더에서  python my_project/analyze_dec.py [--exclude-seed0] [--fig]
출력) results/dec_table.md, results/dec_summary.json, (--fig) results/fig_dec_scatter.png

정의 (EXPERIMENT_LOG.md 에 결과 보기 전 고정)
    Ĵ_D^best = 비교 집합(3,000 update 설정) 중 시드 평균 Ĵ_D 의 최솟값
    R_s = max(Ĵ_D1,s − best_D1, Ĵ_D2,s − best_D2)
    ΔX_s = X_s(설정) − X_s(w=0.4), 같은 학습 시드끼리, n = 공통 시드 수, 95% t 구간
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]
BASE = {"fixed (ppo_cont)": "ppo_cont", "w=0": "marl_rule100", "w=0.2": "marl_rule80",
        "w=0.4": "marl_ruleheavy", "w=0.7": "marl", "w=1": "marl_selfplay"}
REF = "w=0.4"
MAIN = ("e1a", "e1b", "e2u_a0.01", "e2u_a0.03", "e2u_a0.1")
GROUP = {"E0": list(BASE), "E1": ["e1a", "e1b"], "E2(i)": ["e2u_a0.01", "e2u_a0.03", "e2u_a0.1"],
         "E2(ii)": ["e2c_a0.01", "e2c_a0.03", "e2c_a0.1", "e2c_a0.03_w0.7", "e2c_a0.03_w1"], "E3": ["e3_g4_grpo", "e3_g4_dr", "e3_g8_grpo", "e3_g8_dr"],
         "E4": ["e4_dapo", "e4_cispo"], "E5": ["e5_only", "e5_add0.1", "e5_add1"]}


def collect():
    data = defaultdict(dict)  # config -> seed -> (D1, D2)
    for label, sweep in BASE.items():
        for f in Path("runs/sweep").glob(f"{sweep}_s[0-9]/eval_dec.json"):
            s = int(re.search(r"_s(\d+)$", f.parent.name).group(1))
            j = json.loads(f.read_text())
            data[label][s] = (j["D1"]["mean"], j["D2"]["mean"])
    for f in Path("runs/dec").glob("*_s[0-9]/eval_dec.json"):
        m = re.match(r"(.+)_s(\d+)$", f.parent.name)
        if m.group(1).startswith("final"):  # 10k 최종 후보는 비교 집합(Ĵ^best)에서 제외
            continue
        j = json.loads(f.read_text())
        data[m.group(1)][int(m.group(2))] = (j["D1"]["mean"], j["D2"]["mean"])
    return data


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else float("nan"), float("nan"), float("nan")
    h = T975[n - 2] * x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def analyze(data, exclude_seed0=False):
    if exclude_seed0:
        data = {c: {s: v for s, v in d.items() if s != 0} for c, d in data.items()}
    data = {c: d for c, d in data.items() if d}
    mean = {c: np.mean([v for v in d.values()], 0) for c, d in data.items()}
    best1 = min(m[0] for m in mean.values())
    best2 = min(m[1] for m in mean.values())
    R = {c: {s: max(v[0] - best1, v[1] - best2) for s, v in d.items()} for c, d in data.items()}
    rows = {}
    for c, d in data.items():
        seeds = sorted(d)
        r = dict(n=len(seeds), seeds=seeds,
                 D1=ci([d[s][0] for s in seeds]), D2=ci([d[s][1] for s in seeds]),
                 R=ci([R[c][s] for s in seeds]), R_of_mean=max(mean[c][0] - best1, mean[c][1] - best2))
        if c != REF and REF in data:
            common = [s for s in seeds if s in data[REF]]
            r["paired_seeds"] = common
            r["dR"] = ci([R[c][s] - R[REF][s] for s in common])
            r["dD1"] = ci([d[s][0] - data[REF][s][0] for s in common])
            r["dD2"] = ci([d[s][1] - data[REF][s][1] for s in common])
        rows[c] = r
    return dict(best_D1=best1, best_D2=best2, rows=rows)


def fmt(t, d=3):
    m, lo, hi = t
    if math.isnan(lo):
        return f"{m:+.{d}f}"
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{star}"


def table(res, configs=None):
    rows = res["rows"]
    out = [f"Ĵ_D1^best = {res['best_D1']:.3f}, Ĵ_D2^best = {res['best_D2']:.3f}\n",
           "| 설정 | n | Ĵ_D1 | Ĵ_D2 | R (시드 평균) | ΔR vs w=0.4 [95%] | ΔĴ_D1 [95%] | ΔĴ_D2 [95%] |",
           "|---|---|---|---|---|---|---|---|"]
    for c in (configs or sorted(rows, key=lambda c: rows[c]["R"][0])):
        if c not in rows:
            continue
        r = rows[c]
        d = (fmt(r["dR"]), fmt(r["dD1"]), fmt(r["dD2"])) if "dR" in r else ("—", "—", "—")
        out.append(f"| {c} | {r['n']} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | {r['R'][0]:.3f} | {d[0]} | {d[1]} | {d[2]} |")
    out.append("\n`*` = 95% 구간이 0 을 포함하지 않음. Δ 는 같은 학습 시드끼리 짝지은 차이 (음수 = 더 좋음).")
    return "\n".join(out)


def verdict(r):
    if "dR" not in r:
        return "—"
    m, lo, hi = r["dR"]
    if r["n"] < 5 or math.isnan(hi):
        return "판정 보류 (n<5)"
    return "개선" if (m < 0 and hi < 0) else "개선 확인 안 됨"


def scatter(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    def _font():
        files = fm.findSystemFonts() + [str(p) for p in Path("my_project").glob("fonts/*.ttf")]
        for key in ["Paperlogy", "NotoSansCJK", "NotoSansKR", "NanumGothic"]:
            hit = [f for f in files if key.lower() in Path(f).name.lower()]
            if hit:
                for f in hit:
                    fm.fontManager.addfont(f)
                return fm.FontProperties(fname=sorted(hit)[0]).get_name()
        return "DejaVu Sans"

    plt.rcParams.update({"font.family": [_font(), "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a86",
                         "axes.labelcolor": "#2b2b29", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    colors = {"E0": "#3d3d3a", "E1": "#2a78d6", "E2(i)": "#eb6834", "E2(ii)": "#e34948", "E3": "#1baf7a",
              "E4": "#8a8a86", "E5": "#7b4fd6"}
    rows = res["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for g, cs in GROUP.items():
        first = True
        for c in cs:
            if c not in rows:
                continue
            r = rows[c]
            x, y = r["D1"][0], r["D2"][0]
            ax.scatter(x, y, s=34, color=colors[g], label=g if first else None, zorder=3,
                       marker="s" if g == "E0" else "o")
            ax.annotate(c, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7, color="#52514e")
            first = False
    ax.axvline(res["best_D1"], color="#c9c8c3", lw=0.8, ls="--")
    ax.axhline(res["best_D2"], color="#c9c8c3", lw=0.8, ls="--")
    ax.set_xlabel("Ĵ_D1: rule-hard ×3 상대 deal당 벌점")
    ax.set_ylabel("Ĵ_D2: Π_eval 상대 deal당 벌점")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("설정별 (Ĵ_D1, Ĵ_D2), 시드 평균 — 왼쪽 아래가 좋음", fontsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    data = collect()
    res = analyze(data)
    res0 = analyze(data, exclude_seed0=True)
    text = ["## 전체 (모든 시드)\n", table(res), "\n## 민감도: 시드 0 제외 (Π_eval 자기 복사본 문제)\n", table(res0),
            "\n## 주 판정 (E1, E2(i); n=5)\n", "| 설정 | ΔR [95%] | 판정 |", "|---|---|---|"]
    for c in MAIN:
        if c in res["rows"] and "dR" in res["rows"][c]:
            text.append(f"| {c} | {fmt(res['rows'][c]['dR'])} | {verdict(res['rows'][c])} |")
    Path("results/dec_table.md").write_text("\n".join(text) + "\n")
    Path("results/dec_summary.json").write_text(json.dumps(dict(all=res, no_seed0=res0,
                                                               raw={c: d for c, d in data.items()}), indent=1))
    print("\n".join(text))
    if a.fig:
        scatter(res, "results/fig_dec_scatter.png")


if __name__ == "__main__":
    main()
