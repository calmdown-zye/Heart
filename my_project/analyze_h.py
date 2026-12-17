"""H 실험 (12/11~) 분석: 선별·확인 표, mock_lb, 착취 손해 ΔT, 그림.

실행) HEART 폴더에서  python my_project/analyze_h.py [--fig]
출력) results/h_tables.md (전체 표), results/h_summary.json, (--fig) results/fig_h_*.png

정의 (EXPERIMENT_LOG 12/11 에 고정)
  R_G = max(Ĵ_D1 − 4.098, Ĵ_D2 − 6.009)          (G 포함 Ĵ^best, 시드 5–9 기준 상수)
  R_H = max(Ĵ_D1 − b1_H, Ĵ_D2 − b2_H),  b_H = min(G 포함 Ĵ^best, 같은 표(같은 시드 집합)의 H 설정 시드 평균 최솟값)
  mock_lb = my_project/mock_lb.py seed 0 (lineups 2048 × rounds 8) 의 deal 당 벌점. 현재 제출본(f1_sched_s8) 과의 차이는
            같은 lineup 블록끼리 짝지은 차이 (run 하나) / 시드 평균 차이의 t 구간 (설정 하나, 시드 5–9).
  ΔT   = exploit_eval 의 dT (대상 run 마다 착취 정책 1개, 제출 후보 run 은 3개).
  총 update = 그 설정을 만드는 데 필요한 모든 학습 (teacher·exploiter·선행 학생 포함), 공통 출발점 abs_deal(256) 1,000 은 제외.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

T975 = {n: t for n, t in zip(range(2, 12), [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228])}
BEST_G = (4.098, 6.009)
SCREEN, CONFIRM = (0, 1, 2), (5, 6, 7, 8, 9)
H = Path("runs/h")
MOCK = H / "mock_lb"
CUR = "current_f1_sched_s8"
ARCHS = ("a512", "a512d3", "a768d3")
FLOPS = {"a256": 888_501, "a512": 2_732_214, "a512d3": 3_257_014, "a768d3": 4_198_070}   # CPU 값 (40_H0_prep)

# 기존 (H 이전) 설정 → run 폴더 접두
OLD = {"w=0.4": "runs/sweep/marl_ruleheavy", "f1_sched": "runs/dec2/f1_sched", "f1_t10k": "runs/dec2/f1_t10k",
       "e5_add1": "runs/dec/e5_add1"}
MOCK_ALIAS = {"w04": "w=0.4"}
G4X = {"f1_t10k": "f1_t10k", "w04": "w=0.4", "e5_add1": "e5_add1", "f1_sched": "f1_sched", "ppo_cont10k": "ppo_cont10k", "selfplay10k": "selfplay10k"}

GROUPS = {
    "기준": ["w=0.4", "f1_sched", "f1_t10k", "e5_add1"],
    "H1": [f"h1_{k}_{a}" for a in ARCHS for k in ("w04", "sched", "t10k", "b2s")],
    "H2": ["h2_px0.05", "h2_px0.1", "h2_px0.2", "h2_refresh", "h2_entry", "h2_entry_px0.1"],
    "H3": [f"h3_{r}_{l}" for r in ("hard", "mix3", "mix3x") for l in ("sp", "spx", "spe") if (r, l) != ("hard", "sp")],
}
GROUPS["H4"] = ["h3_mix3_spx", "h4_g2", "h4_g3"]
TEACHERS = ["ppo_cont10k", "selfplay10k", "h3r_mix3", "h3r_mix3x", "h3l_spx", "h3l_spe"] + \
    [f"{t}_{a}" for a in ARCHS for t in ("ppo_cont", "selfplay", "ppo_cont10k", "selfplay10k")]


# ---------------------------------------------------------------- 총 update (의존 그래프)
def deps(c):
    """설정 c → (자기 update, 선행 학습 목록)."""
    if c in ("w=0.4", "w04"):
        return 3000, []
    if c in ("ppo_cont", "marl_selfplay"):
        return 3000, []
    if c in ("ppo_cont10k", "selfplay10k", "h3r_mix3", "h3l_spe"):
        return 10000, []
    if c in ("h3r_mix3x", "h3l_spx"):
        return 10000, ["X0"]
    if c == "X0":
        return 3000, ["f1_t10k"]
    if c in ("f1_sched", "e5_add1"):
        return 3000, ["ppo_cont", "marl_selfplay"]
    if c == "f1_t10k":
        return 3000, ["ppo_cont10k", "selfplay10k"]
    m = re.match(r"abs_deal_(a\w+)$", c)
    if m:
        return 1000, []
    m = re.match(r"(ppo_cont10k|selfplay10k|ppo_cont|selfplay)_(a\w+)$", c)
    if m:
        return (10000 if "10k" in m.group(1) else 3000), [f"abs_deal_{m.group(2)}"]
    m = re.match(r"h1_(w04|sched|t10k|b2s)_(a\w+)$", c)
    if m:
        k, a = m.groups()
        init = [] if k == "b2s" else [f"abs_deal_{a}"]
        t = {"w04": [], "sched": [f"ppo_cont_{a}", f"selfplay_{a}"],
             "t10k": [f"ppo_cont10k_{a}", f"selfplay10k_{a}"], "b2s": [f"ppo_cont10k_{a}", f"selfplay10k_{a}"]}[k]
        return 3000, init + t
    if c.startswith("h2_"):
        d = ["ppo_cont10k", "selfplay10k"]
        if "px" in c:
            d.append("X0")
        if c == "h2_refresh":
            d += ["X0", "x_u1000", "x_u2000"]
        return 3000, d
    if c in ("x_u1000", "x_u2000"):
        return 3000, []
    if c.startswith("xof_"):          # 설정 c 의 학생을 겨냥한 exploiter
        return 3000, [c[4:]]
    if c == "h4_g2":
        return 3000, ["h3r_mix3", "h3_mix3_spx", "xof_h3_mix3_spx"]
    if c == "h4_g3":
        return 3000, ["h3r_mix3", "h4_g2", "xof_h3_mix3_spx", "xof_h4_g2"]
    m = re.match(r"h3_(hard|mix3x|mix3)_(spx|spe|sp)$", c)
    if m:
        r = {"hard": "ppo_cont10k", "mix3": "h3r_mix3", "mix3x": "h3r_mix3x"}[m.group(1)]
        l = {"sp": "selfplay10k", "spx": "h3l_spx", "spe": "h3l_spe"}[m.group(2)]
        return 3000, [r, l]
    return 3000, []


def total_updates(c):
    seen, stack, tot = set(), [c], 0
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        u, d = deps(x)
        tot += u
        stack += d
    return tot


# ---------------------------------------------------------------- 수집
def run_path(c, s):
    if c in OLD:
        return Path(f"{OLD[c]}_s{s}")
    return H / f"{c}_s{s}"


def collect():
    data = defaultdict(dict)
    for c in list(OLD) + [x for g in ("H1", "H2", "H3") for x in GROUPS[g]] + TEACHERS + GROUPS.get("H4", []):
        for s in range(10):
            f = run_path(c, s) / "eval_dec.json"
            if c in ("ppo_cont10k", "selfplay10k"):
                f = Path(f"runs/dec2/{c}_s{s}/eval_dec.json")
            if f.exists():
                j = json.loads(f.read_text())
                data[c][s] = (j["D1"]["mean"], j["D2"]["mean"])
    return data


def mock_points():
    """(config, seed) → dict(points, win, last, groups, values)."""
    out = {}
    for f in MOCK.glob("*_seed0.json"):
        j = json.loads(f.read_text())
        n = j["name"]
        if n == CUR or n.endswith("_bin"):
            key = (n, None)
        else:
            m = re.match(r"(.+)_s(\d+)$", n)
            if not m:
                continue
            key = (MOCK_ALIAS.get(m.group(1), m.group(1)), int(m.group(2)))
        z = np.load(f.with_suffix(".npz"))
        out[key] = dict(points=j["points"], stderr=j["stderr"], win=j["win"], last=j["last"], flops=j["flops"],
                        groups=z["groups"], values=z["values"])
    return out


def paired_vs(mk, a, b):
    """같은 lineup 블록끼리 짝지은 차이 a − b 의 평균과 95% 구간."""
    A, B = mk[a], mk[b]
    ga, ia, ib = np.intersect1d(A["groups"], B["groups"], return_indices=True)
    d = A["values"][ia] - B["values"][ib]
    h = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def exploits():
    """(config, seed) → [dT, ...] (착취 정책별)."""
    out = defaultdict(list)
    for f in list(H.glob("x_*/exploit.json")) + list(Path("runs/dec3").glob("g4x_*/exploit.json")):
        n = f.parent.name
        m = re.match(r"(?:x|g4x)_(.+)_s(\d+)_x(\d+)$", n)
        if not m:
            continue
        c = m.group(1)
        if n.startswith("g4x_"):
            if c not in G4X:
                continue
            c = G4X[c]
        out[(c, int(m.group(2)))].append(json.loads(f.read_text())["dT"])
    return out


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan"), float("nan"), float("nan"))
    h = T975[n] * x.std(ddof=1) / math.sqrt(n)
    return (float(x.mean()), float(x.mean() - h), float(x.mean() + h))


# ---------------------------------------------------------------- 표
def analyze(data, mk, ex, configs, seeds, refs=("f1_t10k",)):
    d = {c: {s: data[c][s] for s in seeds if s in data.get(c, {})} for c in configs}
    d = {c: v for c, v in d.items() if v}
    mean = {c: np.mean(list(v.values()), 0) for c, v in d.items()}
    hm = [m for c, m in mean.items() if c not in OLD and c not in TEACHERS]
    b1 = min([BEST_G[0]] + [m[0] for m in hm])
    b2 = min([BEST_G[1]] + [m[1] for m in hm])
    rows = {}
    for c, dd in d.items():
        ss = sorted(dd)
        RG = {s: max(dd[s][0] - BEST_G[0], dd[s][1] - BEST_G[1]) for s in ss}
        RH = {s: max(dd[s][0] - b1, dd[s][1] - b2) for s in ss}
        r = dict(n=len(ss), seeds=ss, D1=ci([dd[s][0] for s in ss]), D2=ci([dd[s][1] for s in ss]),
                 RG=ci(list(RG.values())), RH=ci(list(RH.values())), updates=total_updates(c), _RG=RG)
        cur = mk.get((CUR, None))
        mvals = {s: mk[(c, s)]["points"] for s in ss if (c, s) in mk}
        if mvals:
            r["mock"] = ci(list(mvals.values()))
            r["mock_n"] = len(mvals)
            r["mock_win"] = float(np.mean([mk[(c, s)]["win"] for s in mvals]))
            r["mock_last"] = float(np.mean([mk[(c, s)]["last"] for s in mvals]))
            if cur:
                r["mock_vs_cur"] = ci([mvals[s] - cur["points"] for s in mvals])
                r["mock_best_seed"] = min(mvals, key=mvals.get)
        dts = {s: float(np.mean(ex[(c, s)])) for s in ss if (c, s) in ex}
        if dts:
            r["dT"] = ci(list(dts.values()))
            r["dT_n"] = len(dts)
            r["_dT"] = dts
        rows[c] = r
    for c, r in rows.items():
        for ref in refs:
            if c != ref and ref in rows:
                com = [s for s in r["seeds"] if s in rows[ref]["seeds"]]
                r[f"dRG_{ref}"] = ci([r["_RG"][s] - rows[ref]["_RG"][s] for s in com])
    return dict(best_H=(b1, b2), rows=rows, seeds=list(seeds))


def f3(t, d=3):
    m, lo, hi = t
    if np.isnan(lo):
        return f"{m:.{d}f}" if not np.isnan(m) else "—"
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{star}"


def table(res, configs, title):
    out = [f"### {title}  (시드 {res['seeds']}, R_H 기준 Ĵ^best = ({res['best_H'][0]:.3f}, {res['best_H'][1]:.3f}))\n",
           "| 설정 | n | 총 update | Ĵ_D1 | Ĵ_D2 | R_G | R_H | ΔR_G vs f1_t10k [95%] | mock_lb | mock − 현재 제출본 [95%] | 승률 | 꼴찌율 | ΔT [95%] |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = res["rows"]
    order = [c for c in configs if c in rows]
    order.sort(key=lambda c: rows[c]["RG"][0])
    for c in order:
        r = rows[c]
        mock = f"{r['mock'][0]:.3f}" if "mock" in r else "—"
        out.append(f"| {c} | {r['n']} | {r['updates']:,} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | {r['RG'][0]:.3f} | {r['RH'][0]:.3f} | "
                   f"{f3(r['dRG_f1_t10k']) if 'dRG_f1_t10k' in r else '—'} | {mock} | "
                   f"{f3(r['mock_vs_cur']) if 'mock_vs_cur' in r else '—'} | "
                   f"{r.get('mock_win', float('nan')):.3f} | {r.get('mock_last', float('nan')):.3f} | "
                   f"{f3(r['dT']) if 'dT' in r else '—'} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- 그림
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED = "#2b2b29", "#8a8a86"


def _plt():
    import analyze_f as F
    return F._style()


def _err(ax, x, t, color, label=None, marker="o"):
    m, lo, hi = t
    yerr = None if np.isnan(lo) else [[m - lo], [hi - m]]
    ax.errorbar([x], [m], yerr=yerr, fmt=marker, color=color, ms=8, capsize=3, lw=2, label=label,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)


def fig_model_size(data, mk, ex, seeds, path):
    plt = _plt()
    rec = [("w=0.4 (teacher 없음)", "w=0.4", "h1_w04_{}"), ("f1_sched 방식 (3k teacher)", "f1_sched", "h1_sched_{}"),
           ("f1_t10k 방식 (10k teacher)", "f1_t10k", "h1_t10k_{}")]
    res = analyze(data, mk, ex, GROUPS["기준"] + GROUPS["H1"], seeds)["rows"]
    xs = {"a256": FLOPS["a256"] / 1e6, **{a: FLOPS[a] / 1e6 for a in ARCHS}}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, ttl in zip(axes, ("RG", "mock", "dT"), ("R_G (작을수록 좋음)", "mock_lb deal당 벌점", "착취 손해 ΔT")):
        for i, (lab, base, pat) in enumerate(rec):
            pts = [("a256", base)] + [(a, pat.format(a)) for a in ARCHS]
            X, Y = [], []
            for j, (a, c) in enumerate(pts):
                if c in res and key in res[c]:
                    t = res[c][key]
                    _err(ax, xs[a] + (i - 1) * 0.05, t, PAL[i], label=lab if j == 0 else None)
                    X.append(xs[a] + (i - 1) * 0.05); Y.append(t[0])
            ax.plot(X, Y, color=PAL[i], lw=1.5, alpha=0.6, zorder=2)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        ax.set_xticks([xs[a] for a in ("a256",) + ARCHS])
        ax.set_xticklabels(["256·2층\n0.89M", "512·2층\n2.73M", "512·3층\n3.26M", "768·3층\n4.20M"], fontsize=8)
        ax.grid(axis="y", color="#e8e8e4", lw=0.8); ax.set_axisbelow(True)
        if key == "mock" and (CUR, None) in mk:
            ax.axhline(mk[(CUR, None)]["points"], color=MUTED, ls="--", lw=1)
            ax.text(4.3, mk[(CUR, None)]["points"], "현재 제출본", color=MUTED, fontsize=8, va="bottom", ha="right")
        if key == "dT":
            ax.axhline(0.1, color=MUTED, ls="--", lw=1)
            ax.text(4.3, 0.1, "기준 0.1", color=MUTED, fontsize=8, va="bottom", ha="right")
    axes[0].set_ylabel(f"시드 {list(seeds)} 평균 ± 95% 구간", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("H1. 모델 크기 (결정당 flops) 별 성능", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=160); plt.close(fig)


def fig_exploit_px(data, mk, ex, seeds, path):
    plt = _plt()
    res = analyze(data, mk, ex, GROUPS["기준"] + GROUPS["H2"], seeds)["rows"]
    fixed = [(0.0, "f1_t10k"), (0.05, "h2_px0.05"), (0.1, "h2_px0.1"), (0.2, "h2_px0.2")]
    others = [(0.1, "h2_refresh", "주기적 갱신 (p_x 0.1)", PAL[1], "s"), (0.1, "h2_entry_px0.1", "entry 0.1 + exploiter 0.1", PAL[2], "D"),
              (0.0, "h2_entry", "entry 0.1 만", PAL[3], "^")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, ttl in zip(axes, ("dT", "RG"), ("착취 손해 ΔT (0.1 이하가 목표)", "R_G (f1_t10k 수준 유지가 목표)")):
        X, Y = [], []
        for j, (px, c) in enumerate(fixed):
            if c in res and key in res[c]:
                _err(ax, px, res[c][key], PAL[0], label="고정 exploiter (p_x)" if j == 1 else None)
                X.append(px); Y.append(res[c][key][0])
        ax.plot(X, Y, color=PAL[0], lw=1.5, alpha=0.6)
        for k, (px, c, lab, col, mkr) in enumerate(others):
            if c in res and key in res[c]:
                _err(ax, px + 0.012 * (k + 1), res[c][key], col, label=lab, marker=mkr)
        ax.set_xticks([0, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0\n(f1_t10k)", "0.05", "0.1", "0.2"])
        ax.set_xlabel("학습 상대 중 exploiter 좌석 비율 p_x", color=INK)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        ax.grid(axis="y", color="#e8e8e4", lw=0.8); ax.set_axisbelow(True)
        if key == "dT":
            ax.axhline(0.1, color=MUTED, ls="--", lw=1)
        if key == "RG" and "f1_t10k" in res:
            ax.axhline(res["f1_t10k"]["RG"][0], color=MUTED, ls="--", lw=1)
    axes[0].set_ylabel(f"시드 {list(seeds)} 평균 ± 95% 구간", color=INK)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("H2. exploiter 를 학습 상대에 넣은 비율 별 착취 손해와 R", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=160); plt.close(fig)


def fig_generations(data, mk, ex, path):
    plt = _plt()
    gens = [("1세대\nh3_mix3_spx", "h3_mix3_spx"), ("2세대\nh4_g2", "h4_g2"), ("3세대\nh4_g3", "h4_g3")]
    sc = analyze(data, mk, ex, GROUPS["기준"] + GROUPS["H4"], SCREEN)["rows"]
    co = analyze(data, mk, ex, GROUPS["기준"] + GROUPS["H4"], CONFIRM)["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, ttl in zip(axes, ("RG", "mock", "dT"), ("R_G", "mock_lb deal당 벌점", "착취 손해 ΔT")):
        for res, col, lab, off in ((sc, PAL[0], "선별 시드 0–2", -0.08), (co, PAL[1], "확인 시드 5–9", 0.08)):
            X, Y = [], []
            for i, (_, c) in enumerate(gens):
                if c in res and key in res[c]:
                    _err(ax, i + off, res[c][key], col, label=lab if not X else None)
                    X.append(i + off); Y.append(res[c][key][0])
            ax.plot(X, Y, color=col, lw=1.5, alpha=0.6)
        ref = co.get("f1_t10k") or sc.get("f1_t10k")
        if ref and key in ref:
            ax.axhline(ref[key][0], color=MUTED, ls="--", lw=1, label="f1_t10k (확인 시드 평균)" if key == "RG" else None)
        if key == "dT":
            ax.axhline(0.1, color=MUTED, ls=":", lw=1, label="ΔT 기준 0.1")
            ax.legend(loc="center right", frameon=False, fontsize=8, handles=[h for h in ax.get_lines() if h.get_label() == "ΔT 기준 0.1"])
        ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in gens], fontsize=9)
        ax.set_title(ttl, color=INK, fontsize=11, loc="left")
        ax.grid(axis="y", color="#e8e8e4", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("평균 ± 95% 구간", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("H4. 반복 리그: 세대별 성능 (rule 전문가 mix3 고정, 리그 teacher = 이전 세대 학생)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=160); plt.close(fig)


def fig_mock_rank(rows, cur, path):
    """rows: [(라벨, (m, lo, hi), 규칙 통과 여부)] — 시드 5–9 설정 평균. cur: 현재 제출본 run 값."""
    plt = _plt()
    rows = sorted(rows, key=lambda r: r[1][0])
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.4))
    for i, (lab, t, ok) in enumerate(rows):
        col = PAL[2] if ok else "#b8b8b4"
        ax.errorbar([t[0]], [i], xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="o", color=col, ms=7, capsize=3, lw=2,
                    markeredgecolor="white", markeredgewidth=1.2)
        ax.text(t[2] + 0.004, i, f"{t[0]:.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(cur, color=PAL[1], ls="--", lw=1.2)
    ax.text(cur + 0.003, len(rows) - 1.5, f"현재 제출본 {cur:.3f}", color=PAL[1], fontsize=8, va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("mock_lb deal당 벌점 (시드 5–9 평균 ± 95% 구간, 낮을수록 좋음)", color=INK)
    ax.grid(axis="x", color="#e8e8e4", lw=0.8); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PAL[2], label="규칙 (1)(2)(3) 모두 통과"),
                       Line2D([], [], marker="o", ls="", color="#b8b8b4", label="하나 이상 불통과")],
              loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, frameon=False, fontsize=8)
    ax.set_title("mock_lb 순위 (허용 집합 7명 리그, seed 0)", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    data, mk, ex = collect(), mock_points(), exploits()
    md = ["# H 실험 표 (자동 생성: my_project/analyze_h.py)\n"]
    if (CUR, None) in mk:
        c = mk[(CUR, None)]
        md.append(f"현재 제출본 (f1_sched_s8) mock_lb = {c['points']:.3f} ± {c['stderr']:.3f}, 승률 {c['win']:.3f}, 꼴찌율 {c['last']:.3f}\n")
    summ = {}
    for g in ("기준", "H1", "H2", "H3", "H4"):
        cfgs = GROUPS["기준"] + (GROUPS.get(g, []) if g != "기준" else [])
        for nm, seeds in (("선별", SCREEN), ("확인", CONFIRM)):
            res = analyze(data, mk, ex, cfgs, seeds)
            if any(c in res["rows"] for c in GROUPS.get(g, [])) and (g != "기준" or True):
                md.append(table(res, cfgs, f"{g} {nm}"))
                summ[f"{g}_{nm}"] = {c: {k: v for k, v in r.items() if not k.startswith("_")} for c, r in res["rows"].items()}
    tres = analyze(data, mk, ex, TEACHERS, SCREEN + CONFIRM)
    md.append(table(tres, TEACHERS, "teacher 자체"))
    summ["teachers"] = {c: {k: v for k, v in r.items() if not k.startswith("_")} for c, r in tres["rows"].items()}
    # 개별 run mock_lb (현재 제출본과 lineup 블록 짝 차이)
    if (CUR, None) in mk:
        md.append("### run 별 mock_lb (현재 제출본과 같은 lineup 블록 짝 차이)\n\n| run | mock_lb | 승률 | 꼴찌율 | − 현재 제출본 [95%] |\n|---|---|---|---|---|")
        for k in sorted(mk, key=lambda k: mk[k]["points"]):
            if k == (CUR, None):
                continue
            v = mk[k]
            md.append(f"| {k[0]}{'' if k[1] is None else f'_s{k[1]}'} | {v['points']:.3f} | {v['win']:.3f} | {v['last']:.3f} | "
                      f"{f3(paired_vs(mk, k, (CUR, None)))} |")
        md.append("")
    Path("results/h_tables.md").write_text("\n".join(md))
    if a.fig:
        for nm, seeds in (("screen", SCREEN), ("confirm", CONFIRM)):
            fig_model_size(data, mk, ex, seeds, f"results/fig_h_model_size_{nm}.png")
            fig_exploit_px(data, mk, ex, seeds, f"results/fig_h_exploit_px_{nm}.png")
        fig_generations(data, mk, ex, "results/fig_h_generations.png")
        con = analyze(data, mk, ex, list(dict.fromkeys(GROUPS["기준"] + GROUPS["H1"] + GROUPS["H2"] + GROUPS["H3"] + GROUPS["H4"])), CONFIRM)["rows"]
        rk = []
        for c, r in con.items():
            if "mock" in r and r.get("mock_n", 0) >= 4:
                ok = ("mock_vs_cur" in r and r["mock_vs_cur"][2] < 0 and "dT" in r and r["dT"][0] <= 0.1
                      and FLOPS.get(next((a for a in ARCHS if c.endswith(a)), "a256")) <= 5e6)
                rk.append((f"{c} (n={r['mock_n']})", r["mock"], ok))
        if (CUR, None) in mk:
            fig_mock_rank(rk, mk[(CUR, None)]["points"], "results/fig_h_mock_rank.png")
    Path("results/h_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
