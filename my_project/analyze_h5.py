"""12/14 후속 실험 분석: ① held-out mock_lb (seed 1, 2), ② 앙상블, ③ rule 전문가 hard 비중·λ 스케줄.

실행) HEART 폴더에서  python my_project/analyze_h5.py [--fig]
출력) results/h5_tables.md, results/h5_summary.json, (--fig) results/fig_h5_*.png
규칙은 EXPERIMENT_LOG 12/14 "실행 전에 고정한 규칙" 그대로.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_h import BEST_G, CONFIRM, SCREEN, ci

H, H5 = Path("runs/h"), Path("runs/h5")
MOCK = H / "mock_lb"
CUR = "current_f1_sched_s8"
R_CONFIGS = ["h5_mhh_spx", "h5_ehh_spx", "h5_mix3ft_spx", "h5_mix3_spx_sched"]
REF = "h3_mix3_spx"
RULE_EXPERTS = ["h3r_mix3", "h5r_mhh", "h5r_ehh", "h5r_mix3ft"]
UPD = {"h3_mix3_spx": 49000, "h4_g2": 55000, "h5_mhh_spx": 49000, "h5_ehh_spx": 49000,
       "h5_mix3ft_spx": 51000, "h5_mix3_spx_sched": 49000,
       "ens5_mix3spx": 5 * 49000}   # 앙상블: 구성원 5개가 시드마다 자기 teacher·exploiter 사슬(49k)을 가짐


def run_dir(c, s):
    return (H5 if c.startswith("h5") else H) / f"{c}_s{s}"


def collect(configs):
    d = defaultdict(dict)
    for c in configs:
        for s in range(10):
            f = run_dir(c, s) / "eval_dec.json"
            if f.exists():
                j = json.loads(f.read_text())
                d[c][s] = (j["D1"]["mean"], j["D2"]["mean"])
    return d


def mock(seed):
    """이름 → dict(points, win, last, flops, groups, values) (mock_lb seed 별)."""
    out = {}
    for f in MOCK.glob(f"*_seed{seed}.json"):
        j = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        out[j["name"]] = dict(points=j["points"], win=j["win"], last=j["last"], flops=j["flops"],
                              groups=z["groups"], values=z["values"])
    return out


def block_diff(M, a, b):
    A, B = M[a], M[b]
    _, ia, ib = np.intersect1d(A["groups"], B["groups"], return_indices=True)
    return A["values"][ia] - B["values"][ib]


def z_ci(d):
    d = np.asarray(d, float)
    h = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def exploits():
    """대상 이름 → [dT...]. 대상 이름 = '<설정>_s<시드>' 또는 'ens5_mix3spx'."""
    out = defaultdict(list)
    for f in list(H5.glob("x_*/exploit.json")) + list(H.glob("x_*/exploit.json")) + list(Path("runs/dec3").glob("g4x_*/exploit.json")):
        m = re.match(r"(?:x|g4x)_(.+)_x(\d+)$", f.parent.name)
        if m:
            out[m.group(1)].append(json.loads(f.read_text())["dT"])
    return out


def rg(d1, d2):
    return max(d1 - BEST_G[0], d2 - BEST_G[1])


def fmt(t, star=True):
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return "—"
    if isinstance(t, (int, float)):
        return f"{t:+.3f}"
    m, lo, hi = t
    if lo != lo:
        return f"{m:+.3f}"
    s = "*" if star and (lo > 0 or hi < 0) else ""
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{s}"


def config_rows(configs, seeds, data, M0, ex):
    rows = {}
    for c in configs:
        ss = [s for s in seeds if s in data.get(c, {})]
        if not ss:
            continue
        D = np.array([data[c][s] for s in ss])
        R = np.array([rg(*data[c][s]) for s in ss])
        r = dict(n=len(ss), seeds=ss, D1=ci(D[:, 0]), D2=ci(D[:, 1]), RG=ci(R), updates=UPD.get(c))
        mk = [s for s in ss if f"{c}_s{s}" in M0]
        if mk:
            pts = np.array([M0[f"{c}_s{s}"]["points"] for s in mk])
            r.update(mock=ci(pts), mock_n=len(mk), mock_runs={s: M0[f"{c}_s{s}"]["points"] for s in mk},
                     win=float(np.mean([M0[f"{c}_s{s}"]["win"] for s in mk])),
                     last=float(np.mean([M0[f"{c}_s{s}"]["last"] for s in mk])))
            if CUR in M0:
                r["mock_vs_cur"] = ci(pts - M0[CUR]["points"])
            ref = [s for s in mk if f"{REF}_s{s}" in M0]
            if ref and c != REF:
                r["mock_vs_ref"] = ci(np.array([M0[f"{c}_s{s}"]["points"] - M0[f"{REF}_s{s}"]["points"] for s in ref]))
                r["RG_vs_ref"] = ci(np.array([rg(*data[c][s]) - rg(*data[REF][s]) for s in ref if s in data.get(REF, {})]))
        dts = [np.mean(ex[f"{c}_s{s}"]) for s in ss if f"{c}_s{s}" in ex]
        if dts:
            r.update(dT=ci(dts), dT_n=len(dts), dT_runs={s: [round(v, 3) for v in ex[f"{c}_s{s}"]] for s in ss if f"{c}_s{s}" in ex})
        rows[c] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="store_true")
    a = ap.parse_args()
    data = collect([REF, "h4_g2"] + R_CONFIGS + RULE_EXPERTS)
    Ms = {sd: mock(sd) for sd in (0, 1, 2)}
    ex = exploits()
    S = {}
    L = ["# 12/14 후속 실험 표 (자동 생성: my_project/analyze_h5.py)", ""]

    # ③ 선별
    scr = config_rows([REF] + R_CONFIGS, SCREEN, data, Ms[0], ex)
    S["R_선별"] = scr
    L += ["## ③ 선별 (시드 0–2) — 승격 규칙: ΔT ≤ 0.1 이고 mock_lb(seed 0) 가 h3_mix3_spx 보다 낮음 (시드별 짝 차이 평균 < 0)", "",
          "| 설정 | n | 총 update | Ĵ_D1 | Ĵ_D2 | R_G | ΔR_G vs h3_mix3_spx | mock_lb | − h3_mix3_spx | − 현재 제출본 | ΔT (시드별) | 승격 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    promote = []
    for c, r in sorted(scr.items(), key=lambda x: x[1].get("mock", (9,))[0]):
        ok = c != REF and "dT" in r and r["dT"][0] <= 0.1 and "mock_vs_ref" in r and r["mock_vs_ref"][0] < 0
        if ok:
            promote.append((r["mock"][0], c))
        dts = ", ".join(f"{np.mean(v):+.2f}" for v in r.get("dT_runs", {}).values())
        L.append(f"| {c} | {r['n']} | {r.get('updates') or '—':,} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | {r['RG'][0]:.3f} | "
                 f"{fmt(r.get('RG_vs_ref'))} | {r.get('mock', (float('nan'),))[0]:.3f} | {fmt(r.get('mock_vs_ref'))} | "
                 f"{fmt(r.get('mock_vs_cur'))} | {fmt(r.get('dT'))} ({dts}) | {'✓' if ok else ''} |")
    S["R_승격"] = [c for _, c in sorted(promote)[:2]]
    L += ["", f"승격: {S['R_승격'] or '없음'}", ""]

    # rule 전문가 자체
    L += ["### rule 전문가 자체 (시드 0–2)", "", "| rule 전문가 | n | Ĵ_D1 | Ĵ_D2 | ΔT |", "|---|---|---|---|---|"]
    for t in RULE_EXPERTS:
        ss = [s for s in SCREEN if s in data.get(t, {})]
        if ss:
            D = np.array([data[t][s] for s in ss])
            dts = [np.mean(ex[f"{t}_s{s}"]) for s in ss if f"{t}_s{s}" in ex]
            L.append(f"| {t} | {len(ss)} | {D[:, 0].mean():.3f} | {D[:, 1].mean():.3f} | {fmt(ci(dts)) if dts else '—'} |")
    L.append("")

    # ③ 확인
    con = config_rows([REF, "h4_g2"] + R_CONFIGS, CONFIRM, data, Ms[0], ex)
    con = {c: r for c, r in con.items() if c in (REF, "h4_g2") or c in S["R_승격"]}
    S["R_확인"] = con
    if any(c in con for c in S["R_승격"]):
        L += ["## ③ 확인 (시드 5–9)", "", "| 설정 | n | Ĵ_D1 | Ĵ_D2 | R_G | mock_lb | − 현재 제출본 | − h3_mix3_spx | ΔT |", "|---|---|---|---|---|---|---|---|---|"]
        for c, r in con.items():
            L.append(f"| {c} | {r['n']} | {r['D1'][0]:.3f} | {r['D2'][0]:.3f} | {r['RG'][0]:.3f} | {r.get('mock', (float('nan'),))[0]:.3f} | "
                     f"{fmt(r.get('mock_vs_cur'))} | {fmt(r.get('mock_vs_ref'))} | {fmt(r.get('dT'))} |")
        L.append("")

    # ① held-out: run 단위 후보
    cands = {"현재 제출본 f1_sched_s8": CUR, "후보 h3_mix3_spx_s7 (bin)": "cand_h3_mix3_spx_s7_bin",
             "앙상블 ens5_mix3spx (bin)": "cand_ens5_mix3spx_bin", "앙상블 ens5_mix3spx (pkl)": "ens5_mix3spx"}
    for c in S["R_승격"]:
        for n in Ms[1]:
            if n.startswith(f"cand_{c}_s"):
                cands[f"③ 후보 {n}"] = n
    S["held"] = {}
    L += ["## ① held-out mock_lb (seed 1, 2 = 선택에 쓰지 않은 lineup)", "",
          "| 대상 | seed 0 | seed 1 | seed 2 | seed 1·2 평균 | seed 1·2 − 현재 제출본 (블록 짝) [95%] | 승률 (1·2) | 꼴찌율 (1·2) | flops |",
          "|---|---|---|---|---|---|---|---|---|"]
    for lab, n in cands.items():
        pts = {sd: Ms[sd][n]["points"] for sd in (0, 1, 2) if n in Ms[sd]}
        if not pts:
            continue
        hs = [sd for sd in (1, 2) if sd in pts]
        r = dict(points=pts, mean12=float(np.mean([pts[sd] for sd in hs])) if hs else None)
        if n != CUR and all(CUR in Ms[sd] for sd in hs) and hs:
            r["vs_cur12"] = z_ci(np.concatenate([block_diff(Ms[sd], n, CUR) for sd in hs]))
        if 0 in pts and n != CUR and CUR in Ms[0]:
            r["vs_cur0"] = z_ci(block_diff(Ms[0], n, CUR))
        r["win12"] = float(np.mean([Ms[sd][n]["win"] for sd in hs])) if hs else None
        r["last12"] = float(np.mean([Ms[sd][n]["last"] for sd in hs])) if hs else None
        r["flops"] = next(iter(Ms[sd][n]["flops"] for sd in pts))
        S["held"][lab] = r
        g = lambda sd: f"{pts[sd]:.3f}" if sd in pts else "—"
        L.append(f"| {lab} | {g(0)} | {g(1)} | {g(2)} | {r['mean12']:.3f} | {fmt(r.get('vs_cur12'))} | "
                 f"{r['win12']:.3f} | {r['last12']:.3f} | {r['flops']:,.0f} |" if hs else f"| {lab} | {g(0)} | — | — | — | — | — | — | — |")
    L.append("")

    # ① held-out: 설정 단위 (선택 편향 크기)
    L += ["### 설정 평균 (시드 5–9 run 의 mock_lb, 시드 단위 t 구간)", "",
          "| 설정 | seed 0 평균 | − 현재 제출본 | seed 1·2 평균 | − 현재 제출본 |", "|---|---|---|---|---|"]
    S["held_config"] = {}
    for c in [REF, "h4_g2"] + S["R_승격"]:
        row = {}
        for tag, sds in (("0", (0,)), ("12", (1, 2))):
            vals = []
            for s in CONFIRM:
                if all(f"{c}_s{s}" in Ms[sd] and CUR in Ms[sd] for sd in sds):
                    vals.append((np.mean([Ms[sd][f"{c}_s{s}"]["points"] for sd in sds]),
                                 np.mean([Ms[sd][f"{c}_s{s}"]["points"] - Ms[sd][CUR]["points"] for sd in sds])))
            if len(vals) >= 2:
                v = np.array(vals)
                row[tag] = (float(v[:, 0].mean()), ci(v[:, 1]), len(vals))
        if row:
            S["held_config"][c] = row
            f0 = row.get("0"); f12 = row.get("12")
            L.append(f"| {c} | {f0[0]:.3f} (n={f0[2]}) | {fmt(f0[1])} | " + (f"{f12[0]:.3f} (n={f12[2]}) | {fmt(f12[1])} |" if f12 else "— | — |")
                     if f0 else f"| {c} | — | — | — | — |")
    L.append("")

    # ΔT (후보 run)
    L += ["## 착취 손해 ΔT (후보 run, exploiter 3개)", "", "| 대상 | ΔT 각각 | 평균 [95%] |", "|---|---|---|"]
    S["dT_cand"] = {}
    for lab, k in (("현재 제출본 f1_sched_s8", "f1_sched_s8"), ("후보 h3_mix3_spx_s7", "h3_mix3_spx_s7"),
                   ("앙상블 ens5_mix3spx", "ens5_mix3spx")) + tuple((f"③ {c}", c) for c in [n[5:-4] for n in Ms[1] if n.startswith("cand_h5")]):
        if k in ex:
            S["dT_cand"][lab] = ex[k]
            L.append(f"| {lab} | {', '.join(f'{v:+.3f}' for v in ex[k])} | {fmt(ci(ex[k]))} |")
    L.append("")

    # 앙상블 D1/D2
    ef = H5 / "ens5_mix3spx" / "eval_dec.json"
    if ef.exists():
        j = json.loads(ef.read_text())
        d1, d2 = j["D1"]["mean"], j["D2"]["mean"]
        S["ens_D"] = (d1, d2, rg(d1, d2))
        s7 = data[REF].get(7)
        L += [f"앙상블 Ĵ_D1 {d1:.3f}, Ĵ_D2 {d2:.3f}, R_G {rg(d1, d2):.3f}"
              + (f" (구성원 평균 R_G {np.mean([rg(*data[REF][s]) for s in CONFIRM if s in data[REF]]):.3f}, s7 {rg(*s7):.3f})" if s7 else ""), ""]

    Path("results/h5_tables.md").write_text("\n".join(L) + "\n")
    json.dump(S, open("results/h5_summary.json", "w"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(L))


if __name__ == "__main__":
    main()
