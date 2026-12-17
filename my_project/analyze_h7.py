"""12/16 분석: 증류 정책에서 시작하는 self-play RL 변형 (1단계), 세대 2 (2단계), 새 held-out mock_lb seed 5·6 (최종).

실행) HEART 폴더에서  PYTHONPATH=my_project python my_project/analyze_h7.py
출력) results/h7_tables.md, results/h7_summary.json
규칙은 EXPERIMENT_LOG 12/16 "실행 전에 고정한 규칙" 그대로.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import analyze_h6 as A6
from analyze_h import ci
from analyze_h5 import CUR, block_diff, fmt, mock, rg, z_ci

H7 = Path("runs/h7")
CONF = [5, 6, 7, 8, 9]
CFGS = ["r1_w04", "r1_sp", "r1_league", "r1_pfsp"]
START = "d_ens5sched"
OLD = ["ens5_sched", "d_ens5sched_s9", "ens5_mix3spx", "h5_mix3_spx_sched_s7"]
HO = (5, 6)
NAN3 = (float("nan"),) * 3


def run_path(name):
    if (H7 / name / "eval_dec.json").exists():
        return H7 / name
    return A6.run_path(name)


def dvals(name):
    p = run_path(name)
    if p is None:
        return None
    j = json.loads((p / "eval_dec.json").read_text())
    return j["D1"]["mean"], j["D2"]["mean"]


def exploits_all():
    ex = A6.exploits_all()
    for f in H7.glob("x_*/exploit.json"):
        m = re.match(r"x_(.+)_x(\d+)$", f.parent.name)
        if m:
            ex[m.group(1)].append(json.loads(f.read_text())["dT"])
    return ex


def config_row(c, ref, M0, ex):
    """시드 5–9 설정 행. ref = 시드 짝 비교 대상 설정."""
    ss = [s for s in CONF if dvals(f"{c}_s{s}")]
    if not ss:
        return None
    D = np.array([dvals(f"{c}_s{s}") for s in ss])
    R = np.array([rg(*d) for d in D])
    Rr = np.array([rg(*dvals(f"{ref}_s{s}")) for s in ss])
    mk = [s for s in ss if f"{c}_s{s}" in M0 and f"{ref}_s{s}" in M0]
    pts = np.array([M0[f"{c}_s{s}"]["points"] for s in mk])
    refp = np.array([M0[f"{ref}_s{s}"]["points"] for s in mk])
    vs_cur = ci(pts - M0[CUR]["points"]) if len(mk) > 1 else NAN3
    vs_ref = ci(pts - refp) if len(mk) > 1 else NAN3
    dts = [float(np.mean(ex[f"{c}_s{s}"])) for s in ss if ex.get(f"{c}_s{s}")]
    dT = ci(np.array(dts)) if len(dts) > 1 else NAN3
    ok = bool(len(mk) == 5 and len(dts) == 5 and vs_cur[2] < 0 and dT[0] <= 0.1
              and pts.mean() < refp.mean() and vs_ref[0] < 0)
    best = min(mk, key=lambda s: M0[f"{c}_s{s}"]["points"]) if mk else None
    return dict(n=len(ss), n_mock=len(mk), n_dT=len(dts), D1=float(D[:, 0].mean()), D2=float(D[:, 1].mean()),
                RG=ci(R) if len(R) > 1 else (float(R.mean()),) + NAN3[1:], RG_vs_ref=ci(R - Rr) if len(R) > 1 else NAN3,
                mock=float(pts.mean()) if len(mk) else float("nan"), ref_mock=float(refp.mean()) if len(mk) else float("nan"),
                mock_runs={s: M0[f"{c}_s{s}"]["points"] for s in mk}, vs_cur=vs_cur, vs_ref=vs_ref, dT=dT, dT_runs=dts,
                ok=ok, best=best)


def table(rows, ref, out):
    out.append(f"| 설정 | n (mock, ΔT) | Ĵ_D1 | Ĵ_D2 | R_G | − {ref} R_G (시드 짝) | mock_lb | {ref} | − 현재 제출본 | − {ref} (시드 짝) | ΔT x0 | 통과 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c, r in rows.items():
        out.append(f"| {c} | {r['n']} ({r['n_mock']}, {r['n_dT']}) | {r['D1']:.3f} | {r['D2']:.3f} | {r['RG'][0]:.3f} | {fmt(r['RG_vs_ref'])} | "
                   f"{r['mock']:.3f} | {r['ref_mock']:.3f} | {fmt(r['vs_cur'])} | {fmt(r['vs_ref'])} | {fmt(r['dT'])} | "
                   f"{'✓ s' + str(r['best']) if r['ok'] else ''} |")
    out.append("\nrun 별 mock seed 0: " + "; ".join(f"{c}: " + ", ".join(f"s{s} {v:.3f}" for s, v in r["mock_runs"].items())
                                              for c, r in rows.items()) + "\n")


def final_table(tags, HO, Ms, ex, out, label):
    S = {}
    out.append(f"## {label} — held-out mock_lb seed {HO[0]}·{HO[1]}\n")
    out.append(f"규칙: (a) seed {HO[0]}·{HO[1]} 블록 짝 − 현재 제출본 95% 상한 < 0, (b) ΔT 3개 평균 ≤ 0.1, (c) CPU flops ≤ 5M + validate. 통과 중 평균 최저 추천.\n")
    out.append(f"| 후보 | seed 0 | seed 3·4 | seed 5·6 | seed {HO[0]} | seed {HO[1]} | 평균 | − 현재 제출본 (블록 짝) | (a) | ΔT 3개 | (b) | CPU flops | validate | (c) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    nan = float("nan")
    cur = {sd: Ms[sd][CUR]["points"] for sd in Ms if CUR in Ms[sd]}
    pm = lambda p, a, b: f"{np.mean([p[a], p[b]]):.3f}" if a in p and b in p else "—"
    out.append(f"| 현재 제출본 f1_sched_s8 | {cur.get(0, nan):.3f} | {pm(cur, 3, 4)} | {pm(cur, 5, 6)} | {cur.get(HO[0], nan):.3f} | "
               f"{cur.get(HO[1], nan):.3f} | {pm(cur, *HO)} | — | | | | 887,655 | ✓ | |")
    S["final"] = {}
    for t in tags:
        n = f"cand_{t}_bin"
        if not all(n in Ms[sd] for sd in HO):
            out.append(f"| {t} | (mock seed {HO[0]}·{HO[1]} 없음) |")
            continue
        p = {sd: Ms[sd][n]["points"] for sd in Ms if n in Ms[sd]}
        dd = z_ci(np.concatenate([block_diff(Ms[sd], n, CUR) for sd in HO]))
        dts = ex.get(t, [])
        fl, val = A6.cand_checks(t)
        a_ok, b_ok = dd[2] < 0, len(dts) >= 3 and np.mean(dts) <= 0.1
        c_ok = fl is not None and fl <= 5e6 and val
        m = float(np.mean([p[sd] for sd in HO]))
        S["final"][t] = dict(points=p, mean=m, vs_cur=dd, dT=dts, flops=fl, validate=val, ok=bool(a_ok and b_ok and c_ok))
        out.append(f"| {t} | {p.get(0, nan):.3f} | {pm(p, 3, 4)} | {pm(p, 5, 6)} | {p[HO[0]]:.3f} | {p[HO[1]]:.3f} | {m:.3f} | {fmt(dd)} | {'✓' if a_ok else '✗'} | "
                   f"{', '.join(f'{v:+.3f}' for v in dts)} | {'✓' if b_ok else '✗'} | {fl:,} | {'PASS' if val else '✗'} | {'✓' if c_ok else '✗'} |")
    ok = {t: d for t, d in S["final"].items() if d["ok"]}
    if ok:
        rec = min(ok, key=lambda t: ok[t]["mean"])
        S["recommend"] = rec
        out.append(f"\n**규칙에 따른 추천: {rec}** (평균 {ok[rec]['mean']:.3f})\n")
        singles = {t: d for t, d in ok.items() if d["flops"] < 1e6}
        if singles:
            bs = min(singles, key=lambda t: singles[t]["mean"])
            S["best_single"] = bs
            out.append(f"최선 단일 정책 (flops < 1M): {bs} (평균 {singles[bs]['mean']:.3f})\n")
        ts = sorted(ok, key=lambda t: ok[t]["mean"])
        out.append(f"seed {HO[0]}·{HO[1]} 블록 짝 차이 (행 − 열):\n")
        out.append("| | " + " | ".join(ts) + " |")
        out.append("|---|" + "---|" * len(ts))
        S["pair"] = {}
        for a in ts:
            row = []
            for b in ts:
                if a == b:
                    row.append("—")
                    continue
                dd = z_ci(np.concatenate([block_diff(Ms[sd], f"cand_{a}_bin", f"cand_{b}_bin") for sd in HO]))
                S["pair"][f"{a}-{b}"] = dd
                row.append(fmt(dd))
            out.append(f"| {a} | " + " | ".join(row) + " |")
    else:
        S["recommend"] = "현재 제출본 유지"
        out.append("\n**통과 후보 없음 → 현재 제출본 유지**\n")
    return S


def main():
    ex = exploits_all()
    Ms = {s: mock(s) for s in range(9)}
    M0 = Ms[0]
    out, S = ["# 12/16 분석 표 (자동 생성: my_project/analyze_h7.py)\n"], {}

    # ---------- 1단계
    out.append(f"## 1단계: {START} 에서 시작하는 RL 변형 (시드 5–9, mock seed 0)\n")
    out.append("판정: H5 (1)(2)(3) + mock 설정 평균 < 시작점 설정 평균 + 시드 짝 차이 평균 < 0. 통과 중 mock 최저 = 최선 설정.\n")
    rows = {c: r for c in CFGS if (r := config_row(c, START, M0, ex))}
    table(rows, START, out)
    passed = {c: r for c, r in rows.items() if r["ok"]}
    best_cfg = min(passed, key=lambda c: passed[c]["mock"]) if passed else None
    S["stage1"] = rows
    S["best_cfg"] = best_cfg
    out.append(f"**최선 설정: {best_cfg or '없음 (1단계 개선 없음)'}**\n")

    tags = list(OLD)
    if best_cfg:
        tags.append(f"{best_cfg}_s{passed[best_cfg]['best']}")
        # ---------- 2단계
        out.append(f"## 2단계: 세대 2 ({best_cfg})\n")
        e = f"ens5_{best_cfg}"
        d = dvals(e)
        if d:
            rm = np.mean([rg(*dvals(f"{best_cfg}_s{s}")) for s in CONF])
            out.append(f"앙상블 {e}: Ĵ_D1 {d[0]:.3f}, Ĵ_D2 {d[1]:.3f}, R_G {rg(*d):.3f} (구성원 평균 {rm:.3f}), "
                       f"ΔT {', '.join(f'{v:+.3f}' for v in ex.get(e, []))}\n")
            S[e] = dict(D1=d[0], D2=d[1], RG=rg(*d), member_RG=rm, dT=ex.get(e, []))
            tags.append(e)
        r2 = config_row(f"d2_{best_cfg}", best_cfg, M0, ex)
        if r2:
            table({f"d2_{best_cfg}": r2}, best_cfg, out)
            S["stage2_d2"] = r2
            if r2["ok"]:
                tags.append(f"d2_{best_cfg}_s{r2['best']}")

    S["final56"] = final_table(tags, (5, 6), Ms, ex, out, "최종 1 (2단계까지)")

    # ---------- 3단계 + 최종 2
    r3 = config_row("r2_w04", "r1_w04", M0, ex)
    tags2 = ["ens5_sched", "r1_w04_s6", "ens5_r1_w04", "d2_r1_w04_s5"]
    if r3:
        out.append("## 3단계: r2_w04 (r1_w04 에서 시작, teacher = ens5_r1_w04)\n")
        table({"r2_w04": r3}, "r1_w04", out)
        S["stage3"] = r3
        if r3["ok"]:
            tags2.append(f"r2_w04_s{r3['best']}")
    S["final78"] = final_table(tags2, (7, 8), Ms, ex, out, "최종 2 (3단계 포함)")

    Path("results/h7_tables.md").write_text("\n".join(out) + "\n")
    Path("results/h7_summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("\n".join(out))


if __name__ == "__main__":
    main()
