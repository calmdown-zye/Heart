"""12/15 분석: A. ens5_sched 앙상블, B. 앙상블 teacher 증류, 새 held-out (mock_lb seed 3, 4).

실행) HEART 폴더에서  PYTHONPATH=my_project python my_project/analyze_h6.py
출력) results/h6_tables.md, results/h6_summary.json
규칙은 EXPERIMENT_LOG 12/15 "실행 전에 고정한 규칙" 그대로.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from analyze_h import ci
from analyze_h5 import CUR, H, H5, block_diff, exploits, fmt, mock, rg, z_ci

H6 = Path("runs/h6")
CONF = [5, 6, 7, 8, 9]
DIST = {"d_ens5mix3": "h3_mix3_spx", "d_ens5sched": "h5_mix3_spx_sched"}
MEMBER_MOCK0 = {"h3_mix3_spx": 5.698, "h5_mix3_spx_sched": 5.680}   # 규칙에 적은 구성원 설정 평균 (seed 0)
OLD = ["h3_mix3_spx_s7", "ens5_mix3spx", "h5_mix3_spx_sched_s7", "h5_ehh_spx_s8"]
# 12/12·12/14 에 CPU 로 잰 값 (그 뒤 후보는 로그에서 읽음)
CPU_FLOPS = {"h3_mix3_spx_s7": 887655, "ens5_mix3spx": 4345342}


def run_path(name):
    for root in (H6, H5, H):
        if (root / name / "eval_dec.json").exists():
            return root / name
    return None


def dvals(name):
    p = run_path(name)
    if p is None:
        return None
    j = json.loads((p / "eval_dec.json").read_text())
    return j["D1"]["mean"], j["D2"]["mean"]


def exploits_all():
    ex = exploits()
    for f in H6.glob("x_*/exploit.json"):
        m = re.match(r"x_(.+)_x(\d+)$", f.parent.name)
        if m:
            ex[m.group(1)].append(json.loads(f.read_text())["dT"])
    return ex


def cand_checks(tag):
    """후보 파일 로그에서 CPU flops 와 validate 결과."""
    logs = sorted(Path("logs/dec").glob(f"*_cand_{tag}.log"))
    flops, ok = CPU_FLOPS.get(tag), tag in CPU_FLOPS
    if logs:
        t = logs[-1].read_text()
        fl = re.findall(r"\[calmdown-zye\] OK .*flops/decision=\s*([\d,]+)", t)
        if len(fl) >= 2:
            flops = int(fl[1].replace(",", ""))   # 두 번째 = JAX_PLATFORMS=cpu
        ok = "[validate] PASS" in t
    return flops, ok


def main():
    ex = exploits_all()
    Ms = {s: mock(s) for s in range(5)}
    out, S = [], {}
    out.append("# 12/15 분석 표 (자동 생성: my_project/analyze_h6.py)\n")

    # ---------- B. 증류 설정
    out.append("## B. 앙상블 teacher 증류 (시드 5–9, mock seed 0)\n")
    out.append("후보 규칙: H5 (1) mock − 현재 제출본 95% 상한 < 0, (2) ΔT 평균 ≤ 0.1, (3) flops ≤ 5M, 그리고 mock 설정 평균 < 구성원 설정 평균.\n")
    out.append("| 설정 | n | Ĵ_D1 | Ĵ_D2 | R_G | − 구성원 R_G (시드 짝) | mock_lb | − 현재 제출본 | − 구성원 (시드 짝) | ΔT x0 | 후보 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    M0 = Ms[0]
    S["dist"] = {}
    for c, mem in DIST.items():
        ss = [s for s in CONF if dvals(f"{c}_s{s}")]
        if not ss:
            continue
        D = np.array([dvals(f"{c}_s{s}") for s in ss])
        R = np.array([rg(*d) for d in D])
        Rm = np.array([rg(*dvals(f"{mem}_s{s}")) for s in ss])
        mk = [s for s in ss if f"{c}_s{s}" in M0]
        pts = np.array([M0[f"{c}_s{s}"]["points"] for s in mk])
        memp = np.array([M0[f"{mem}_s{s}"]["points"] for s in mk])
        vs_cur = ci(pts - M0[CUR]["points"]) if len(mk) > 1 else (float("nan"),) * 3
        vs_mem = ci(pts - memp) if len(mk) > 1 else (float("nan"),) * 3
        dts = [np.mean(ex[f"{c}_s{s}"]) for s in ss if ex.get(f"{c}_s{s}")]
        dT = ci(np.array(dts)) if len(dts) > 1 else (float("nan"),) * 3
        ok = (len(mk) == 5 and len(dts) == 5 and vs_cur[2] < 0 and dT[0] <= 0.1 and pts.mean() < MEMBER_MOCK0[mem])
        best = min(mk, key=lambda s: M0[f"{c}_s{s}"]["points"]) if mk else None
        S["dist"][c] = dict(n=len(ss), D1=D[:, 0].mean(), D2=D[:, 1].mean(), RG=ci(R), RG_vs_mem=ci(R - Rm),
                            mock=pts.mean() if len(mk) else None, mock_runs={s: M0[f"{c}_s{s}"]["points"] for s in mk},
                            vs_cur=vs_cur, vs_mem=vs_mem, dT=dT, dT_runs=dts, ok=bool(ok), best=best)
        out.append(f"| {c} (← {mem}) | {len(ss)} | {D[:, 0].mean():.3f} | {D[:, 1].mean():.3f} | {R.mean():.3f} | {fmt(ci(R - Rm))} | "
                   f"{pts.mean():.3f} | {fmt(vs_cur)} | {fmt(vs_mem)} | {fmt(dT)} | {'✓ s' + str(best) if ok else ''} |")
    out.append("\nrun 별 mock seed 0: " + "; ".join(f"{c}: " + ", ".join(f"s{s} {v:.3f}" for s, v in d["mock_runs"].items())
                                              for c, d in S["dist"].items()) + "\n")

    # ---------- A. 앙상블
    out.append("## A. 앙상블\n")
    out.append("| 앙상블 | Ĵ_D1 | Ĵ_D2 | R_G | 구성원 평균 R_G | ΔT |")
    out.append("|---|---|---|---|---|---|")
    for e, mem in (("ens5_mix3spx", "h3_mix3_spx"), ("ens5_sched", "h5_mix3_spx_sched")):
        d = dvals(e)
        if d is None:
            continue
        rm = np.mean([rg(*dvals(f"{mem}_s{s}")) for s in CONF])
        out.append(f"| {e} | {d[0]:.3f} | {d[1]:.3f} | {rg(*d):.3f} | {rm:.3f} | {', '.join(f'{v:+.3f}' for v in ex.get(e, []))} |")
        S[e] = dict(D1=d[0], D2=d[1], RG=rg(*d), member_RG=rm, dT=ex.get(e, []))
    out.append("")

    # ---------- 최종 (seed 3·4)
    tags = OLD + ["ens5_sched"] + [f"{c}_s{d['best']}" for c, d in S["dist"].items() if d["ok"]]
    out.append("## 최종 비교 — 새 held-out mock_lb seed 3·4\n")
    out.append("규칙: (a) seed 3·4 블록 짝 − 현재 제출본 95% 상한 < 0, (b) ΔT 3개 평균 ≤ 0.1, (c) CPU flops ≤ 5M + validate. 통과 중 seed 3·4 평균 최저 추천.\n")
    out.append("| 후보 | seed 0 | seed 1·2 | seed 3 | seed 4 | seed 3·4 평균 | − 현재 제출본 (3·4 블록 짝) | (a) | ΔT 3개 | (b) | CPU flops | validate | (c) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    cur = {sd: Ms[sd][CUR]["points"] for sd in range(5) if CUR in Ms[sd]}
    out.append(f"| 현재 제출본 f1_sched_s8 | {cur.get(0, 0):.3f} | {np.mean([cur.get(1), cur.get(2)]):.3f} | "
               f"{cur.get(3, float('nan')):.3f} | {cur.get(4, float('nan')):.3f} | "
               f"{np.mean([cur.get(3, np.nan), cur.get(4, np.nan)]):.3f} | — | | {', '.join(f'{v:+.3f}' for v in ex.get('f1_sched_s8', []))} | | 887,655 | ✓ | |")
    S["final"] = {}
    for t in tags:
        n = f"cand_{t}_bin"
        if not all(n in Ms[sd] for sd in (3, 4)):
            out.append(f"| {t} | (mock seed 3·4 없음) |")
            continue
        p = {sd: Ms[sd][n]["points"] for sd in range(5) if n in Ms[sd]}
        d34 = z_ci(np.concatenate([block_diff(Ms[sd], n, CUR) for sd in (3, 4)]))
        dts = ex.get(t, [])
        fl, val = cand_checks(t)
        a_ok, b_ok = d34[2] < 0, len(dts) >= 3 and np.mean(dts) <= 0.1
        c_ok = fl is not None and fl <= 5e6 and val
        m34 = float(np.mean([p[3], p[4]]))
        S["final"][t] = dict(points=p, mean34=m34, vs_cur34=d34, dT=dts, flops=fl, validate=val, ok=bool(a_ok and b_ok and c_ok))
        s12 = f"{np.mean([p[1], p[2]]):.3f}" if 1 in p and 2 in p else "—"
        out.append(f"| {t} | {p.get(0, float('nan')):.3f} | {s12} | {p[3]:.3f} | {p[4]:.3f} | {m34:.3f} | {fmt(d34)} | {'✓' if a_ok else '✗'} | "
                   f"{', '.join(f'{v:+.3f}' for v in dts)} | {'✓' if b_ok else '✗'} | {fl:,} | {'PASS' if val else '✗'} | {'✓' if c_ok else '✗'} |")
    passed = {t: d for t, d in S["final"].items() if d["ok"]}
    if passed:
        rec = min(passed, key=lambda t: passed[t]["mean34"])
        S["recommend"] = rec
        out.append(f"\n**규칙에 따른 추천: {rec}** (seed 3·4 평균 {passed[rec]['mean34']:.3f})\n")
        singles = {t: d for t, d in passed.items() if d["flops"] < 1e6}
        if singles:
            bs = min(singles, key=lambda t: singles[t]["mean34"])
            S["best_single"] = bs
            out.append(f"최선 단일 정책 (flops < 1M): {bs} (seed 3·4 평균 {singles[bs]['mean34']:.3f})\n")
        out.append("seed 3·4 블록 짝 차이 (행 − 열):\n")
        ts = sorted(passed, key=lambda t: passed[t]["mean34"])
        out.append("| | " + " | ".join(ts) + " |")
        out.append("|---|" + "---|" * len(ts))
        S["pair34"] = {}
        for a in ts:
            row = []
            for b in ts:
                if a == b:
                    row.append("—")
                    continue
                d = z_ci(np.concatenate([block_diff(Ms[sd], f"cand_{a}_bin", f"cand_{b}_bin") for sd in (3, 4)]))
                S["pair34"][f"{a}-{b}"] = d
                row.append(fmt(d))
            out.append(f"| {a} | " + " | ".join(row) + " |")
    else:
        S["recommend"] = "현재 제출본 유지"
        out.append("\n**통과 후보 없음 → 현재 제출본 유지**\n")

    Path("results/h6_tables.md").write_text("\n".join(out) + "\n")
    Path("results/h6_summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("\n".join(out))


if __name__ == "__main__":
    main()
