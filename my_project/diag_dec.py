"""설정별 진단 지표 (log.csv 마지막 100 update 평균, 시드 평균) + 보조 실험의 같은 w 기준선 대비 짝지은 Δ."""
import csv, json, math, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "my_project")
from analyze_dec import BASE, ci, fmt

COLS = ["entropy", "clip_frac", "approx_kl", "kl_ref", "kl_t1", "kl_t2", "moon_succ", "moon_att",
        "rule_opp_frac", "silent_frac", "valid_frac", "train_penalty"]

def last(path, n=100):
    rows = list(csv.DictReader(open(path)))[-n:]
    return {c: np.mean([float(r[c]) for r in rows if r.get(c) not in (None, "")]) if c in rows[0] else np.nan for c in COLS}

runs = defaultdict(list)
for label, sw in BASE.items():
    for d in sorted(Path("runs/sweep").glob(f"{sw}_s[0-9]")):
        runs[label].append(d)
for d in sorted(Path("runs/dec").glob("*_s[0-9]")):
    if d.name.startswith("final"):
        continue
    runs[re.match(r"(.+)_s\d+$", d.name).group(1)].append(d)
out = ["| 설정 | n | " + " | ".join(COLS) + " |", "|---|---|" + "---|" * len(COLS)]
for c, ds in runs.items():
    vals = [last(d / "log.csv") for d in ds if (d / "log.csv").exists()]
    m = {k: np.nanmean([v[k] for v in vals]) for k in COLS}
    out.append(f"| {c} | {len(vals)} | " + " | ".join("—" if np.isnan(m[k]) else f"{m[k]:.4f}" for k in COLS) + " |")
text = "\n".join(out)
# 보조: e2c_a0.03_w{0.7,1} vs 같은 w 의 기준선
summ = json.load(open("results/dec_summary.json"))
raw, b1, b2 = summ["all"]["raw"] if "raw" in summ["all"] else summ["raw"], summ["all"]["best_D1"], summ["all"]["best_D2"]
lines = ["\n### 보조: KL→전문가(α=0.03)를 같은 w 기준선과 비교 (시드 0–2 짝)\n",
         "| 비교 | ΔR | ΔĴ_D1 | ΔĴ_D2 |", "|---|---|---|---|"]
for new, ref in (("e2c_a0.03_w0.7", "w=0.7"), ("e2c_a0.03_w1", "w=1"), ("e2c_a0.03", "w=0.4")):
    A, B = raw[new], raw[ref]
    ss = sorted(set(A) & set(B))
    R = lambda v: max(v[0] - b1, v[1] - b2)
    lines.append(f"| {new} − {ref} (n={len(ss)}) | {fmt(ci([R(A[s]) - R(B[s]) for s in ss]))} | "
                 f"{fmt(ci([A[s][0] - B[s][0] for s in ss]))} | {fmt(ci([A[s][1] - B[s][1] for s in ss]))} |")
text += "\n" + "\n".join(lines)
Path("results/dec_diag.md").write_text(text + "\n")
print(text)
