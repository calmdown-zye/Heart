"""results/2x 문서에 확인(시드 5–9) 절을 붙이거나 갱신: python dec/confirm_section.py <doc> <설정...>"""
import sys
p, cs = sys.argv[1], sys.argv[2:] + ["e5_add1", "w04_9k", "w=0.4"]
s = open(p).read()
mark = "## 확인 (새 시드 5–9)"
if mark in s:
    s = s[:s.index(mark)]
c = open("results/f_confirm.md").read()
main = c[:c.index("`*`")]
hdr = [l for l in main.split("\n") if l.startswith("| 실험군")][0]
rows = [l for l in main.split("\n") if l.startswith("|") and l.split("|")[2].strip() in cs]
hos = c[c.index("## hold-out"):]
hh = [l for l in hos.split("\n") if l.startswith("| 설정 |")][0]
hrows = [l for l in hos.split("\n") if l.startswith("|") and l.split("|")[1].strip() in cs]
best = [l for l in main.split("\n") if l.startswith("시드 [5")][0]
s += f"""{mark}

{best}

{hdr}
|{'---|' * (hdr.count('|') - 1)}
{chr(10).join(rows)}

hold-out (시드 5–9 평균, h2h = 현재 제출본과 같은 match 에서의 deal당 벌점 차이, 시드 수준 95% 구간):

{hh}
|{'---|' * (hh.count('|') - 1)}
{chr(10).join(hrows)}
"""
open(p, "w").write(s)
