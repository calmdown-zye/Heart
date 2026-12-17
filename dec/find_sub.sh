# 현재 제출본(submissions/calmdown-zye/entry.bin)의 원본 체크포인트 찾기: 후보를 export 해 md5 비교
cd /home1/zye614/HEART; O=runs/dec3/subid; mkdir -p $O
want=$(md5sum submissions/calmdown-zye/entry.bin | cut -d' ' -f1)
for c in runs/sweep_long/marl_ruleheavy_s0/params_final.pkl runs/sweep/marl_ruleheavy_s{0,1,2,3,4}/params_final.pkl \
         runs/sweep_long/marl_s0/params_final.pkl runs/sweep/marl_s{0,1,2}/params_final.pkl; do
  [[ -e $c ]] || continue
  n=$(echo $c | tr '/' '_'); python my_project/export_entry.py $c --handle x --name x --description x --out $O/$n >/dev/null 2>&1
  m=$(md5sum $O/$n/entry.bin | cut -d' ' -f1); echo "$c $m $([[ $m == $want ]] && echo MATCH)" | tee -a $O/result.txt
done
