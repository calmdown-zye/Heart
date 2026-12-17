cd /home1/zye614/HEART; O=runs/dec3/subid; want=$(md5sum submissions/calmdown-zye/entry.bin | cut -d' ' -f1)
while read c; do
  grep -q "^$c " $O/result.txt 2>/dev/null && continue
  n=$(echo $c | tr '/' '_'); python my_project/export_entry.py $c --handle x --name x --description x --out $O/$n >/dev/null 2>&1 || { echo "$c FAIL" >> $O/result.txt; continue; }
  m=$(md5sum $O/$n/entry.bin | cut -d' ' -f1); rm -rf $O/$n
  echo "$c $m $([[ $m == $want ]] && echo MATCH)" | tee -a $O/result.txt
  [[ $m == $want ]] && break
done < $O/cands.txt
