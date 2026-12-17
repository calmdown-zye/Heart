#!/bin/bash
# 12/15 앙상블 teacher 증류 smoke. GPU 작업으로만 실행.
set -e
cd /home1/zye614/HEART
S=runs/h6/smoke; rm -rf $S; mkdir -p $S
T=runs/h/h3_mix3_spx_s7/params_final.pkl
python my_project/make_ensemble.py --out $S/ens1 $T
C="--p-self 0.2 --p-pool 0.2 --p-rule 0.6 --seed 0 --num-envs 512 --rollout-len 128 --save-every 500 --opd only --opd-coef 1"
# (1) K=1 앙상블 teacher = 단일 teacher (같은 시드, kl_T1 줄이 같아야 함)
python my_project/train_marl.py --init-actor runs/h/h3_mix3_spx_s5/params_final.pkl $C --updates 10 --teacher-rule $T --teacher-league $T --out $S/a > $S/a.log
python my_project/train_marl.py --init-actor runs/h/h3_mix3_spx_s5/params_final.pkl $C --updates 10 --teacher-rule $S/ens1/params_final.pkl --teacher-league $S/ens1/params_final.pkl --out $S/b > $S/b.log
grep -o "kl_T1=[0-9.]*" $S/a.log > $S/a.kl; grep -o "kl_T1=[0-9.]*" $S/b.log > $S/b.kl
cat $S/a.kl $S/b.kl
diff $S/a.kl $S/b.kl
# (2) K=5 앙상블 teacher 로 30 update, kl_T1 유한하고 감소
python my_project/train_marl.py --init-actor runs/h/h3_mix3_spx_s5/params_final.pkl $C --updates 30 --teacher-rule runs/h5/ens5_mix3spx/params_final.pkl --teacher-league runs/h5/ens5_mix3spx/params_final.pkl --out $S/c > $S/c.log
python - <<'PY'
import re
k = [float(x) for x in re.findall(r"kl_T1=([0-9.]+)", open("runs/h6/smoke/c.log").read())]
print("[smoke] kl_T1", k)
assert all(x == x for x in k) and k[-1] < k[0], "증류 KL 이 줄지 않음"
PY
python my_project/eval_dec.py $S/c
touch $S/OK
echo "[smoke_distill] OK"
