set -e
cd /home1/zye614/HEART
O=runs/h/smoke; rm -rf $O; mkdir -p $O
# 0) 기본값 불변: 12/11 이전 코드 사본(_orig)과 같은 인자로 4 update → log 숫자 비교
OR=$O/origcode; mkdir -p $OR; cp my_project/*.py $OR/
cp my_project/_orig/train_marl_dec11.py $OR/train_marl.py; cp my_project/_orig/hearts_net_dec11.py $OR/hearts_net.py
cp my_project/_orig/train_ppo_dec11.py $OR/train_ppo.py
INIT=runs/abs_deal_s0/params_final.pkl
T1=runs/dec2/ppo_cont10k_s0/params_final.pkl; T2=runs/dec2/selfplay10k_s0/params_final.pkl
A="--seed 0 --num-envs 64 --rollout-len 128 --updates 4 --save-every 2 --init-actor $INIT --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --teacher-rule $T1 --teacher-league $T2"
python $OR/train_marl.py $A --out $O/reg_old > $O/reg_old.txt 2>&1
python $OR/train_marl.py $A --out $O/reg_old2 > $O/reg_old2.txt 2>&1
python my_project/train_marl.py $A --out $O/reg_new > $O/reg_new.txt 2>&1
python - <<PY
import csv
def L(n): return list(csv.DictReader(open(f"$O/{n}/log.csv")))
a, a2, b = L("reg_old"), L("reg_old2"), L("reg_new")
def diff(x, y): return [(r["update"], k) for r, q in zip(x, y) for k in r if k != "seconds" and r[k] != q[k]]
same_new, same_old = not diff(a, b), not diff(a, a2)
print("REG marl: new==old", same_new, "| old==old2", same_old, "| update1 train_penalty", a[0]["train_penalty"], b[0]["train_penalty"])
assert same_new or (not same_old and a[0]["train_penalty"] == b[0]["train_penalty"])
PY
P="--seed 0 --num-envs 64 --rollout-len 64 --updates 3 --save-every 3 --init $INIT"
python $OR/train_ppo.py $P --out $O/regp_old > /dev/null 2>&1; python $OR/train_ppo.py $P --out $O/regp_old2 > /dev/null 2>&1
python my_project/train_ppo.py $P --out $O/regp_new > /dev/null 2>&1
python - <<PY
import csv
def L(n): return list(csv.DictReader(open(f"$O/{n}/log.csv")))
a, a2, b = L("regp_old"), L("regp_old2"), L("regp_new")
def diff(x, y): return [(r["update"], k) for r, q in zip(x, y) for k in r if k != "seconds" and r[k] != q[k]]
same_new, same_old = not diff(a, b), not diff(a, a2)
print("REG ppo: new==old", same_new, "| old==old2", same_old, "| update1 train_penalty", a[0]["train_penalty"], b[0]["train_penalty"])
assert same_new or (not same_old and a[0]["train_penalty"] == b[0]["train_penalty"])
PY
# 1) 큰 모델: ppo 초기점 → teacher → 학생(OPD) → x-opp/entry/stop-at/resume → eval_dec/exploit_eval/mock_lb
BIG="--hidden 768 --depth 3 --embed 256 --head-hidden 128"
python my_project/train_ppo.py --seed 0 --num-envs 64 --rollout-len 64 --updates 3 --save-every 3 $BIG --out $O/big_ppo 2>&1 | tail -1
python -c "
import pickle,sys; sys.path.insert(0,'my_project'); from hearts_net import arch_of
print('arch', arch_of(pickle.load(open('$O/big_ppo/params_final.pkl','rb'))))"
BI=$O/big_ppo/params_final.pkl
S="python my_project/train_marl.py --seed 0 --num-envs 64 --rollout-len 128 --save-every 2"
$S --updates 4 --init-actor $BI --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --teacher-rule $BI --teacher-league $BI --out $O/big_st 2>&1 | tail -1
$S --updates 4 --init-actor $O/big_st/params_final.pkl --fixed-opp $O/big_st/params_final.pkl --fixed-opp-greedy --p-self 0 --p-pool 1 --p-rule 0 --out $O/big_x 2>&1 | tail -1
X=$O/big_x/params_final.pkl
$S --updates 6 --stop-at 2 --resume --init-actor $BI --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --p-x 0.2 --x-opp $X --out $O/big_px 2>&1 | grep -E "stop-at|x-opp"
$S --updates 6 --stop-at 4 --resume --init-actor $BI --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --p-x 0.2 --x-opp $X $X --out $O/big_px 2>&1 | grep -E "resume|stop-at|x-opp"
$S --updates 6 --resume --init-actor $BI --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --p-x 0.2 --x-opp $X $X $X --entry-opp entries/hyunwoo-jung/entry.bin --p-entry 0.2 --out $O/big_px 2>&1 | grep -E "resume|entry|done"
# 큰 teacher → 256 학생
$S --updates 2 --init-actor $INIT --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --teacher-rule $BI --teacher-league $BI --out $O/big2small 2>&1 | tail -1
python my_project/eval_dec.py $O/big_px 2>&1 | tail -3
python my_project/exploit_eval.py $O/big_x --target $O/big_st/params_final.pkl --M 8 --chunk 32 | grep dT\"
python my_project/mock_lb.py --cand big=$O/big_px/params_final.pkl --cand cur=entries/candidates/f1_sched_s8/calmdown-zye/entry.bin --out $O/mock --lineups 16 --rounds 4 --chunk 16
# 2) 속도 (update/h): 512 env × 128, w=0.4 + OPD (teacher 같은 크기), 30 update
for arch in "256 2 128 64" "512 2 256 128" "512 3 256 128" "768 3 256 128"; do
  set -- $arch; AR="--hidden $1 --depth $2 --embed $3 --head-hidden $4"; n=sp_$1_$2_$3_$4
  python my_project/train_ppo.py --seed 0 --num-envs 512 --rollout-len 64 --updates 30 --save-every 30 $AR --out $O/${n}_ppo > /dev/null 2>&1
  TP=$O/${n}_ppo/params_final.pkl
  python my_project/train_marl.py --seed 0 --num-envs 512 --rollout-len 128 --updates 30 --save-every 30 --init-actor $TP \
     --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --teacher-rule $TP --teacher-league $TP --out $O/${n}_marl > /dev/null 2>&1
  python - <<PY
import csv
for k,f in (("ppo","$O/${n}_ppo/log.csv"),("marl","$O/${n}_marl/log.csv")):
    r=list(csv.DictReader(open(f))); t=float(r[-1]["seconds"])-float(r[9]["seconds"]); print("SPEED $n",k, f"{20/t*3600:.0f} update/h")
PY
done
python my_project/train_marl.py --seed 0 --num-envs 512 --rollout-len 128 --updates 30 --save-every 30 --init-actor $INIT \
     --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --entry-opp entries/hyunwoo-jung/entry.bin --p-entry 0.1 --out $O/sp_entry > /dev/null 2>&1
python - <<PY
import csv
r=list(csv.DictReader(open("$O/sp_entry/log.csv"))); t=float(r[-1]["seconds"])-float(r[9]["seconds"]); print("SPEED entry marl", f"{20/t*3600:.0f} update/h")
PY
touch $O/OK
