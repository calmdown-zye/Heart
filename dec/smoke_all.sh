set -e
cd /home1/zye614/HEART
S="--num-envs 32 --rollout-len 128 --updates 3 --eval-every 3 --eval-matches 32 --snapshot-every 1 --save-every 2 --seed 0 --init-actor runs/abs_deal_s0/params_final.pkl"
W="--p-self 0.2 --p-pool 0.2 --p-rule 0.6"
R=runs_smoke_dec; rm -rf $R; mkdir -p $R
t0=$(date +%s)
PYTHONPATH=my_project python my_project/_orig/train_marl.py $S --out $R/orig > $R/orig.txt 2>&1
python my_project/train_marl.py $S --out $R/new > $R/new.txt 2>&1
echo "[equiv] orig vs new train_penalty"; cut -d, -f1,3,5 $R/orig/log.csv; cut -d, -f1,3,5 $R/new/log.csv
echo "[time] default 3 updates $(( $(date +%s) - t0 ))s"
run() { n=$1; shift; t=$(date +%s); python my_project/train_marl.py $S $W "$@" --out $R/$n > $R/$n.txt 2>&1 && echo "[ok] $n $(( $(date +%s)-t ))s" || { echo "[FAIL] $n"; tail -30 $R/$n.txt; }; }
run e1a --opp-sampler pfsp --pfsp-self 0
run e1b --opp-sampler pfsp --pfsp-self 0.2
run e2u --kl-ref uniform --kl-coef 0.03
run e2c --kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt runs/sweep/ppo_cont_s0/params_final.pkl
run e5o --opd only --teacher-rule runs/sweep/ppo_cont_s0/params_final.pkl --teacher-league runs/sweep/marl_selfplay_s0/params_final.pkl
run e5a --opd add --opd-coef 0.1 --teacher-rule runs/sweep/ppo_cont_s0/params_final.pkl --teacher-league runs/sweep/marl_selfplay_s0/params_final.pkl
run e3g --adv group --group-size 4 --group-std
run e3d --adv group --group-size 8
run e4d --clip-high 0.28
run e4c --pg-loss cispo
# resume: e4c 를 5 update 로 이어서
python my_project/train_marl.py $S $W --pg-loss cispo --updates 5 --resume --out $R/e4c > $R/e4c_resume.txt 2>&1 && grep -E "resume|done" $R/e4c_resume.txt
for n in e1a e2u e2c e5o e3g e4c; do echo "== $n"; tail -2 $R/$n/log.csv; done
head -3 $R/e1a/pfsp.csv | cut -c1-300
python dec/smoke_group.py
# 평가 시간 측정 (실제 크기)
t=$(date +%s); python my_project/eval_dec.py $R/new --cache-name eval_smoke.json; echo "[time] eval_dec 1 target $(( $(date +%s)-t ))s"
