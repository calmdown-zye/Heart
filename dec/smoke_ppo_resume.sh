set -e
cd /home1/zye614/HEART
O=runs/dec3/smoke_ppo; rm -rf $O
python my_project/train_ppo.py --init runs/abs_deal_s0/params_final.pkl --seed 0 --num-envs 64 --rollout-len 32 --updates 4 --save-every 2 --eval-every 2 --eval-matches 16 --out $O 2>&1 | tail -2
rm -f $O/ppo_state.pkl
python my_project/train_ppo.py --init runs/abs_deal_s0/params_final.pkl --seed 0 --num-envs 64 --rollout-len 32 --updates 6 --save-every 2 --eval-every 2 --eval-matches 16 --resume --out $O 2>&1 | grep -E "resume|done|upd"
python my_project/train_ppo.py --init runs/abs_deal_s0/params_final.pkl --seed 0 --num-envs 64 --rollout-len 32 --updates 8 --save-every 2 --eval-every 2 --eval-matches 16 --resume --out $O 2>&1 | grep -E "resume|done|upd"
cat $O/log.csv | cut -d, -f1 | tr '\n' ' '
touch $O/OK
