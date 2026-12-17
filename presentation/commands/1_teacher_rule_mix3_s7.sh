set -e
cd /home1/zye614/HEART
# DEPS: runs/h/smoke/OK
python my_project/train_ppo.py --seed 7 --num-envs 512 --rollout-len 128 --updates 10000 --save-every 500 --init runs/abs_deal_s0/params_final.pkl --opponents easy,medium,hard --resume --out runs/h/h3r_mix3_s7
python my_project/eval_dec.py runs/h/h3r_mix3_s7
