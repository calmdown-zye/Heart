set -e
cd /home1/zye614/HEART
# DEPS: runs/smoke2/OK runs/h/smoke/OK runs/dec3/g4x_f1_t10k_s7_x0/params_final.pkl
python my_project/train_marl.py --init-actor runs/abs_deal_s0/params_final.pkl --seed 7 --num-envs 512 --rollout-len 128 --save-every 500 --updates 10000 --p-self 1 --p-pool 0 --p-rule 0 --p-x 0.1 --x-opp runs/dec3/g4x_f1_t10k_s7_x0/params_final.pkl --resume --out runs/h/h3l_spx_s7
python my_project/eval_dec.py runs/h/h3l_spx_s7
