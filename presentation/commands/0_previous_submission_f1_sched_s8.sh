set -e
cd /home1/zye614/HEART
# DEPS: runs/smoke2/OK runs/sweep/ppo_cont_s8/params_final.pkl runs/sweep/marl_selfplay_s8/params_final.pkl
python my_project/train_marl.py --init-actor runs/abs_deal_s0/params_final.pkl --seed 8 --num-envs 512 --rollout-len 128 --save-every 500 --updates 3000 --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --opd-coef-final 0.1 --teacher-rule runs/sweep/ppo_cont_s8/params_final.pkl --teacher-league runs/sweep/marl_selfplay_s8/params_final.pkl --resume --out runs/dec2/f1_sched_s8
python my_project/eval_dec.py runs/dec2/f1_sched_s8
