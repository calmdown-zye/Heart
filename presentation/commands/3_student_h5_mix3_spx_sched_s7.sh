set -e
cd /home1/zye614/HEART
# DEPS: runs/smoke2/OK runs/h/smoke/OK runs/h5/smoke/OK runs/h/h3r_mix3_s7/params_final.pkl runs/h/h3l_spx_s7/params_final.pkl
python my_project/train_marl.py --init-actor runs/abs_deal_s0/params_final.pkl --seed 7 --num-envs 512 --rollout-len 128 --save-every 500 --updates 3000 --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --opd add --opd-coef 1 --opd-coef-final 0.1 --teacher-rule runs/h/h3r_mix3_s7/params_final.pkl --teacher-league runs/h/h3l_spx_s7/params_final.pkl --resume --out runs/h5/h5_mix3_spx_sched_s7
python my_project/eval_dec.py runs/h5/h5_mix3_spx_sched_s7 && python my_project/mock_lb.py --cand h5_mix3_spx_sched_s7=runs/h5/h5_mix3_spx_sched_s7/params_final.pkl --out runs/h/mock_lb
