set -e
cd /home1/zye614/HEART
S="python my_project/train_marl.py --init-actor runs/abs_deal_s0/params_final.pkl --seed 0 --num-envs 64 --rollout-len 128 --updates 4 --save-every 2 --p-self 0.2 --p-pool 0.2 --p-rule 0.6"
T="--teacher-rule runs/sweep/ppo_cont_s0/params_final.pkl --teacher-league runs/sweep/marl_selfplay_s0/params_final.pkl"
O=runs/smoke2; rm -rf $O; mkdir -p $O
run(){ n=$1; shift; echo "=== $n"; $S "$@" --out $O/$n 2>&1 | grep -E "^\s*(u|upd|[0-9]+ )|Error|error|Traceback" | tail -3; test -f $O/$n/params_final.pkl && tail -1 $O/$n/log.csv; }
run base
run opd_half --opd add --opd-coef 1 $T --opd-weight half
run opd_max_fwd --opd add --opd-coef 1 $T --opd-weight maxprob --opd-dir forward
run opd_types --opd add --opd-coef 1 $T --teacher-easy runs/sweep/ppo_cont_s0/params_final.pkl --teacher-medium runs/sweep/ppo_cont_s0/params_final.pkl --teacher-third runs/sweep/marl_ruleheavy_s0/params_final.pkl --opd-coef-final 0.1
run opd_only --opd only --opd-coef 1 $T
run kl_mix --kl-ref mix --kl-coef 0.03 --kl-ref-ckpt runs/sweep/ppo_cont_s0/params_final.pkl --kl-ref-ckpt2 runs/sweep/marl_selfplay_s0/params_final.pkl --kl-coef-pass 0.1
run kl_ema --kl-ref ema --kl-coef 0.03 --kl-ema 0.9
run kl_snap --kl-ref snap --kl-coef 0.03 --kl-snap-every 2
run kl_rew --kl-ref ckpt --kl-coef 0.03 --kl-ref-ckpt runs/sweep/ppo_cont_s0/params_final.pkl --kl-in-reward
run kl_rew_uni --kl-ref uniform --kl-coef 0.03 --kl-in-reward --kl-coef-final 0.003
run bel_in_sg --belief-input stopgrad --belief-coef 0.3
run bel_in_g --belief-input grad --belief-coef 0.3
run bel_pre --belief-pretrain 2 --belief-coef 0.1
run seq --seq
run seq_bel --seq --belief-input stopgrad --belief-coef 0.3
run resume_ema --kl-ref ema --kl-coef 0.03 --resume
run init_state --init-state runs/smoke2/opd_half/state.pkl
echo "=== eval seq / bel_in"
python my_project/eval_dec.py $O/seq $O/bel_in_sg $O/base
echo "=== export flops (seq+belief)"
python my_project/export_entry.py $O/seq_bel/params_final.pkl --handle x --name smoke --description smoke --out $O/export_seq_bel
python my_project/export_entry.py $O/bel_in_g/params_final.pkl --handle x --name smoke --description smoke --out $O/export_bel
