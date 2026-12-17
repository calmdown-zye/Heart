set -e
cd /home1/zye614/HEART
O=runs/dec3/smoke_g; rm -rf $O; mkdir -p $O
T=runs/dec2/f1_t10k_s8/params_final.pkl
S="python my_project/train_marl.py --seed 0 --num-envs 64 --rollout-len 128 --updates 4 --save-every 2"
echo "=== base (기본값 불변 확인)"
$S --init-actor runs/abs_deal_s0/params_final.pkl --p-self 0.2 --p-pool 0.2 --p-rule 0.6 --out $O/base 2>&1 | tail -2
echo "=== g4 exploiter"
$S --init-actor $T --fixed-opp $T --fixed-opp-greedy --p-self 0 --p-pool 1 --p-rule 0 --out $O/g4 2>&1 | tail -3
python my_project/exploit_eval.py $O/g4 --target $T --M 8 --chunk 32
echo "=== g4 resume"
python my_project/train_marl.py --seed 0 --num-envs 64 --rollout-len 128 --updates 6 --save-every 2 --init-actor $T --fixed-opp $T --fixed-opp-greedy --p-self 0 --p-pool 1 --p-rule 0 --resume --out $O/g4 2>&1 | tail -2
echo "=== g5"
python my_project/lb_mock.py --out $O/g5 --lineups 8 --rounds 4 --chunk 8
touch $O/OK
