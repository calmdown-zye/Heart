#!/bin/bash
# 12/14 앙상블 경로 smoke. GPU 작업으로만 실행.
set -e
cd /home1/zye614/HEART
S=runs/h5/smoke; rm -rf $S; mkdir -p $S
M="runs/h/h3_mix3_spx_s5/params_final.pkl runs/h/h3_mix3_spx_s6/params_final.pkl runs/h/h3_mix3_spx_s7/params_final.pkl runs/h/h3_mix3_spx_s8/params_final.pkl runs/h/h3_mix3_spx_s9/params_final.pkl"
python my_project/make_ensemble.py --out $S/ens1 runs/h/h3_mix3_spx_s7/params_final.pkl
python my_project/make_ensemble.py --out $S/ens5 $M
# (1) 회귀 + 앙상블 경로: 같은 GPU 에서 12/12 export entry.bin(우리 코드 안 거침) = 새 코드 s7 pkl = K=1 앙상블 이어야 함
#     (12/12 값 5.674763 은 RTX3090, A10 에서는 bin 자체가 5.675108 → GPU 종류 차이, 12/14 regress 확인)
python my_project/mock_lb.py --cand bin=entries/candidates/h3_mix3_spx_s7/calmdown-zye/entry.bin --cand s7=runs/h/h3_mix3_spx_s7/params_final.pkl --cand ens1=$S/ens1/params_final.pkl --out $S/mock
python - <<'PY'
import json
r = {n: json.load(open(f"runs/h5/smoke/mock/{n}_seed0.json"))["points"] for n in ("bin", "s7", "ens1")}
print("[smoke]", r)
assert abs(r["s7"] - r["bin"]) < 1e-6, "회귀: 새 코드 pkl 경로가 export bin 과 다름"
assert abs(r["ens1"] - r["s7"]) < 1e-6, "앙상블(K=1) 경로가 단일 정책과 다름"
PY
# (2) 5개 앙상블 export → flops·크기·load_submission
python my_project/export_entry.py $S/ens5/params_final.pkl --handle calmdown-zye --name smoke --description smoke --out $S/ens5_export/calmdown-zye
python my_project/check_entry.py $S/ens5_export/calmdown-zye/entry.bin
# (3) 앙상블을 고정 상대로 exploiter 20 update + exploit_eval
python my_project/train_marl.py --init-actor runs/h/h3_mix3_spx_s7/params_final.pkl --fixed-opp $S/ens5/params_final.pkl --fixed-opp-greedy \
  --p-self 0 --p-pool 1 --p-rule 0 --seed 0 --num-envs 512 --rollout-len 128 --save-every 500 --updates 20 --out $S/x
python my_project/exploit_eval.py $S/x --target $S/ens5/params_final.pkl --M 32
touch $S/OK
echo "[smoke_ens] OK"
