#!/bin/bash
# 12/16 RL 변형 smoke: 4 설정 각 10 update (+ OPD 앙상블 teacher), eval_dec. GPU 작업으로만 실행.
set -e
cd /home1/zye614/HEART
S=runs/h7/smoke; rm -rf $S; mkdir -p $S
python - <<'PY' > $S/cmds.sh
import sys; sys.path.insert(0, "dec")
from make_tasks7 import CFG, OPD, init_of
for c, extra in CFG.items():
    print(f"python my_project/train_marl.py --init-actor {init_of(5)} --seed 5 --num-envs 512 --rollout-len 128 --save-every 500 "
          f"--updates 10 {extra} {OPD} --out runs/h7/smoke/{c} > runs/h7/smoke/{c}.log 2>&1 && "
          f"grep -E 'upd +10\\]' runs/h7/smoke/{c}.log && grep -E 'x-opp|pfsp|opd' runs/h7/smoke/{c}.log | head -3")
PY
bash -e $S/cmds.sh
python my_project/eval_dec.py $S/r1_league
touch $S/OK
echo "[smoke7] OK"
