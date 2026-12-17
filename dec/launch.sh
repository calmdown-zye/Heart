#!/bin/bash
# 로그인 노드에서: auto_srun.sh 로 GPU N 개 확보 → 각 할당에 worker 를 백그라운드로 붙이고, 끝나면 반납.
# 사용: launch.sh <N> <SLOTS> [IDLE_MIN]
N=${1:-1}; SLOTS=${2:-2}; IDLE=${3:-15}
ROOT=/home1/zye614/HEART; cd $ROOT
out=$(~/bin/auto_srun.sh -n $N ${AUTO_ARGS:-} -J heart-dec 2>&1); echo "$out" | grep -E "확보|불가능|없음 \(" 
for j in $(grep -oP '확보: job \K[0-9]+' <<<"$out"); do
  setsid nohup bash -c "srun --jobid=$j --overlap bash $ROOT/dec/worker.sh $SLOTS $IDLE; scancel $j" \
     > $ROOT/logs/dec/worker_$j.log 2>&1 < /dev/null &
  echo "worker 시작: job $j → logs/dec/worker_$j.log"
done
