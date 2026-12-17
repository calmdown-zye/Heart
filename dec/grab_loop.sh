#!/bin/bash
# 확보한 GPU 가 TARGET 개가 될 때까지 5분마다 1개씩 확보 시도 (대기열이 비면 종료)
TARGET=${1:-9}; ROOT=/home1/zye614/HEART
while true; do
  # 잡이 끝나(TIMEOUT 등) 주인이 없어진 running 작업 → pending 으로 되돌림
  for f in $ROOT/dec/queue/running/*.sh; do
    [[ -e $f ]] || continue
    n=$(basename $f .sh)
    j=$(grep -P "^\[start\] $n " $ROOT/dec/queue/events.log | tail -1 | grep -oP 'job=\K[0-9]+')
    (( $(date +%s) - $(stat -c %Z $f) > 90 )) || continue   # 방금 옮겨진 작업은 건너뜀 ([start] 기록 전)
    if [[ -n $j ]] && ! squeue -h -j $j -t R 2>/dev/null | grep -q .; then
      mv $f $ROOT/dec/queue/pending/ && echo "[recover] $(date '+%F %T') $n (job $j 종료) → pending" | tee -a $ROOT/dec/queue/events.log
    fi
  done
  n_pend=$(ls $ROOT/dec/queue/pending/*.sh 2>/dev/null | wc -l)
  n_runq=$(ls $ROOT/dec/queue/running/*.sh 2>/dev/null | wc -l)
  (( n_pend == 0 && n_runq == 0 )) && { echo "[grab] 대기열 비어 종료 $(date '+%F %T')"; exit 0; }
  (( n_pend == 0 )) && { sleep 120; continue; }   # 진행 중 작업만 있으면 확보는 안 하고 고아 작업 감시만
  n_run=$(squeue -u $USER -h -n heart-dec -t R | wc -l)
  if (( n_run < TARGET )); then
    AUTO_ARGS="--short" $ROOT/dec/launch.sh 1 ${SLOTS:-2} 30
  fi
  sleep 120
done
