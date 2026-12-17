#!/bin/bash
# 모드 2 로 1개 확보 → 스크립트를 터미널과 분리해 실행 → 끝나면 scancel. 사용: launch_once.sh <script> <logname>
SCRIPT=$1; LOG=/home1/zye614/HEART/logs/dec/$2.log
out=$(~/bin/auto_srun.sh -n 1 --short -J heart-dec 2>&1); j=$(grep -oP '확보: job \K[0-9]+' <<<"$out")
[[ -z $j ]] && { echo "확보 실패"; echo "$out" | tail -2; exit 1; }
setsid nohup bash -c "srun --jobid=$j --overlap bash $SCRIPT > $LOG 2>&1; scancel $j" > /dev/null 2>&1 < /dev/null &
echo "job $j → $LOG"
