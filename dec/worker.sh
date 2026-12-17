#!/bin/bash
# GPU 노드에서 실행: 대기열(dec/queue/pending)의 작업을 SLOTS 개까지 동시에 처리.
# 사용: worker.sh <SLOTS> <IDLE_MIN>
SLOTS=${1:-2}; IDLE_MIN=${2:-15}
ROOT=/home1/zye614/HEART; Q=$ROOT/dec/queue
cd $ROOT
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rl-class
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$ROOT/.jax_cache
echo "[worker] $(hostname) job=$SLURM_JOB_ID slots=$SLOTS $(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
slot() {
  local s=$1 idle=0
  while (( idle < IDLE_MIN * 6 )); do
    local t
    local L left
    L=$(squeue -h -j $SLURM_JOB_ID -o %L 2>/dev/null)   # 남은 시간 [D-]HH:MM:SS 또는 MM:SS
    left=$(awk -v t="$L" 'BEGIN{d=0; if (index(t,"-")) {split(t,a,"-"); d=a[1]; t=a[2]} n=split(t,b,":");
           if (n==3) m=b[1]*60+b[2]; else if (n==2) m=b[1]; else m=100000; print d*1440+m}')
    (( left < 25 )) && { echo "[slot $s] 남은 시간 ${left}분 → 새 작업 안 받음"; break; }
    t=$(flock $Q/.lock bash $ROOT/dec/pick.sh $Q $left)
    if [[ -z $t ]]; then sleep 10; ls $Q/pending/*.sh >/dev/null 2>&1 || idle=$((idle+1)); continue; fi
    idle=0
    local name=${t%.sh}
    echo "[start] $name slot=$s $(hostname) job=$SLURM_JOB_ID $(date '+%F %T')" | tee -a $Q/events.log
    bash $Q/running/$t > $ROOT/logs/dec/$name.log 2>&1
    local rc=$?
    if (( rc == 0 )); then mv $Q/running/$t $Q/done/; st=done; else mv $Q/running/$t $Q/failed/; st="FAILED rc=$rc"; fi
    echo "[end]   $name $st $(date '+%F %T')" | tee -a $Q/events.log
  done
}
for s in $(seq 1 $SLOTS); do slot $s & sleep 3; done
wait
echo "[worker] idle → 종료 $(date '+%F %T')"
