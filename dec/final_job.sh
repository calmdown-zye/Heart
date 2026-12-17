# 분리 실행 smoke + 남은 GPU 작업: E3 점검, 최종 후보 export, 규격 검사. 끝나면 자기 잡 반납.
set -x
cd /home1/zye614/HEART
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rl-class
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "[final_job] start $(hostname) job=$SLURM_JOB_ID $(date '+%F %T')"
sleep 120   # 분리 확인용: 이 동안 실행한 셸이 끝나도 잡이 살아 있는지 squeue 로 확인
python dec/e3_check.py
S=entries/final_stage; rm -rf $S; mkdir -p $S
python my_project/export_entry.py runs/dec/final_e5_add1_10k_s0/params_final.pkl --handle calmdown-zye \
  --name zye-mopd --description "MARL PPO + multi-teacher on-policy distillation (rule expert + self-play expert), 10k updates" \
  --out $S/calmdown-zye
python my_project/check_entry.py $S/calmdown-zye/entry.bin
cp submissions/validate.py $S/validate.py
python $S/validate.py && echo "[validate] PASS"
# 제출 그래프가 체크포인트와 같은 행동을 하는지: bin 정책으로 D_1 일부 비교
python my_project/h2h_eval.py bin:$S/calmdown-zye/entry.bin runs/dec/final_e5_add1_10k_s0/params_final.pkl rule:hard rule:medium --matches 8 --out $S/h2h_bin_vs_pkl
echo "[final_job] end $(date '+%F %T')"
