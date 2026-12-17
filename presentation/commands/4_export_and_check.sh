set -e
cd /home1/zye614/HEART
# DEPS: runs/h5/smoke/OK runs/h5/h5_mix3_spx_sched_s7/params_final.pkl
# ③ 후보 파일. 규격 검사까지만, 제출·commit 안 함.
mkdir -p entries/candidates/h5_mix3_spx_sched_s7 && cp entries/candidates/f1_sched_s8/validate.py entries/candidates/h5_mix3_spx_sched_s7/
python my_project/export_entry.py runs/h5/h5_mix3_spx_sched_s7/params_final.pkl --handle calmdown-zye --name zye-mopd-mix3-sched-s7 --description "MARL PPO policy distilled from a rule-bot expert and a self-play expert" --out entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye
python my_project/check_entry.py entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye/entry.bin
JAX_PLATFORMS=cpu python my_project/check_entry.py entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye/entry.bin
cd entries/candidates/h5_mix3_spx_sched_s7 && python validate.py && echo "[validate] PASS" && cd /home1/zye614/HEART
python dec/check_export.py runs/h5/h5_mix3_spx_sched_s7/params_final.pkl entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye/entry.bin
for sd in 0 1 2; do python my_project/mock_lb.py --cand cand_h5_mix3_spx_sched_s7_bin=entries/candidates/h5_mix3_spx_sched_s7/calmdown-zye/entry.bin --out runs/h/mock_lb --seed $sd; done
