# 대기열에서 (1) # DEPS: 파일이 모두 있고 (2) 예상 시간이 잡의 남은 시간 안에 드는 첫 작업을 running 으로 옮기고 이름 출력.
# 사용: pick.sh <Q> [남은 분]   (flock 안에서 호출)
# 예상 시간(분) = --updates N 의 N/3000×60 + 10 (평가). 이미 state.pkl 이 있으면 남은 update 만큼. 학습 없는 작업 = 15.
Q=$1; LEFT=${2:-100000}; cd /home1/zye614/HEART
for f in $(ls $Q/pending/*.sh 2>/dev/null | sort); do
  ok=1
  for d in $(grep -m1 '^# DEPS:' $f | cut -d: -f2-); do [[ -e $d ]] || { ok=0; break; }; done
  (( ok )) || continue
  upd=$(grep -oP -- '--updates \K[0-9]+' $f | head -1)
  out=$(grep -oP -- '--out \K\S+' $f | head -1)
  est=15
  if [[ -n $upd ]]; then
    grep -q train_ppo.py $f && out=/nonexistent   # train_ppo 는 resume 없음 → 처음부터
    done_u=0
    for c in $(ls $out/params_0*.pkl 2>/dev/null); do u=$(basename $c .pkl); u=$((10#${u#params_})); (( u > done_u )) && done_u=$u; done
    est=$(( (upd - done_u) * 60 / 3000 + 10 ))
  fi
  if grep -q -- '--resume' $f; then
    (( LEFT >= 40 )) || continue            # resume 가능: 500 update(≈10분)마다 저장 → 남은 시간이 짧아도 시작
  else
    (( est + 10 <= LEFT )) || continue
  fi
  mv $f $Q/running/ && basename $f; exit 0
done
