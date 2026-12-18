#!/bin/bash
# q24 LETTER 토크나이저 감독(cron 매분). 데이터셋마다 flock 하나, 끝나면 DONE_<nm>, 3회 실패 시 포기(FAIL_<nm> 줄 수). 정지 = STOP 파일.
D=/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/letter; PY=/home/hklee/ETC/research_failure_probe/.venv-letter/bin/python
[ -f $D/STOP ] && exit 0
for nm in beauty toys sports; do
  [ -f $D/DONE_$nm ] && continue
  [ -f $D/HOLD_$nm ] && continue
  [ -f $D/FAIL_$nm ] && [ $(wc -l < $D/FAIL_$nm) -ge 3 ] && continue
  flock -n $D/lock_$nm true || continue
  echo "$(date '+%m-%d %H:%M') launch $nm" >> $D/tick.log
  setsid nohup flock -n $D/lock_$nm bash -c "cd /data2/home/hklee/ETC/genrec_repro && $PY -m genrec.run --config $D/${nm}raw2014_letter4.yaml --steps 3-4 --wait >> $D/log_$nm.txt 2>&1 && touch $D/DONE_$nm || date >> $D/FAIL_$nm" > /dev/null 2>&1 < /dev/null &
done
