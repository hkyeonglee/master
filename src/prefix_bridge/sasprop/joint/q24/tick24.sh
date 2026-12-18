#!/bin/bash
# q24 대기열 감시(cron 매분): sched24가 없으면 flock으로 하나만 띄운다. 정지 = q24/logs/sched24.stop
cd /data2/home/hklee/ETC/prefix_bridge || exit 1
[ -f sasprop/joint/q24/logs/sched24.stop ] && exit 0
exec 9>sasprop/joint/q24/logs/sched24.lock
flock -n 9 || exit 0
echo "$(date '+%m-%d %H:%M') start sched24" >> sasprop/joint/q24/logs/tick24.log
/home/hklee/miniconda3/envs/mvsid/bin/python sasprop/joint/q24/sched24.py >> sasprop/joint/q24/logs/sched24.out 2>&1
