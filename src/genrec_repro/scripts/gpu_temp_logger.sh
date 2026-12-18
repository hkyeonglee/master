#!/bin/bash
# GPU temperature / power / utilisation log every 60 s (single instance via flock; started by supervise.sh)
ROOT=/home/hklee/ETC/genrec_repro
exec 8>$ROOT/supervisor/gpu_temp.lock
flock -n 8 || exit 0
while true; do
  nvidia-smi --query-gpu=timestamp,index,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader >> $ROOT/logs/gpu_temp.log 2>/dev/null
  sleep 60
done
