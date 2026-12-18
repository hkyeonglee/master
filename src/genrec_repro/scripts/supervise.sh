#!/bin/bash
# Cron supervisor (idempotent; run every 5 minutes, see README "장시간 실행").
#   queue: supervisor/queue.txt, lines "GROUP CONFIG STEPS"  (# comments).  A line is
#     done     when runs/<run_name>/DONE_steps_<STEPS> exists,
#     running  when another process holds runs/<run_name>/_run.lock,
#     given up after MAX_FAIL entries in runs/<run_name>/FAILED.
#   GROUP limits concurrency (capacity from supervisor/capacity.txt "GROUP N", default 1), e.g. g01 = GPUs 0,1.
#   GPU pools (2026-10-26): capacity.txt "pool P gpu..." makes P a pool group: each line of group P runs on ONE free
#     GPU of the pool (one job per GPU), launched with --set recommender.gpus=G --set evaluate.gpus=G (non-semantic,
#     keys unchanged); the GPU is recorded in runs/<name>/RUN_GPU. A GPU is free when no pool job uses it, no
#     running job of an "excl" group covers it ("excl GROUP gpu..."), and it has >= POOL_MIN_FREE_MB free memory.
#     Conversely an excl group (e.g. g01 = 2-GPU DDP jobs) launches only when none of its GPUs hosts a pool job.
#   Children are started with setsid nohup and with the lock fd 9 closed (9>&-), so a dying cron shell or a
#   killed session never takes them down, and they never inherit the supervisor lock.
ROOT=/home/hklee/ETC/genrec_repro
PY=${GENREC_PY:-/home/hklee/ETC/research_failure_probe/.venv-letter/bin/python}   # orchestrator interpreter (needs pyyaml)
Q=${1:-$ROOT/supervisor/queue.txt}
MAX_FAIL=${MAX_FAIL:-3}
TMAX=${TMAX:-88}
mkdir -p $ROOT/logs
exec 9>$ROOT/supervisor/supervisor.lock
flock -n 9 || exit 0
cd $ROOT
log(){ echo "$(date '+%F %T') $*" >> $ROOT/logs/supervisor.log; }

# GPU temperature logger (single instance, 60 s interval)
if ! flock -n $ROOT/supervisor/gpu_temp.lock true 2>/dev/null; then :; else
  setsid nohup $ROOT/scripts/gpu_temp_logger.sh >> /dev/null 2>&1 < /dev/null 9>&- &
fi
while read -r idx temp; do
  [ -n "$temp" ] && [ "$temp" -ge "$TMAX" ] && log "WARNING gpu $idx temperature ${temp}C >= ${TMAX}C"
done < <(nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ',')

declare -A CAP RUNNING POOL EXCL BUSY
POOL_MIN_FREE_MB=${POOL_MIN_FREE_MB:-6000}
[ -f $ROOT/supervisor/capacity.txt ] && while read -r g n rest; do
  [ -z "$g" ] || [ "${g:0:1}" = "#" ] && continue
  case $g in
    pool) POOL[$n]="$rest" ;;
    excl) EXCL[$n]="$rest" ;;
    *) CAP[$g]=$n ;;
  esac
done < $ROOT/supervisor/capacity.txt
declare -A FREEMB
while read -r idx mb; do [ -n "$mb" ] && FREEMB[$idx]=$mb; done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ',')

run_name(){ grep -m1 '^run_name:' "$1" | awk '{print $2}'; }
is_running(){ [ -f "$1/_run.lock" ] && ! flock -n "$1/_run.lock" true 2>/dev/null; }

# pass 1: count running per group
while read -r G CFG STEPS; do
  [ -z "$G" ] || [ "${G:0:1}" = "#" ] && continue
  RD=$ROOT/runs/$(run_name $CFG)
  # count a running run only for the queue line (group + steps) that launched it (fix 2026-10-26: the same run_name
  # appears in several groups, e.g. tokenizer steps 0-4 in g2 and recommender steps 5-6 in g01)
  if is_running $RD && [ "$(cat $RD/RUN_GROUP 2>/dev/null)" = "$G $STEPS" ]; then
    RUNNING[$G]=$(( ${RUNNING[$G]:-0} + 1 ))
    [ -n "${POOL[$G]}" ] && [ -f $RD/RUN_GPU ] && BUSY[$(cat $RD/RUN_GPU)]=1
    for g in ${EXCL[$G]}; do BUSY[$g]=1; done
  fi
done < $Q
pick_gpu(){  # first free GPU of pool $1
  for g in ${POOL[$1]}; do
    [ -z "${BUSY[$g]}" ] && [ "${FREEMB[$g]:-0}" -ge "$POOL_MIN_FREE_MB" ] && { echo $g; return 0; }
  done
  return 1
}
# pass 2: launch in queue order while capacity allows
while read -r G CFG STEPS; do
  [ -z "$G" ] || [ "${G:0:1}" = "#" ] && continue
  NAME=$(run_name $CFG); RD=$ROOT/runs/$NAME
  [ -z "$NAME" ] && { log "no run_name in $CFG"; continue; }
  [ -f "$RD/DONE_steps_$STEPS" ] && continue
  is_running $RD && continue
  NF=$( [ -f $RD/FAILED ] && wc -l < $RD/FAILED || echo 0 )
  if [ "$NF" -ge "$MAX_FAIL" ]; then
    [ -f $RD/GAVE_UP ] || { log "giving up $NAME after $NF failures (see $RD/FAILED)"; touch $RD/GAVE_UP; }
    continue
  fi
  SETS=""; GPU=""
  if [ -n "${POOL[$G]}" ]; then
    GPU=$(pick_gpu $G) || continue
    SETS="--set recommender.gpus=$GPU --set evaluate.gpus=$GPU"
  else
    [ "${RUNNING[$G]:-0}" -ge "${CAP[$G]:-1}" ] && continue
    blocked=""; for g in ${EXCL[$G]}; do [ -n "${BUSY[$g]}" ] && blocked=1; done
    [ -n "$blocked" ] && continue
  fi
  $PY -m genrec.run --config $CFG --steps $STEPS --check-ready > /dev/null 2>&1 9>&- || continue   # upstream not done
  mkdir -p $RD
  echo "$G $STEPS" > $RD/RUN_GROUP
  if [ -n "$GPU" ]; then echo $GPU > $RD/RUN_GPU; BUSY[$GPU]=1; else rm -f $RD/RUN_GPU; fi
  for g in ${EXCL[$G]}; do BUSY[$g]=1; done
  setsid nohup $PY -m genrec.run --config $CFG --steps $STEPS --wait $SETS >> $ROOT/logs/run_$NAME.log 2>&1 < /dev/null 9>&- &
  RUNNING[$G]=$(( ${RUNNING[$G]:-0} + 1 ))
  log "launched $NAME steps $STEPS (group $G${GPU:+, gpu $GPU}, pid $!)"
  sleep 5
done < $Q
