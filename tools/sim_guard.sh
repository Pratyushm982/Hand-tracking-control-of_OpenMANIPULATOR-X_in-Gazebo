#!/usr/bin/env bash
# Run a command with a RAM/time guard so a simulation can never take the laptop down (D21).
#
#   bash tools/sim_guard.sh [--max-mb 2500] [--max-s 0] -- ros2 launch ...
#
# - Runs the command at low CPU priority (nice 10) in its own process group.
# - Every 2 s samples WSL memory in use (MemTotal - MemAvailable) and the group's CPU.
# - Kills the whole group if memory in use goes above --max-mb, or after --max-s seconds (0 = no limit).
# - Prints peak memory and average CPU when it ends, and writes them to /tmp/sim_guard_last.txt.
set -u
MAX_MB=2500
MAX_S=0
while [ $# -gt 0 ]; do
  case "$1" in
    --max-mb) MAX_MB="$2"; shift 2 ;;
    --max-s) MAX_S="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: sim_guard.sh [--max-mb N] [--max-s N] -- command..." >&2; exit 2; }

used_mb() { awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%d", (t-a)/1024}' /proc/meminfo; }

start_mb=$(used_mb)
setsid nice -n 10 "$@" &
pid=$!
pgid=$(ps -o pgid= "$pid" | tr -d ' ')
peak=$start_mb; t0=$(date +%s); samples=0; cpu_sum=0; reason="command exited"

stop_group() { kill -INT -- "-$pgid" 2>/dev/null; sleep 3; kill -KILL -- "-$pgid" 2>/dev/null; }
trap 'reason="interrupted"; stop_group' INT TERM

while kill -0 "$pid" 2>/dev/null; do
  sleep 2
  mb=$(used_mb); [ "$mb" -gt "$peak" ] && peak=$mb
  cpu=$(ps -o %cpu= -g "$pgid" 2>/dev/null | awk '{s+=$1}END{printf "%d", s}')
  samples=$((samples+1)); cpu_sum=$((cpu_sum+cpu))
  if [ "$mb" -gt "$MAX_MB" ]; then reason="memory ${mb} MB > ${MAX_MB} MB"; stop_group; break; fi
  if [ "$MAX_S" -gt 0 ] && [ $(( $(date +%s) - t0 )) -ge "$MAX_S" ]; then reason="time limit ${MAX_S} s"; stop_group; break; fi
done
wait "$pid" 2>/dev/null
avg_cpu=$(( samples > 0 ? cpu_sum / samples : 0 ))
summary="sim_guard: stopped ($reason). WSL memory in use: start ${start_mb} MB, peak ${peak} MB. Average CPU of the run: ${avg_cpu}% of one thread (8 threads = 800%)."
echo "$summary"; echo "$summary" > /tmp/sim_guard_last.txt
