#!/usr/bin/env bash
# R20 (docs/PROTOCOL_test6.md): scripts/r19/gated_batch.sh with the R20 launcher and log directory. Run one SITL batch only while the rest of the machine is idle (decisions use load only, never outcomes).
# (Re)start: AC power, MemAvailable > 5 GB, other processes < START_MAX cores (default 2.5, like the load < 3 gate
# of earlier batches) and no foreign GPU compute process, for 3 consecutive checks (~1 min apart). While flying: if
# other processes use > PAUSE_MIN cores (default 4), or a foreign GPU process appears, in 2 consecutive checks (~30 s
# apart), the batch is stopped -- the in-flight run leaves no result -- and restarted later with the identical
# command; eval.py --resume keeps finished runs and redoes the interrupted one. $D/runs/r20/gate.env, if present, is
# sourced at every check and may override START_MAX / PAUSE_MIN.
# usage: gated_batch.sh NAME OUT LIMIT MANIFEST EVAL_EXTRA SYSTEM=POLICY_DIR ...
set -u
NAME=$1; OUT=$2; LIMIT=$3; MAN=$4; EXTRA=$5; shift 5
D=/home/sup/data/diffdodge; cd /home/sup/DA2
SID=$(ps -o sid= -p $$ | tr -d ' ')
LOG=$D/runs/r20/$NAME.gate.log; mkdir -p $D/runs/r20
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
START_MAX=${GATE_START_MAX:-2.5}; PAUSE_MIN=${GATE_PAUSE_MIN:-4.0}
tune() { [ -f $D/runs/r20/gate.env ] && . $D/runs/r20/gate.env; return 0; }
nidle=0
count() {   # "<have> <need>": results present for the first LIMIT manifest worlds x the given systems
  python3 - "$MAN" "$OUT" "$LIMIT" "$@" <<'PYEOF'
import json, sys
from pathlib import Path
man, out, limit, systems = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), [s.split("=")[0] for s in sys.argv[4:]]
worlds = sorted(json.load(open(man)))[:limit]
print(sum((out / "results" / f"{w}__{s}.json").is_file() for w in worlds for s in systems), len(worlds) * len(systems))
PYEOF
}
complete() { read -r have need < <(count "$@"); [ "$have" -ge "$need" ]; }
idle_ok() {
  local ac m c g
  tune; nidle=$((nidle+1))
  ac=$(cat /sys/class/power_supply/ACAD/online 2>/dev/null || echo 1); m=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  read -r c g < <(python3 scripts/r19/ext_cpu.py "$SID" 5)
  [ $((nidle % 15)) = 1 ] && say "waiting: other processes $c cores (start < $START_MAX), foreign GPU $g, mem ${m} kB, AC $ac"
  python3 -c "import sys; sys.exit(0 if $ac == 1 and $m > 5000000 and $c < $START_MAX and $g == 0 else 1)"
}
busy() {
  local c g
  tune
  read -r c g < <(python3 scripts/r19/ext_cpu.py "$SID" 5)
  python3 -c "import sys; sys.exit(0 if $c > $PAUSE_MIN or $g > 0 else 1)" && { say "busy: other processes $c cores (pause > $PAUSE_MIN), foreign GPU $g"; return 0; }
  return 1
}
stop_batch() {   # control processes first (no new run starts), then the run's SITL from its pid file, then the node
  for p in $(ps -o pid=,cmd= -s "$SID" | awk '/diffdodge_ros\.eval|scripts\.r20\.eval_anchor|scripts\/r20\/sitl_anchor\.sh/ {print $1}'); do kill -TERM "$p" 2>/dev/null; done
  sleep 3
  for f in "$OUT"/runs/*/attempt_*/sitl/pids; do [ -s "$f" ] && bash diffdodge_ros/scripts/sitl_down.sh --run-dir "$(dirname "$f")" >> "$LOG" 2>&1; done
  for p in $(ps -o pid=,cmd= -s "$SID" | awk '/diffdodge_ros\.node|scripts\.r20\.node_anchor|timeout 200|ros_gz_bridge|parameter_bridge/ {print $1}'); do kill -TERM "$p" 2>/dev/null; done
  sleep 2
}
fails=0
while ! complete "$@"; do
  ok=0
  while [ $ok -lt 3 ]; do if idle_ok; then ok=$((ok+1)); else ok=0; fi; [ $ok -lt 3 ] && sleep 55; done
  read -r before need < <(count "$@"); say "start: $before/$need done"
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why="r20 $NAME" env MANIFEST="$MAN" DA2=$D/da2/ft_v3b/best.pt \
    EVAL_EXTRA="$EXTRA" bash scripts/r20/sitl_anchor.sh "$OUT" "$LIMIT" "$@" >> "$LOG" 2>&1 &
  BPID=$!; hot=0; paused=0
  while kill -0 $BPID 2>/dev/null; do
    sleep 25
    find "$OUT" -name '*.ulg' -mmin +5 -delete 2>/dev/null
    if busy; then hot=$((hot+1)); else hot=0; fi
    if [ $hot -ge 2 ]; then say "pause"; stop_batch; kill -TERM $BPID 2>/dev/null; paused=1; break; fi
  done
  wait $BPID 2>/dev/null
  read -r after need < <(count "$@"); say "stopped: $after/$need done (paused=$paused)"
  if [ $paused = 0 ] && [ "$after" -lt "$need" ]; then
    if [ "$after" -le "$before" ]; then fails=$((fails+1)); else fails=0; fi
    [ $fails -ge 3 ] && { say "abort: the batch keeps exiting without progress"; exit 1; }
  fi
done
find "$OUT" -name '*.ulg' -delete 2>/dev/null
say "complete"
