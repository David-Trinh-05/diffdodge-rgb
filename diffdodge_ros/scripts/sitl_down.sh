#!/usr/bin/env bash
# Stop ONLY processes recorded by sitl_up.sh that carry GZ_PARTITION=diffdodge (never other projects).
RUN=
while [ $# -gt 0 ]; do case $1 in --run-dir) RUN=$2; shift 2;; *) shift;; esac; done
[ -n "$RUN" ] && [ -f "$RUN/pids" ] || { echo "no pid file"; exit 0; }
ours() { tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | grep -qx "GZ_PARTITION=diffdodge"; }
killed=""
while read -r name pid; do
  if kill -0 "$pid" 2>/dev/null; then
    if ours "$pid"; then
      for c in $(pgrep -P "$pid" || true); do ours "$c" && kill "$c" 2>/dev/null && killed="$killed $c"; done
      kill "$pid" && echo "stopped $name $pid" && killed="$killed $pid"
    else echo "skip $name $pid (not ours)"; fi
  fi
done < "$RUN/pids"
# gz sim forks a server child; stop children started from our world copy that carry our partition
for p in $(pgrep -f "$RUN/world\.sdf" || true); do ours "$p" && kill "$p" 2>/dev/null && killed="$killed $p"; done
for _ in $(seq 1 30); do
  alive=0; for p in $killed; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break; sleep 0.5
done
for p in $killed; do kill -0 "$p" 2>/dev/null && ours "$p" && kill -9 "$p" 2>/dev/null; done
: > "$RUN/pids"
