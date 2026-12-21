#!/usr/bin/env bash
# test5 reruns (PROTOCOL_test5 §5) are part of run_set.sh, which sitl_test5.sh calls: after the first pass it builds
# the rerun lists from latency / infra status only (rerun_lists.py) and reruns those pairs once, gated on idle.
echo "reruns run inside scripts/r19/run_set.sh test5 (called by sitl_test5.sh); nothing to do here"
