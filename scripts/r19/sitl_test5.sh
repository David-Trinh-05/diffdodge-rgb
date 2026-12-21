#!/usr/bin/env bash
# test5 (docs/PROTOCOL_test5.md): first pass and the one-time reruns of overloaded pairs, each gated on an idle machine.
# The configuration is fixed by results/LOCK_test5.json; run_set.sh refuses to start (and to finish) if it differs.
exec bash /home/sup/DA2/scripts/r19/run_set.sh test5
