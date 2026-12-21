"""CPU cores used by processes outside session SID over a short window, and foreign GPU compute processes.
usage: python3 scripts/r19/ext_cpu.py SID [SECONDS]   -> prints "<cores> <n_foreign_gpu_procs>" """
import os
import subprocess
import sys
import time

SID = int(sys.argv[1])
W = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
TCK = os.sysconf("SC_CLK_TCK")


def snap():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            s = open(f"/proc/{p}/stat").read()
        except OSError:
            continue
        r = s[s.rindex(")") + 2:].split()   # state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime
        out[int(p)] = (int(r[3]), int(r[11]) + int(r[12]))
    return out


a = snap()
time.sleep(W)
b = snap()
ticks = sum(t - a[p][1] if p in a else t for p, (sid, t) in b.items() if sid != SID and (p not in a or t >= a[p][1]))
gpu = 0
try:
    pids = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                          text=True, timeout=10).stdout.split()
    gpu = sum(1 for pid in pids if pid.isdigit() and b.get(int(pid), (SID,))[0] != SID)
except (OSError, subprocess.SubprocessError):
    pass
print(f"{ticks / TCK / W:.2f} {gpu}")
