"""CPU cores used by processes outside session SID, and foreign GPU processes that really use the GPU (R21 load gate).

Same CPU measure as scripts/r19/ext_cpu.py. That script counted every foreign compute process on the GPU, also an idle one (an Android
emulator that sits at 1-9 %), which would block a whole night. Here a foreign compute process counts only if its mean GPU
utilisation over the window is above 10 % or if it holds more than 2 GB of GPU memory. Rule written 2026-12-22 23:42, before any
R21 flight; it looks at the load only, never at outcomes.
usage: python3 scripts/r21/ext_load.py SID [SECONDS]   -> prints "<cores> <n_busy_foreign_gpu_procs>" """
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SID, W = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "5"
SM, FB = 10.0, 2000.0


def session(pid):
    try:
        s = open(f"/proc/{pid}/stat").read()
    except OSError:
        return SID
    return int(s[s.rindex(")") + 2:].split()[3])


mon = subprocess.Popen(["nvidia-smi", "pmon", "-c", "4", "-s", "um"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
cores, old = subprocess.run([sys.executable, os.path.join(HERE, "../r19/ext_cpu.py"), str(SID), W], capture_output=True, text=True).stdout.split()
use = {}
try:
    for l in mon.communicate(timeout=20)[0].splitlines():
        f = l.split()
        if len(f) < 10 or f[0].startswith("#") or not f[1].isdigit() or "C" not in f[2]: continue
        n = lambda x: float(x) if x.replace(".", "", 1).isdigit() else 0.0
        use.setdefault(int(f[1]), []).append((n(f[3]), n(f[9])))
    gpu = sum(1 for p, v in use.items() if session(p) != SID and (sum(a for a, _ in v) / len(v) > SM or max(b for _, b in v) > FB))
except (subprocess.TimeoutExpired, IndexError, ValueError):
    mon.kill(); gpu = int(old)                                       # no reading: fall back to the strict rule
if not use: gpu = int(old)
print(cores, gpu)
