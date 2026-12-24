"""R21: when the velocity estimate suddenly breaks in a logged flight, what is touching? (devI, R19 flights, logs only, CPU)

Trigger: horizontal EKF velocity differs from the derivative of the Gazebo position by more than 1 m/s for the first time.
Around that moment (+-0.15 s) the smallest gap is computed for the scored sphere (0.30 m around p_gt) and for the four rotors of the
x500 model (dyn2.py geometry). The lean comes from the logged commands through the calibrated delay and lag, as in lever_check.py.
Control: the same two gaps, smallest value over the whole flight, for flights that never trigger.
Reading: errors above 1.5 m/s are contacts (16 of 16 in the four devI sets); a fast policy also crosses 1 m/s for less than 0.15 s when it turns
hard, far from everything, because the logged position is the model foot, 0.24 m below the centre of mass.
python -m scripts.r21.contact ROOT ARM[,ARM] [OUT.json]"""
import collections, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from diffdodge.geometry import obstacle_sdf
from diffdodge.worlds import to_tensor
from scripts.r19.analyze_devI import D, label, load
from scripts.r21 import dyn2
from scripts.r21.ekf_check import series
from scripts.r21.openloop_check import flight

CFG = SimpleNamespace(**json.load(open(D / "ckpt/r19_camz26c38_s0/policy.json"))["sim_cfg"])


def gaps(run, w, dt=.01):
    """-> time, gap of the scored sphere, gap of the nearest rotor."""
    tc, st, a, t, p, v = flight(run); n = np.linalg.norm(a[:, :2], axis=1); a = a[:, :2] * np.minimum(1, 6 / np.maximum(n, 1e-6))[:, None]
    g = np.arange(tc[3], t[-1], dt); s = np.zeros((len(g), 2))
    for j in (0, 1):
        u = a[(np.searchsorted(tc, g - (CFG.delay_s[j] - .03), side="right") - 1).clip(0), j]; y = 0.0
        for k in range(len(g)): y += dt / CFG.tau[j] * (u[k] - y); s[k, j] = y
    z = np.c_[s, np.full(len(g), 9.81)]; z /= np.linalg.norm(z, axis=1)[:, None]; y = np.cross(z, [1.0, 0, 0]); y /= np.linalg.norm(y, axis=1)[:, None]; x = np.cross(y, z)
    f = np.stack([np.interp(g, t, p[:, j]) for j in range(3)], -1); com = f + dyn2.COM * z; c = dyn2.ROTORS.numpy()
    q = np.stack([f] + [com + r[0] * x + r[1] * y + r[2] * z for r in c], 1)
    o = to_tensor([json.loads((D / f"worlds_devI/dev/{w}.json").read_text())])
    d = obstacle_sdf(torch.tensor(q.reshape(-1, 3), dtype=torch.float32), o.expand(len(g) * 5, -1, -1)).numpy().reshape(-1, 5)
    return g, d[:, 0] - .30, d[:, 1:].min(1) - dyn2.R_ROTOR


def main():
    root = Path(sys.argv[1]); J = {}
    for arm in sys.argv[2].split(","):
        n, hits, touch = 0, [], collections.Counter()
        for w, r in sorted(load(root)[arm].items()):
            if r["outcome"] == "infra_error" or r["t_sim"] < 3: continue
            n += 1; run = root / r["run_dir"]; g, vt, ve, a, p = series(run, 0.0); e = np.linalg.norm((ve(0) - vt)[:, :2], axis=1); T, foot, rot = gaps(run, w); touch[label(root, r), bool(rot.min() <= 0), bool(foot.min() <= 0)] += 1
            if (e > 1).any():
                t0 = g[int(np.argmax(e > 1))]; m = np.abs(T - t0) < .15
                if m.any(): hits.append((w, label(root, r), round(float(T[-1] - t0), 1), foot[m].min(), rot[m].min(), float(e.max())))
        J[arm] = dict(flights=n, breaks=[dict(world=h[0], outcome=h[1], seconds_before_end=h[2], sphere_gap_m=round(float(h[3]), 3), rotor_gap_m=round(float(h[4]), 3), largest_error_mps=round(h[5], 2)) for h in hits],
                      outcomes=[dict(outcome=o, rotor_touched=ro, sphere_touched=fo, flights=k) for (o, ro, fo), k in sorted(touch.items())])
        print(f"== {root.name} {arm}: {n} flights, velocity estimate breaks in {len(hits)}")
        for h in hits: print(f"   {h[0]} {h[1]:9s} {h[2]:5.1f} s before the end | gap of the scored sphere {h[3]:+.2f} m, of the nearest rotor {h[4]:+.2f} m | largest error {h[5]:.2f} m/s")
        for (o, ro, fo), k in sorted(touch.items()): print(f"   {o:9s} rotor gap reached 0: {ro!s:5s} scored sphere reached 0: {fo!s:5s} {k}")
    if len(sys.argv) > 3: Path(sys.argv[3]).write_text(json.dumps(dict(source=f"{root.name}, logged PX4 flights", window_s=0.15, **J), indent=1))


if __name__ == "__main__":
    main()
