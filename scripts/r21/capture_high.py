"""R21: real Gazebo pictures at the places the deployed system really flew (dev worlds, camera rig only, no PX4).

No training capture has the camera above 3.23 m, but the R19 policy spends a lot of time there. This takes the flown positions of
PX4 SITL dev flights (trace.jsonl), rebuilds the attitude from the measured acceleration, puts the camera rig there and stores RGB +
true depth, so a network can be scored on real Gazebo pictures at every altitude.

/usr/bin/python3 -m scripts.r21.capture_high --worlds 20 --per 24        (system python: gz-transport)
"""
import argparse, glob, json, math, os, signal, subprocess, sys, time
from pathlib import Path

import numpy as np

from diffdodge.capture import _FrameStream, write_frame

D = Path("/home/sup/data/diffdodge")
REPO = Path(__file__).resolve().parents[2]
PX4 = Path("/home/sup/PX4-Autopilot")


def flown(trace, per, rng):
    """Rig poses (x, y, z, roll, pitch, yaw) along one flight: half above 2.8 m if it got there, at least 0.2 s apart."""
    T = [r for r in map(json.loads, open(trace)) if r["mode"] == "policy"]
    if len(T) < 40:
        return []
    t, p, v = (np.array([r[k] for r in T], float) for k in ("t_sim", "p_gt", "v"))
    acc = np.zeros_like(v)
    for i in range(len(t)):
        k = (t > t[i] - .08) & (t < t[i] + .08)
        if k.sum() > 2 and np.ptp(t[k]) > .05:
            acc[i] = np.polyfit(t[k] - t[i], v[k], 1)[0]
    keep, last = [], -1.0
    for i in range(len(t)):
        if t[i] - last >= .2:
            keep.append(i); last = t[i]
    keep = np.array(keep); hi = keep[p[keep, 2] > 2.8]; lo = keep[p[keep, 2] <= 2.8]
    pick = lambda a, n: rng.permutation(a)[:n]
    a = pick(hi, per // 2); sel = np.sort(np.r_[a, pick(lo, per - len(a))]); out = []
    for i in sel:
        f = np.clip(acc[i], [-8, -8, -6], [8, 8, 6]) + [0, 0, 9.81]; z = f / np.linalg.norm(f)
        y = np.cross(z, [1, 0, 0]); y /= np.linalg.norm(y); x = np.cross(y, z)                 # as DodgeSim.body_R, yaw 0
        cam = p[i] + [0.33, 0, 0.26]; rig = cam - 0.10 * x
        out.append((*rig.tolist(), math.atan2(y[2], z[2]), -math.asin(x[2]), math.atan2(x[1], x[0])))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worlds", type=int, default=20); ap.add_argument("--per", type=int, default=24)
    ap.add_argument("--runs", default=str(D / "runs/r19/devI/runs")); ap.add_argument("--set", default="devI"); ap.add_argument("--system", default="rgb_ppo")
    ap.add_argument("--out", default=str(D / "capture_high"))
    a = ap.parse_args(); rng = np.random.default_rng(21); F = []
    for r in sorted(glob.glob(f"{a.runs}/*__{a.system}")):
        tr = sorted(glob.glob(r + "/attempt_*/trace.jsonl"))
        if tr:
            P = flown(tr[-1], a.per, rng); F.append((sum(q[2] > 2.6 for q in P), Path(r).name.split("__")[0], P))
    F = sorted(F, key=lambda x: (-x[0], x[1]))[: a.worlds]                                      # the worlds flown highest
    env = dict(os.environ, GZ_PARTITION="diffdodge_r21cap", GZ_SIM_RESOURCE_PATH=f"{REPO}/diffdodge/gz/models:{PX4}/Tools/simulation/gz/models")
    os.environ.update(env); print("worlds", len(F), "poses", sum(len(x[2]) for x in F), flush=True)
    for _, wid, P in F:
        wj = D / f"worlds_{a.set}/dev/{wid}.json"; world = json.loads(wj.read_text()); t0 = time.time()
        if (Path(a.out) / world["split"] / wid).exists():
            continue
        gz = subprocess.Popen(["gz", "sim", "-r", "-s", "--headless-rendering", str(wj.with_suffix(".sdf"))], env=env, start_new_session=True,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        n = 0
        try:
            for _ in range(60):
                if "/world/dd/create\n" in subprocess.run(["gz", "service", "-l"], env=env, capture_output=True, text=True).stdout:
                    break
                time.sleep(.5)
            subprocess.run(["gz", "service", "-s", "/world/dd/create", "--reqtype", "gz.msgs.EntityFactory", "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
                            "--req", 'sdf_filename: "model://dd_cam_rig" name: "dd_cam_rig" pose: {position: {x: 1, y: 0, z: 1.5}}'], env=env, check=True, capture_output=True)
            s = _FrameStream("/world/dd/clock")
            try:
                for i, q in enumerate(P):
                    stamp, K, rgb, depth = s.after_pose(q, 10.0)
                    write_frame(Path(a.out) / world["split"] / wid / f"{i:06d}", world, q, stamp, K, rgb, depth); n += 1
            finally:
                s.close()
        except Exception as e:
            print(wid, "stopped:", repr(e)[:200], flush=True)
        finally:
            os.killpg(gz.pid, signal.SIGTERM)                                                  # only the server started above
            try:
                gz.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(gz.pid, signal.SIGKILL)
        print(wid, n, "pictures", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
