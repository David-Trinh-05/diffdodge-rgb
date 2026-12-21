"""R19: same parity test as parity_sitl.py, on the 60 devB oracle flights that kept their PX4 log (runs/v4devB/v4c32),
so the TRUE body attitude (vehicle_attitude_groundtruth) is available. Three sim renderings at each policy tick vs the
Gazebo grid the policy saw:  model = attitude from thrust direction (what the sim assumes) + yaw-only camera offset;
true = PX4 attitude + rigid camera mount (what Gazebo does);  true_noroll = true pitch only."""
import glob, json, math, sys
import numpy as np, torch
from pyulog import ULog
sys.path.insert(0, "/home/sup/DA2")
from diffdodge.sim import DodgeSim, SimCfg
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r19.eval_pilot import pool_from_dir
_, pool = pool_from_dir("/home/sup/data/diffdodge/worlds/dev")
idx = {w: i for i, w in enumerate(pool["ids"])}
A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float); Bm = np.diag([1.0, -1.0, -1.0])
def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
cfg = SimCfg(render_hw=(48, 64), cam_offset=(0.33, 0.0, 0.02), dr=False)
ZS = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.02,0.26").split(",")]
FL = []; GZ = []
for run in sorted(glob.glob("/home/sup/data/diffdodge/runs/v4devB/v4c32/runs/*__oracle/attempt_0")):
    w = run.split("/")[-2].split("__")[0]; logs = glob.glob(run + "/sitl/px4_i*/log/*/*.ulg")
    if len(logs) != 1 or w not in idx: continue
    U = [d for d in ULog(logs[0], ["vehicle_attitude_groundtruth"]).data_list if d.name == "vehicle_attitude_groundtruth"]
    if not U: continue
    q = U[0].data; tq = q["timestamp_sample"] * 1e-6
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    ts = np.array([t["t_sim"] for t in T]); P = np.array([t["p_gt"] for t in T]); V = np.array([t["v"] for t in T])
    L = [json.loads(l) for l in open(run + "/policy_io.jsonl")]
    st = np.array([r["stamp"] for r in L]); ok = (st > tq[0]) & (st < tq[-1]) & (st > ts[0] + 0.1) & (st < ts[-1] - 0.1)
    if ok.sum() < 10: continue
    st = st[ok]; obs_gz = np.array([r["grid"] for r, o in zip(L, ok) if o], np.float32).reshape(-1, 12, 16)
    p = np.stack([np.interp(st, ts, P[:, k]) for k in range(3)], 1)
    a = np.stack([(np.interp(st + 0.1, ts, V[:, k]) - np.interp(st - 0.1, ts, V[:, k])) / 0.2 for k in range(3)], 1)
    a = a + 0.15 * np.stack([np.interp(st, ts, V[:, k]) for k in range(3)], 1)
    j = np.clip(np.searchsorted(tq, st), 1, len(tq) - 1)
    Rt = np.stack([A @ quat_R(q["q[0]"][k], q["q[1]"][k], q["q[2]"][k], q["q[3]"][k]) @ Bm for k in j])
    FL.append((idx[w], p, a, Rt)); GZ.append(obs_to_depth(torch.from_numpy(obs_gz)).numpy())
Gz = np.concatenate(GZ)
def top_row(X):
    near = (X[:, :, 4:12] < 3.0).any(2); return np.where(near.any(1), near.argmax(1), 12)
def render(mode, z):
    out = []
    for i, p, a, Rt in FL:
        for c0 in range(0, len(p), 512):
            b = min(512, len(p) - c0); pp = p[c0:c0 + b]
            if mode == "true":
                pp = pp + np.einsum("bij,j->bi", Rt[c0:c0 + b], np.array([0.33, 0.0, z]))
                sim = DodgeSim(b, SimCfg(render_hw=(48, 64), cam_offset=(0.0, 0.0, 0.0), dr=False), "cuda")
            else:
                sim = DodgeSim(b, SimCfg(render_hw=(48, 64), cam_offset=(0.33, 0.0, z), dr=False), "cuda")
            sim.reset(pool["obstacles"][i:i + 1].expand(b, -1, -1), torch.as_tensor(pp, dtype=torch.float32), pool["goal"][i:i + 1].expand(b, -1))
            sim.a_act = torch.as_tensor(a[c0:c0 + b], dtype=torch.float32, device="cuda")
            if mode == "true":
                Rb = torch.as_tensor(Rt[c0:c0 + b], dtype=torch.float32, device="cuda"); sim.body_R = lambda Rb=Rb: Rb
            with torch.no_grad():
                out.append(obs_to_depth(depth_proc(sim.render(), 4)).cpu().numpy()[:, 0])
    return np.concatenate(out)
print(f"flights {len(FL)}, ticks {len(Gz)}")
for mode in ("model", "true"):
    for z in ZS:
        S = render(mode, z); m = np.minimum(S, Gz) < 4.0; lr = np.log(Gz[m] / S[m])
        a_, b_ = top_row(S), top_row(Gz); both = (a_ < 12) & (b_ < 12)
        print(f"{mode:5s} z {z:.2f}: cells off >20% {np.mean(np.abs(np.exp(lr) - 1) > .2):.3f}, median log ratio {np.median(lr):+.3f}, "
              f"top row gazebo - sim {np.mean(b_[both] - a_[both]):+.3f}", flush=True)
