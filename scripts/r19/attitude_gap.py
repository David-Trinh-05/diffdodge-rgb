"""R19: how far is the sim's attitude model (thrust direction from acceleration, yaw fixed 0) from the true PX4 attitude
along the devB oracle SITL flights that kept a PX4 log? Yaw, pitch and roll differences at policy ticks."""
import glob, json, math, sys
import numpy as np, torch
from pyulog import ULog
sys.path.insert(0, "/home/sup/DA2")
from diffdodge.sim import DodgeSim, SimCfg
A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float); Bm = np.diag([1.0, -1.0, -1.0])
def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
def euler(R):   # ENU body R (columns forward, left, up) -> yaw, pitch (+ nose down), roll in degrees
    yaw = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0])); pitch = np.degrees(np.arcsin(-R[:, 2, 0]))
    roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])); return yaw, pitch, roll
Y, P_, R_ = [], [], []
for run in sorted(glob.glob("/home/sup/data/diffdodge/runs/v4devB/v4c32/runs/*__oracle/attempt_0")):
    logs = glob.glob(run + "/sitl/px4_i*/log/*/*.ulg")
    if len(logs) != 1: continue
    U = [d for d in ULog(logs[0], ["vehicle_attitude_groundtruth"]).data_list if d.name == "vehicle_attitude_groundtruth"]
    if not U: continue
    q = U[0].data; tq = q["timestamp_sample"] * 1e-6
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    ts = np.array([t["t_sim"] for t in T]); V = np.array([t["v"] if t["v"] else [np.nan] * 3 for t in T], float)
    st = np.array([json.loads(l)["stamp"] for l in open(run + "/policy_io.jsonl")])
    st = st[(st > tq[0]) & (st < tq[-1]) & (st > ts[0] + 0.1) & (st < ts[-1] - 0.1)]
    if len(st) < 10: continue
    a = np.stack([(np.interp(st + 0.1, ts, V[:, k]) - np.interp(st - 0.1, ts, V[:, k])) / 0.2 for k in range(3)], 1)
    a = a + 0.15 * np.stack([np.interp(st, ts, V[:, k]) for k in range(3)], 1)
    j = np.clip(np.searchsorted(tq, st), 1, len(tq) - 1)
    Rt = np.stack([A @ quat_R(q["q[0]"][k], q["q[1]"][k], q["q[2]"][k], q["q[3]"][k]) @ Bm for k in j])
    sim = DodgeSim(len(st), SimCfg(dr=False), "cpu"); sim.a_act = torch.as_tensor(a, dtype=torch.float32); sim.cam_pitch = torch.zeros(len(st))
    Rm = sim.body_R().numpy()
    yt, pt, rt = euler(Rt); ym, pm, rm = euler(Rm)
    Y.append(yt - ym); P_.append(pt - pm); R_.append(rt - rm)
for name, x in (("yaw", Y), ("pitch", P_), ("roll", R_)):
    x = np.concatenate(x); x = x[np.isfinite(x)]; ax = np.abs(x)
    print(f"{name:5s} true - model (deg): median {np.median(x):+.2f}, |.| median {np.median(ax):.2f}, |.| p90 {np.quantile(ax, .9):.2f}, |.| p99 {np.quantile(ax, .99):.2f}, n {len(x)}")
