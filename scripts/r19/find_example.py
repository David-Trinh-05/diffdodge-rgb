"""R19: pick one policy tick (devB oracle SITL flight with a PX4 log) where a box top is ahead and the sim grid with
camera z 0.02 shows the top higher in the image than Gazebo, while z 0.26 matches Gazebo. Saves the three grids."""
import glob, json, sys
import numpy as np, torch
from pyulog import ULog
sys.path.insert(0, "/home/sup/DA2")
from diffdodge.sim import DodgeSim, SimCfg
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r19.eval_pilot import pool_from_dir
from scripts.r19.attitude_gap import quat_R, A, Bm
_, pool = pool_from_dir("/home/sup/data/diffdodge/worlds/dev")
idx = {w: i for i, w in enumerate(pool["ids"])}
def render(i, p, Rt, z):
    pp = p + np.einsum("bij,j->bi", Rt, np.array([0.33, 0.0, z]))
    sim = DodgeSim(len(p), SimCfg(render_hw=(48, 64), cam_offset=(0.0, 0.0, 0.0), dr=False), "cuda")
    sim.reset(pool["obstacles"][i:i + 1].expand(len(p), -1, -1), torch.as_tensor(pp, dtype=torch.float32), pool["goal"][i:i + 1].expand(len(p), -1))
    Rb = torch.as_tensor(Rt, dtype=torch.float32, device="cuda"); sim.body_R = lambda: Rb
    with torch.no_grad():
        return obs_to_depth(depth_proc(sim.render(), 4)).cpu().numpy()[:, 0]
def top_row(X):
    near = (X[:, :, 4:12] < 3.0).any(2); return np.where(near.any(1), near.argmax(1), 12)
best = None
for run in sorted(glob.glob("/home/sup/data/diffdodge/runs/v4devB/v4c32/runs/*__oracle/attempt_0")):
    w = run.split("/")[-2].split("__")[0]; logs = glob.glob(run + "/sitl/px4_i*/log/*/*.ulg")
    if len(logs) != 1 or w not in idx: continue
    U = [d for d in ULog(logs[0], ["vehicle_attitude_groundtruth"]).data_list if d.name == "vehicle_attitude_groundtruth"]
    if not U: continue
    q = U[0].data; tq = q["timestamp_sample"] * 1e-6
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    ts = np.array([t["t_sim"] for t in T]); P = np.array([t["p_gt"] for t in T])
    L = [json.loads(l) for l in open(run + "/policy_io.jsonl")]
    st = np.array([r["stamp"] for r in L]); ok = (st > tq[0]) & (st < tq[-1]) & (st > ts[0] + 0.1) & (st < ts[-1] - 0.1)
    if ok.sum() < 10: continue
    st = st[ok]; gz = obs_to_depth(torch.from_numpy(np.array([r["grid"] for r, o in zip(L, ok) if o], np.float32).reshape(-1, 12, 16))).numpy()
    p = np.stack([np.interp(st, ts, P[:, k]) for k in range(3)], 1)
    j = np.clip(np.searchsorted(tq, st), 1, len(tq) - 1)
    Rt = np.stack([A @ quat_R(q["q[0]"][k], q["q[1]"][k], q["q[2]"][k], q["q[3]"][k]) @ Bm for k in j])
    s02, s26 = render(idx[w], p, Rt, 0.02), render(idx[w], p, Rt, 0.26)
    r02, r26, rg = top_row(s02), top_row(s26), top_row(gz)
    err26 = np.abs(np.log(np.clip(gz, .2, 20) / np.clip(s26, .2, 20))).mean((1, 2))
    score = (rg - r02) - 3 * np.abs(rg - r26) - 10 * err26          # top shifted in z 0.02, matched in z 0.26, clean overall
    k = int(np.argmax(np.where((rg < 12) & (r02 < 12) & (p[:, 2] > 1.8), score, -99)))
    if best is None or score[k] > best[0]:
        best = (float(score[k]), w, float(st[k]), p[k].tolist(), dict(s02=s02[k], s26=s26[k], gz=gz[k]), int(r02[k]), int(r26[k]), int(rg[k]))
sc, w, t, pk, G, a, b, c = best
print(f"best {w} t={t:.2f} p={np.round(pk, 2)} top rows: sim z0.02 {a}, sim z0.26 {b}, gazebo {c}, score {sc:.2f}")
np.savez("/home/sup/data/diffdodge/runs/r19/example_tick.npz", world=w, t=t, p=np.array(pk), **G)
