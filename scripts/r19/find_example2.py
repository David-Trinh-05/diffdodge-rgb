"""R19: example frame from a SITL oracle flight that ended in an overhead (box-top) collision (devC+D, fm class
'overhead'). Attitude from the measured acceleration (these runs kept no PX4 log). Sim grids at camera z 0.02 and 0.26
vs the Gazebo grid the policy saw, within the 2 s before the collision."""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, "/home/sup/DA2")
from diffdodge.sim import DodgeSim, SimCfg
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r19.eval_pilot import pool_from_dir
_, pool = pool_from_dir("/home/sup/data/diffdodge/worlds_devCD/dev")
idx = {w: i for i, w in enumerate(pool["ids"])}
fm = {r["world_id"]: r for r in json.load(open("/home/sup/data/diffdodge/runs/r19/fm_oracle_devCD.json"))["runs"]
      if r["system"] == "oracle" and r["class"] == "overhead"}
def render(i, p, a, z):
    sim = DodgeSim(len(p), SimCfg(render_hw=(48, 64), cam_offset=(0.33, 0.0, z), dr=False), "cuda")
    sim.reset(pool["obstacles"][i:i + 1].expand(len(p), -1, -1), torch.as_tensor(p, dtype=torch.float32), pool["goal"][i:i + 1].expand(len(p), -1))
    sim.a_act = torch.as_tensor(a, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        return obs_to_depth(depth_proc(sim.render(), 4)).cpu().numpy()[:, 0]
def top_row(X):
    near = (X[:, :, 4:12] < 3.0).any(2); return np.where(near.any(1), near.argmax(1), 12)
best = None
for run in sorted(glob.glob("/home/sup/data/diffdodge/runs/v8/oracle_devCD/runs/*__oracle/attempt_*")):
    w = run.split("/")[-2].split("__")[0]
    if w not in fm or w not in idx: continue
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    ts = np.array([t["t_sim"] for t in T]); P = np.array([t["p_gt"] for t in T]); V = np.array([t["v"] if t["v"] else [np.nan] * 3 for t in T], float)
    L = [json.loads(l) for l in open(run + "/policy_io.jsonl")]
    st = np.array([r["stamp"] for r in L]); tc = fm[w]["t_sim"]
    ok = (st > tc - 2.0) & (st < tc - 0.2) & (st > ts[0] + 0.1)
    if ok.sum() < 3: continue
    st = st[ok]; gz = obs_to_depth(torch.from_numpy(np.array([r["grid"] for r, o in zip(L, ok) if o], np.float32).reshape(-1, 12, 16))).numpy()
    p = np.stack([np.interp(st, ts, P[:, k]) for k in range(3)], 1)
    a = np.stack([(np.interp(st + 0.1, ts, V[:, k]) - np.interp(st - 0.1, ts, V[:, k])) / 0.2 for k in range(3)], 1) + 0.15 * np.stack([np.interp(st, ts, V[:, k]) for k in range(3)], 1)
    s02, s26 = render(idx[w], p, a, 0.02), render(idx[w], p, a, 0.26)
    r02, r26, rg = top_row(s02), top_row(s26), top_row(gz)
    err26 = np.abs(np.log(np.clip(gz, .2, 20) / np.clip(s26, .2, 20))).mean((1, 2))
    score = (rg - r02) - 3 * np.abs(rg - r26) - 10 * err26
    k = int(np.argmax(np.where((rg < 12) & (r02 < 12), score, -99)))
    if best is None or score[k] > best[0]:
        best = (float(score[k]), w, float(st[k]), float(tc), p[k].tolist(), dict(s02=s02[k], s26=s26[k], gz=gz[k]), int(r02[k]), int(r26[k]), int(rg[k]),
                float(fm[w]["obstacle_top_m"]), float(fm[w]["z_m"]))
sc, w, t, tc, pk, G, a_, b_, c_, top, zc = best
print(f"best {w} t={t:.2f} (collision at {tc:.2f}, z {zc:.2f}, box top {top:.2f}) p={np.round(pk, 2)} top rows: z0.02 {a_}, z0.26 {b_}, gazebo {c_}, score {sc:.2f}")
np.savez("/home/sup/data/diffdodge/runs/r19/example_tick.npz", world=w, t=t, t_collision=tc, top=top, z_collision=zc, p=np.array(pk), **G)
