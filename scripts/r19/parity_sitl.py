"""R19: renderer parity on real SITL trajectories. For every policy tick of the SITL oracle flights (devC+D), render the
sim depth grid at the same body position (camera offset 0.33,0,0.02; attitude from the measured acceleration, yaw 0)
and compare with the Gazebo grid the policy actually saw (policy_io 'grid'). Focus: where the box top appears."""
import glob, json, sys
import numpy as np, torch
sys.path.insert(0, "/home/sup/DA2")
from diffdodge.sim import DodgeSim, SimCfg, G
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.r19.eval_pilot import pool_from_dir
worlds, pool = pool_from_dir("/home/sup/data/diffdodge/worlds_devCD/dev")
idx = {w: i for i, w in enumerate(pool["ids"])}
hw = tuple(map(int, (sys.argv[1] if len(sys.argv) > 1 else "48,64").split(",")))
pool_k = hw[0] // 12
inflate = (sys.argv[2] != "noinflate") if len(sys.argv) > 2 else True
cfg = SimCfg(render_hw=hw, cam_offset=(0.33, 0.0, 0.02), dr=False, inflate_thin=inflate)
CH = max(8, 512 * 48 * 64 // (hw[0] * hw[1]))   # ticks per render chunk (memory)
rows_sim, rows_gz, near_s, near_g = [], [], [], []
for run in sorted(glob.glob("/home/sup/data/diffdodge/runs/v8/oracle_devCD/runs/*__oracle/attempt_*")):
    w = run.split("/")[-2].split("__")[0]
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    ts = np.array([t["t_sim"] for t in T]); P = np.array([t["p_gt"] for t in T]); V = np.array([t["v"] for t in T])
    L = [json.loads(l) for l in open(run + "/policy_io.jsonl")]
    if not L: continue
    st = np.array([r["stamp"] for r in L]); obs_gz = np.array([r["grid"] for r in L], np.float32).reshape(-1, 12, 16)
    p = np.stack([np.interp(st, ts, P[:, k]) for k in range(3)], 1)
    a = np.stack([(np.interp(st + 0.1, ts, V[:, k]) - np.interp(st - 0.1, ts, V[:, k])) / 0.2 for k in range(3)], 1)
    a = a + 0.15 * np.stack([np.interp(st, ts, V[:, k]) for k in range(3)], 1)   # thrust acc = dv/dt + drag*v
    i = idx[w]; parts = []
    for c0 in range(0, len(st), CH):
        B = min(CH, len(st) - c0); sim = DodgeSim(B, cfg, "cuda")
        sim.reset(pool["obstacles"][i:i + 1].expand(B, -1, -1), torch.as_tensor(p[c0:c0 + B], dtype=torch.float32), pool["goal"][i:i + 1].expand(B, -1))
        sim.a_act = torch.as_tensor(a[c0:c0 + B], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            parts.append(obs_to_depth(depth_proc(sim.render(), pool_k)).cpu().numpy()[:, 0])
    g_sim = np.concatenate(parts)
    g_gz = obs_to_depth(torch.from_numpy(obs_gz)).numpy()
    rows_sim.append(g_sim); rows_gz.append(g_gz)
S = np.concatenate(rows_sim); Gz = np.concatenate(rows_gz)
m = (np.minimum(S, Gz) < 4.0)
lr = np.log(Gz[m] / S[m])
print(f"render {hw} inflate={inflate}, ticks {len(S)}, near cells {m.sum()}: log(gazebo/sim) median {np.median(lr):+.3f}, p10 {np.quantile(lr,.1):+.3f}, p90 {np.quantile(lr,.9):+.3f}; |ratio-1|>0.2: {np.mean(np.abs(np.exp(lr)-1)>0.2):.3f}")
for r0, r1, name in ((0, 4, "rows 0-3 (top)"), (4, 8, "rows 4-7"), (8, 12, "rows 8-11 (bottom)")):
    mm = m[:, r0:r1]; l2 = np.log(Gz[:, r0:r1][mm] / S[:, r0:r1][mm])
    print(f"  {name}: n {mm.sum()}, median {np.median(l2):+.3f}, near in sim but far (>2x) in gazebo {np.mean(l2 > np.log(2)):.3f}, near in gazebo but far in sim {np.mean(l2 < -np.log(2)):.3f}")
def top_row(X):  # topmost row with a near (<3 m) cell among the central 8 columns; 12 if none
    near = (X[:, :, 4:12] < 3.0).any(2)
    return np.where(near.any(1), near.argmax(1), 12)
ts_, tg_ = top_row(S), top_row(Gz)
both = (ts_ < 12) & (tg_ < 12)
print(f"topmost near row (central cols), ticks with near obstacle in both: {both.sum()}; gazebo - sim rows: mean {np.mean(tg_[both]-ts_[both]):+.3f}, "
      f"gazebo lower (box looks shorter) {np.mean(tg_[both] > ts_[both]):.3f}, higher {np.mean(tg_[both] < ts_[both]):.3f}")
