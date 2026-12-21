"""R19: vertical execution residual at box-top passes (SITL oracle, devC+devD = runs/v8/oracle_devCD).
For each pass over a box top, replay the sim actuator model (scripts/v7/replay_dyn.predict) over the 1 s before the
moment of minimum top clearance, and compare predicted vs actual height. Also split by commanded |a_xy| (lift loss)."""
import glob, json, math, sys
import numpy as np
sys.path.insert(0, "/home/sup/DA2/scripts/v7")
from replay_dyn import predict, K0, DELAY0, TAU0, DRAG0
W = "/home/sup/data/diffdodge/worlds_devCD/dev"
boxes = {}
for f in glob.glob(f"{W}/*.json"):
    w = json.load(open(f)); boxes[w["world_id"]] = [(np.array(o["c"]), np.array(o["size"]) / 2, o.get("yaw", 0.0)) for o in w["obstacles"] if o["type"] == "box"]
res, axy_pass, clr = [], [], []
for f in glob.glob("/home/sup/data/diffdodge/runs/v8/oracle_devCD/runs/*/attempt_*/trace.jsonl"):
    wid = f.split("/")[-3].split("__")[0]
    L = [json.loads(l) for l in open(f)]; L = [r for r in L if r.get("mode") == "policy"]
    if len(L) < 100: continue
    t = np.array([r["t_sim"] for r in L]); p = np.array([r["p_gt"] for r in L]); v = np.array([r["v"] for r in L]); a = np.array([r["a_cmd"] for r in L])
    for c, h, yaw in boxes[wid]:
        dx, dy = p[:, 0] - c[0], p[:, 1] - c[1]; cy, sy = math.cos(-yaw), math.sin(-yaw)
        u, vv = cy * dx - sy * dy, sy * dx + cy * dy
        inside = np.hypot(np.maximum(np.abs(u) - h[0], 0), np.maximum(np.abs(vv) - h[1], 0)) <= 0.30
        sel = np.flatnonzero(inside & (p[:, 2] > c[2] + h[2] - 0.3))
        if not sel.size: continue
        i = sel[np.argmin(p[sel, 2])]; ts = t[i] - 1.0
        if ts < t[0] + 0.6: continue
        e_model, _ = predict(t, p, v, a, ts, K0, DELAY0, TAU0, DRAG0, win=1.0)   # predicted - actual at t[i]
        j0 = np.searchsorted(t, ts)
        res.append(-e_model[2]); clr.append(p[i, 2] - c[2] - h[2])
        axy_pass.append(np.linalg.norm(a[j0:i + 1, :2], axis=1).max())
res, axy_pass, clr = map(np.array, (res, axy_pass, clr))
print(f"box-top passes {res.size}: actual - predicted z after 1 s: median {np.median(res):+.3f} m, p10 {np.quantile(res,.1):+.3f}, p90 {np.quantile(res,.9):+.3f}")
for lo, hi in ((0, 3), (3, 5), (5, 99)):
    s = (axy_pass >= lo) & (axy_pass < hi)
    if s.any(): print(f"  max |a_xy cmd| in window [{lo},{hi}) m/s2: n={s.sum()}, residual median {np.median(res[s]):+.3f}, clearance median {np.median(clr[s]):.3f}, frac<0.30 {np.mean(clr[s]<.3):.2f}")
print(f"  passes with clearance < 0.30: residual median {np.median(res[clr<.3]):+.3f} (n={np.sum(clr<.3)}); >= 0.30: {np.median(res[clr>=.3]):+.3f}")
