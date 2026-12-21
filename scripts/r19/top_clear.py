"""Vertical clearance when passing over box tops: sim (v4c32, oracle depth, cam 0.33) vs SITL oracle, same 120 devC+D worlds."""
import glob, json, math, pathlib, sys
import numpy as np, torch
sys.path.insert(0, "/home/sup/DA2")
from diffdodge import eval_sim, train_bptt
S = "/home/sup/data/diffdodge/runs/r19"; W = "/home/sup/data/diffdodge/worlds_devCD/dev"
from scripts.r19.eval_pilot import pool_from_dir
_, pool = pool_from_dir(W)
actor, cfg, meta, _ = eval_sim.load_policy(pathlib.Path("/home/sup/data/diffdodge/ckpt/v4c32_s0"), "cuda")
import os
CAMZ = float(os.environ.get("R19_CAMZ", "0.02"))
cfg.cam_offset = (0.33, 0.0, CAMZ)
boxes = {}
for f in sorted(pathlib.Path(W).glob("*.json")):
    w = json.loads(f.read_text())
    boxes[w["world_id"]] = [(np.array(o["c"]), np.array(o["size"]) / 2, o.get("yaw", 0.0)) for o in w["obstacles"] if o["type"] == "box"]

def over_top(world, P, r_xy=0.30):
    """per box flown over: min(z - top) while the body is within r_xy of the footprint and above the top"""
    out = {}
    for j, (c, h, yaw) in enumerate(boxes[world]):
        dx, dy = P[:, 0] - c[0], P[:, 1] - c[1]
        cy, sy = math.cos(-yaw), math.sin(-yaw)
        u, v = cy * dx - sy * dy, sy * dx + cy * dy
        ex, ey = np.maximum(np.abs(u) - h[0], 0), np.maximum(np.abs(v) - h[1], 0)
        inside = np.hypot(ex, ey) <= r_xy
        top = c[2] + h[2]
        sel = inside & (P[:, 2] > top - 0.3)
        if sel.any():
            out[j] = float((P[sel, 2] - top).min())
    return out

sim = {}
n = len(pool["ids"])
for s in range(0, n, 30):
    b = tuple(pool[k][s:s + 30] for k in ("obstacles", "start", "goal"))
    PP = []
    ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg, obs_fn=lambda d, env: (PP.append(env.p.detach().clone()), d)[1], seed=0)
    PP = torch.stack(PP).cpu().numpy()
    for i, (out, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
        k = min(int(round(t * cfg.ctl_hz)), len(PP) - 1)
        sim[pool["ids"][s + i]] = over_top(pool["ids"][s + i], PP[:k + 1, i])
sitl = {}
for run in glob.glob("/home/sup/data/diffdodge/runs/v8/oracle_devCD/runs/*__oracle/attempt_*"):
    w = run.split("/")[-2].split("__")[0]
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    P = np.array([t["p_gt"] for t in T if t.get("mode") == "policy"])
    if len(P): sitl[w] = over_top(w, P)
a, b2 = [], []
for w in sorted(set(sim) & set(sitl)):
    for j in set(sim[w]) & set(sitl[w]):
        a.append(sim[w][j]); b2.append(sitl[w][j])
a, b2 = np.array(a), np.array(b2)
allsim = np.array([v for d in sim.values() for v in d.values()]); allsitl = np.array([v for d in sitl.values() for v in d.values()])
q = [.05, .1, .25, .5]
print(f"box-top passes: sim {allsim.size}, SITL {allsitl.size}, same (world, box) {a.size}")
print("sim  z-top quantiles", np.round(np.quantile(allsim, q), 3), " frac < 0.30:", np.mean(allsim < .3).round(3))
print("SITL z-top quantiles", np.round(np.quantile(allsitl, q), 3), " frac < 0.30:", np.mean(allsitl < .3).round(3))
print("paired (same box): median SITL - sim %.3f m, p10 %.3f, p90 %.3f" % (np.median(b2 - a), np.quantile(b2 - a, .1), np.quantile(b2 - a, .9)))
json.dump(dict(sim=allsim.tolist(), sitl=allsitl.tolist(), paired_sim=a.tolist(), paired_sitl=b2.tolist()),
          open(f"{S}/top_clear_v4c32_devCD.json" if CAMZ == 0.02 else f"{S}/top_clear_v4c32_devCD_camz{round(CAMZ * 100)}.json", "w"))
