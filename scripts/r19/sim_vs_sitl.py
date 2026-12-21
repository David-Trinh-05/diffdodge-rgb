"""Same 120 devC+devD worlds: v4c32 with oracle depth in the differentiable sim vs PX4 SITL (runs/v8/oracle_devCD, label 'oracle').
Compares outcomes, overhead collisions and time spent above the training altitude band (z > 2.5 m)."""
import collections, glob, json, pathlib, sys
import numpy as np, torch
sys.path.insert(0, "/home/sup/DA2")
from diffdodge import eval_sim, train_bptt
from diffdodge.geometry import obstacle_sdf
S = "/home/sup/data/diffdodge/runs/r19"
from scripts.r19.eval_pilot import pool_from_dir
_, pool = pool_from_dir("/home/sup/data/diffdodge/worlds_devCD/dev")
actor, cfg, meta, _ = eval_sim.load_policy(pathlib.Path("/home/sup/data/diffdodge/ckpt/v4c32_s0"), "cuda")
cfg.cam_offset = (0.33, 0.0, 0.02)
n = len(pool["ids"]); sim = {}
for s in range(0, n, 30):
    b = tuple(pool[k][s:s + 30] for k in ("obstacles", "start", "goal"))
    P, V = [], []
    ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg, obs_fn=lambda d, env: (P.append(env.p.detach().clone()), V.append(env.v.detach().clone()), d)[2], seed=0)
    P = torch.stack(P).cpu(); V = torch.stack(V).cpu()
    for i, (out, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
        k = min(int(round(t * cfg.ctl_hz)), len(P) - 1); z = P[:k + 1, i, 2].numpy()
        lab = out
        if out == "collision":
            p = P[k, i]; o = b[0][i]; valid = torch.where(o[:, 0] != 0)[0]
            d = obstacle_sdf(p.expand(len(valid), 3), o[valid, None, :]); ob = o[int(valid[d.argmin()])]
            top = float(ob[3] + ob[{1: 5, 2: 6, 3: 4}[int(ob[0])]])
            lab = "ground" if p[2] < 0.3 else ("overhead" if p[2] > top - 0.3 else "collision_other")
        sim[pool["ids"][s + i]] = dict(out=lab, frac_high=float((z > 2.5).mean()), zmax=float(z.max()))
# SITL: label 'oracle' traces + scored outcomes
fm = {r["world_id"]: r["class"] for r in json.load(open(f"{S}/fm_oracle_devCD.json"))["runs"] if r["system"] == "oracle"}
sitl = {}
for run in glob.glob("/home/sup/data/diffdodge/runs/v8/oracle_devCD/runs/*__oracle/attempt_*"):
    w = run.split("/")[-2].split("__")[0]
    T = [json.loads(l) for l in open(run + "/trace.jsonl")]
    z = np.array([t["p_gt"][2] for t in T if t.get("mode") == "policy"])
    if len(z) == 0: continue
    sitl[w] = dict(out=fm.get(w, "success"), frac_high=float((z > 2.5).mean()), zmax=float(z.max()))
common = sorted(set(sim) & set(sitl)); print("worlds", len(common))
for name, D in (("sim", sim), ("SITL", sitl)):
    c = collections.Counter(D[w]["out"] for w in common)
    fh = np.array([D[w]["frac_high"] for w in common]); zm = np.array([D[w]["zmax"] for w in common])
    print(f"{name:5s} outcomes {dict(c)} | time above 2.5 m: mean {fh.mean():.3f}, runs with any >2.5 m {np.mean(zm > 2.5):.2f} | zmax median {np.median(zm):.2f} p90 {np.quantile(zm, .9):.2f}")
both = collections.Counter((sim[w]["out"] == "success", sitl[w]["out"] == "success") for w in common)
print("paired (sim ok, SITL ok):", dict(both))
ov_sitl_only = [w for w in common if sitl[w]["out"] == "overhead" and sim[w]["out"] == "success"]
print("SITL overhead on worlds the sim solves:", len(ov_sitl_only), "of", sum(sitl[w]["out"] == "overhead" for w in common))
json.dump(dict(sim=sim, sitl=sitl), open(f"{S}/sim_vs_sitl.json", "w"))
