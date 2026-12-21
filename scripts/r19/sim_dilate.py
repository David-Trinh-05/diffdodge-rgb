"""Sim pilot (dev worlds only): does inflating obstacles upward in the policy grid (existing dilate_up) raise box-top
clearance without costing success? v4c32, oracle depth, Gazebo camera offset, the same 120 devC+D worlds as SITL."""
import json, math, pathlib, sys
import numpy as np, torch
sys.path.insert(0, "/home/sup/DA2")
from diffdodge import eval_sim, train_bptt
from diffdodge.depth_proc import dilate_up
S = "/home/sup/data/diffdodge/runs/r19"; W = "/home/sup/data/diffdodge/worlds_devCD/dev"
pool = torch.load(f"{S}/devCD_pool.pt", map_location="cpu", weights_only=True)
actor, cfg, meta, _ = eval_sim.load_policy(pathlib.Path("/home/sup/data/diffdodge/ckpt/v4c32_s0"), "cuda")
cfg.cam_offset = (0.33, 0.0, 0.02)
exec(open(f"{S}/top_clear.py").read().split("sim = {}")[0].split("boxes = {}")[1].join(["boxes = {}", ""]) if False else "")
boxes = {}
for f in sorted(pathlib.Path(W).glob("*.json")):
    w = json.loads(f.read_text())
    boxes[w["world_id"]] = [(np.array(o["c"]), np.array(o["size"]) / 2, o.get("yaw", 0.0)) for o in w["obstacles"] if o["type"] == "box"]
def over_top(world, P, r_xy=0.30):
    out = []
    for c, h, yaw in boxes[world]:
        dx, dy = P[:, 0] - c[0], P[:, 1] - c[1]
        cy, sy = math.cos(-yaw), math.sin(-yaw)
        u, v = cy * dx - sy * dy, sy * dx + cy * dy
        inside = np.hypot(np.maximum(np.abs(u) - h[0], 0), np.maximum(np.abs(v) - h[1], 0)) <= r_xy
        sel = inside & (P[:, 2] > c[2] + h[2] - 0.3)
        if sel.any(): out.append(float((P[sel, 2] - c[2] - h[2]).min()))
    return out
for k in (0, 1, 2):
    pol = (lambda x, st, k=k: actor(dilate_up(x, k) if k else x, st))
    res, clear, zs = {"success": 0, "collision": 0, "timeout": 0}, [], []
    for s in range(0, len(pool["ids"]), 30):
        b = tuple(pool[kk][s:s + 30] for kk in ("obstacles", "start", "goal"))
        PP = []
        ev = train_bptt.evaluate(pol, *b, "cuda", sim_cfg=cfg, obs_fn=lambda d, env: (PP.append(env.p.detach().clone()), d)[1], seed=0)
        PP = torch.stack(PP).cpu().numpy()
        for i, (out, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
            res[out] = res.get(out, 0) + 1
            kk = min(int(round(t * cfg.ctl_hz)), len(PP) - 1)
            clear += over_top(pool["ids"][s + i], PP[:kk + 1, i]); zs.append(PP[:kk + 1, i, 2])
    c = np.array(clear); z = np.concatenate(zs)
    # projection: SITL passes ~0.14 m lower than sim at the median (top_clear.py: sim p50 0.531, SITL p50 0.387)
    print(f"dilate_up={k}: {res} | top passes {c.size}, clearance p10 {np.quantile(c,.1):.3f} p50 {np.median(c):.3f}, "
          f"frac<0.30 {np.mean(c<.3):.3f}, projected SITL graze frac (shift 0.14) {np.mean(c-0.14<.3):.3f} | z p50 {np.median(z):.2f}, frac z>2.5 {np.mean(z>2.5):.3f}")
