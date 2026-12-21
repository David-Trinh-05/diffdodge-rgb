"""R19: sim evaluation (camera 0.33, standard r = 0.30) on dev worlds: outcomes, overhead collisions, box-top clearance.
python -m scripts.r19.eval_pilot CKPT_NAME [CKPT_NAME ...]  -> JSON lines in runs/r19/eval_pilot.jsonl"""
import json, os, math, pathlib, sys
import numpy as np, torch
from diffdodge import eval_sim, train_bptt
from diffdodge.geometry import obstacle_sdf
from diffdodge.worlds import to_tensor
D = pathlib.Path("/home/sup/data/diffdodge")


def pool_from_dir(path):
    worlds = [json.loads(p.read_text()) for p in sorted(pathlib.Path(path).glob("*.json"))]
    return worlds, dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                        start=torch.tensor([w["start"] for w in worlds], dtype=torch.float32),
                        goal=torch.tensor([w["goal"] for w in worlds], dtype=torch.float32))


def box_list(worlds):
    return {w["world_id"]: [(np.array(o["c"]), np.array(o["size"]) / 2, o.get("yaw", 0.0))
                            for o in w["obstacles"] if o["type"] == "box"] for w in worlds}


def over_top(boxes, P, r_xy=0.30):
    out = []
    for c, h, yaw in boxes:
        dx, dy = P[:, 0] - c[0], P[:, 1] - c[1]
        cy, sy = math.cos(-yaw), math.sin(-yaw)
        u, v = cy * dx - sy * dy, sy * dx + cy * dy
        inside = np.hypot(np.maximum(np.abs(u) - h[0], 0), np.maximum(np.abs(v) - h[1], 0)) <= r_xy
        sel = inside & (P[:, 2] > c[2] + h[2] - 0.3)
        if sel.any():
            out.append(float((P[sel, 2] - c[2] - h[2]).min()))
    return out


CAM = tuple(float(x) for x in os.environ.get("R19_CAM", "0.33,0,0.02").split(","))   # camera offset from the logged pose


def run(ckpt, pool, boxes, bs=30):
    actor, cfg, meta, _ = eval_sim.load_policy(D / "ckpt" / ckpt, "cuda")
    cfg.cam_offset = CAM
    res = dict(success=0, collision=0, timeout=0, overhead=0); clear, per = [], {}
    for s in range(0, len(pool["ids"]), bs):
        b = tuple(pool[k][s:s + bs] for k in ("obstacles", "start", "goal"))
        PP = []
        ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg,
                                 obs_fn=lambda d, env: (PP.append(env.p.detach().clone()), d)[1], seed=0)
        PP = torch.stack(PP).cpu().numpy()
        for i, (out, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
            wid = pool["ids"][s + i]; res[out] += 1; per[wid] = out
            k = min(int(round(t * cfg.ctl_hz)), len(PP) - 1)
            clear += over_top(boxes[wid], PP[:k + 1, i])
            if out == "collision":
                p = torch.as_tensor(PP[k, i]); o = b[0][i]; valid = torch.where(o[:, 0] != 0)[0]
                d = obstacle_sdf(p.expand(len(valid), 3), o[valid, None, :]); ob = o[int(valid[d.argmin()])]
                top = float(ob[3] + ob[{1: 5, 2: 6, 3: 4}[int(ob[0])]])
                res["overhead"] += int(p[2] >= 0.3 and p[2] > top - 0.3)
    c = np.array(clear)
    q = {f"clr_p{int(x * 100)}": round(float(np.quantile(c, x)), 3) for x in (0.1, 0.25, 0.5)} if c.size else {}
    return res | q | dict(n_top_passes=int(c.size), frac_below_030=round(float(np.mean(c < 0.30)), 3) if c.size else None,
                          frac_below_044=round(float(np.mean(c < 0.44)), 3) if c.size else None), per


if __name__ == "__main__":
    out = D / "runs/r19/eval_pilot.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
    names = os.environ.get("R19_SETS", "devCD,dev_pool").split(",")
    sets = {n: pool_from_dir(D / f"worlds_{n}/dev") for n in names if n != "dev_pool"}
    if "dev_pool" in names:
        dev = torch.load(D / "worlds/dev_pool.pt", map_location="cpu", weights_only=True)
        ids, _ = eval_sim.pool_ids(dev, "dev")
        devw = [json.loads(p.read_text()) for p in sorted((D / "worlds/dev").glob("*.json"))]
        if len(devw) == len(dev["obstacles"]) and [w["world_id"] for w in devw] == list(ids):
            sets["dev_pool"] = (devw, dict(dev, ids=list(ids)))
    for ck in sys.argv[1:]:
        for name, (worlds, pool) in sets.items():
            r, per = run(ck, pool, box_list(worlds))
            row = dict(ckpt=ck, set=name, n=len(pool["ids"]), cam=list(CAM)) | r
            print(json.dumps(row), flush=True)
            with out.open("a") as f:
                f.write(json.dumps(row | dict(per_world=per)) + "\n")
