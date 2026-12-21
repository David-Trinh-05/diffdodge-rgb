"""R19: where do the sim timeouts happen (Gazebo camera)? Final x progress, z, distance to goal, and whether the
drone is pressed against the training ceiling, for each timeout on the given dev sets."""
import os, sys, json
import numpy as np, torch
from diffdodge import eval_sim, train_bptt
from scripts.r19.eval_pilot import pool_from_dir, D
CAM = tuple(float(x) for x in os.environ.get("R19_CAM", "0.33,0,0.26").split(","))
for ck in sys.argv[1:]:
    actor, cfg, meta, _ = eval_sim.load_policy(D / "ckpt" / ck, "cuda"); cfg.cam_offset = CAM
    rows = []
    for s in ("devCD", "devF", "devG", "devH"):
        _, pool = pool_from_dir(D / f"worlds_{s}/dev")
        for b0 in range(0, len(pool["ids"]), 30):
            b = tuple(pool[k][b0:b0 + 30] for k in ("obstacles", "start", "goal"))
            PP = []
            ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg, obs_fn=lambda d, env: (PP.append(env.p.detach().clone()), d)[1], seed=0)
            PP = torch.stack(PP).cpu().numpy()
            for i, out in enumerate(ev["outcomes"]):
                if out != "timeout": continue
                P = PP[:, i]; g = b[2][i].numpy()
                rows.append(dict(x=P[-1, 0], z=P[-1, 2], dgoal=float(np.linalg.norm(P[-1] - g)), zmax=P[:, 2].max(),
                                 high=float((P[:, 2] > 3.0).mean()), last5_dx=P[-1, 0] - P[-75, 0] if len(P) > 75 else np.nan))
    if not rows: print(ck, "no timeouts"); continue
    x = np.array([r["x"] for r in rows]); z = np.array([r["z"] for r in rows]); dg = np.array([r["dgoal"] for r in rows])
    hi = np.array([r["high"] for r in rows]); dx5 = np.array([r["last5_dx"] for r in rows])
    print(f"{ck}: {len(rows)} timeouts on devCD+F+G+H | final dist to goal median {np.median(dg):.1f} m (< 3 m: {np.mean(dg < 3):.2f}) | "
          f"final z median {np.median(z):.2f} (z > 2.8: {np.mean(z > 2.8):.2f}) | time above 3.0 m median {np.median(hi):.2f} | "
          f"x progress in last 5 s median {np.nanmedian(dx5):.2f} m (< 1 m: {np.nanmean(dx5 < 1):.2f})")
