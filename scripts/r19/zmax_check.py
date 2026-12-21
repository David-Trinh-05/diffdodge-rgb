"""R19: max altitude per flight in sim (Gazebo camera) on the 480 dev worlds, to check headroom under the 4 m scoring
rule given the measured SITL vertical overshoot over the actuator model (+0.11 m median, +0.24 m p90)."""
import json, os, sys
import numpy as np, torch
from diffdodge import eval_sim, train_bptt
from scripts.r19.eval_pilot import pool_from_dir, D
CAM = tuple(float(x) for x in os.environ.get("R19_CAM", "0.33,0,0.26").split(","))
for ck in sys.argv[1:]:
    actor, cfg, meta, _ = eval_sim.load_policy(D / "ckpt" / ck, "cuda"); cfg.cam_offset = CAM
    zm, ok, kk = [], [], []
    for s in ("devB", "devCD", "devE", "devF", "devG", "devH"):
        _, pool = pool_from_dir(D / f"worlds_{s}/dev")
        for b0 in range(0, len(pool["ids"]), 30):
            b = tuple(pool[k][b0:b0 + 30] for k in ("obstacles", "start", "goal"))
            PP = []
            ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg, obs_fn=lambda d, env: (PP.append(env.p.detach().clone()), d)[1], seed=0)
            PP = torch.stack(PP).cpu().numpy()
            for i, (out, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
                k = min(int(round(t * cfg.ctl_hz)), len(PP) - 1); zm.append(PP[:k + 1, i, 2].max()); ok.append(out == "success"); kk.append(f"{s}/{pool['ids'][b0 + i]}")
    (D / f"runs/r19/zmax_{ck}.json").write_text(json.dumps({k: float(z) for k, z in zip(kk, zm)}))
    zm, ok = np.array(zm), np.array(ok)
    print(f"{ck}: zmax median {np.median(zm):.2f}, p90 {np.quantile(zm, .9):.2f}, max {zm.max():.2f}; flights with zmax > 3.60: {np.sum(zm > 3.6)}, "
          f"> 3.76 (= 4 - 0.24): {np.sum(zm > 3.76)} ({np.sum((zm > 3.76) & ok)} of them successes)")
