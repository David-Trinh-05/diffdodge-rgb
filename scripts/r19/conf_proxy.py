"""R19: crude sim proxy of the RGB conformal arm: the true depth is shrunk by the alpha = 0.05 per-bin factor
(d' = d / q(d), as applied to DA2 at deployment), Gazebo camera. Pessimistic (no DA2 over-estimates to offset the
shrink) -- only to see whether a policy stalls when obstacles look closer. 480 dev worlds."""
import json, os, sys
import numpy as np, torch
from diffdodge import eval_sim, train_bptt
from scripts.r19.eval_pilot import pool_from_dir, D
T = json.load(open(D / "da2/conformal_ft_v3b_a02.json"))
ALPHA = os.environ.get("R19_ALPHA", "0.05")
BINS = torch.tensor(T["bins"]); Q = torch.tensor(T[ALPHA])
def shrink(d, env):
    idx = (torch.bucketize(d.clamp(max=98.0), BINS.to(d.device), right=True) - 1).clamp(0, len(Q) - 1)
    return d / Q.to(d.device)[idx]
for ck in sys.argv[1:]:
    actor, cfg, meta, _ = eval_sim.load_policy(D / "ckpt" / ck, "cuda"); cfg.cam_offset = (0.33, 0.0, 0.26)
    tot = dict(success=0, collision=0, timeout=0); per = {}
    for s in ("devB", "devCD", "devE", "devF", "devG", "devH"):
        _, pool = pool_from_dir(D / f"worlds_{s}/dev")
        for b0 in range(0, len(pool["ids"]), 30):
            b = tuple(pool[k][b0:b0 + 30] for k in ("obstacles", "start", "goal"))
            ev = train_bptt.evaluate(actor, *b, "cuda", sim_cfg=cfg, obs_fn=shrink, seed=0)
            for i, o in enumerate(ev["outcomes"]):
                tot[o] += 1; per[pool["ids"][b0 + i]] = o
    print(json.dumps(dict(ckpt=ck, proxy=f"conformal a{ALPHA} on true depth", **tot)), flush=True)
    with open(D / "runs/r19/conf_proxy.jsonl", "a") as f:
        f.write(json.dumps(dict(ckpt=ck, alpha=ALPHA, **tot, per_world=per)) + "\n")
