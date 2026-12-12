"""v9: sim dev success (100 dev worlds) with the Gazebo camera offset (0.33,0,0.02). python scripts/v7/sim_cam.py CKPT_DIR -> prints rate"""
import collections, pathlib, sys, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from diffdodge import eval_sim
D = "/home/sup/data/diffdodge"
pool = torch.load(f"{D}/worlds/dev_pool.pt", map_location="cpu", weights_only=True)
ids, _ = eval_sim.pool_ids(pool, "dev"); n = len(ids)
actor, cfg, meta, ck = eval_sim.load_policy(pathlib.Path(sys.argv[1]), "cuda")
cfg.cam_offset = (0.33, 0.0, 0.02)
c = collections.Counter()
for s in range(0, n, 25):
    b = tuple(pool[k][s:s + 25] for k in ("obstacles", "start", "goal"))
    for m in eval_sim.evaluate_batch(actor, b, "cuda", cfg, None, 0):
        c[m["outcome"]] += 1
print(f"{c['success'] / n:.2f}", dict(c), file=sys.stderr)
print(f"{c['success'] / n:.2f}")
