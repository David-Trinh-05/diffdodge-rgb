"""R19: how well the sim predicts the real SITL RGB arm (v4c32 + DA2 ft_v3b + conformal a 0.05) on devF/G/H:
conformal-shrink proxy vs Gazebo-camera oracle sim, aggregate and per world."""
import glob, json
from scripts.r19.eval_pilot import D
ARM = {"devF": "rgb_gauss", "devG": "rgb_gauss", "devH": "rgb_clean"}  # the DA2 + a 0.05 arm of each batch
sitl = {}
for s, arm in ARM.items():
    for f in glob.glob(str(D / f"runs/v10/{s}/results/*__{arm}.json")):
        r = json.load(open(f)); sitl[r["world_id"]] = (s, r["outcome"] == "success")
px = {r["ckpt"]: r["per_world"] for r in map(json.loads, open(D / "runs/r19/conf_proxy.jsonl"))
      if r.get("alpha", "0.05") == "0.05"}["v4c32_s0"]
orc = {}
for r in map(json.loads, open(D / "runs/r19/eval_pilot.jsonl")):
    if r["ckpt"] == "v4c32_s0" and r.get("cam") == [0.33, 0.0, 0.26] and r["set"] in ARM:
        orc.update(r["per_world"])
for s in list(ARM) + ["all"]:
    W = [w for w in sitl if s == "all" or sitl[w][0] == s]
    S = sum(sitl[w][1] for w in W)
    for name, P in (("proxy a0.05", px), ("oracle sim", orc)):
        Q = [P[w] == "success" for w in W]
        agree = sum(q == sitl[w][1] for q, w in zip(Q, W))
        print(f"{s:5s} n={len(W):3d} SITL RGB {S:3d} | {name:11s} {sum(Q):3d}, per-world agreement {agree}/{len(W)}")
# alpha 0.1: devF arm rgb_ppo was DA2 + conformal a 0.1 (v4c32)
s1 = {}
for f in glob.glob(str(D / "runs/v10/devF/results/*__rgb_ppo.json")):
    r = json.load(open(f)); s1[r["world_id"]] = r["outcome"] == "success"
p1 = {r["ckpt"]: r["per_world"] for r in map(json.loads, open(D / "runs/r19/conf_proxy.jsonl")) if r.get("alpha") == "0.1"}["v4c32_s0"]
Q = [p1[w] == "success" for w in s1]
print(f"devF  n={len(s1):3d} SITL RGB a0.1 {sum(s1.values()):3d} | proxy a0.1  {sum(Q):3d}, per-world agreement {sum(q == s1[w] for q, w in zip(Q, s1))}/{len(s1)}")
