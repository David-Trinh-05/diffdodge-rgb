"""R21: which surface did the simulated crashes touch? (end positions stored by rgb_loop.py; dev worlds only)

python -m scripts.r21.crash_kind NAME ...          NAME = arm name in rgb_loop.jsonl
"""
import collections, json, sys

import numpy as np
import torch

from diffdodge import geometry as G
from diffdodge.worlds import to_tensor

D = "/home/sup/data/diffdodge/"


def touched(world, p):
    """-> (obstacle, its top, class) of the obstacle nearest to the last position."""
    P = torch.tensor(p, dtype=torch.float32)[None, None]
    d = [float(G.obstacle_sdf(P, to_tensor([dict(world, obstacles=[o])]))) for o in world["obstacles"]]
    k = int(np.argmin(d)); o = world["obstacles"][k]
    top = o["c"][2] + o["size"][2] / 2 if o["type"] == "box" else o["h"]                    # cylinders stand on the ground
    return o, top, d[k]


def main():
    L = [json.loads(l) for l in open(D + "runs/r21/rgb_loop.jsonl")]
    for name in sys.argv[1:]:
        R = {r["set"]: r for r in L if r["name"] == name and r["n"] >= 80 and "end" in r}; C = collections.Counter(); Z = []
        for s, r in R.items():
            for w, o in r["per_world"].items():
                if o != "collision":
                    continue
                W = json.load(open(f"{D}worlds_{s}/dev/{w}.json")); p = r["end"][w]; ob, top, d = touched(W, p)
                kind = "over the top" if p[2] > top - 0.1 else ("front" if p[0] < (ob["c"] if "c" in ob else ob["xy"])[0] else "side / rear")
                C[kind, "above 3 m" if p[2] > 3 else "below 3 m"] += 1; Z.append((round(p[2], 2), round(top, 2), ob["type"], kind, round(d, 2)))
        print(name, len(Z), "crashes:", {" ".join(k): v for k, v in sorted(C.items())})
        print("   (z, top, type, class, distance)", sorted(Z, reverse=True)[:12])


if __name__ == "__main__":
    main()
