"""R21: is the picture part worse in real PX4 flights than in the RGB simulator? (dev worlds only)

The simulator was up to 16 points too optimistic for the current RGB system. This compares, tick by tick, the 12x16 grid the policy
received with the true grid at the same pose:
  sitl ROOT SYSTEM : grid from policy_io.jsonl (margin already applied), truth rendered at the logged position; attitude rebuilt from
                     the measured acceleration. Run it on the true-depth arm as well: its error is the floor of this method.
  sim SET SPEC     : the same numbers inside the simulator (rgb_loop.fly), SPEC as in rgb_loop (CKPT[*V]:PERC[:MARGIN]).
Cells with a true distance below 4 m; ratio = received / true. Output: runs/r21/flight_grid_error.jsonl

python -m scripts.r21.flight_grid_error sitl $D/runs/r19/devI rgb_ppo
python -m scripts.r21.flight_grid_error sim devI r19_camz26c38_s0:da2:0.1
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.worlds import to_tensor
from scripts.r19.analyze_devI import load
from scripts.r21 import rgb_render as rr

D = Path("/home/sup/data/diffdodge"); CAM = np.array([0.33, 0, 0.26]); DEV = "cuda" if torch.cuda.is_available() else "cpu"; BANDS = ((0, 2.0), (2.0, 3.0), (3.0, 3.4), (3.4, 4.5))


def poses(run):
    """Policy ticks of one flight: (stamp, position, rotation, grid) until the end of the policy phase."""
    T = [t for t in map(json.loads, open(run / "trace.jsonl")) if t.get("p_gt") is not None and t.get("v") is not None]
    P = [json.loads(l) for l in open(run / "policy_io.jsonl")]
    t, p, v = (np.array([r[k] for r in T], float) for k in ("t_sim", "p_gt", "v")); keep = np.r_[True, np.diff(t) > 0]; t, p, v = t[keep], p[keep], v[keep]
    out = []
    for q in P:
        s = q["stamp"]; k = (t > s - .08) & (t < s + .08)
        if k.sum() < 3 or np.ptp(t[k]) < .05: continue
        a = np.polyfit(t[k] - s, v[k], 1)[0]; f = np.clip(a, [-8, -8, -6], [8, 8, 6]) + [0, 0, 9.81]; z = f / np.linalg.norm(f)
        y = np.cross(z, [1.0, 0, 0]); y /= np.linalg.norm(y); R = np.stack([np.cross(y, z), y, z], -1)
        out.append((s, np.array([np.interp(s, t, p[:, i]) for i in range(3)]), R, 3 / (np.array(q["grid"], np.float32).reshape(12, 16) + 0.6)))
    return out


def table(name, alt, got, true, extra=""):
    rec = dict(name=name); print(f"== {name}: {len(alt)} pictures {extra}")
    for lo, hi in BANDS + ((0, 9),):
        k = (alt >= lo) & (alt < hi); m = true[k] < 4; r = (got[k] / true[k])[m]
        if len(r) < 200: continue
        n = true[k] < 2; rn = (got[k] / true[k])[n]
        rec[f"{lo}-{hi}"] = dict(n=int(k.sum()), cover=float(np.mean(r <= 1.0)), over12=float(np.mean(r > 1.2)), over15=float(np.mean(r > 1.5)), median=float(np.median(r)), over15_2m=float(np.mean(rn > 1.5)) if len(rn) else None)
        print(f"   z {lo}-{hi}: {k.sum():6d} pictures | ratio median {np.median(r):.2f}  > 1.0x {np.mean(r > 1.0):.3f}  > 1.2x {np.mean(r > 1.2):.3f}  > 1.5x {np.mean(r > 1.5):.3f} | true < 2 m: > 1.5x {np.mean(rn > 1.5) if len(rn) else float('nan'):.3f}")
    open(D / "runs/r21/flight_grid_error.jsonl", "a").write(json.dumps(rec) + "\n")


def main():
    mode, a, b = sys.argv[1:4]; torch.set_grad_enabled(False); A, G, Y = [], [], []
    if mode == "sitl":
        every = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        for w, r in sorted(load(a)[b].items()):
            if r["outcome"] == "infra_error": continue
            world = json.loads((D / f"worlds_{sys.argv[5] if len(sys.argv) > 5 else 'devI'}/dev/{w}.json").read_text()); Q = poses(Path(a) / r["run_dir"])[::every]
            if not Q: continue
            o = to_tensor([world]).to(DEV)
            for i in range(0, len(Q), 8):
                q = Q[i:i + 8]; R = torch.tensor(np.stack([x[2] for x in q]), dtype=torch.float32, device=DEV); c = torch.tensor(np.stack([x[1] + x[2] @ CAM for x in q]), dtype=torch.float32, device=DEV)
                Y.append(obs_to_depth(depth_proc(rr.depth_only(c, R, o.expand(len(q), -1, -1)), 20))[:, 0].cpu().numpy()); G.append(np.stack([x[3] for x in q])); A += [x[1][2] for x in q]
        table(f"sitl {Path(a).name} {b}", np.array(A), np.concatenate(G), np.concatenate(Y))
        return
    from diffdodge import eval_sim
    from scripts.r21 import rgb_loop as L
    ck, pk, al = (b.split(":") + [""])[:3]; ck, _, v = ck.partition("*"); actor, cfg, _, _ = eval_sim.load_policy(D / "ckpt" / ck, "cuda"); perc = L.perception(pk); shade = L.load_shade(); W = L.load_worlds(a); O = []

    def keep(t, k, grid, gt, sim):
        if t % 3 == 0: A.append(sim.p[k, 2].cpu().numpy()); G.append(grid.cpu().numpy()); Y.append(gt.cpu().numpy())
    for i in range(0, len(W), 40): O += L.fly(W[i:i + 40], actor, cfg, perc, L.margin(al), shade, v_cmd=float(v or 3), keep=keep)[0]
    table(f"sim {a} {b}", np.concatenate(A), np.concatenate(G), np.concatenate(Y), f"success {O.count('success')}/{len(O)}")


if __name__ == "__main__":
    main()
