"""R21 pilot: one policy, commanded speed as an input (train worlds for training, new pilot worlds for the sweep).

The 17-value state is unchanged in size: the goal direction is multiplied by v_cmd / 3, so v_cmd = 3 m/s is exactly the old input
and the deployed policy is a valid starting point. Training draws v_cmd per flight; the loss tracks that speed.

  python -m scripts.r21.speed train --init CKPT --out DIR [--v-lo 2 --v-hi 7 --updates 1700]
  python -m scripts.r21.speed sweep NAME[=CKPT] ... [--rho 0.04,0.08,0.15 --v 3,4,5,6,7 --n 100]
"""
import argparse, json, math, pathlib, sys, time

import numpy as np
import torch

from diffdodge import train_bptt, worlds as W
from diffdodge.eval_sim import load_policy
from diffdodge.sim import DodgeSim, Z_CEIL
from scripts.r21 import dyn2                                             # R21_DYN=2 switches to the corrected motion model

D = pathlib.Path("/home/sup/data/diffdodge")
CAM = (0.33, 0.0, 0.26)
V = dict(cmd=None, lo=3.0, hi=3.0, gen=None)
_state, _reset = DodgeSim.state_vec, DodgeSim.reset


def state_vec(self, last, a_max):
    s = _state(self, last, a_max)
    c = getattr(self, "v_cmd", None)
    return s if c is None else torch.cat([s[:, :3], s[:, 3:6] * (c[:, None] / 3.0), s[:, 6:]], 1)


def reset(self, obs, start, goal):
    _reset(self, obs, start, goal)
    if V["gen"] is not None:                                          # training: a new speed command per flight
        self.v_cmd = V["lo"] + (V["hi"] - V["lo"]) * torch.rand(self.B, device=self.dev, generator=V["gen"])
        V["cmd"] = self.v_cmd


def target_velocity(p, goal, v_cruise, guide=None):
    to = goal - p.detach(); n = to.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = V["cmd"][:, None] if V["cmd"] is not None and len(V["cmd"]) == len(p) else torch.full_like(n, v_cruise)
    return to / n * torch.minimum(n, v)


DodgeSim.state_vec, DodgeSim.reset = state_vec, reset


def pilot_worlds(rho, n, seed0=910_000_000):
    """n feasible worlds of the project's own family at density rho (own seeds, no overlap with any split)."""
    out, s = [], seed0 + int(rho * 1000) * 1000
    while len(out) < n:
        rng = np.random.default_rng(s); s += 1
        w = W._world(s, "pilot", "normal", "medium", f"pilot_{s}")
        count = int(25 * 10 * rho + 0.5)
        while len(w["obstacles"]) < count:
            o = W._round_numbers(W._sample_obstacle(rng, "normal", False))
            if all(W._footprint_distance(o, x, y) >= 1.5 for x, y, _ in (W.START, W.GOAL)):
                w["obstacles"].append(o)
        if W.corridor_path(w):
            out.append(w)
    return out


@torch.no_grad()
def fly(actor, cfg, ws, v_cmd, t_max=20.0):
    obs = W.to_tensor(ws); st = torch.tensor([w["start"] for w in ws], dtype=torch.float32); go = torch.tensor([w["goal"] for w in ws], dtype=torch.float32)
    cfg.dr, cfg.r_margin, cfg.z_ceil_train, cfg.cam_offset = False, 0.0, 0.0, CAM
    V["gen"] = None; V["cmd"] = None
    B, res, mean_v, peak = 50, [], [], []
    for i in range(0, len(ws), B):
        tr = []
        def pol(x, s, tr=tr):
            tr.append(s[:, :3].clone())
            s = torch.cat([s[:, :3], s[:, 3:6] * (v_cmd / 3.0), s[:, 6:]], 1)
            return actor(x, s)
        ev = train_bptt.evaluate(pol, obs[i:i + B], st[i:i + B], go[i:i + B], "cuda", sim_cfg=cfg, t_max=t_max)
        v = torch.stack(tr).norm(dim=-1).cpu().numpy()
        for j, (o, t) in enumerate(zip(ev["outcomes"], ev["t_end"])):
            res.append(o)
            if o == "success":
                k = int(t * cfg.ctl_hz); mean_v.append(25.0 / t); peak.append(np.percentile(v[:k, j], 95))
    return res, mean_v, peak


def main():
    if sys.argv[1] == "train":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
        ap.add_argument("--v-lo", type=float, default=2.0); ap.add_argument("--v-hi", type=float, default=7.0)
        ap.add_argument("--updates", type=int, default=1700); ap.add_argument("--lr", default="3e-4"); ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--budget-min", default="90"); ap.add_argument("--z-ceil", default="3.8", help="training ceiling, m; 3.2 keeps the camera at heights the RGB network was trained on")
        ap.add_argument("--warm", type=int, default=0, help="raise the learning rate linearly over the first N updates: Adam's first step moves every weight by the full rate, "
                                                              "and 3e-4 on a finished speed policy took its dev score from 0.85 to 0 in one step")
        a = ap.parse_args()
        if a.warm:
            LR = torch.optim.lr_scheduler
            LR.CosineAnnealingLR = lambda opt, T, lo: LR.LambdaLR(opt, lambda u: min(1.0, (u + 1) / a.warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(u, T) / T))))
        V.update(lo=a.v_lo, hi=a.v_hi, gen=torch.Generator(device="cuda").manual_seed(77 + a.seed))
        train_bptt.target_velocity = target_velocity
        real_eval = train_bptt.evaluate

        def evaluate(policy, o, s, g, dev, **kw):                      # dev score = mean success at 3, 5 and 7 m/s (Gazebo camera)
            gen, V["gen"] = V["gen"], None
            r = []
            for v in (3.0, 5.0, 7.0):
                r.append(real_eval(lambda x, st, v=v: policy(x, torch.cat([st[:, :3], st[:, 3:6] * (v / 3.0), st[:, 6:]], 1)), o, s, g, dev, **kw))
            V["gen"] = gen
            print("dev at 3/5/7 m/s:", [round(x["rate"], 2) for x in r], flush=True)
            return dict(rate=sum(x["rate"] for x in r) / 3, outcomes=sum((x["outcomes"] for x in r), []), t_end=[])
        train_bptt.evaluate = evaluate
        sys.argv = ["train_bptt", "--seed", str(a.seed), "--updates", str(a.updates), "--budget-min", a.budget_min, "--device", "cuda", "--eval-every", "150",
                    "--main-pools", f"{D}/worlds/train_medium_pool.pt:0.7,{D}/worlds/train_thin_pool.pt:0.15,{D}/worlds/train_sparse_pool.pt:0.15",
                    "--dev-pool", f"{D}/worlds/dev_pool.pt", "--warm-pool", f"{D}/worlds/train_sparse_pool.pt", "--calib", f"{D}/runs/d1/calib.json",
                    "--coef-v", "4", "--barrier-range", "0.6", "--vpt-cap", "10", "--guide", "0", "--coef-speed-floor", "4", "--speed-floor", "0.5",
                    "--extra-delay", "0.12", "--curriculum-frac", "0", "--r-margin", "0.15", "--floor-after", "-1", "--lr", a.lr, "--init", a.init,
                    "--cam-offset", "0.33,0,0.26", "--z-ceil-train", a.z_ceil, "--v-cruise", "5", "--out", a.out]   # v-cruise: only the start speed here
        train_bptt.main()
        return
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("arms", nargs="+")
    ap.add_argument("--rho", default="0.04,0.08,0.15"); ap.add_argument("--v", default="3,4,5,6,7"); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args(); log = open(D / "runs/r21/speed.jsonl", "a")
    for rho in map(float, a.rho.split(",")):
        ws = pilot_worlds(rho, a.n)
        for arm in a.arms:
            name, _, ck = arm.partition("=")
            actor, cfg, _, _ = load_policy(D / "ckpt" / (ck or name), "cuda")
            for v in map(float, a.v.split(",")):
                t = time.time(); r, mv, pk = fly(actor, cfg, ws, v)
                row = dict(name=name, rho=rho, v_cmd=v, n=len(r), success=r.count("success"), collision=r.count("collision"), timeout=r.count("timeout"),
                           mean_speed=round(float(np.median(mv)), 2) if mv else None, p95_speed=round(float(np.median(pk)), 2) if pk else None)
                print(json.dumps(row), f"{time.time() - t:.0f}s", flush=True); log.write(json.dumps(row) + "\n"); log.flush()


if __name__ == "__main__":
    main()
