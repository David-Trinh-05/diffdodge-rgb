"""Quick closed-loop diagnostics of a checkpoint on dev worlds (sim): outcome, final distance, mean speed."""
import argparse, json, math
import torch
from .depth_proc import depth_proc
from .policy import Actor
from .sim import DodgeSim, SimCfg
import dataclasses


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--t-max", type=float, default=20.0)
    a = ap.parse_args()
    dev = "cuda"
    d = torch.load(a.pool)
    obs, st, gl = d["obstacles"][: a.n].to(dev), d["start"][: a.n].to(dev), d["goal"][: a.n].to(dev)
    pol = Actor().to(dev); pol.load_state_dict(torch.load(a.ckpt, map_location=dev)); pol.eval()
    cfg = dataclasses.replace(SimCfg(), dr=False)
    sim = DodgeSim(a.n, cfg, dev); sim.reset(obs, st, gl)
    last = torch.zeros(a.n, 3, 3, device=dev)
    T = int(a.t_max * 15)
    hit_t = torch.full((a.n,), -1.0, device=dev)
    speeds, xs = [], []
    first_goal = torch.full((a.n,), -1.0, device=dev)
    for t in range(T):
        x = depth_proc(sim.render(), 4)
        act = pol(x, sim.state_vec(last, 6.0))
        clr = sim.step(act)
        last = torch.cat([last[:, 1:], act[:, None]], 1)
        hit = (clr.min(0).values <= 0) | (sim.p[:, 2] < 0.1)
        hit_t = torch.where((hit_t < 0) & hit, torch.full_like(hit_t, t / 15), hit_t)
        ing = (sim.p - sim.goal).norm(dim=-1) < 1.0
        first_goal = torch.where((first_goal < 0) & ing, torch.full_like(first_goal, t / 15), first_goal)
        speeds.append(sim.v.norm(dim=-1)); xs.append(sim.p.clone())
    sp = torch.stack(speeds); P = torch.stack(xs)
    dist_end = (P[-1] - gl).norm(dim=-1)
    print(json.dumps(dict(
        mean_speed=float(sp.mean()), max_speed=float(sp.max()),
        speed_p50_first5s=float(sp[:75].median()),
        reached_goal_sphere=int((first_goal >= 0).sum()), hit=int((hit_t >= 0).sum()),
        hit_before_goal=int(((hit_t >= 0) & ((first_goal < 0) | (hit_t < first_goal))).sum()),
        dist_end_median=float(dist_end.median()), x_end_median=float(P[-1, :, 0].median()),
        z_end_median=float(P[-1, :, 2].median()), y_abs_max_median=float(P[..., 1].abs().max(0).values.median()),
        t_first_goal_median=float(first_goal[first_goal >= 0].median()) if (first_goal >= 0).any() else None,
    ), indent=1))


if __name__ == "__main__":
    main()
