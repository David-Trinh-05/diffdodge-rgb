"""Reference distribution of policy inputs/outputs in the sim (dev pool), for comparison with SITL runs
(diffdodge_ros/analyze_run.py --sim-ref). Statistics over steps before collision/goal.

python -m diffdodge.sim_ref --ckpt CKPT --pool dev_pool.pt --out sim_ref.json [--dr 1]
"""
import argparse, dataclasses, json
from pathlib import Path
import torch
from .depth_proc import depth_proc, obs_to_depth
from .policy import Actor
from .sim import DodgeSim, SimCfg, parse_cam_offset
from .train_bptt import pool_of


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--dr", type=int, default=1)
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--cam-offset", type=parse_cam_offset, metavar="X,Y,Z")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.load(a.pool)
    obs, st, gl = d["obstacles"][: a.n].to(dev), d["start"][: a.n].to(dev), d["goal"][: a.n].to(dev)
    pol = Actor().to(dev); pol.load_state_dict(torch.load(a.ckpt, map_location=dev)); pol.eval()
    cfg = dataclasses.replace(SimCfg(), dr=bool(a.dr))
    meta = Path(a.ckpt).with_name("policy.json")
    if a.cam_offset is not None:
        cfg.cam_offset = a.cam_offset
    elif meta.is_file():
        cfg.cam_offset = (json.loads(meta.read_text()).get("sim_cfg") or {}).get("cam_offset", 0.10)
    sim = DodgeSim(obs.shape[0], cfg, dev, 0); sim.reset(obs, st, gl)
    pool, a_max = pool_of(cfg), cfg.a_max_xy
    last = torch.zeros(obs.shape[0], 3, 3, device=dev)
    alive = torch.ones(obs.shape[0], dtype=torch.bool, device=dev)
    A, M, G, Z = [], [], [], []
    for _ in range(int(a.t_max * cfg.ctl_hz)):
        x = depth_proc(sim.render(), pool)
        act = pol(x, sim.state_vec(last, a_max))
        clr = sim.step(act)
        last = torch.cat([last[:, 1:], act[:, None]], 1)
        A.append(act); M.append(alive.clone()); Z.append(sim.p[:, 2].clone())
        G.append(obs_to_depth(x)[alive].flatten())
        alive &= ~((clr.min(0).values <= 0) | (sim.p[:, 2] < 0.1) | ((sim.p - sim.goal).norm(dim=-1) < 1.0))
        if not alive.any():
            break
    A, M, Z = torch.stack(A), torch.stack(M), torch.stack(Z)        # [T,B,3], [T,B]
    m2 = M[1:] & M[:-1]
    da = (A[1:] - A[:-1]).abs()[m2]
    flips = ((torch.sign(A[1:, :, 2]) != torch.sign(A[:-1, :, 2])) & m2).sum() / (m2.sum() / cfg.ctl_hz)
    g = torch.cat(G)
    am = A[M]
    sat = ((am[:, :2].norm(dim=-1) >= 5.9) | (am[:, 2].abs() >= 2.95)).float().mean()
    out = dict(ckpt=a.ckpt, dr=bool(a.dr), cam_offset=cfg.cam_offset, n=int(obs.shape[0]),
               grid_frac_le031=float((g <= 0.31).float().mean()), grid_frac_lt1=float((g < 1).float().mean()),
               grid_frac_sky=float((g >= 19.9).float().mean()),
               abs_a=am.abs().mean(0).tolist(), abs_da=da.mean(0).tolist(), sat_frac=float(sat),
               az_sign_flips_per_s=float(flips), z_p50=float(Z[M].median()), z_p95=float(Z[M].quantile(0.95)))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
