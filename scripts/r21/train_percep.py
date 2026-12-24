"""R21 pilot: train the RGB -> policy-grid network inside the closed loop.

Flights run in the differentiable simulator (random train worlds, dynamics randomisation). Every tick renders the RGB
picture and the true grid at the poses the policy actually reaches with the network's own answers (on-policy), stores them in a ring
buffer, and takes gradient steps on random buffer samples. Asymmetric loss as in TinyGrid (too far costs w_far x more).
Selection/report: 476 real Gazebo flight frames (capture_flight/dev) -- never used for training here.

Half of the flights use the deployed 3 m/s policy, half the speed-conditioned one at 3-7 m/s. A quarter of every batch are
stored Gazebo pictures, so the network cannot drift to details of our renderer.

python -m scripts.r21.train_percep --h 1 --init $DATA/da2/r21_off_h/best.pt --out $DATA/da2/r21_loop_h --minutes 60
"""
import argparse, json, math, os, pathlib, time

import torch

from diffdodge import eval_sim, tinygrid
from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.geometry import obstacle_sdf
from diffdodge.sim import DodgeSim
from diffdodge.train_bptt import random_starts
from diffdodge.policy import Actor
from scripts.r21 import rgb_render as rr, tinygrid_h as th
from scripts.r21.fit_shade import load_shade

D = pathlib.Path("/home/sup/data/diffdodge")
CAM = torch.tensor([0.33, 0.0, 0.26])


def augment(rgb):
    """Photometric jitter per picture (as TinyGrid) + sensor noise. uint8 in, uint8 out."""
    B, dev = rgb.shape[0], rgb.device
    g = 1 + 0.25 * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)
    b = 20 * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)
    s = 2.0 * torch.rand(B, 1, 1, 1, device=dev)
    return (rgb.float() * g + b + s * torch.randn_like(rgb, dtype=torch.float32)).round().clamp(0, 255).to(torch.uint8)


def gazebo_store():
    """Training captures (uint8, RAM) with their recovered ground planes, and the 476 dev flight frames."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    out = {}
    for k, v in torch.load(D / "runs/r21/planes.pt", weights_only=False).items():
        X = np.empty((len(v["files"]), rr.H, rr.W, 3), np.uint8)
        def rd(i, X=X, v=v): X[i] = np.asarray(Image.open(v["files"][i]).convert("RGB"))
        with ThreadPoolExecutor(6) as ex: list(ex.map(rd, range(len(X))))
        out[k] = dict(v, rgb=torch.from_numpy(X))
    return out


@torch.no_grad()
def eval_gz(model, dv):
    """Gazebo flight frames, never trained on: all frames, and those that show the ground."""
    was = model.training; r = th.evaluate(model, dv, noise=True); k = dv["share"] >= .1
    g = th.evaluate(model, dict(rgb=dv["rgb"][k], obs=dv["obs"][k], plane=dv["plane"][k]), noise=True); model.train(was)
    f = lambda m: {q: round(v, 3) for q, v in m.items() if q != "n"}
    return dict(gz=f(r), gz_ground=f(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--init", required=True); ap.add_argument("--h", type=int, default=1); ap.add_argument("--policy", default="r19_camz26c38_s0")
    ap.add_argument("--fast", default="r21_speed_s0"); ap.add_argument("--gz", type=int, default=12, help="stored Gazebo pictures per batch")
    ap.add_argument("--envs", type=int, default=16); ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=120); ap.add_argument("--buf", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--w-far", type=float, default=3.0)
    ap.add_argument("--teacher-frac", type=float, default=0.25, help="fraction of flights steered with the true depth")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-min", type=float, default=6)
    a = ap.parse_args()
    dev = "cuda"; torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(4200 + a.seed); cg = torch.Generator().manual_seed(4300 + a.seed)
    shade, off = load_shade(), CAM.to(dev)
    pools = [(torch.load(D / f"worlds/train_{n}_pool.pt", map_location="cpu"), w) for n, w in (("medium", 0.7), ("thin", 0.2), ("sparse", 0.1))]
    actor, cfg, _, _ = eval_sim.load_policy(D / "ckpt" / a.policy, dev)
    cfg.dr, cfg.r_margin, cfg.z_ceil_train = True, 0.0, 0.0
    fast = Actor(a_max_xy=cfg.a_max_xy, a_max_z=cfg.a_max_z)
    fast.load_state_dict(torch.load(D / "ckpt" / a.fast / "best.pt", map_location="cpu", weights_only=True)); fast = fast.to(dev).eval()
    model = th.TinyGridH(bool(a.h))
    model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    model = model.to(dev).train()
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr * 0.3}, {"params": model.head.parameters(), "lr": a.lr}], weight_decay=1e-4)
    base = [g["lr"] for g in opt.param_groups]
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    student = th.TinyGridH(bool(a.h)).to(dev).eval()
    store = gazebo_store(); gz, dv = store["train"], store["dev"]; usable = torch.nonzero(gz["share"] > .02).flatten()
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    class Group:                                                       # flights that reset together; groups are staggered
        def __init__(self, k):
            self.sim = DodgeSim(a.envs, cfg, dev, seed=100 * a.seed + k); self.t = a.horizon; self.t0 = k * a.horizon // a.groups; self.fast = k % 2 == 1

        def reset(self):
            which = torch.multinomial(torch.tensor([w for _, w in pools]), a.envs, replacement=True, generator=cg)
            rows = [(pools[int(j)][0], int(torch.randint(0, len(pools[int(j)][0]["start"]), (1,), generator=cg))) for j in which]
            obs, st, go = (torch.stack([p[k][i] for p, i in rows]).to(dev) for k in ("obstacles", "start", "goal"))
            self.mat = torch.randint(0, 8, obs.shape[:2], device=dev, generator=gen)
            rs = random_starts(obs, st, go, gen)
            use = torch.rand(a.envs, device=dev, generator=gen) < 0.6
            self.sim.reset(obs, torch.where(use[:, None], rs, st), go)
            self.sim.v = torch.cat([3.0 * torch.rand(a.envs, 1, device=dev, generator=gen) * use[:, None], torch.zeros(a.envs, 2, device=dev)], -1)
            self.obs, self.last, self.t = obs, torch.zeros(a.envs, 3, 3, device=dev), 0
            self.k = (3.0 + 4.0 * torch.rand(a.envs, 1, device=dev, generator=gen)) / 3.0      # commanded speed / 3 m/s
            self.teacher = torch.rand(a.envs, device=dev, generator=gen) < a.teacher_frac
            self.dead = torch.zeros(a.envs, dtype=torch.bool, device=dev)

    G = [Group(k) for k in range(a.groups)]
    for g in G:
        g.reset(); g.t = g.t0
    X = torch.empty(a.buf, rr.H, rr.W, 3, dtype=torch.uint8, device=dev); Y = torch.empty(a.buf, 1, 12, 16, device=dev); Q = torch.empty(a.buf, 3, device=dev)
    n = ptr = it = 0; t0 = time.time(); next_eval = 0.0; best = None; run = None
    print(json.dumps(dict(start=True, **eval_gz(model.eval(), dv))), flush=True); model.train()
    while time.time() - t0 < a.minutes * 60:
        frac = (time.time() - t0) / (a.minutes * 60)
        for q, lr in zip(opt.param_groups, base):
            q["lr"] = lr * min(1.0, it / 200 + 0.05) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02)
        g = G[it % len(G)]
        with torch.no_grad():
            if g.t >= a.horizon:
                g.reset()
            s = g.sim; R = s.body_R()
            rgb, z = rr.render(s.p + off, R, g.obs, g.mat, shade)
            gt = depth_proc(z, 20)
            if it % 20 == 0:
                student.load_state_dict(ema)
            pl = th.plane_of_state(R, s.p[:, 2] + CAM[2])
            x = torch.where(g.teacher[:, None, None, None], gt, student(rgb, th.jitter(pl)))
            st = s.state_vec(g.last, cfg.a_max_xy)
            act = fast(x, torch.cat([st[:, :3], st[:, 3:6] * g.k, st[:, 6:]], 1)) if g.fast else actor(x, st)
            clr = s.step(act).min(0).values
            g.last = torch.cat([g.last[:, 1:], act[:, None]], 1); g.t += 1
            ok = ~g.dead                                               # frames up to (not beyond) a crash or the goal
            g.dead |= (clr < -0.1) | (s.p[:, 2] < 0.2) | (s.p[:, 2] > 4.3) | ((s.p - s.goal).norm(dim=-1) < 0.5)
            k = torch.nonzero(ok).flatten()
            if len(k):
                j = (ptr + torch.arange(len(k), device=dev)) % a.buf
                X[j], Y[j], Q[j] = rgb[k], gt[k], pl[k]; ptr = (ptr + len(k)) % a.buf; n = min(a.buf, n + len(k))
        it += 1
        if n < 512:
            continue
        for _ in range(a.steps):
            j = torch.randint(0, n, (a.batch - a.gz,), device=dev); i = usable[torch.randint(0, len(usable), (a.gz,))]
            xb = augment(torch.cat([X[j], gz["rgb"][i].to(dev)])); yb = torch.cat([Y[j], gz["obs"][i].to(dev)])
            pb = th.jitter(torch.cat([Q[j], gz["plane"][i].to(dev)]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = model(xb, pb)
            loss = tinygrid.asym_huber(pr.float(), yb, a.w_far)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        run = float(loss) if run is None else 0.98 * run + 0.02 * float(loss)
        d = min(0.999, (1 + it) / (10 + it))
        for k, v in model.state_dict().items():
            ema[k].mul_(d).add_(v, alpha=1 - d) if v.is_floating_point() else ema[k].copy_(v)
        if time.time() - t0 > next_eval:
            next_eval += a.eval_min * 60
            student.load_state_dict(ema)
            r = dict(it=it, min=round((time.time() - t0) / 60, 1), loss=round(run, 4), **eval_gz(student, dv))
            j = torch.randint(0, n, (256,), device=dev)
            with torch.no_grad():
                r["sim"] = {k: round(v, 3) for k, v in tinygrid.grid_metrics(torch.cat([student(X[i], th.jitter(Q[i])) for i in j.split(64)]), Y[j]).items() if k != "n"}
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            torch.save(ema, os.path.join(a.out, "last.pt"))
    torch.save(ema, os.path.join(a.out, "best.pt"))
    json.dump(dict(arch="tinygrid_h" if a.h else "tinygrid", in_hw=tinygrid.IN_HW, r21="on-policy RGB in the differentiable sim", args=vars(a), iters=it), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    student.load_state_dict(ema)
    print(json.dumps(dict(final=True, it=it, **eval_gz(student, dv))), flush=True)


if __name__ == "__main__":
    main()
