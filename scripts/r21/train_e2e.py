"""R21 rung B: long end-to-end training, RGB picture -> acceleration, through the differentiable flight.

Same learning rule as the pilot (train_rgb_bptt.py --e2e 1): the picture is rendered without gradient, dL/d(grid) of every
step comes from the backward pass through the flight and is replayed through the network next to the supervised loss.
Added for the long run:
  - 12 stored Gazebo pictures next to every 48 rendered ones in the supervised loss, so the network cannot drift to our renderer
  - state.pt every --save-every updates and on SIGTERM/SIGINT; the same command resumes it (the GPU can be lent to a SITL set)
  - every --eval-every updates: 100 worlds of the training dev set at 5 m/s with RGB, and the Gazebo flight frames
The last checkpoint is the result (cosine schedule); the dev numbers are only for watching and for choosing between seeds.

python -m scripts.r21.train_e2e --out $DATA/ckpt/r21_e2eL_s0 --updates 600 --seed 0
"""
import argparse, copy, json, math, os, signal, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from diffdodge import tinygrid
from diffdodge.depth_proc import obs_to_depth
from diffdodge.eval_sim import load_policy
from diffdodge.losses import LossCfg, bptt_loss
from diffdodge.sim import DodgeSim
from diffdodge.train_bptt import random_starts, sha256_state
from scripts.r21 import rgb_loop as RL, tinygrid_h as th
from scripts.r21.fit_shade import load_shade
from scripts.r21.train_percep import augment, eval_gz
from scripts.r21.train_rgb_bptt import D, OFF, see

STOP = []


def rd(q):
    return np.asarray(Image.open(q).convert("RGB"))


class Pictures:
    """Stored pictures read from their own files when asked for (same pixels as the 1.1 GB copy used before 2026-12-23, without the disk space)."""

    def __init__(self, files):
        self.files, self.ex = files, ThreadPoolExecutor(3)

    def __getitem__(self, k):
        return np.stack(list(self.ex.map(rd, [self.files[int(i)] for i in k])))


def gazebo_frames(n=5000):
    """n stored Gazebo training pictures (evenly spread, ground plane known), and the 476 dev flight frames."""
    pl = torch.load(D / "runs/r21/planes.pt", weights_only=False); t, v = pl["train"], pl["dev"]
    k = torch.nonzero(t["share"] > .02).flatten(); k = k[torch.linspace(0, len(k) - 1, n).long()]
    return dict(rgb=Pictures([t["files"][int(j)] for j in k]), obs=t["obs"][k], plane=t["plane"][k]), dict(v, rgb=torch.from_numpy(np.stack([rd(q) for q in v["files"]])))


def dev_flights(actor, net, cfg, worlds, shade, v=5.0):
    g = torch.Generator(device="cuda").manual_seed(5); net.eval(); actor.eval()
    f = torch.no_grad()(lambda rgb, z, R, h: obs_to_depth(net(rgb, th.jitter(th.plane_of_state(R, h), g)))[:, 0]); f.extra, f.rgb, f.state = 0, True, True
    o = []
    for i in range(0, len(worlds), 50):
        o += RL.fly(worlds[i:i + 50], actor, copy.deepcopy(cfg), f, RL.margin(""), shade, v_cmd=v)[0]
    actor.train(); return {k: o.count(k) for k in ("success", "collision", "timeout", "ceiling")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--net", default=str(D / "da2/r21_loop_h/best.pt")); ap.add_argument("--policy", default="r21_speed_s0")
    ap.add_argument("--updates", type=int, default=600); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--lam", type=float, default=0.05); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr-net", type=float, default=1e-4)
    ap.add_argument("--v-lo", type=float, default=3.0); ap.add_argument("--v-hi", type=float, default=7.0); ap.add_argument("--gz", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=60); ap.add_argument("--save-every", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warm", type=int, default=0, help="raise both learning rates linearly over the first N updates (Adam's first step moves every weight by the full rate)")
    ap.add_argument("--stop-after", type=int, default=0, help="leave after this many updates in this process (timing tests)"); ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: STOP.append(1))
    dev = "cuda"; torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(8200 + a.seed); cg = torch.Generator().manual_seed(8300 + a.seed); shade = load_shade()
    net = th.TinyGridH(True, pretrained=False); net.load_state_dict(torch.load(a.net, map_location="cpu", weights_only=True)); net = net.to(dev)
    actor, cfg0, meta, _ = load_policy(D / "ckpt" / a.policy, dev); actor.train(); cfg = copy.deepcopy(cfg0)
    cfg.dr, cfg.r_margin, cfg.z_ceil_train, cfg.dr_extra_delay_s, cfg.cam_offset = True, 0.15, 3.8, 0.12, tuple(OFF.tolist())
    lc = LossCfg(coef_v=4.0, barrier_range=0.6, vpt_cap=10.0, coef_speed_floor=4.0, speed_floor=0.5)
    pools = [(torch.load(D / f"worlds/train_{n}_pool.pt", map_location="cpu"), w) for n, w in (("medium", 0.8), ("thin", 0.2))]
    opt = torch.optim.AdamW(actor.parameters(), a.lr); optn = torch.optim.AdamW(net.parameters(), a.lr_net, weight_decay=1e-4)
    sim = DodgeSim(a.batch, cfg, dev, seed=a.seed); state = os.path.join(a.out, "state.pt"); u = 0; spent = 0.0
    if os.path.exists(state):
        s = torch.load(state, map_location="cpu", weights_only=False)
        actor.load_state_dict(s["actor"]); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); optn.load_state_dict(s["optn"])
        gen.set_state(s["gen"]); cg.set_state(s["cg"]); torch.set_rng_state(s["rng"]); torch.cuda.set_rng_state(s["crng"]); u, spent = s["u"], s["spent"]
        print("resumed at update", u, flush=True)

    def save():
        torch.save(dict(actor=actor.state_dict(), net=net.state_dict(), opt=opt.state_dict(), optn=optn.state_dict(), gen=gen.get_state(), cg=cg.get_state(),
                        rng=torch.get_rng_state(), crng=torch.cuda.get_rng_state(), u=u, spent=spent + time.time() - t0, args=vars(a)), state + ".tmp")
        os.replace(state + ".tmp", state)
    gz, dv = gazebo_frames(); worlds = RL.load_worlds("worlds/dev")
    log = open(os.path.join(a.out, "log.jsonl"), "a"); t0 = time.time(); first = u

    def report():
        r = dict(u=u, dev=dev_flights(actor, net, cfg0, worlds, shade), **eval_gz(net.eval(), dv)); print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
    if u == 0 and not a.stop_after:
        report()
    while u < a.updates and not STOP and not (a.stop_after and u - first >= a.stop_after):
        f = (0.5 * (1 + math.cos(math.pi * u / a.updates)) * 0.98 + 0.02) * (min(1.0, (u + 1) / a.warm) if a.warm else 1.0)
        for q in opt.param_groups: q["lr"] = a.lr * f
        for q in optn.param_groups: q["lr"] = a.lr_net * f
        which = torch.multinomial(torch.tensor([w for _, w in pools]), a.batch, replacement=True, generator=cg)
        rows = [(pools[int(j)][0], int(torch.randint(0, len(pools[int(j)][0]["start"]), (1,), generator=cg))) for j in which]
        obs, st, go = (torch.stack([p[k][i] for p, i in rows]).to(dev) for k in ("obstacles", "start", "goal"))
        mat = torch.randint(0, 8, obs.shape[:2], device=dev, generator=gen)
        rs = random_starts(obs, st, go, gen); use = torch.rand(a.batch, device=dev, generator=gen) < 0.7
        sim.reset(obs, torch.where(use[:, None], rs, st), go)
        sim.v = torch.cat([5.0 * torch.rand(a.batch, 1, device=dev, generator=gen) * use[:, None], torch.zeros(a.batch, 2, device=dev)], -1)
        vc = a.v_lo + (a.v_hi - a.v_lo) * torch.rand(a.batch, 1, device=dev, generator=gen)
        net.eval(); actor.train(); last = torch.zeros(a.batch, 3, 3, device=dev); t1 = time.time()
        V, TV, P, C, A, I, X, Y, L = [], [], [], [], [torch.zeros(a.batch, 3, device=dev)], [], [], [], []
        for _ in range(a.horizon):
            rgb, pl, x, y = see(net, sim, mat, shade, gen, a.chunk); x.requires_grad_(True); I.append(rgb); Y.append(y); L.append(pl); X.append(x)
            s = sim.state_vec(last, cfg.a_max_xy); act = actor(x, torch.cat([s[:, :3], s[:, 3:6] * (vc / 3.0), s[:, 6:]], 1))
            C.append(sim.step(act)); last = torch.cat([last[:, 1:], act[:, None].detach()], 1)
            A.append(act); V.append(sim.v); P.append(sim.p); to = sim.goal - sim.p.detach(); n = to.norm(dim=-1, keepdim=True).clamp_min(1e-6); TV.append(to / n * torch.minimum(n, vc))
        t2 = time.time(); loss, parts = bptt_loss(torch.stack(V), torch.stack(TV), torch.cat(C, 0), torch.stack(A), torch.stack(P), cfg.ctl_hz, cfg.substeps, lc)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            continue
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt.step(); u += 1; t3 = time.time()
        I, Y, L = torch.cat(I), torch.cat(Y), torch.cat(L); G = torch.cat([x.grad for x in X])
        G = G / G.flatten(1).norm(dim=1).mean().clamp_min(1e-12)                                                  # unit mean size: lam = weight against the supervised loss
        G = G * (5.0 / G.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)[:, None, None, None]             # no single near-crash frame dominates
        net.train(); su = 0.0; order = torch.randperm(len(I), device=dev)[: 48 * 24].split(48)
        for j in order:
            k = torch.randint(0, len(gz["obs"]), (a.gz,), generator=cg).sort().values
            gx, gy, gp = torch.from_numpy(gz["rgb"][k.numpy()]).to(dev), gz["obs"][k].to(dev), th.jitter(gz["plane"][k].to(dev), gen)
            fl = torch.rand(a.gz, device=dev, generator=gen) < 0.5
            gx = torch.where(fl[:, None, None, None], gx.flip(2), gx); gy = torch.where(fl[:, None, None, None], gy.flip(-1), gy); gp = torch.where(fl[:, None], gp * gp.new_tensor([1., -1., 1.]), gp)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = net(augment(torch.cat([I[j], gx])), torch.cat([L[j], gp]))
            pr = pr.float(); sup = tinygrid.asym_huber(pr, torch.cat([Y[j], gy]), 3.0); task = (pr[:len(j)] * G[j]).flatten(1).sum(1).mean()
            optn.zero_grad(set_to_none=True); (sup + a.lam * task).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); optn.step(); su += float(sup.detach())
        torch.cuda.synchronize(); t4 = time.time()
        rec = dict(u=u, t=round(spent + t4 - t0, 1), s=[round(t2 - t1, 1), round(t3 - t2, 1), round(t4 - t3, 1)], loss=float(loss.detach()), gn=float(gn), sup=su / len(order), **{k: float(v) for k, v in parts.items()})
        del X, I, Y, L; log.write(json.dumps(rec) + "\n"); log.flush()
        if u % 10 == 0 or a.stop_after:
            print(json.dumps(rec), flush=True)
        if u % a.save_every == 0 and not a.stop_after:
            save()
        if u % a.eval_every == 0 and not a.stop_after:
            report()
    if a.stop_after:
        return
    save()
    if u < a.updates:
        print("paused at update", u, flush=True); return
    torch.save(actor.state_dict(), os.path.join(a.out, "best.pt")); torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
    sd = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu", weights_only=True)
    json.dump(dict(meta, sha256=sha256_state(sd), r21=dict(note="end-to-end, RGB in the loop", args=vars(a), updates=u)), open(os.path.join(a.out, "policy.json"), "w"), indent=1, default=str)
    print(f"done {u} updates, {(spent + time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
