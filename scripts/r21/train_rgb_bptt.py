"""R21 pilot: back-propagation through the flight with the RGB picture inside the loop.

Every control step renders the RGB picture at the current pose (no gradient through the renderer, as D.Va, NeurIPS 2025),
the perception network turns it into the 12 x 16 grid, the policy acts, the differentiable point mass moves.
  --e2e 0 : only the policy learns; it meets the real errors of the perception network, not a noise model
  --e2e 1 : the perception network learns too. dL/d(grid) of every step is collected by the backward pass through the
            flight, then replayed through the network in small batches (exact first-order gradient, fits in 8 GB), next to
            the supervised loss on the same pictures.
Loss, pools, margins and randomisation are those of the deployed policy (scripts/r19/run_camz_c38.sh).

Network: TinyGridH of train_percep.py (camera height and tilt from the drone state). Speed command drawn per flight as in speed.py.
Control arms: --true 1 = same start, same updates, but the policy sees the true depth (so "more training" is not mistaken for "RGB in the loop");
              --e2e 1 --lam 0 = both learn on the same flights, but the network only from the true depth of its own pictures: no flight gradient.
SIGTERM: finishes the update, writes state.pt and leaves; the same command goes on from there (polite_train.py, 2026-12-23).

python -m scripts.r21.train_rgb_bptt --out $DATA/ckpt/r21_rgb_s0 --updates 200 [--e2e 1 | --true 1]
"""
import argparse, json, math, os, pathlib, signal, time

import torch

from diffdodge import tinygrid
from diffdodge.depth_proc import depth_proc
from diffdodge.eval_sim import load_policy
from diffdodge.losses import LossCfg, bptt_loss
from diffdodge.sim import DodgeSim
from diffdodge.train_bptt import random_starts, sha256_state
from scripts.r21 import dyn2, rgb_render as rr, tinygrid_h as th
from scripts.r21.fit_shade import load_shade
from scripts.r21.train_percep import augment

D = pathlib.Path("/home/sup/data/diffdodge")
OFF = torch.tensor([0.33, 0.0, 0.26])
STOP = []


def see(net, sim, mat, shade, gen, chunk=16):
    """-> uint8 pictures, ground planes, predicted grid, true grid at the current poses (all without gradient)."""
    with torch.no_grad():
        R = sim.body_R().detach(); p = dyn2.cam(sim, None, R, OFF)
        if net is None:
            return None, None, depth_proc(torch.cat([rr.depth_only(p[k], R[k], sim.obs[k]) for k in torch.arange(sim.B, device=sim.dev).split(chunk)]), 20), None
        pl = th.jitter(th.plane_of_state(R, p[:, 2]), gen); I, X, Y = [], [], []
        for k in torch.arange(sim.B, device=sim.dev).split(chunk):
            rgb, z = rr.render(p[k], R[k], sim.obs[k], mat[k], shade)
            I.append(rgb); Y.append(depth_proc(z, 20))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                X.append(net(rgb, pl[k]))
    return torch.cat(I), pl, torch.cat(X).float(), torch.cat(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=str(D / "da2/r21_loop_h/best.pt")); ap.add_argument("--out", required=True); ap.add_argument("--policy", default="r21_speed_s0")
    ap.add_argument("--true", type=int, default=0); ap.add_argument("--v-lo", type=float, default=3.0); ap.add_argument("--v-hi", type=float, default=7.0)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--e2e", type=int, default=0); ap.add_argument("--lam", type=float, default=0.03, help="weight of the flight gradient (0.03: about the size of the supervised gradient)")
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--minutes", type=float, default=600); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr-net", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: STOP.append(1))
    dev = "cuda"; torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(6200 + a.seed); cg = torch.Generator().manual_seed(6300 + a.seed)
    shade = load_shade(); net = None
    if not a.true:
        net = th.TinyGridH(True); net.load_state_dict(torch.load(a.net, map_location="cpu", weights_only=True)); net = net.to(dev)
    actor, cfg, meta, _ = load_policy(D / "ckpt" / a.policy, dev); actor.train()
    cfg.dr, cfg.r_margin, cfg.z_ceil_train, cfg.dr_extra_delay_s, cfg.cam_offset = True, 0.15, 3.8, 0.12, tuple(OFF.tolist())
    lc = LossCfg(coef_v=4.0, barrier_range=0.6, vpt_cap=10.0, coef_speed_floor=4.0, speed_floor=0.5)
    pools = [(torch.load(D / f"worlds/train_{n}_pool.pt", map_location="cpu"), w) for n, w in (("medium", 0.8), ("thin", 0.2))]
    opt = torch.optim.AdamW(actor.parameters(), a.lr)
    optn = torch.optim.AdamW(net.parameters(), a.lr_net, weight_decay=1e-4) if a.e2e else None
    sim = DodgeSim(a.batch, cfg, dev, seed=a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a"); t0 = time.time(); u = 0; state = os.path.join(a.out, "state.pt")
    parts_of = dict(actor=actor, opt=opt, **({"net": net, "optn": optn} if a.e2e else {})); gens = dict(gen=gen, cg=cg, sim=sim.gen)
    if os.path.exists(state):
        q = torch.load(state, map_location="cpu", weights_only=False); u = q["u"]; t0 -= q["spent"]
        for k, m in parts_of.items(): m.load_state_dict(q[k])
        for k, g in gens.items(): g.set_state(q["g_" + k])
        torch.set_rng_state(q["rng"]); torch.cuda.set_rng_state(q["crng"]); print("resumed at update", u, flush=True)

    def save():
        torch.save(dict({k: m.state_dict() for k, m in parts_of.items()}, **{"g_" + k: g.get_state() for k, g in gens.items()}, rng=torch.get_rng_state(), crng=torch.cuda.get_rng_state(), u=u, spent=time.time() - t0), state + ".tmp")
        os.replace(state + ".tmp", state)
    while u < a.updates and time.time() - t0 < a.minutes * 60 and not STOP:
        frac = u / a.updates; f = 0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02
        for q in opt.param_groups: q["lr"] = a.lr * f
        which = torch.multinomial(torch.tensor([w for _, w in pools]), a.batch, replacement=True, generator=cg)
        rows = [(pools[int(j)][0], int(torch.randint(0, len(pools[int(j)][0]["start"]), (1,), generator=cg))) for j in which]
        obs, st, go = (torch.stack([p[k][i] for p, i in rows]).to(dev) for k in ("obstacles", "start", "goal"))
        mat = torch.randint(0, 8, obs.shape[:2], device=dev, generator=gen)
        rs = random_starts(obs, st, go, gen); use = torch.rand(a.batch, device=dev, generator=gen) < 0.7
        sim.reset(obs, torch.where(use[:, None], rs, st), go)
        sim.v = torch.cat([5.0 * torch.rand(a.batch, 1, device=dev, generator=gen) * use[:, None], torch.zeros(a.batch, 2, device=dev)], -1)
        vc = a.v_lo + (a.v_hi - a.v_lo) * torch.rand(a.batch, 1, device=dev, generator=gen)
        if net is not None: net.eval()
        last = torch.zeros(a.batch, 3, 3, device=dev)
        V, TV, P, C, A, I, X, Y, L = [], [], [], [], [torch.zeros(a.batch, 3, device=dev)], [], [], [], []
        for _ in range(a.horizon):
            rgb, pl, x, y = see(net, sim, mat, shade, gen)
            if a.e2e:
                x.requires_grad_(True); I.append(rgb); Y.append(y); L.append(pl)
            X.append(x); s = sim.state_vec(last, cfg.a_max_xy)
            act = actor(x, torch.cat([s[:, :3], s[:, 3:6] * (vc / 3.0), s[:, 6:]], 1))
            C.append(sim.step(act)); last = torch.cat([last[:, 1:], act[:, None].detach()], 1)
            A.append(act); V.append(sim.v); P.append(sim.p); to = sim.goal - sim.p.detach(); n = to.norm(dim=-1, keepdim=True).clamp_min(1e-6); TV.append(to / n * torch.minimum(n, vc))
        loss, parts = bptt_loss(torch.stack(V), torch.stack(TV), torch.cat(C, 0), torch.stack(A), torch.stack(P), cfg.ctl_hz, cfg.substeps, lc)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt.step(); u += 1
        rec = dict(u=u, t=round(time.time() - t0, 1), loss=float(loss), gn=float(gn), **{k: float(v) for k, v in parts.items()})
        if a.e2e:
            I, Y, L = torch.cat(I), torch.cat(Y), torch.cat(L); G = torch.cat([x.grad for x in X])
            G = G / G.flatten(1).norm(dim=1).mean().clamp_min(1e-12)     # unit mean size: lam sets the weight against the supervised loss
            G = G * (5.0 / G.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)[:, None, None, None]   # no single near-crash frame dominates
            for q in optn.param_groups: q["lr"] = a.lr_net * f
            net.train(); su = 0.0
            order = torch.randperm(len(I), device=dev)[: 48 * 24]
            for j in order.split(48):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pr = net(augment(I[j]), L[j])
                sup = tinygrid.asym_huber(pr.float(), Y[j], 3.0)
                task = (pr.float() * G[j]).flatten(1).sum(1).mean()
                optn.zero_grad(set_to_none=True); (sup + a.lam * task).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); optn.step(); su += float(sup)
            rec["sup"] = su / (len(order) / 48)
        del X, I, Y, L
        log.write(json.dumps(rec) + "\n"); log.flush()
        if u % 10 == 0:
            print(json.dumps(rec), flush=True); save()
    if STOP and u < a.updates:
        save(); print("paused at update", u, flush=True); return
    torch.save(actor.state_dict(), os.path.join(a.out, "best.pt"))
    if a.e2e:
        torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
    sd = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu", weights_only=True)
    meta = dict(meta, sha256=sha256_state(sd), r21=dict(note="BPTT with RGB in the loop", args=vars(a), updates=u))
    json.dump(meta, open(os.path.join(a.out, "policy.json"), "w"), indent=1, default=str)
    print(f"done {u} updates, {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
