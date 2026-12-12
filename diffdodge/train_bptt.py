"""BPTT training of the depth-grid policy through the differentiable sim (K4).

python -m diffdodge.train_bptt --device cuda --budget-min 60 --seed 0 --out $DATA/ckpt/clean_s0
"""
import argparse
import dataclasses
import hashlib
import io
import json
import math
import os
import subprocess
import time

import torch

from .depth_proc import depth_proc
from .losses import LossCfg, bptt_loss
from .policy import Actor
from .sim import Z_CEIL, DodgeSim, SimCfg, parse_cam_offset, sample_worlds


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return "nogit"


def pool_of(cfg: SimCfg):
    return cfg.render_hw[0] // 12


def target_velocity(p, goal, v_cruise, guide=None):
    """Loss target: straight to goal, or along the privileged guidance field (guide.py) when given."""
    to_goal = goal - p.detach()
    n = to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    if guide is None:
        u = to_goal / n
    else:
        from .guide import sample_dir
        u = sample_dir(guide, p.detach(), goal)
    return u * torch.minimum(n, torch.full_like(n, v_cruise))


def random_starts(obs, start, goal, gen, x_lo=1.0, x_hi=20.0, clear=1.0, tries=16):
    """Move each start to a random free point along the course (so training episodes include arrival)."""
    from .geometry import obstacle_sdf
    B, dev = start.shape[0], start.device
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    cand = torch.stack([x_lo + (x_hi - x_lo) * r(B, tries), 2.0 * (2 * r(B, tries) - 1), 1.0 + 1.0 * r(B, tries)], -1)
    sdf = obstacle_sdf(cand.reshape(-1, 3), obs.repeat_interleave(tries, 0)).reshape(B, tries)
    ok = sdf > clear
    first = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(B, dtype=torch.long, device=dev))
    new = cand[torch.arange(B, device=dev), first]
    return torch.where(ok.any(1, keepdim=True), new, start)


def rollout(sim: DodgeSim, policy, T: int, v_cruise: float, obs_fn=None, record=False):
    """Run T control steps. Returns dict of histories (with grad) and terminal stats."""
    B, dev = sim.B, sim.dev
    pool = pool_of(sim.cfg)
    a_max = sim.cfg.a_max_xy
    last = torch.zeros(B, 3, 3, device=dev)
    v_h, tv_h, p_h, clr_h, a_h = [], [], [], [], [torch.zeros(B, 3, device=dev)]
    frames = []
    for _ in range(T):
        depth = sim.render()
        if obs_fn is not None:
            depth = obs_fn(depth, sim)
        x = depth_proc(depth, pool)
        s = sim.state_vec(last, a_max)
        a = policy(x, s)
        clr_h.append(sim.step(a))
        last = torch.cat([last[:, 1:], a[:, None].detach()], 1)
        a_h.append(a)
        v_h.append(sim.v)
        p_h.append(sim.p)
        tv = target_velocity(sim.p, sim.goal, v_cruise, getattr(sim, "guide", None))
        if sim.cfg.planar:   # v6: altitude is held by the PD loop, the velocity target is horizontal
            tv = torch.cat([tv[:, :2], torch.zeros_like(tv[:, 2:])], -1)
        tv_h.append(tv)
        if record:
            frames.append(x[0, 0].detach().cpu())
    out = dict(v=torch.stack(v_h), tv=torch.stack(tv_h), p=torch.stack(p_h),
               clr=torch.cat(clr_h, 0), a=torch.stack(a_h))
    if record:
        out["frames"] = frames
    return out


@torch.no_grad()
def evaluate(policy, obstacles, start, goal, device, v_cruise=3.0, t_max=20.0, hold=0.3, goal_r=1.0,
             sim_cfg: SimCfg = None, obs_fn=None, seed=0, escape=None):
    """Deterministic closed-loop eval (CONTRACT H7). Returns outcomes list and success rate."""
    cfg = dataclasses.replace(sim_cfg or SimCfg(), dr=False, r_margin=0.0, z_ceil_train=0.0)
    B = obstacles.shape[0]
    sim = DodgeSim(B, cfg, device, seed)
    sim.reset(obstacles, start, goal)
    pool, a_max = pool_of(cfg), cfg.a_max_xy
    last = torch.zeros(B, 3, 3, device=device)
    steps = int(round(t_max * cfg.ctl_hz))
    need = int(math.ceil(hold * cfg.ctl_hz))
    outcome = ["timeout"] * B
    done = torch.zeros(B, dtype=torch.bool, device=device)
    in_goal = torch.zeros(B, dtype=torch.long, device=device)
    t_end = torch.full((B,), t_max, device=device)
    esc = None
    if escape is not None:   # v6: inference-time deadlock breaker (diffdodge/escape.py); dict of Escape kwargs
        from .escape import Escape
        esc = Escape(B, device, ctl_hz=cfg.ctl_hz, **escape)
    for t in range(steps):
        depth = sim.render()
        if obs_fn is not None:
            depth = obs_fn(depth, sim)
        x, st = depth_proc(depth, pool), sim.state_vec(last, a_max)
        if esc is not None:
            st = esc(x, st)
        a = policy(x, st)
        clr = sim.step(a)
        last = torch.cat([last[:, 1:], a[:, None]], 1)
        hit = (clr.min(0).values <= 0) | (sim.p[:, 2] < 0.1) | (sim.p[:, 2] > Z_CEIL)
        in_goal = torch.where((sim.p - sim.goal).norm(dim=-1) < goal_r, in_goal + 1, torch.zeros_like(in_goal))
        succ = in_goal >= need
        for i in torch.nonzero(~done & (hit | succ)).flatten().tolist():
            outcome[i] = "collision" if bool(hit[i]) else "success"   # collision wins ties
            t_end[i] = (t + 1) / cfg.ctl_hz
        done |= hit | succ
        if bool(done.all()):
            break
    rate = sum(o == "success" for o in outcome) / B
    out = dict(rate=rate, outcomes=outcome, t_end=t_end.tolist())
    if esc is not None:
        out["escape_triggers"] = esc.n_triggers.tolist()
    return out


def sha256_state(sd) -> str:
    buf = io.BytesIO()
    torch.save(sd, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--updates", type=int, default=10**9)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--curriculum-frac", type=float, default=0.3)
    ap.add_argument("--init", default=None, help="init from best.pt (noise branches)")
    ap.add_argument("--noise", default="clean", choices=["clean", "gauss", "bridge"])
    ap.add_argument("--calib", default=None, help="calib.json from D1 (K, delay_s, tau)")
    ap.add_argument("--render-hw", default="48,64")
    ap.add_argument("--dev-pool", default=None, help="tensor file with dev worlds {obstacles,start,goal}")
    ap.add_argument("--warm-pool", default=None, help="train pool (.pt) for the warm-up stage (2 m/s)")
    ap.add_argument("--main-pools", default=None, help="comma list pool.pt[:weight] for the main stage (3 m/s)")
    ap.add_argument("--coef-v", type=float, default=1.0)
    ap.add_argument("--barrier-range", type=float, default=1.0)
    ap.add_argument("--vpt-cap", type=float, default=1e9)
    ap.add_argument("--floor-after", type=float, default=-1, help="v3: seconds of stage A (no speed floor); then enable the floor and switch to --lr2")
    ap.add_argument("--gn-skip", type=float, default=float("inf"), help="v3: skip the update when the pre-clip grad norm exceeds this (exploding BPTT gradients)")
    ap.add_argument("--gn-skip-rel", type=float, default=float("inf"), help="v3: skip the update when grad norm > this x EMA of accepted grad norms")
    ap.add_argument("--lr2", type=float, default=3e-4)
    ap.add_argument("--r-margin", type=float, default=0.0, help="v3: training-only safety margin added to r_drone")
    ap.add_argument("--z-ceil-train", type=float, default=0.0, help="v4: training-only ceiling plane (m) added to clearance")
    ap.add_argument("--v-cruise", type=float, default=3.0, help="v7: cruise speed of the velocity-tracking target")
    ap.add_argument("--planar", type=int, default=0, help="v6: fixed-altitude flight, az from the PD altitude hold (SimCfg.planar)")
    ap.add_argument("--z-kp", type=float, default=SimCfg.z_kp)
    ap.add_argument("--z-kd", type=float, default=SimCfg.z_kd)
    ap.add_argument("--margin-mode", choices=["hard", "soft"], default="hard", help="soft: margin only in the barrier term, collision term at true contact")
    ap.add_argument("--extra-delay", type=float, default=0.0, help="DR: one-sided extra latency U(0, x) s")
    ap.add_argument("--coef-speed-floor", type=float, default=0.0)
    ap.add_argument("--speed-floor", type=float, default=0.5)
    ap.add_argument("--guide", type=int, default=0, help="use privileged guidance fields (*_guide.pt) in the v-loss")
    ap.add_argument("--random-start", type=float, default=0.7, help="fraction of episodes with random start x/v0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cam-offset", type=parse_cam_offset, default=SimCfg.cam_offset, metavar="X,Y,Z")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    H, W = map(int, a.render_hw.split(","))
    sim_cfg = SimCfg(render_hw=(H, W), dr_extra_delay_s=a.extra_delay, cam_offset=a.cam_offset, r_margin=a.r_margin,
                     z_ceil_train=a.z_ceil_train, planar=bool(a.planar), z_kp=a.z_kp, z_kd=a.z_kd)
    if a.calib:
        cj = json.load(open(a.calib))
        f = cj["fit_ned"]          # NED x -> ENU y, NED y -> ENU x, z same magnitude
        lat = float(cj.get("extra_latency_s", 0.03))
        sim_cfg.K = (f["y"]["K"], f["x"]["K"], f["z"]["K"])
        sim_cfg.delay_s = (f["y"]["delay_s"] + lat, f["x"]["delay_s"] + lat, f["z"]["delay_s"] + lat)
        sim_cfg.tau = (f["y"]["tau"], f["x"]["tau"], max(f["z"]["tau"], 0.02))
    loss_cfg = LossCfg(coef_v=a.coef_v, barrier_range=a.barrier_range, vpt_cap=a.vpt_cap,
                       coef_speed_floor=a.coef_speed_floor, speed_floor=a.speed_floor,
                       col_offset=a.r_margin if a.margin_mode == "soft" else 0.0)
    policy = Actor(a_max_xy=sim_cfg.a_max_xy, a_max_z=sim_cfg.a_max_z).to(dev)
    init_sha = None
    if a.init:
        sd = torch.load(a.init, map_location=dev)
        policy.load_state_dict(sd)
        init_sha = sha256_state(sd)
    obs_fn = None
    if a.noise != "clean":
        from . import noise
        obs_fn = noise.make_obs_fn(a.noise, dev)

    opt = torch.optim.AdamW(policy.parameters(), a.lr)
    est_updates = a.updates if a.updates < 10**8 else 4000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, est_updates, a.lr * 0.01)
    gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)

    # dev proxy: fixed-seed worlds from the GPU sampler until worlds.py dev manifests are available
    if a.dev_pool:
        dp = torch.load(a.dev_pool)
        dev_obs, dev_start, dev_goal = dp["obstacles"][: a.eval_n], dp["start"][: a.eval_n], dp["goal"][: a.eval_n]
        dev_src = a.dev_pool
    else:
        g2 = torch.Generator(device=dev).manual_seed(200000)
        dev_obs, dev_start, dev_goal = sample_worlds(a.eval_n, g2, dev, density=0.15)
        dev_src = "sample_worlds(seed=200000,density=0.15)"

    def load_pool(spec):
        path, _, w = spec.partition(":")
        d = torch.load(path)
        gpath = path.replace("_pool.pt", "_guide.pt")
        guide = None
        if a.guide and os.path.exists(gpath):
            g = torch.load(gpath)
            assert g["ids"] == d["ids"], gpath
            guide = g["field"].to(dev)
        return dict(obs=d["obstacles"].to(dev), start=d["start"].to(dev), goal=d["goal"].to(dev), guide=guide,
                    w=float(w or 1), path=path)

    warm_pool = load_pool(a.warm_pool) if a.warm_pool else None
    main_pools = [load_pool(x) for x in a.main_pools.split(",")] if a.main_pools else None
    cpu_gen = torch.Generator().manual_seed(5000 + a.seed)

    def draw(pools):
        w = torch.tensor([p["w"] for p in pools])
        which = torch.multinomial(w, a.batch, replacement=True, generator=cpu_gen)
        parts = []
        for k, p in enumerate(pools):
            n = int((which == k).sum())
            if n:
                idx = torch.randint(0, p["obs"].shape[0], (n,), generator=cpu_gen).to(dev)
                parts.append((p["obs"][idx], p["start"][idx], p["goal"][idx],
                              p["guide"][idx] if p["guide"] is not None else None))
        out = [torch.cat([q[i] for q in parts], 0) for i in range(3)]
        gd = None if any(q[3] is None for q in parts) else torch.cat([q[3] for q in parts], 0)
        return (*out, gd)

    sim = DodgeSim(a.batch, sim_cfg, dev, seed=a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.monotonic()
    budget = a.budget_min * 60
    best = -1.0
    u = 0
    floor_coef = loss_cfg.coef_speed_floor
    gn_ema = None
    stage_b = a.floor_after < 0
    if not stage_b:
        loss_cfg.coef_speed_floor = 0.0
    while u < a.updates and time.monotonic() - t0 < budget:
        frac = (time.monotonic() - t0) / budget
        if not stage_b and time.monotonic() - t0 >= a.floor_after:
            stage_b = True                          # v3 two-stage: avoidance first, then anti-deadlock floor at low lr
            loss_cfg.coef_speed_floor = floor_coef
            for g in opt.param_groups:
                g["lr"] = a.lr2
            est_updates = u                          # freeze the cosine schedule
            print(json.dumps(dict(stage_b_at=u, t=round(time.monotonic() - t0, 1))), flush=True)
        warm = frac < a.curriculum_frac
        v_cruise, density = (2.0, 0.08) if warm else (a.v_cruise, 0.15)
        guide = None
        if warm and warm_pool is not None:
            obs, start, goal, guide = draw([warm_pool])
        elif not warm and main_pools is not None:
            obs, start, goal, guide = draw(main_pools)
        else:
            obs, start, goal = sample_worlds(a.batch, gen, dev, density=density)
        if a.random_start > 0:
            rs = random_starts(obs, start, goal, gen)
            use = torch.rand(a.batch, generator=gen, device=dev) < a.random_start
            start = torch.where(use[:, None], rs, start)
        sim.reset(obs, start, goal)
        sim.guide = guide
        if a.random_start > 0:
            v0 = v_cruise * torch.rand(a.batch, 1, generator=gen, device=dev) * use[:, None]
            sim.v = torch.cat([v0, torch.zeros(a.batch, 2, device=dev)], -1)
        r = rollout(sim, policy, a.horizon, v_cruise, obs_fn)
        loss, parts = bptt_loss(r["v"], r["tv"], r["clr"], r["a"], r["p"], sim_cfg.ctl_hz, sim_cfg.substeps, loss_cfg)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log.write(json.dumps(dict(u=u, nan=True)) + "\n")
            log.flush()
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        if not (float(gn) <= a.gn_skip) or (gn_ema is not None and float(gn) > a.gn_skip_rel * gn_ema):
            log.write(json.dumps(dict(u=u, skip=True, gn=float(gn))) + "\n")
            continue
        gn_ema = float(gn) if gn_ema is None else 0.98 * gn_ema + 0.02 * float(gn)
        opt.step()
        if u < est_updates:
            sched.step()
        u += 1
        rec = dict(u=u, t=round(time.monotonic() - t0, 1), loss=float(loss), gn=float(gn), v_cruise=v_cruise,
                   min_clr=float(r["clr"].min()), **parts)
        if u % a.eval_every == 0 or u == 1:
            policy.eval()
            ev = evaluate(policy, dev_obs, dev_start, dev_goal, dev, v_cruise=a.v_cruise, sim_cfg=sim_cfg, obs_fn=obs_fn)
            policy.train()
            rec["dev_rate"] = ev["rate"]
            rec["dev_counts"] = {k: ev["outcomes"].count(k) for k in ("success", "collision", "timeout")}
            if ev["rate"] > best:
                best = ev["rate"]
                torch.save(policy.state_dict(), os.path.join(a.out, "best.pt"))
            print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    torch.save(policy.state_dict(), os.path.join(a.out, "last.pt"))
    best_path = os.path.join(a.out, "best.pt")
    if not os.path.exists(best_path):
        torch.save(policy.state_dict(), best_path)
    sd = torch.load(best_path, map_location="cpu")
    meta = dict(schema="dd-policy-v1", obs_layout=[["v", 3], ["goal_dir", 3], ["dist10", 1], ["z", 1], ["last_a", 9]],
                a_max=[sim_cfg.a_max_xy, sim_cfg.a_max_z], dt=1 / sim_cfg.ctl_hz, pool=pool_of(sim_cfg),
                render_hw=[H, W], git=git_hash(), seed=a.seed, sha256=sha256_state(sd), init_from=init_sha,
                noise=a.noise, noise_meta=getattr(obs_fn, "meta", None), err_dir=os.environ.get("DD_ERR_DIR") if obs_fn else None, best_dev_rate=best, dev_src=dev_src, warm_pool=a.warm_pool, main_pools=a.main_pools, random_start=a.random_start, guide=a.guide, v_cruise=a.v_cruise, updates=u, wall_s=round(time.monotonic() - t0, 1),
                sim_cfg=dataclasses.asdict(sim_cfg), loss_cfg=dataclasses.asdict(loss_cfg), calib=a.calib)
    json.dump(meta, open(os.path.join(a.out, "policy.json"), "w"), indent=1)
    print(json.dumps(dict(done=True, best=best, updates=u)))


if __name__ == "__main__":
    main()
