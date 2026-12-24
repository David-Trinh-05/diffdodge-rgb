"""R21 pilot: closed-loop RGB flights in the differentiable simulator (dev worlds only).

Same loop as train_bptt.evaluate, but the policy grid comes from a perception function fed with the rendered RGB picture
(rgb_render.py), so the real per-frame errors of the depth network are in the loop -- unlike conf_proxy.py, which only
shrinks the true depth. Finished flights leave the render/inference batch.

python -m scripts.r21.rgb_loop SET[,SET] NAME=CKPT:PERC[:MARGIN] ...      e.g.
    old05=v4c32_s0:da2:0.05   raw=v4c32_s0:da2   new=r19_camz26c38_s0:gt   tg=v4c32_s0:tiny@tinygrid_w3
"""
import json, os, pathlib, sys, time

import numpy as np
import torch
import torch.nn.functional as F

from diffdodge import eval_sim
from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.sim import Z_CEIL, DodgeSim
from diffdodge.worlds import to_tensor
from scripts.r21 import dyn2, rgb_render as rr
from scripts.r21.fit_shade import load_shade

D = pathlib.Path("/home/sup/data/diffdodge")
CAM = (0.33, 0.0, 0.26)
CONF = json.load(open(D / "da2/conformal_ft_v3b_a02.json"))
PMAX = 16
LAST = {}                                                            # share of time above 3 m and end positions of the last fly() call, for crash-altitude tables


def load_worlds(name):
    if "/" in name:                                                 # e.g. worlds/train_medium
        return [json.loads(p.read_text()) for p in sorted((D / name).glob("*.json"))]
    return [json.loads(p.read_text()) for p in sorted((D / f"worlds_{name}/dev").glob("*.json"))]


def margin(alpha):
    """Per-bin margin of the deployed system: grid depth d -> d / q(d) (commutes with the min-pool)."""
    if not alpha:
        return lambda d: d
    if alpha.startswith("alt"):                                     # alt:FILE = one table per altitude band (fit_alt_margin.py)
        c = json.load(open(D / "runs/r21" / (alpha.split("%")[1] + ".json"))); b = torch.tensor(c["bins"]).cuda()
        e, q = torch.tensor(c["alt"]).cuda(), torch.tensor(c["q"], dtype=torch.float32).cuda()

        def f(d, alt):
            i = (torch.bucketize(d.clamp(max=98.0), b, right=True) - 1).clamp(0, q.shape[1] - 1)
            return d / q[torch.bucketize(alt, e, right=True)[:, None, None].expand_as(i), i]
        f.alt = True
        return f
    if alpha.startswith("d"):                                       # constant offset, e.g. d0.1
        x = float(alpha[1:]); return lambda d: d - x
    alpha, _, f = alpha.partition("@")                               # 0.05@tinygrid_w3 = the margin table of that network
    c = json.load(open(D / "da2" / f / "conformal.json")) if f else CONF
    b, q = torch.tensor(c["bins"]).cuda(), torch.tensor(c[alpha], dtype=torch.float32).cuda()
    return lambda d: d / q[(torch.bucketize(d.clamp(max=98.0), b, right=True) - 1).clamp(0, len(q) - 1)]


def perception(spec):
    """-> f(rgb uint8 [B,240,320,3] cuda, zdepth) -> grid depth [B,12,16]; attribute extra = extra delay in substeps."""
    spec, _, lag = spec.partition("~")                               # da2~3 = three extra substeps (1/60 s) of delay
    if lag:
        f = perception(spec); f.extra = int(lag); return f
    kind, _, path = spec.partition("@")
    if kind == "gt":
        f = lambda rgb, z: obs_to_depth(depth_proc(z, 20))[:, 0]; f.extra = 0; f.rgb = False
        return f
    if kind in ("gthigh", "gtlow"):                                  # attribution: true depth only above / only below the altitude given, DA2 elsewhere
        zc, _, w = path.partition(","); zc = float(zc); net = perception("da2@" + w if w else "da2"); hi = kind == "gthigh"; mg = margin("0.1")

        def f(rgb, z, R, h):
            use = ((h - CAM[2]) > zc) == hi; g = obs_to_depth(depth_proc(z, 20))[:, 0]
            if bool((~use).any()):
                g[~use] = mg(net(rgb[~use], None))                    # margin only where the network is used
            return g
        f.extra = 1; f.rgb = True; f.state = True
        return f
    if kind == "da2":
        from diffdodge.da2 import infer
        m = infer.load_model(str(D / "da2" / (path or "ft_v3b") / "best.pt"))
        mean, std = infer.MEAN.cuda(), infer.STD.cuda()

        @torch.no_grad()
        def f(rgb, z):
            out = []
            for x in rgb.split(8):
                x = F.interpolate(x.permute(0, 3, 1, 2).float() / 255.0, size=infer.IN_HW, mode="bicubic", align_corners=False)
                with torch.autocast("cuda", dtype=torch.float16):
                    y = m(pixel_values=(x - mean) / std).predicted_depth
                out.append(F.interpolate(y[:, None].float(), size=(240, 320), mode="bilinear", align_corners=False)[:, 0])
            return obs_to_depth(depth_proc(torch.cat(out), 20))[:, 0]
        f.extra = 1; f.rgb = True
        return f
    if kind == "tinyh":
        from scripts.r21 import tinygrid_h as th
        sd = torch.load(path if os.path.sep in path else str(D / "da2" / path / "best.pt"), map_location="cpu", weights_only=True)
        m = th.TinyGridH(True); m.load_state_dict(sd); m = m.cuda().eval(); g = torch.Generator(device="cuda").manual_seed(5)
        f = torch.no_grad()(lambda rgb, z, R, h: obs_to_depth(m(rgb, th.jitter(th.plane_of_state(R, h), g)))[:, 0])
        f.extra = 0; f.rgb = True; f.state = True
        return f
    from diffdodge import tinygrid
    m = tinygrid.load(path if os.path.sep in path else str(D / "da2" / path / "best.pt"))
    f = torch.no_grad()(lambda rgb, z: obs_to_depth(m(rgb))[:, 0]); f.extra = 0; f.rgb = True
    return f


@torch.no_grad()
def fly(worlds, actor, cfg, perc, marg, shade, t_max=20.0, seed=0, keep=None, sub_extra=None, v_cmd=3.0):
    """-> list of outcome strings; keep(t, active, grid, gt_grid) is called every tick if given."""
    B, dev = len(worlds), "cuda"
    obs = to_tensor(worlds).to(dev); mat = rr.mats(worlds).to(dev)
    start = torch.tensor([w["start"] for w in worlds], dtype=torch.float32); goal = torch.tensor([w["goal"] for w in worlds], dtype=torch.float32)
    cfg.dr = False; cfg.r_margin = 0.0; cfg.z_ceil_train = 0.0
    sim = DodgeSim(B, cfg, dev, seed); sim.reset(obs, start, goal)
    sim.delay = (sim.delay + (perc.extra if sub_extra is None else sub_extra)).clamp(max=sim.L - 1)
    last = torch.zeros(B, 3, 3, device=dev); a_max = cfg.a_max_xy
    done = torch.zeros(B, dtype=torch.bool, device=dev); ing = torch.zeros(B, dtype=torch.long, device=dev)
    out = ["timeout"] * B; tend = [t_max] * B; need = int(np.ceil(0.3 * cfg.ctl_hz)); off = torch.tensor(CAM, device=dev)
    grid = torch.full((B, 12, 16), 20.0, device=dev); LAST["end"] = end = [None] * B
    hi = tick = 0
    for t in range(int(round(t_max * cfg.ctl_hz))):
        act = torch.nonzero(~done).flatten()
        R = sim.body_R()
        for k in act.split(PMAX):
            c = dyn2.cam(sim, k, R[k], off)
            rgb, z = rr.render(c, R[k], obs[k], mat[k], shade) if perc.rgb else (None, rr.depth_only(c, R[k], obs[k]))
            d = perc(rgb, z, R[k], c[:, 2]) if getattr(perc, "state", False) else perc(rgb, z)
            grid[k] = marg(d, sim.p[k, 2]) if getattr(marg, "alt", False) else marg(d)
            if keep is not None:
                keep(t, k, grid[k], obs_to_depth(depth_proc(z, 20))[:, 0], sim)
        hi += int((sim.p[act, 2] > 3).sum()); tick += len(act)
        x = 3.0 / grid.clamp(0.3, 20.0) - 0.6
        s = sim.state_vec(last, a_max)
        a = actor(x[:, None], s if v_cmd == 3.0 else torch.cat([s[:, :3], s[:, 3:6] * (v_cmd / 3.0), s[:, 6:]], 1))   # speed.py
        if t > 0: LAST["jerk"] = LAST.get("jerk", 0.0) + float((sim.clip_action(a) - sim.clip_action(last[:, -1]))[act].norm(dim=-1).sum()); LAST["jn"] = LAST.get("jn", 0) + len(act)
        clr = sim.step(a)
        last = torch.cat([last[:, 1:], a[:, None]], 1)
        col = clr.min(0).values <= 0; low = sim.p[:, 2] < 0.1; high = sim.p[:, 2] > Z_CEIL
        ing = torch.where((sim.p - sim.goal).norm(dim=-1) < 1.0, ing + 1, torch.zeros_like(ing))
        succ = ing >= need
        for i in torch.nonzero(~done & (col | low | high | succ)).flatten().tolist():
            out[i] = "collision" if bool(col[i] | low[i]) else "ceiling" if bool(high[i]) else "success"
            tend[i] = (t + 1) / cfg.ctl_hz; end[i] = [round(float(q), 2) for q in sim.p[i]]
        done |= col | low | high | succ
        if bool(done.all()):
            break
    LAST["hi"] = LAST.get("hi", 0) + hi; LAST["tick"] = LAST.get("tick", 0) + tick; LAST["touch"] = LAST.get("touch", 0) + (int(sim.touch.sum()) if hasattr(sim, "touch") else 0)
    return out, tend


def main():
    sets, arms = sys.argv[1].split(","), sys.argv[2:]
    shade = load_shade(); log = open(D / "runs/r21/rgb_loop.jsonl", "a")
    n = int(os.environ.get("R21_N", "0"))
    for arm in arms:
        name, _, spec = arm.partition("=")
        ck, pk, al = (spec.split(":") + [""])[:3]
        ck, _, v = ck.partition("*")                                  # r21_speed_s0*5 = commanded 5 m/s
        v = float(v or 3)
        actor, cfg, _, _ = eval_sim.load_policy(D / "ckpt" / ck, "cuda")
        perc = perception(pk)
        for s in sets:
            W = load_worlds(s)[: n or None]; t0 = time.time()
            O = []; Tn = []; E = []; LAST["hi"] = LAST["tick"] = LAST["touch"] = LAST["jn"] = 0; LAST["jerk"] = 0.0
            for i in range(0, len(W), 40):
                o, te = fly(W[i:i + 40], actor, cfg, perc, margin(al), shade, v_cmd=v); O += o; Tn += te; E += LAST["end"]
            c = {k: O.count(k) for k in ("success", "collision", "timeout", "ceiling")}
            ts = [w["goal"][0] - w["start"][0] for w in W]; sp = sorted(L / x for L, x, o in zip(ts, Tn, O) if o == "success")
            c["above3"] = round(LAST["hi"] / max(LAST["tick"], 1), 3)
            c["jerk"] = round(LAST["jerk"] / max(LAST["jn"], 1), 2)            # mean change of the command per tick, m/s2
            if dyn2.BODY: c["touch"] = LAST["touch"]                         # collisions where a rotor came before the scored sphere
            c["speed"] = round(sp[len(sp) // 2], 2) if sp else None      # median straight-line speed of successful flights
            print(f"{s:6s} {name:10s} {spec:42s} n={len(O)} " + " ".join(f"{k} {v}" for k, v in c.items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
            log.write(json.dumps(dict(set=s, name=name, spec=spec, dyn=3 if dyn2.BODY else 2 if dyn2.ON else 1, n=len(O), **c, per_world={w["world_id"]: x for w, x in zip(W, O)}, end={w["world_id"]: x for w, x in zip(W, E)})) + "\n"); log.flush()


if __name__ == "__main__":
    main()
