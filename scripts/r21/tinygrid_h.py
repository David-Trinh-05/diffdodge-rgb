"""R21 pilot: TinyGrid that knows the camera height and tilt (IMU + altitude), next to an RGB-only control trained the same way.

One picture has no metric scale: a scene twice as large seen from twice the height looks the same. The drone knows its
height h and its tilt. For flat ground the inverse z-depth along the ray r is linear, g(r) = -(R[2,:] . r) / h, so the pixel
where an obstacle meets the ground carries its metric distance. That map is the 4th input channel (zero-initialised first
layer) and is also given to the head at the 12 x 16 cells.

python -m scripts.r21.tinygrid_h prep                      # plane of every capture frame -> $DATA/runs/r21/capture.pt (uint8 pictures + grids + planes)
python -m scripts.r21.tinygrid_h train --h 1 --out DIR     # --h 0 = control
"""
import argparse, json, os, pathlib, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from diffdodge import tinygrid
from diffdodge.depth_proc import depth_proc

D = pathlib.Path("/home/sup/data/diffdodge")
FX, CX, CY, H, W = 160.0, 160.0, 120.0, 240, 320


def rays(h=H, w=W, device="cpu"):
    """Body-frame directions (forward 1, left, up) of the pixel centres of an h x w picture with the 240 x 320 field of view."""
    v, u = torch.meshgrid((torch.arange(h, device=device) + 0.5) * H / h, (torch.arange(w, device=device) + 0.5) * W / w, indexing="ij")
    return torch.stack([torch.ones_like(u), -(u - CX) / FX, -(v - CY) / FX], -1)


def plane_of_state(R, h):
    """R [B,3,3] body -> world, h [B] camera height -> [B,3] with inverse z-depth of the ground = plane . ray."""
    return -R[:, 2, :] / h[:, None]


def gmap(plane, h, w):
    """[B,1,h,w] inverse-depth observation 3/d of the ground (0 above the horizon, clipped like the grid at 0.3 m)."""
    return (3.0 * torch.einsum("hwk,bk->bhw", rays(h, w, plane.device), plane)).clamp(0.0, 10.0)[:, None]


def jitter(plane, gen=None, deg=1.0, rel=0.03):
    """Sensor error of the state: tilt N(0, deg) about two axes, height N(0, rel)."""
    n = plane.norm(dim=1, keepdim=True); up = plane / n
    e = torch.randn(plane.shape, device=plane.device, generator=gen) * np.deg2rad(deg)
    e = e - (e * up).sum(1, keepdim=True) * up
    return F.normalize(up + e, dim=1) * n * torch.exp(rel * torch.randn(n.shape, device=plane.device, generator=gen))


def fit_plane(depth, hyps=256, seed=0):
    """RANSAC on inverse depth. depth [B,240,320] -> plane [B,3], inlier share. Ground = near-horizontal, 0.2-6 m below."""
    B = len(depth); dev = depth.device; g = torch.Generator(device=dev).manual_seed(seed)
    d = depth[:, 2::4, 2::4].reshape(B, -1); r = rays(device=dev)[2::4, 2::4].reshape(-1, 3)
    ok = torch.isfinite(d) & (d > 0.05); y = torch.where(ok, 1.0 / d.clamp_min(0.05), torch.full_like(d, -9.0))
    w = ok.float() * (r[None, :, 2] < 0.6) + 1e-9
    j = torch.multinomial(w, 3 * hyps, replacement=True, generator=g).view(B, hyps, 3)
    A = r[j]; b = torch.gather(y, 1, j.view(B, -1)).view(B, hyps, 3)
    P = torch.linalg.solve_ex(A + 1e-9 * torch.eye(3, device=dev), b[..., None])[0][..., 0]
    n = P.norm(dim=-1).clamp_min(1e-9); hgt = 1 / n; up = -P[..., 2] / n
    good = torch.isfinite(P).all(-1) & (hgt > 0.2) & (hgt < 6.0) & (up > 0.6)
    e = (torch.einsum("bhk,rk->bhr", torch.nan_to_num(P), r) - y[:, None]).abs() < 0.0025
    s = (e & ok[:, None]).sum(-1).float() * good
    k = s.argmax(1); P = P[torch.arange(B), k]; inl = e[torch.arange(B), k] & ok
    for _ in range(2):                                                # least squares on the inliers
        W_ = inl.float()[..., None]
        AtA = torch.einsum("rk,br,rl->bkl", r, inl.float(), r) + 1e-6 * torch.eye(3, device=dev); Atb = torch.einsum("rk,br,br->bk", r, inl.float(), y)
        P = torch.linalg.solve(AtA, Atb[..., None])[..., 0]
        inl = ((P @ r.T) - y).abs() < 0.0025; inl &= ok
    return P, inl.float().sum(1) / ok.float().sum(1).clamp_min(1)


class TinyGridH(nn.Module):
    def __init__(self, h=True, init=None, pretrained=True):
        super().__init__()
        t = tinygrid.TinyGrid(pretrained=pretrained and init is None)
        if init:
            t.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        self.h, self.backbone, self.head = h, t.backbone, t.head
        if h:
            c = self.backbone[0][0]; n = nn.Conv2d(4, c.out_channels, c.kernel_size, c.stride, c.padding, bias=c.bias is not None)
            with torch.no_grad():
                n.weight.zero_(); n.weight[:, :3] = c.weight
            self.backbone[0][0] = n
            c = self.head[0]; n = nn.Conv2d(577, c.out_channels, 3, padding=1)
            with torch.no_grad():
                n.weight.zero_(); n.weight[:, :576] = c.weight; n.bias.copy_(c.bias)
            self.head[0] = n

    def forward(self, rgb, plane=None):
        x = F.interpolate(rgb.permute(0, 3, 1, 2).float() / 255.0, size=tinygrid.IN_HW, mode="bilinear", align_corners=False)
        x = (x - tinygrid.MEAN.to(x.device)) / tinygrid.STD.to(x.device)
        if not self.h:
            return self.head(self.backbone(x)).clamp(tinygrid.OBS_MIN, tinygrid.OBS_MAX)
        f = self.backbone(torch.cat([x, gmap(plane, *tinygrid.IN_HW) / 3.0], 1))
        return self.head(torch.cat([f, gmap(plane, 12, 16)], 1)).clamp(tinygrid.OBS_MIN, tinygrid.OBS_MAX)


def prep():
    out = {}
    for name, roots in (("train", tinygrid.TRAIN_ROOTS), ("dev", [tinygrid.DEV_ROOT])):
        fs = tinygrid.frames(roots); X = np.empty((len(fs), H, W, 3), np.uint8); Y, P, S, chk = [], [], [], []
        for i in range(0, len(fs), 32):
            dd = []
            for k, f in enumerate(fs[i:i + 32]):
                X[i + k] = np.asarray(Image.open(f).convert("RGB")); dd.append(np.load(f.replace("rgb.png", "depth.npy")).astype(np.float32))
            d = torch.from_numpy(np.stack(dd)); Y.append(depth_proc(d, 20)); p, s = fit_plane(d); P.append(p); S.append(s)
            for k, f in enumerate(fs[i:i + 32]):
                m = f.replace("rgb.png", "meta.json")
                if os.path.exists(m) and len(chk) < 3000:
                    q = json.load(open(m))["pose"]; chk.append((q[2], float(1 / p[k].norm()), float(s[k])))
        P, S = torch.cat(P), torch.cat(S)
        print(name, len(fs), "plane found (>10% of pixels)", float((S > .1).float().mean()), "height quantiles", (1 / P.norm(dim=1)).quantile(torch.tensor([.01, .5, .99])).tolist())
        if chk:
            c = np.array(chk); e = np.abs(c[:, 1] - c[:, 0]); g = c[:, 2] > .1
            print("  height error against the stored pose: median %.4f m, p95 %.4f m, > 0.1 m: %.3f (n=%d)" % (np.median(e[g]), np.quantile(e[g], .95), (e[g] > .1).mean(), g.sum()))
        out[name] = dict(rgb=torch.from_numpy(X), obs=torch.cat(Y), plane=P, share=S, files=fs)
    return out


@torch.no_grad()
def evaluate(model, d, noise=False):
    model.eval(); g = torch.Generator(device="cuda").manual_seed(1); P = []
    for i in range(0, len(d["rgb"]), 64):
        pl = d["plane"][i:i + 64].cuda()
        P.append(model(d["rgb"][i:i + 64].cuda(), jitter(pl, g) if noise else pl).float().cpu())
    return tinygrid.grid_metrics(torch.cat(P), d["obs"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--h", type=int, default=1); ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=48); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-far", type=float, default=3.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(4)
    if a.cmd == "prep":
        o = prep(); torch.save({k: {q: v[q] for q in ("obs", "plane", "share", "files")} for k, v in o.items()}, D / "runs/r21/planes.pt"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
    pl = torch.load(D / "runs/r21/planes.pt", weights_only=False); data = {}
    from concurrent.futures import ThreadPoolExecutor
    for k, v in pl.items():
        X = np.empty((len(v["files"]), H, W, 3), np.uint8)
        def rd(i, X=X, v=v): X[i] = np.asarray(Image.open(v["files"][i]).convert("RGB"))
        with ThreadPoolExecutor(6) as ex: list(ex.map(rd, range(len(X))))
        data[k] = dict(v, rgb=torch.from_numpy(X))
    tr, dv = data["train"], data["dev"]; good = torch.nonzero(tr["share"] > .02).flatten()
    print("frames with a usable plane", len(good), "of", len(tr["rgb"]), flush=True)
    model = TinyGridH(bool(a.h)).cuda()
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr * 0.3}, {"params": model.head.parameters(), "lr": a.lr}], weight_decay=1e-4)
    n = len(good) // a.batch; sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.3, a.lr], total_steps=a.epochs * n)
    best = None; log = open(os.path.join(a.out, "log.jsonl"), "a")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0; order = good[torch.randperm(len(good))]
        for i in range(n):
            j = order[i * a.batch:(i + 1) * a.batch]; x, y, p = tr["rgb"][j].cuda(non_blocking=True), tr["obs"][j].cuda(), jitter(tr["plane"][j].cuda())
            fl = torch.rand(len(j), device="cuda") < 0.5
            x = torch.where(fl[:, None, None, None], x.flip(2), x); y = torch.where(fl[:, None, None, None], y.flip(-1), y); p = torch.where(fl[:, None], p * p.new_tensor([1., -1., 1.]), p)
            g = 1 + 0.25 * (2 * torch.rand(len(j), 1, 1, 1, device="cuda") - 1); b = 20 * (2 * torch.rand(len(j), 1, 1, 1, device="cuda") - 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = model((x.float() * g + b).clamp(0, 255).to(torch.uint8), p)
            loss = tinygrid.asym_huber(pr.float(), y, a.w_far)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss.detach())
        m = evaluate(model, dv, noise=True); score = m["coverage"] - m["absrel_near"]
        row = dict(epoch=ep, loss=round(tot / n, 4), s=round(time.time() - t0, 1), score=round(score, 4), **{k: round(v, 4) for k, v in m.items()})
        print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        if best is None or score > best:
            best = score; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    json.dump(dict(arch="tinygrid_h", args=vars(a), best_score=best), open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
