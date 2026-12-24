"""R21 pilot: fit the per-material colour table on static Gazebo captures (even dev worlds) and check the picture on odd dev worlds.
python -m scripts.r21.fit_shade [--n-fit 160 --n-dev 100]  -> $DATA/runs/r21/shade.pt + parity numbers on stdout."""
import argparse, glob, json, pathlib
import numpy as np, torch
from PIL import Image
from diffdodge.worlds import to_tensor
from scripts.r21 import rgb_render as rr

D = pathlib.Path("/home/sup/data/diffdodge")
OUT = D / "runs/r21"


def world_of(wid):
    """World JSON by id from any worlds dir."""
    return json.loads(next(D.glob(f"worlds*/*/{wid}.json")).read_text())


def frames(part, n, seed=0):
    """Static dev captures; fit on even world indices, check on odd ones (only colours are fitted)."""
    fs = [f for f in sorted(glob.glob(str(D / "capture/dev/*/*/meta.json"))) if int(f.split("/")[-3].split("_")[1]) % 2 == part]
    return [fs[i] for i in np.random.default_rng(seed).permutation(len(fs))[:n]]


def load(f, cache):
    m = json.load(open(f))
    if m["world_id"] not in cache:
        cache[m["world_id"]] = world_of(m["world_id"])
    rgb = np.asarray(Image.open(f.replace("meta.json", "rgb.png")).convert("RGB"))
    return m, cache[m["world_id"]], rgb, np.load(f.replace("meta.json", "depth.npy"))


def cam(m, dev):
    p = torch.tensor([m["pose"]], dtype=torch.float32, device=dev)
    return p[:, :3], rr.rpy_R(p[:, 3], p[:, 4], p[:, 5])


def load_shade(dev="cuda"):
    net = rr.Shade().to(dev); net.load_state_dict(torch.load(OUT / "shade.pt", map_location=dev))
    return net.eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=300); ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--ss", type=int, default=1); ap.add_argument("--iters", type=int, default=20000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev, cache = "cuda", {}
    torch.manual_seed(0)
    X, M, Y = [], [], []
    for f in frames(0, a.n_fit):
        m, w, rgb, _ = load(f, cache)
        o, R = cam(m, dev)
        t, mat, x = rr.gbuffer(o, R, to_tensor([w]).to(dev), rr.mats([w]).to(dev))
        k = torch.randperm(rr.H * rr.W, device=dev)[:20000]
        k = k[mat[0, k] != rr.SKY]
        X.append(x[0, k]); M.append(mat[0, k]); Y.append(torch.as_tensor(rgb.copy(), device=dev).reshape(-1, 3)[k].float())
    X, M, Y = torch.cat(X), torch.cat(M), torch.cat(Y)
    net = rr.Shade().to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    graze = torch.nonzero((M == rr.GROUND) & (X[:, 1] < 0.25) & (X[:, 0] > 0)).flatten()
    for it in range(a.iters):                                # L1: edge pixels (1-pixel shifts, shadow-map edges) are outliers
        k = torch.cat([torch.randint(0, len(X), (16384,), device=dev), graze[torch.randint(0, len(graze), (8192,), device=dev)]])
        loss = (net(M[k], X[k]) - Y[k]).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        for n, k in (("all", torch.randint(0, len(X), (10**5,), device=dev)), ("ground, grazing", graze[:10**5])):
            e = (net(M[k], X[k]) - Y[k]).abs().mean(-1); print(f"fit {n}: median {float(e.median()):.2f} p95 {float(e.quantile(.95)):.2f}")
    torch.save(net.state_dict(), OUT / "shade.pt")
    T = net.eval()
    err, dep, frac = [], [], []
    for f in frames(1, a.n_dev):
        m, w, rgb, gt = load(f, cache)
        o, R = cam(m, dev)
        im, t = rr.render(o, R, to_tensor([w]).to(dev), rr.mats([w]).to(dev), T, a.ss)
        e = (im[0].float().cpu() - torch.as_tensor(rgb.copy()).float()).abs().mean(-1)
        err.append(float(e.mean())); frac.append(float((e > 20).float().mean()))
        t = t[0].cpu().numpy(); g = np.isfinite(gt) & np.isfinite(t)
        dep.append((np.median(np.abs(t[g] - gt[g])), np.mean(np.abs(t[g] - gt[g]) > 0.1), np.mean(np.isfinite(gt) != np.isfinite(t))))
    print("dev frames", len(err), "| mean |dRGB| %.2f /255 | pixels off by > 20: %.2f %%" % (np.mean(err), 100 * np.mean(frac)))
    print("depth: median |dz| %.4f m | > 0.1 m: %.2f %% | valid mask differs %.2f %%" % tuple(np.array(dep).mean(0) * [1, 100, 100]))


if __name__ == "__main__":
    main()
