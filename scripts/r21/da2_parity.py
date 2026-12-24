"""R21 pilot: does the depth network answer the same on the PyTorch picture as on the Gazebo picture (static dev captures)?"""
import json, sys, time
import numpy as np, torch
from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.worlds import to_tensor
from scripts.r21 import rgb_render as rr
from scripts.r21.fit_shade import D, OUT, cam, frames, load, load_shade

grid = lambda z: obs_to_depth(depth_proc(z, 20))[:, 0]
T = load_shade(); SS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
m = infer.load_model(str(D / "da2/ft_v3b/best.pt"))
A, B, G, cache = [], [], [], {}
for f in frames(1, int(sys.argv[1]) if len(sys.argv) > 1 else 200):
    me, w, rgb, gt = load(f, cache)
    o, R = cam(me, "cuda")
    im, _ = rr.render(o, R, to_tensor([w]).cuda(), rr.mats([w]).cuda(), T, SS)
    A.append(grid(infer.predict(m, rgb)).cpu()); B.append(grid(infer.predict(m, im.cpu().numpy())).cpu()); G.append(grid(torch.from_numpy(gt)[None]))
A, B, G = (torch.cat(x) for x in (A, B, G))
near = G < 4
lr = (B[near] / A[near]).log()
print("grids", len(A), "near cells", int(near.sum()))
print("DA2(torch) / DA2(gazebo), near cells: median ratio %.3f, median |log| %.3f, p95 |log| %.3f" % (lr.median().exp(), lr.abs().median(), lr.abs().quantile(0.95)))
for n, P in (("gazebo", A), ("torch", B)):
    r = P[near] / G[near]
    print(f"{n:7s} AbsRel<4m {float(((P[near]-G[near]).abs()/G[near]).mean()):.3f}  P(d<=GT) {float((r <= 1).float().mean()):.3f}  median ratio {float(r.median()):.3f}  >1.2: {float((r > 1.2).float().mean()):.3f}")
# throughput
w = [cache[k] for k in list(cache)[:4]]
o = torch.tensor([[3.0, 0.0, 1.5]] * 8, device="cuda"); R = torch.eye(3, device="cuda").expand(8, 3, 3)
obs = to_tensor([w[i % len(w)] for i in range(8)]).cuda(); mt = rr.mats([w[i % len(w)] for i in range(8)]).cuda()
for _ in range(3): rr.render(o, R, obs, mt, T)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(10): rr.render(o, R, obs, mt, T)
torch.cuda.synchronize(); print("render ms/frame (batch 8): %.2f" % ((time.perf_counter() - t) / 80 * 1000))
im, _ = rr.render(o, R, obs, mt, T); im = im.cpu().numpy()
for bs in (1, 4, 8):
    for _ in range(3): infer.predict(m, im[:bs])
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10): infer.predict(m, im[:bs])
    torch.cuda.synchronize(); print("DA2 ms/frame batch", bs, "%.1f" % ((time.perf_counter() - t) / 10 / bs * 1000))
print("peak GPU MB", torch.cuda.max_memory_allocated() // 2**20)
