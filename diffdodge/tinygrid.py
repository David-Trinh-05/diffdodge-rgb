"""v10 TinyGrid: task-aware monocular depth for the policy grid.

A MobileNetV3-Small backbone (ImageNet weights) reads RGB at 384x512; its stride-32 feature map is exactly the 12x16
policy grid, and a small head regresses the grid's inverse-depth observation (3/d - 0.6, min-pooled nearest depth)
directly. Training uses an asymmetric Huber loss that penalises predicting an obstacle FARTHER than it is (the error
that causes collisions) w_far times more than predicting it nearer.

    python -m diffdodge.tinygrid train --out $DATA/da2/tinygrid_v1 [--w-far 3 --epochs 15]
    python -m diffdodge.tinygrid eval --ckpt $DATA/da2/tinygrid_v1/best.pt
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .depth_proc import depth_proc, obs_to_depth

DATA = "/home/sup/data/diffdodge"
IN_HW = (384, 512)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OBS_MIN, OBS_MAX = 3.0 / 20.0 - 0.6, 3.0 / 0.3 - 0.6
TRAIN_ROOTS = [f"{DATA}/capture/train", f"{DATA}/capture_v3/train", f"{DATA}/capture_flight/train"]
DEV_ROOT = f"{DATA}/capture_flight/dev"


class TinyGrid(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = net.features   # [B, 576, H/32, W/32]
        self.head = nn.Sequential(nn.Conv2d(576, 128, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 1, 1))

    def forward(self, rgb_uint8):
        """rgb [B,H,W,3] uint8 -> obs grid [B,1,12,16] (3/d - 0.6)."""
        x = rgb_uint8.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=IN_HW, mode="bilinear", align_corners=False)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        return self.head(self.backbone(x)).clamp(OBS_MIN, OBS_MAX)


def load(ckpt, device="cuda"):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = TinyGrid(pretrained=False)
    m.load_state_dict(sd)
    return m.to(device).eval()


@torch.no_grad()
def predict_depth(model, rgb, device="cuda"):
    """Drop-in for da2.infer.predict: metric depth [B,240,320] whose 20x20 min-pool is the predicted grid."""
    x = torch.as_tensor(np.asarray(rgb))
    if x.dim() == 3:
        x = x[None]
    d = obs_to_depth(model(x.to(device)))[:, 0]   # [B,12,16]
    return d.repeat_interleave(20, 1).repeat_interleave(20, 2)


def frames(roots):
    out = []
    for r in roots:
        out += sorted(glob.glob(os.path.join(r, "*", "*", "rgb.png")))
    return out


class GridPairs(torch.utils.data.Dataset):
    def __init__(self, files, augment=False):
        self.files, self.augment = files, augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        rgb = torch.from_numpy(np.asarray(Image.open(f).convert("RGB")).copy())
        d = torch.from_numpy(np.load(os.path.join(os.path.dirname(f), "depth.npy")).astype(np.float32))
        obs = depth_proc(d[None], 20)[0]   # [1,12,16]
        if self.augment:
            if random.random() < 0.5:
                rgb, obs = rgb.flip(1), obs.flip(-1)
            g = 1.0 + 0.25 * (2 * random.random() - 1)   # brightness / contrast jitter
            b = 20.0 * (2 * random.random() - 1)
            rgb = (rgb.float() * g + b).clamp(0, 255).to(torch.uint8)
        return rgb, obs


def asym_huber(pred, gt, w_far, w_near_cells=1.0):
    """pred/gt obs (larger = nearer). pred < gt means the obstacle is predicted farther: weighted w_far."""
    e = pred - gt
    h = F.smooth_l1_loss(pred, gt, reduction="none", beta=0.1)
    w = torch.where(e < 0, torch.full_like(e, w_far), torch.ones_like(e))
    w = w * (1.0 + w_near_cells * gt.clamp(min=0.0))   # near cells (gt obs large) matter more
    return (w * h).mean()


@torch.no_grad()
def grid_metrics(pred_obs, gt_obs):
    p, g = obs_to_depth(pred_obs).flatten(), obs_to_depth(gt_obs).flatten()
    m = g < 4.0
    r = p[m] / g[m]
    near = g < 2.0
    return dict(coverage=float((r <= 1.0).float().mean()), over_1_2=float((r > 1.2).float().mean()),
                median_ratio=float(r.median()), absrel_near=float(((p[m] - g[m]).abs() / g[m]).mean()),
                coverage_2m=float((p[near] <= g[near]).float().mean()),
                miss_2m=float((p[near] >= 4.0).float().mean()), n=int(m.sum()))


@torch.no_grad()
def evaluate(model, files, device, bs=32):
    model.eval()
    P, G = [], []
    loader = torch.utils.data.DataLoader(GridPairs(files), batch_size=bs, num_workers=4)
    for rgb, obs in loader:
        P.append(model(rgb.to(device)).cpu())
        G.append(obs)
    return grid_metrics(torch.cat(P), torch.cat(G))


def train(a):
    torch.manual_seed(a.seed); random.seed(a.seed)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    tr, va = frames(TRAIN_ROOTS), frames([DEV_ROOT])
    model = TinyGrid().to(dev)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr * 0.3},
                             {"params": model.head.parameters(), "lr": a.lr}], weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(GridPairs(tr, augment=True), batch_size=a.batch, shuffle=True,
                                         num_workers=a.workers, drop_last=True, persistent_workers=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.3, a.lr], total_steps=a.epochs * len(loader))
    best, log = None, open(os.path.join(a.out, "log.jsonl"), "a")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for rgb, obs in loader:
            loss = asym_huber(model(rgb.to(dev, non_blocking=True)), obs.to(dev, non_blocking=True), a.w_far)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss)
        m = evaluate(model, va, dev)
        # selection: near accuracy with a coverage floor (safety): score = coverage - absrel_near
        score = m["coverage"] - m["absrel_near"]
        row = dict(epoch=ep, loss=tot / len(loader), s=round(time.time() - t0, 1), score=score, **m)
        print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        if best is None or score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    json.dump(dict(arch="tinygrid", in_hw=IN_HW, w_far=a.w_far, epochs=a.epochs, lr=a.lr, seed=a.seed,
                   train_roots=TRAIN_ROOTS, n_train=len(tr), best_score=best), open(os.path.join(a.out, "meta.json"), "w"), indent=1)


def bench(model, device, n=200):
    x = torch.randint(0, 255, (1, 240, 320, 3), dtype=torch.uint8, device=device)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=48)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--w-far", type=float, default=3.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--device", default="cuda")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        m = load(a.ckpt, a.device)
        r = evaluate(m, frames([DEV_ROOT]), a.device)
        r["ms_gpu"] = bench(m, a.device)
        r["ms_cpu"] = bench(load(a.ckpt, "cpu"), "cpu", n=30)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
