"""DA2 head-only fine-tune on Gazebo capture pairs (K7, PIPELINE C2) + evaluation used by G2.

python -m diffdodge.da2.ft --capture $DATA/capture --out $DATA/da2/ft_run1 --budget-min 120
python -m diffdodge.da2.ft --capture $DATA/capture --eval-only [--weights W.pt] --split dev --out DIR

Loss: SiLog(lambda=0.5) + 0.5 * mean(w * |log D_hat - log D|), w = 2 where D < 5 m, valid 0.3-20 m.
Backbone frozen; neck + head trained. Best-on-dev saved; locked only if it beats the base model on dev
(AbsRel 0-5 m, then near-cell F1). Writes ft.json.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..depth_proc import depth_proc, obs_to_depth
from .infer import IN_HW, MEAN, STD, file_sha256, load_model

BINS = [(0, 3), (3, 5), (5, 10), (10, 20)]


def list_frames(root, split):
    return sorted(glob.glob(os.path.join(root, split, "*", "*", "rgb.png")))


class Pairs(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        rgb = np.asarray(Image.open(f).convert("RGB"))
        d = np.load(os.path.join(os.path.dirname(f), "depth.npy")).astype(np.float32)
        return torch.from_numpy(rgb.copy()), torch.from_numpy(d)


def nyu_train(root, hw=(240, 320)):
    """NYUv2 official trainNdxs (disjoint from the E8 testNdxs), resized to the Gazebo capture resolution."""
    from ..ext_eval import load_nyuv2
    rgbs, depths = [], []
    for rgb, d in load_nyuv2(os.path.join(root, "nyu_depth_v2_labeled.mat"), os.path.join(root, "splits.mat"), "trainNdxs"):
        rgbs.append(np.asarray(Image.fromarray(rgb).resize(hw[::-1], Image.BICUBIC)))
        depths.append(np.asarray(Image.fromarray(d).resize(hw[::-1], Image.NEAREST)))
    return torch.utils.data.TensorDataset(torch.from_numpy(np.stack(rgbs)), torch.from_numpy(np.stack(depths)))


def prep(rgb):
    x = rgb.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=IN_HW, mode="bicubic", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def forward(model, rgb, device):
    y = model(pixel_values=prep(rgb.to(device))).predicted_depth
    return F.interpolate(y[:, None].float(), size=rgb.shape[1:3], mode="bilinear", align_corners=False)[:, 0]


def valid_mask(d):
    return torch.isfinite(d) & (d >= 0.3) & (d <= 20.0)


SKY_M = 20.0     # model max_depth; gt beyond the 20 m clip (sky / far background) is supervised to this value


def loss_fn(pred, gt, lam=0.5, w_sky=0.5, w_near=1.0):
    """SiLog + 0.5*L1(log) with w=2 below 5 m on valid pixels, plus a far/sky term (D2 finding: without it the
    indoor model predicts ~2.4 m on Gazebo sky, i.e. phantom near obstacles)."""
    m = valid_mask(gt)
    p = pred.clamp_min(1e-3)
    g = torch.log(p[m]) - torch.log(gt[m])
    silog = torch.sqrt((g ** 2).mean() - lam * g.mean() ** 2 + 1e-8)
    w = torch.where(gt[m] < 5.0, 2.0, 1.0)
    if w_near != 1.0:   # v3: extra weight on the < 1.5 m band DA2 misses in flight
        w = torch.where(gt[m] < 1.5, w * w_near, w)
    loss = silog + 0.5 * (w * g.abs()).mean()
    sky = ~torch.isfinite(gt) | (gt > 20.0)
    if sky.any():
        loss = loss + w_sky * (torch.log(p[sky]) - torch.log(torch.tensor(SKY_M, device=p.device))).abs().mean()
    return loss


@torch.no_grad()
def evaluate(model, files, device, bs=16):
    dl = torch.utils.data.DataLoader(Pairs(files), batch_size=bs, num_workers=4)
    acc = {b: [0.0, 0.0, 0] for b in BINS}   # sum absrel, sum delta1, count
    tp = fp = fn = 0
    lat = []
    for rgb, gt in dl:
        gt = gt.to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            pred = forward(model, rgb, device)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000 / rgb.shape[0])
        m = valid_mask(gt)
        for lo, hi in BINS:
            mb = m & (gt >= lo) & (gt < hi)
            if mb.any():
                p, g = pred[mb], gt[mb]
                acc[(lo, hi)][0] += float((torch.abs(p - g) / g).sum())
                acc[(lo, hi)][1] += float((torch.maximum(p / g, g / p) < 1.25).sum())
                acc[(lo, hi)][2] += int(mb.sum())
        gnear = obs_to_depth(depth_proc(gt, 20)) < 3.0
        pnear = obs_to_depth(depth_proc(pred, 20)) < 3.0
        tp += int((gnear & pnear).sum()); fp += int((~gnear & pnear).sum()); fn += int((gnear & ~pnear).sum())
    out = {}
    for (lo, hi), (ar, d1, n) in acc.items():
        out[f"absrel_{lo}_{hi}"] = ar / n if n else None
        out[f"delta1_{lo}_{hi}"] = d1 / n if n else None
    n05 = acc[(0, 3)][2] + acc[(3, 5)][2]
    out["absrel_0_5"] = (acc[(0, 3)][0] + acc[(3, 5)][0]) / n05 if n05 else None
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    out.update(near_f1=2 * prec * rec / max(prec + rec, 1e-9), near_prec=prec, near_rec=rec,
               n_frames=len(files), ms_per_frame=float(np.median(lat)) if lat else None)
    return out


def gate_level(r):
    """G2: 2 = DAT (AbsRel 0-5 m <= 0.15 and near F1 >= 0.85), 1 = TOI THIEU (<= 0.25 and >= 0.80), 0 = fail."""
    if r["absrel_0_5"] <= 0.15 and r["near_f1"] >= 0.85:
        return 2
    if r["absrel_0_5"] <= 0.25 and r["near_f1"] >= 0.80:
        return 1
    return 0


def better(a, b):
    """Gate-aware selection on dev: higher G2 level first, then near F1 - AbsRel(0-5 m)."""
    ka = (gate_level(a), a["near_f1"] - a["absrel_0_5"])
    kb = (gate_level(b), b["near_f1"] - b["absrel_0_5"])
    return ka > kb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra-train", nargs="+", default=None, help="v3: extra capture roots whose train/ splits are added (v7: several)")
    ap.add_argument("--dev-capture", default=None, help="v3: capture root used for dev selection (default --capture)")
    ap.add_argument("--unfreeze-last", type=int, default=0, help="v3: also train the last N ViT encoder blocks")
    ap.add_argument("--w-near", type=float, default=1.0)
    ap.add_argument("--save-epochs", type=int, default=1, help="v7: 0 = keep only best.pt (disk)")
    ap.add_argument("--mix-nyu", help="dir with nyu_depth_v2_labeled.mat + splits.mat: add NYUv2 trainNdxs to training")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    torch.manual_seed(0)
    model = load_model(a.weights, dev)
    if a.eval_only:
        r = evaluate(model, list_frames(a.capture, a.split), dev)
        r.update(weights=a.weights, split=a.split)
        json.dump(r, open(os.path.join(a.out, f"eval_{a.split}.json"), "w"), indent=1)
        print(json.dumps(r, indent=1))
        return
    tr, dv = list_frames(a.capture, "train"), list_frames(a.dev_capture or a.capture, "dev")
    if a.extra_train:
        extra = [f for root in a.extra_train for f in list_frames(root, "train")]
        print("extra train frames:", len(extra), flush=True)
        tr = tr + extra
    assert tr and dv, "need capture/train and capture/dev"
    base = evaluate(model, dv, dev)
    print("base", json.dumps(base))
    for n, p in model.named_parameters():
        p.requires_grad = not n.startswith("backbone.") or any(
            n.startswith(f"backbone.encoder.layer.{i}.") for i in range(12 - a.unfreeze_last, 12))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, a.lr, weight_decay=0.01)
    train_set = Pairs(tr)
    n_nyu = 0
    if a.mix_nyu:
        nyu = nyu_train(a.mix_nyu)
        n_nyu = len(nyu)
        train_set = torch.utils.data.ConcatDataset([train_set, nyu])
        print("mixed NYUv2 train frames:", n_nyu, flush=True)
    dl = torch.utils.data.DataLoader(train_set, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    t0 = time.monotonic()
    best, best_ep, hist = base, -1, []
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    for ep in range(a.epochs):
        model.train()
        for k, (rgb, gt) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = forward(model, rgb, dev)
            loss = loss_fn(pred.float(), gt.to(dev), w_near=a.w_near)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if k % 50 == 0:
                log.write(json.dumps(dict(ep=ep, it=k, loss=float(loss), t=round(time.monotonic() - t0))) + "\n"); log.flush()
            if time.monotonic() - t0 > a.budget_min * 60:
                break
        model.eval()
        r = evaluate(model, dv, dev)
        r["epoch"] = ep
        r["g2"] = gate_level(r)
        hist.append(r)
        if a.save_epochs:
            torch.save(model.state_dict(), os.path.join(a.out, f"ep{ep}.pt"))
        print("epoch", ep, json.dumps(r), flush=True)
        if better(r, best):
            best, best_ep = r, ep
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        if time.monotonic() - t0 > a.budget_min * 60:
            break
    base["g2"] = gate_level(base)
    res = dict(base_dev=base, best_dev=best, best_g2=gate_level(best), best_epoch=best_ep, history=hist, n_train=len(tr), n_nyu=n_nyu, n_dev=len(dv),
               lr=a.lr, bs=a.bs, wall_s=round(time.monotonic() - t0), beats_base=best_ep >= 0)
    if best_ep >= 0:
        res["best_sha"] = file_sha256(os.path.join(a.out, "best.pt"))
    json.dump(res, open(os.path.join(a.out, "ft.json"), "w"), indent=1)
    print(json.dumps(dict(beats_base=res["beats_base"], best=best), indent=1))


if __name__ == "__main__":
    main()
