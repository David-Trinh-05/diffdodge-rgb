"""Fit the spatial and temporal DA2 residual model (pipeline C3/C4)."""

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .depth_proc import D_MAX, D_MIN, GRID_H, GRID_W

NEAR_M = 3.0
HIST_EDGES = np.linspace(-4.2, 4.2, 61)  # Covers the residual range after clipping both depths.


class ErrorOutput(NamedTuple):
    mu: torch.Tensor
    log_sigma: torch.Tensor
    logit_miss: torch.Tensor


def residual_labels(gt_m, da2_m):
    """Return log residual, miss label and the mask of finite depth pairs."""
    valid = torch.isfinite(gt_m) & torch.isfinite(da2_m)
    gt = gt_m.clamp(D_MIN, D_MAX)
    da2 = da2_m.clamp(D_MIN, D_MAX)
    residual = torch.where(valid, da2.log() - gt.log(), 0.0)
    miss = valid & (gt < NEAR_M) & (da2 > 1.5 * gt)
    return residual, miss, valid


def features(gt_m):
    """Encode a [B,12,16] GT grid as normalized log depth, edges, validity, u, v."""
    valid = torch.isfinite(gt_m)
    log_d = (gt_m.clamp(D_MIN, D_MAX).log() - math.log(D_MIN)) / math.log(D_MAX / D_MIN)
    log_d = torch.where(valid, log_d, 1.0)
    dx = log_d.diff(dim=2) * (valid[:, :, 1:] & valid[:, :, :-1])
    dy = log_d.diff(dim=1) * (valid[:, 1:, :] & valid[:, :-1, :])
    v, u = torch.meshgrid(
        torch.linspace(-1, 1, GRID_H, device=gt_m.device, dtype=gt_m.dtype),
        torch.linspace(-1, 1, GRID_W, device=gt_m.device, dtype=gt_m.dtype),
        indexing="ij",
    )
    return torch.stack((
        log_d, F.pad(dx, (0, 1)), F.pad(dy, (0, 0, 0, 1)),
        valid, u.expand_as(gt_m), v.expand_as(gt_m),
    ), dim=1)


class ErrorModel(nn.Module):
    """Map features(gt_m) to three [B,12,16] fields."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
        )
        self.mu = nn.Conv2d(32, 1, 1)
        self.log_sigma = nn.Conv2d(32, 1, 1)
        self.logit_miss = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        h = self.body(x)
        return ErrorOutput(self.mu(h)[:, 0], self.log_sigma(h)[:, 0].clamp(-5, 1),
                           self.logit_miss(h)[:, 0])


def _nll(r, mu, log_sigma):
    return 0.5 * ((r - mu) * torch.exp(-log_sigma)).square() + log_sigma + 0.5 * math.log(2 * math.pi)


def loss(model_out, r, miss, valid):
    """Gaussian NLL plus valid-cell BCE balanced by the negative/positive ratio."""
    mu, log_sigma, logit = (field[valid] for field in model_out)
    if not mu.numel():
        return mu.sum() + log_sigma.sum() + logit.sum()
    target = miss[valid].to(logit.dtype)
    positives = target.sum()
    negatives = target.numel() - positives
    weight = torch.where((positives > 0) & (negatives > 0), negatives / positives.clamp_min(1), 1.0)
    return _nll(r[valid], mu, log_sigma).mean() + F.binary_cross_entropy_with_logits(
        logit, target, pos_weight=weight,
    )


def miss_probability(logit_miss, gt_m, platt=(1.0, 0.0)):
    """Mask the sampler's probabilities to finite GT cells closer than 3 m.

    `platt` = (a, b) maps the raw logit to a calibrated one, a * logit + b. The BCE in `loss` is class-balanced
    (pos_weight = neg/pos), so raw sigmoid(logit) overstates the miss rate ~10x (D6 finding: 65 % predicted vs
    11 % observed below 1.5 m). `fit_miss_calibration` fits (a, b) on train cells.
    """
    a, b = platt
    return torch.where(torch.isfinite(gt_m) & (gt_m < NEAR_M), (a * logit_miss + b).sigmoid(), 0.0)


MISS_LR_MIN = math.log(1.5)   # miss label: DA2 > 1.5 * GT


def fit_miss_calibration(logit, target, steps=200):
    """Platt scaling (a, b) by LBFGS on near valid cells. Returns floats."""
    a = torch.ones((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")
    x, y = logit.detach().double(), target.double()

    def closure():
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(a.double() * x + b.double(), y)
        l.backward()
        return l
    opt.step(closure)
    return float(a.detach()), float(b.detach())


def miss_logratio_stats(gt_m, da2_m):
    """Mean / sd of log(DA2/GT) over labelled miss cells (real misses are ~1.75x GT, not free space)."""
    _, miss, _ = residual_labels(gt_m, da2_m)
    lr = (da2_m[miss].clamp(D_MIN, D_MAX).log() - gt_m[miss].clamp(D_MIN, D_MAX).log())
    return float(lr.mean()), float(lr.std())


def sample_field(mu, sigma, p_miss, z_prev, rho, gen, *, gt_m=None, miss_lr=None):
    """Sample error and misses. Supply gt_m or pre-mask p_miss with miss_probability."""
    def randn(shape):
        return torch.randn(shape, dtype=mu.dtype, device=mu.device, generator=gen)

    if not -1 <= rho <= 1:
        raise ValueError("rho must be within [-1, 1]")
    coarse = randn((mu.shape[0], 1, 3, 4))
    n = F.interpolate(coarse, size=mu.shape[-2:], mode="nearest")[:, 0] + randn(mu.shape)
    n = n - n.mean(dim=(-2, -1), keepdim=True)
    n = n / n.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(torch.finfo(n.dtype).eps)
    z_new = n if z_prev is None else rho * z_prev + math.sqrt(1 - rho**2) * n
    miss = torch.rand(mu.shape, dtype=mu.dtype, device=mu.device, generator=gen) < p_miss
    if gt_m is not None:
        miss = miss & torch.isfinite(gt_m) & (gt_m < NEAR_M)
    eps = mu + sigma * z_new
    if miss_lr is not None:
        # v2 mixture: miss cells get a log-ratio >= log 1.5 from the empirical miss distribution; near non-miss cells
        # are capped at log 1.5 so the Gaussian tail does not double-count misses. Misses stay finite.
        near = p_miss > 0 if gt_m is None else torch.isfinite(gt_m) & (gt_m < NEAR_M)
        m_mu, m_sd = miss_lr
        lr = (m_mu + m_sd * randn(mu.shape)).clamp_min(MISS_LR_MIN)
        eps = torch.where(miss, lr, torch.where(near, eps.clamp_max(MISS_LR_MIN), eps))
    return eps, miss, z_new


def _lag_pairs(labels):
    world = np.asarray(labels["world_id"])
    seq = np.asarray(labels["seq_id"])
    t = np.asarray(labels["t"])
    # Place unknown timestamps at the end and exclude those pairs below.
    order = np.lexsort((t, seq, world))
    left, right = order[:-1], order[1:]
    keep = ((world[left] == world[right]) & (seq[left] == seq[right]) & (seq[left] >= 0)
            & np.isfinite(t[left]) & np.isfinite(t[right]) & (t[left] < t[right]))
    return left[keep], right[keep]


def fit_rho(labels, *, model_out=None):
    """Pearson lag-one correlation within each (world_id, seq_id), ordered by t.

    Standardize by predicted mu/sigma when provided, or by the pooled residual
    mean/std. Negative sequence IDs denote static samples. Return 0 without pairs.
    """
    left, right = _lag_pairs(labels)
    if not len(left):
        return 0.0
    r, _, valid = residual_labels(torch.as_tensor(labels["gt_m"]), torch.as_tensor(labels["da2_m"]))
    pairs = valid[left] & valid[right]
    if model_out is None:
        values = r[valid]
        if not values.numel():
            return 0.0
        z = (r - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)
    else:
        z = (r - model_out.mu) * torch.exp(-model_out.log_sigma)
    a, b = z[left][pairs].double(), z[right][pairs].double()
    if a.numel() < 2:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return float((torch.dot(a, b) / denom).clamp(-1, 1)) if denom > 0 else 0.0


def gaussian_sigma(r):
    """RMS residual for a zero-mean homoskedastic baseline."""
    return float(r.square().mean().sqrt().clamp_min(1e-6))


def calibration_metrics(model_out, r, miss, valid, *, gauss_sigma=None):
    """Compare calibration against a zero-mean constant-sigma Gaussian."""
    from scipy.stats import rankdata

    if not valid.any():
        return dict(nll=None, gauss_nll=None, gauss_sigma=gauss_sigma,
                    coverage_1sigma=None, coverage_2sigma=None, miss_auroc=None)
    mu, log_sigma, logit = (field[valid].detach().cpu() for field in model_out)
    r, miss = r[valid].cpu(), miss[valid].cpu().numpy().astype(bool)
    sigma = gaussian_sigma(r) if gauss_sigma is None else gauss_sigma
    z = ((r - mu) * torch.exp(-log_sigma)).abs()
    pos = int(miss.sum())
    neg = len(miss) - pos
    auc = None
    if pos and neg:
        ranks = rankdata(logit.numpy())
        auc = float((ranks[miss].sum() - pos * (pos + 1) / 2) / (pos * neg))
    return dict(nll=float(_nll(r, mu, log_sigma).mean()),
                gauss_nll=float(_nll(r, 0.0, r.new_tensor(math.log(sigma))).mean()),
                gauss_sigma=sigma, coverage_1sigma=float((z <= 1).float().mean()),
                coverage_2sigma=float((z <= 2).float().mean()), miss_auroc=auc)


def _load_labels(path, split):
    with np.load(path, allow_pickle=False) as data:
        labels = {name: data[name] for name in
                  ("gt_m", "da2_m", "world_id", "split", "da2_sha", "manifest_sha", "seq_id", "t")}
    for field in ("split", "da2_sha", "manifest_sha"):
        labels[field] = str(labels[field].item())
    gt = labels["gt_m"]
    if labels["split"] != split or not labels["da2_sha"] or not labels["manifest_sha"]:
        raise ValueError(f"{path}: expected split={split} and nonempty lock hashes")
    if gt.ndim != 3 or gt.shape[1:] != (GRID_H, GRID_W) or labels["da2_m"].shape != gt.shape:
        raise ValueError(f"{path}: expected matching gt_m and da2_m grids [N,12,16]")
    if any(labels[field].shape != (len(gt),) for field in ("world_id", "seq_id", "t")):
        raise ValueError(f"{path}: expected one world_id, seq_id and t per grid")
    return labels


def _depth_pair(labels):
    return tuple(torch.as_tensor(labels[field], dtype=torch.float32) for field in ("gt_m", "da2_m"))


def _predict(model, gt, batch_size):
    batches = [model(features(chunk)) for chunk in gt.split(batch_size)]
    return ErrorOutput(*(torch.cat(fields) for fields in zip(*batches)))


def train(train_path, dev_path, out, *, epochs=20, batch_size=32, lr=0.001, seed=0):
    """Train on CPU and write the state dict and calibration JSON."""
    train_labels, dev_labels = _load_labels(train_path, "train"), _load_labels(dev_path, "dev")
    for key in ("da2_sha", "manifest_sha"):
        if train_labels[key] != dev_labels[key]:
            raise ValueError(f"train/dev {key} lock mismatch")
    gt, da2 = _depth_pair(train_labels)
    dev_gt, dev_da2 = _depth_pair(dev_labels)
    if gt.shape[0] == 0 or dev_gt.shape[0] == 0 or min(epochs, batch_size, lr) <= 0:
        raise ValueError("train/dev must be nonempty and epochs, batch size and learning rate positive")
    r, miss, valid = residual_labels(gt, da2)
    dev_r, dev_miss, dev_valid = residual_labels(dev_gt, dev_da2)
    if not valid.any() or not dev_valid.any():
        raise ValueError("train/dev must both contain finite depth pairs")

    gen = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ErrorModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(gt), generator=gen).split(batch_size):
            optimizer.zero_grad()
            step = loss(model(features(gt[idx])), r[idx], miss[idx], valid[idx])
            step.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        dev_out = _predict(model, dev_gt, batch_size)
        metrics = calibration_metrics(dev_out, dev_r, dev_miss, dev_valid, gauss_sigma=gaussian_sigma(r[valid]))
        left, right = _lag_pairs(train_labels)
        if (valid[left] & valid[right]).sum() >= 2:
            rho = fit_rho(train_labels, model_out=_predict(model, gt, batch_size))
            rho_split = "train"
        else:
            rho = fit_rho(dev_labels, model_out=dev_out)
            left, right = _lag_pairs(dev_labels)
            rho_split = "dev" if (dev_valid[left] & dev_valid[right]).sum() >= 2 else None
        sample, _, _ = sample_field(dev_out.mu, dev_out.log_sigma.exp(),
                                    miss_probability(dev_out.logit_miss, dev_gt), None, rho, gen)
        sample = sample[dev_valid].numpy()
        metrics.update(dev_cells=int(dev_valid.sum()), rho=rho, rho_split=rho_split, da2_sha=train_labels["da2_sha"],
                       manifest_sha=train_labels["manifest_sha"],
                       residual_histogram={"edges": HIST_EDGES.tolist(),
                                           "dev": np.histogram(dev_r[dev_valid].numpy(), HIST_EDGES)[0].tolist(),
                                           "sample": np.histogram(sample, HIST_EDGES)[0].tolist(),
                                           "sample_underflow": int((sample < HIST_EDGES[0]).sum()),
                                           "sample_overflow": int((sample > HIST_EDGES[-1]).sum())})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "err_model.pt")
    (out / "err.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def calibrate(train_path, dev_path, err_dir, *, batch_size=256, seed=0):
    """Bridge v2: add Platt miss calibration + empirical miss log-ratio to an existing err.json (CNN unchanged).

    Also writes per-distance-bin parity of sampled vs real DA2 residuals on dev (mean, sd, miss, phantom).
    """
    err_dir = Path(err_dir)
    model = ErrorModel()
    model.load_state_dict(torch.load(err_dir / "err_model.pt", map_location="cpu"))
    model.eval()
    tr, dv = _load_labels(train_path, "train"), _load_labels(dev_path, "dev")
    gt, da2 = _depth_pair(tr)
    dev_gt, dev_da2 = _depth_pair(dv)
    with torch.inference_mode():
        out, dev_out = _predict(model, gt, batch_size), _predict(model, dev_gt, batch_size)
    _, miss, valid = residual_labels(gt, da2)
    near = valid & (gt < NEAR_M)
    platt = fit_miss_calibration(out.logit_miss[near], miss[near].float())
    miss_lr = miss_logratio_stats(gt, da2)
    gen = torch.Generator().manual_seed(seed)
    eps, smiss, _ = sample_field(dev_out.mu, dev_out.log_sigma.exp(),
                                 miss_probability(dev_out.logit_miss, dev_gt, platt), None, 0.0, gen,
                                 gt_m=dev_gt, miss_lr=miss_lr)
    r, dmiss, dvalid = residual_labels(dev_gt, dev_da2)
    parity = []
    for lo, hi in ((0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 19.9)):
        b = dvalid & (dev_gt >= lo) & (dev_gt < hi)
        if not b.any():
            continue
        rr, ss = r[b], eps[b]
        parity.append(dict(bin=[lo, hi], n=int(b.sum()),
                           real=dict(mean=float(rr.mean()), sd=float(rr.std()), miss=float((rr > MISS_LR_MIN).float().mean()),
                                     phantom=float((rr < math.log(0.67)).float().mean())),
                           bridge=dict(mean=float(ss.mean()), sd=float(ss.std()), miss=float((ss > MISS_LR_MIN).float().mean()),
                                       phantom=float((ss < math.log(0.67)).float().mean()))))
    meta_path = err_dir / "err.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(bridge_version=2, miss_platt=list(platt), miss_logratio=list(miss_lr), parity_dev=parity)
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    for name in ("train", "dev", "err_dir"):
        cal.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    cli = sub.add_parser("train")
    for name in ("train", "dev", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        meta = calibrate(args.train, args.dev, args.err_dir)
        print(json.dumps(dict(miss_platt=meta["miss_platt"], miss_logratio=meta["miss_logratio"],
                              parity_dev=meta["parity_dev"]), indent=1))
        return
    try:
        train(args.train, args.dev, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
              seed=args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
