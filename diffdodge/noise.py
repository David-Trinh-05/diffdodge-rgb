"""Observation-noise branches for BPTT fine-tuning (K8, K9, PIPELINE B5/C4).

Both act on the rendered z-depth image BEFORE depth_proc, at 16x12 cell level: a per-cell log factor is
upsampled (nearest) to pixels, so after min-pool the cell value is exactly d_min * exp(eps).
  gauss : eps ~ N(0, sigma_g^2) i.i.d. per cell and per frame (naive baseline B5)
  bridge: eps, miss ~ learned ErrorModel(gt grid) with AR(1) temporal + block spatial correlation
v1: missed near cells set to +Inf (free space), with uncalibrated (class-balanced) miss probability -- wrong, see D6.
  v2 (err.json bridge_version=2): Platt-calibrated miss probability; a miss multiplies depth by exp(N(mu,sd)) >= 1.5,
  the empirical DA2 miss magnitude (~1.75x), and near non-miss cells are capped at 1.5x.
"""
import json
import os

import torch
import torch.nn.functional as F

from .depth_proc import D_MAX, D_MIN

ERR_DIR = os.environ.get("DD_ERR_DIR", "/home/sup/data/diffdodge/err")


def _cell_minpool_m(depth, pool):
    d = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, D_MAX))
    return (-F.max_pool2d(-d[:, None], pool, pool))[:, 0].clamp(D_MIN, D_MAX)


def _apply(depth, eps, miss, pool):
    fac = torch.exp(eps)[:, None]
    fac = F.interpolate(fac, scale_factor=pool, mode="nearest")[:, 0]
    out = depth * fac
    if miss is not None:
        m = F.interpolate(miss[:, None].float(), scale_factor=pool, mode="nearest")[:, 0] > 0.5
        out = torch.where(m, torch.full_like(out, float("inf")), out)
    return out


def make_obs_fn(kind: str, device, sigma_g: float = None, err_dir: str = ERR_DIR):
    if kind == "gauss":
        if sigma_g is None:
            meta = os.path.join(err_dir, "err.json")
            sigma_g = json.load(open(meta))["gauss_sigma"] if os.path.exists(meta) else 0.15
        gen = torch.Generator(device=device).manual_seed(777)

        def gauss_fn(depth, sim):
            pool = depth.shape[-1] // 16
            eps = sigma_g * torch.randn(depth.shape[0], 12, 16, generator=gen, device=depth.device)
            return _apply(depth, eps, None, pool)
        gauss_fn.meta = dict(kind="gauss", sigma_g=sigma_g)
        return gauss_fn

    if kind == "bridge":
        from . import depth_error as de
        model = de.ErrorModel()
        model.load_state_dict(torch.load(os.path.join(err_dir, "err_model.pt"), map_location=device))
        model = model.to(device).eval()
        meta = json.load(open(os.path.join(err_dir, "err.json")))
        # static captures carry no temporal pairs -> rho_split null; use 0.7 (ULL) until D4 flight frames
        rho = float(meta["rho"]) if meta.get("rho_split") else float(os.environ.get("DD_RHO", 0.7))
        gen = torch.Generator(device=device).manual_seed(778)
        # v2 (D6): calibrated miss probability, finite empirical miss magnitude. v1 (legacy, D3-D5 checkpoints):
        # raw class-balanced probability and misses set to +Inf -- ~6x too many near misses, all as free space.
        v2 = meta.get("bridge_version", 1) >= 2
        platt = tuple(meta.get("miss_platt", (1.0, 0.0)))
        miss_lr = tuple(meta["miss_logratio"]) if v2 else None

        @torch.no_grad()
        def bridge_fn(depth, sim):
            pool = depth.shape[-1] // 16
            gt = _cell_minpool_m(depth, pool)
            mu, logsig, logit = model(de.features(gt))
            z_prev = getattr(sim, "noise_state", None)
            if v2:
                eps, _, z_new = de.sample_field(mu, logsig.exp(), de.miss_probability(logit, gt, platt), z_prev, rho,
                                                gen, gt_m=gt, miss_lr=miss_lr)
                sim.noise_state = z_new
                return _apply(depth, eps, None, pool)
            eps, miss, z_new = de.sample_field(mu, logsig.exp(), de.miss_probability(logit, gt), z_prev, rho, gen)
            miss = miss & (gt < 3.0)
            sim.noise_state = z_new
            return _apply(depth, eps, miss, pool)
        bridge_fn.meta = dict(kind="bridge", rho=rho, da2_sha=meta.get("da2_sha"), bridge_version=2 if v2 else 1)
        return bridge_fn
    raise ValueError(kind)
