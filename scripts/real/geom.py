"""R15 §2.1–2.2: shared pinhole geometry for cropped RGB and aligned z-depth.

K refers to the image after cropping. Integer coordinates are pixel centres.
All depths are in metres. d435_valid is for offline reference processing only.
"""
import numpy as np
import torch

from diffdodge.depth_proc import depth_proc, obs_to_depth

SIM_W, SIM_H, SIM_HFOV_DEG, CELL = 320, 240, 90.0, 20
FAR_FILL_M = 20.0
GRID = (SIM_H // CELL, SIM_W // CELL)


def sim_K() -> np.ndarray:
    return np.array([[160., 0., 160.], [0., 160., 120.], [0., 0., 1.]])


def _projection(K_real):
    k = np.asarray(K_real, dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1] or k[1, 0] or not np.array_equal(k[2], [0, 0, 1])):
        raise ValueError("Expected finite, rectified pinhole intrinsics")
    scale = k.diagonal()[:2] / sim_K().diagonal()[:2]
    return scale, k[:2, 2] - scale * sim_K()[:2, 2]


def cell_coverage(K_real, size_real) -> np.ndarray:
    """Whole cell footprints within the color image. size_real is (width, height)."""
    scale, offset = _projection(K_real)
    axes = []
    for i, extent in enumerate((SIM_W, SIM_H)):
        edges = scale[i] * (np.arange(0, extent + 1, CELL) - .5) + offset[i]
        axes.append((edges[:-1] >= -.5) & (edges[1:] <= size_real[i] - .5))
    return axes[1][:, None] & axes[0][None, :]


def d435_valid(depth_m):
    """Apply to the reference only, before ray lookup and pooling."""
    d = np.asarray(depth_m)
    return np.isfinite(d) & (d >= .4) & (d <= 6.)


def resample_to_sim(depth_real, K_real, valid=None) -> tuple[np.ndarray, np.ndarray]:
    """Sample one nearest pixel per sim ray, preserving holes and missing FOV.

    Pooling these samples can miss thin features between rays in a larger image.
    """
    depth = np.asarray(depth_real)
    h, w = depth.shape
    scale, offset = _projection(K_real)
    x, y = [np.floor(scale[i] * np.arange(n) + offset[i] + .5).astype(int)
            for i, n in enumerate((SIM_W, SIM_H))]
    inside = ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]
    lookup = np.ix_(y.clip(0, h - 1), x.clip(0, w - 1))
    z = depth[lookup]
    ok = inside & np.isfinite(z) & (z > 0)
    if valid is not None:
        if np.shape(valid) != depth.shape:
            raise ValueError("Pixel validity shape mismatch")
        ok &= np.asarray(valid, dtype=bool)[lookup]
    return np.where(ok, z, np.nan), ok


def _cells(a):
    return a.reshape(GRID[0], CELL, GRID[1], CELL).transpose(0, 2, 1, 3).reshape(*GRID, -1)


def pool_grid(depth_sim, valid_sim, mode="min", min_valid_frac=0.70) -> tuple[np.ndarray, np.ndarray]:
    """Pool valid rays. Callers supply sensor-specific validity, never applied to RGB."""
    z = np.asarray(depth_sim, dtype=np.float32)
    if z.shape != (SIM_H, SIM_W) or np.shape(valid_sim) != z.shape:
        raise ValueError("Expected two 240x320 images")
    if mode not in ("min", "p5") or not 0 <= min_valid_frac <= 1:
        raise ValueError("Invalid pooling configuration")
    valid = np.asarray(valid_sim, dtype=bool) & np.isfinite(z) & (z > 0)
    counts = _cells(valid).sum(-1)
    ok = (counts > 0) & (counts >= min_valid_frac * CELL**2)
    if mode == "min":
        depth = torch.from_numpy(np.where(valid, z, np.inf))
        grid = obs_to_depth(depth_proc(depth, CELL))[0, 0].numpy()
    else:
        grid = np.full(GRID, np.nan, dtype=np.float32)
        if ok.any():
            grid[ok] = np.nanpercentile(_cells(np.where(valid, z, np.nan))[ok], 5, axis=-1)
    return np.where(ok, grid, np.nan), ok


def policy_grid(depth_grid, cell_ok, coverage) -> np.ndarray:
    """RGB-only fill. cell_ok must come from the prediction itself."""
    if any(np.shape(a) != GRID for a in (depth_grid, cell_ok, coverage)):
        raise ValueError("Expected 12x16 grids")
    return np.where(np.asarray(cell_ok, bool) & np.asarray(coverage, bool), depth_grid, FAR_FILL_M)
