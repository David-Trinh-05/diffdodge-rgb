"""R20 SITL arm: emulated VIO anchors on one Gazebo RGB-D frame, then per-frame metric alignment of DA2 depth.

The definitions are those of the VOID study (scripts/real/void_anchor_analyze.py: seed, perturb, thin, irls_inv and
the 'glob_inv' branch of align), with the configuration chosen there on 21 VOID sequences and confirmed on 35 fresh
ones (results/void_anchor_b2.json, H-V1): model ft_v3b, aligner glob_inv, at most 150 points, VIO noise 'mod'.

Anchors (as the Gazebo calibration of the VOID study): Shi-Tomasi corners of the RGB frame (385, quality 0.01,
min distance 3 px), depth read from the Gazebo depth image at those pixels, kept in [0.2, 10] m, perturbed with the
assumed VIO error 'mod', then thinned to at most 150 points (noise drawn before thinning, as in the VOID study).
Fewer than 10 usable points: the frame is left unanchored.

Shared by the margin calibration (calib_anchor.py) and the flight node (node_anchor.py), so the two cannot drift.
scripts/r20/check_anchor.py checks these functions against the VOID study's on random inputs.
"""
import hashlib

import cv2
import numpy as np

NOISE = (0.05, 0.05, 0.03)  # 'mod': per-point log-normal sigma, outlier fraction (factor logU[0.5, 2]), frame sigma
LEVEL = "mod"
MAXC, QUALITY, MIN_DIST = 385, 0.01, 3
ZMIN, ZMAX, MIN_PTS, DENSITY = 0.2, 10.0, 10, 150
CONFIG = dict(model="ft_v3b", aligner="glob_inv", density=DENSITY, noise=LEVEL, noise_params=list(NOISE),
              corners=dict(max_corners=MAXC, quality=QUALITY, min_distance=MIN_DIST), z_range=[ZMIN, ZMAX],
              min_points=MIN_PTS)


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def perturb(z, key):
    sig, rho, beta = NOISE
    rng = np.random.default_rng(seed("noise", LEVEL, key))
    out = z * np.exp(sig * rng.standard_normal(len(z)))
    bad = rng.random(len(z)) < rho
    out[bad] = z[bad] * np.exp(rng.uniform(np.log(.5), np.log(2.), int(bad.sum())))
    return out * np.exp(beta * rng.standard_normal())


def thin(idx, key):
    if len(idx) <= DENSITY:
        return idx
    return np.sort(np.random.default_rng(seed("thin", DENSITY, key)).choice(idx, DENSITY, replace=False))


def irls_inv(d, z):
    """Huber IRLS for 1/z = a/d + b."""
    x, y = 1.0 / d, 1.0 / z
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    for _ in range(20):
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ sol
        k = 1.345 * (1.4826 * np.median(np.abs(r)) + 1e-9)
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
    return sol


def glob_inv(pred, d, z):
    """pred: DA2 depth map; d: pred at the anchor pixels; z: anchor depths. -> (aligned map, anchored?)."""
    ok = np.isfinite(d) & (d > .05) & np.isfinite(z)
    d, z = d[ok], z[ok]
    if len(z) < MIN_PTS:
        return pred, False
    lg = float(np.log(np.median(z / d)))
    a, b = irls_inv(d, z)
    if not a > 0:
        return pred * np.exp(lg), True
    inv = a / pred + b
    return np.where(inv > 1 / 50., 1 / np.maximum(inv, 1e-6), 50.).astype(np.float32), True


def anchor_points(gray, depth, key):
    """-> rows, cols, noisy depths of the (at most DENSITY) emulated VIO points of one frame."""
    h, w = depth.shape
    c = cv2.goodFeaturesToTrack(gray, maxCorners=MAXC, qualityLevel=QUALITY, minDistance=MIN_DIST)
    xy = np.zeros((0, 2), int) if c is None else np.rint(c[:, 0, :]).astype(int)
    xs, ys = xy[:, 0].clip(0, w - 1), xy[:, 1].clip(0, h - 1)
    z = depth[ys, xs].astype(np.float64)
    k = np.isfinite(z) & (z >= ZMIN) & (z <= ZMAX)
    ys, xs, z = ys[k], xs[k], z[k]
    zn = perturb(z, key)
    sel = thin(np.arange(len(z)), key)
    return ys[sel], xs[sel], zn[sel]


def anchor(pred, rgb, depth, key):
    """pred: DA2 metric depth [H, W]; rgb: the frame (uint8 RGB); depth: Gazebo depth of the same frame (m).
    -> (anchored depth [H, W] float32, anchored?, number of points)."""
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    ys, xs, z = anchor_points(gray, np.asarray(depth, np.float32), key)
    pred = np.asarray(pred, np.float32)
    al, ok = glob_inv(pred, pred[ys, xs], z)
    return np.asarray(al, np.float32), ok, int(len(z))
