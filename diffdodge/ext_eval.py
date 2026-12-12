"""E8 evaluation of a metric-depth callable on NYUv2 or iBims-1."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.stats import wasserstein_distance
import torch
from torch.nn import functional as F

from .depth_error import HIST_EDGES, NEAR_M, ErrorModel, ErrorOutput, calibration_metrics, features, residual_labels
from .depth_proc import D_MAX, depth_proc, obs_to_depth

SIZE = (320, 240)
POOL = 20
BANDS = ((0, 3), (3, 5), (5, 10))


def load_nyuv2(labeled_mat, splits_mat, split="testNdxs"):
    """Yield raw RGB and metres from a one-based official index list (testNdxs for E8, trainNdxs for FT mixing)."""
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("NYUv2 .mat v7.3 requires h5py in the evaluation environment") from error
    indices = loadmat(splits_mat)[split].ravel()
    with h5py.File(labeled_mat, "r") as data:
        images, depths = data["images"], data["depths"]
        if (not len(indices) or not np.issubdtype(indices.dtype, np.integer)
                or (indices < 1).any() or (indices > len(images)).any()
                or len(np.unique(indices)) != len(indices) or len(images) != len(depths)):
            raise ValueError(f"Invalid NYUv2 {split} or image/depth counts")
        for idx in indices.astype(np.int64) - 1:
            yield images[idx].transpose(2, 1, 0), depths[idx].T.astype(np.float32)


def load_ibims1(root):
    """iBims-1 core raw: rgb/<stem>.png + depth/<stem>.png (uint16, metres = value * 50 / 65535, per the dataset
    readme) with mask_invalid/<stem>.png and mask_transp/<stem>.png (non-zero = valid). Invalid pixels -> NaN."""
    root = Path(root)
    rgb_files = sorted((root / "rgb").glob("*.png"))
    if not rgb_files:
        raise ValueError(f"No iBims-1 RGB PNGs under {root / 'rgb'}")
    for rgb_path in rgb_files:
        with Image.open(rgb_path) as rgb, Image.open(root / "depth" / rgb_path.name) as depth:
            raw = np.asarray(depth).astype(np.float64)
            if raw.min() < 0 or raw.max() > 65535:
                raise ValueError(f"{depth.filename}: expected uint16 PNG depth")
            depth_m = (raw * 50.0 / 65535.0).astype(np.float32)
            for mname in ("mask_invalid", "mask_transp"):
                mp = root / mname / rgb_path.name
                if mp.is_file():
                    with Image.open(mp) as m:
                        depth_m[np.asarray(m) == 0] = np.nan
            depth_m[(depth_m <= 0) | (raw >= 65535)] = np.nan
            yield np.array(rgb.convert("RGB")), depth_m


def prepare(rgb, depth_m):
    """Center-crop matching RGB/GT arrays to 4:3 and resize to 320x240."""
    depth_m = np.asarray(depth_m, dtype=np.float32)
    rgb = np.asarray(rgb)
    if depth_m.ndim != 2 or rgb.shape != (*depth_m.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected matching uint8 RGB [H,W,3] and depth [H,W]")
    h, w = depth_m.shape
    scale = min(w // 4, h // 3)
    if scale == 0:
        raise ValueError("Image is too small for a 4:3 crop")
    cw, ch = 4 * scale, 3 * scale
    x, y = (w - cw) // 2, (h - ch) // 2
    box = (x, y, x + cw, y + ch)
    rgb = Image.fromarray(rgb).crop(box).resize(SIZE, Image.Resampling.BICUBIC)
    depth = Image.fromarray(depth_m).crop(box).resize(SIZE, Image.Resampling.NEAREST)
    return np.array(rgb), np.array(depth)


def _valid_depth(depth):
    return np.isfinite(depth) & (depth > 0)


def _grid_depth(gt, pred):
    d = torch.as_tensor(np.stack((gt, pred)))
    valid = d.isfinite() & (d > 0) & (d <= D_MAX)
    obs = depth_proc(torch.where(valid, d, torch.inf), pool=POOL)
    has_samples = F.max_pool2d(valid[:, None].float(), POOL, POOL).bool()
    return torch.where(has_samples, obs_to_depth(obs), torch.inf)[:, 0]


@torch.inference_mode()
def run(model_fn, dataset, err_model=None, *, gazebo_labels=None, gauss_sigma=None):
    """Score an iterable of (raw uint8 RGB, raw GT metres) image pairs.

    Gazebo labels may be a loaded mapping or a labels_dev.npz path.
    """
    pixel_stats = np.zeros((len(BANDS), 3), dtype=np.float64)
    gt_grids, pred_grids, predictions = [], [], []
    if err_model is not None:
        err_model.eval()
        device = next(err_model.parameters(), torch.empty(0)).device
    for rgb, gt in dataset:
        rgb, gt = prepare(rgb, gt)
        pred = model_fn(rgb)
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        pred = np.asarray(pred, dtype=np.float32)
        if pred.shape != gt.shape:
            raise ValueError(f"model_fn must return depth metres with shape {gt.shape}, got {pred.shape}")
        valid = _valid_depth(gt) & _valid_depth(pred)
        for i, (lo, hi) in enumerate(BANDS):
            mask = valid & (gt >= lo) & ((gt <= hi) if i == len(BANDS) - 1 else (gt < hi))
            ratio = pred[mask].astype(np.float64) / gt[mask]
            pixel_stats[i] += (mask.sum(), np.abs(ratio - 1).sum(), (np.maximum(ratio, 1 / ratio) < 1.25).sum())
        gt_d, pred_d = _grid_depth(gt, pred)
        gt_grids.append(gt_d)
        pred_grids.append(pred_d)
        if err_model is not None:
            predictions.append(ErrorOutput(*(x.cpu() for x in err_model(features(gt_d[None].to(device))))))
    if not gt_grids:
        raise ValueError("The evaluation dataset is empty")

    gt_d, pred_d = torch.stack(gt_grids), torch.stack(pred_grids)
    r, miss, valid = residual_labels(gt_d, pred_d)
    gt_near = gt_d < NEAR_M
    pred_near = (pred_d < NEAR_M) & gt_d.isfinite()
    tp = int((gt_near & pred_near).sum())
    p, g = int(pred_near.sum()), int(gt_near.sum())
    result = dict(environment="ext", images=len(gt_grids), near_f1=2 * tp / (p + g) if p + g else None,
                  near_counts={"tp": tp, "fp": p - tp, "fn": g - tp})
    result["pixel_bands"] = {
        f"{lo}-{hi}": dict(pixels=int(n), abs_rel=float(err / n) if n else None,
                           delta1=float(hit / n) if n else None)
        for (lo, hi), (n, err, hit) in zip(BANDS, pixel_stats)
    }
    if err_model is not None:
        out = ErrorOutput(*(torch.cat(fields) for fields in zip(*predictions)))
        result["error_model"] = calibration_metrics(out, r, miss, valid, gauss_sigma=gauss_sigma)

    residual = r[valid].numpy()
    hist = dict(edges=HIST_EDGES.tolist(), ext=np.histogram(residual, HIST_EDGES)[0].tolist())
    if gazebo_labels is not None:
        if isinstance(gazebo_labels, (str, Path)):
            with np.load(gazebo_labels, allow_pickle=False) as data:
                gt_ref, da2_ref = (torch.from_numpy(data[key]) for key in ("gt_m", "da2_m"))
        else:
            gt_ref, da2_ref = (torch.as_tensor(gazebo_labels[key]) for key in ("gt_m", "da2_m"))
        r_ref, _, valid_ref = residual_labels(gt_ref, da2_ref)
        ref = r_ref[valid_ref].numpy()
        hist["gazebo"] = np.histogram(ref, HIST_EDGES)[0].tolist()
        result["residual_w1"] = float(wasserstein_distance(residual, ref)) if residual.size and ref.size else None
    result["residual_histogram"] = hist
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nyuv2", "ibims1"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-fn", required=True, help="Python callable as module:attribute")
    parser.add_argument("--err-model", type=Path)
    parser.add_argument("--gazebo-labels", type=Path, help="Path to Gazebo labels_dev.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="smoke test on the first N images only")
    args = parser.parse_args(argv)
    try:
        module, name = args.model_fn.split(":", 1)
        model_fn = getattr(importlib.import_module(module), name)
        if not callable(model_fn):
            raise ValueError("--model-fn must resolve to a callable")
        err_model = gauss_sigma = None
        if args.err_model is not None:
            err_model = ErrorModel()
            err_model.load_state_dict(torch.load(args.err_model, map_location="cpu", weights_only=True))
            metadata = args.err_model.with_name("err.json")
            if metadata.is_file():
                gauss_sigma = json.loads(metadata.read_text(encoding="utf-8"))["gauss_sigma"]
        dataset = (load_nyuv2(args.root / "nyu_depth_v2_labeled.mat", args.root / "splits.mat")
                   if args.dataset == "nyuv2" else load_ibims1(args.root))
        if args.limit:
            import itertools
            dataset = itertools.islice(dataset, args.limit)
        result = run(model_fn, dataset, err_model, gazebo_labels=args.gazebo_labels, gauss_sigma=gauss_sigma)
        result.update(dataset=args.dataset, model_fn=args.model_fn, limit=args.limit,
                      fov_note="Dataset camera FOV differs from the 90° Gazebo camera; crop does not match FOV.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, ImportError, AttributeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
