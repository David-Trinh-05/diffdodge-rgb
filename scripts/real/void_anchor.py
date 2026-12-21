"""Exploratory R20 pilot: anchor DA2 depth to sparse visual-inertial (VIO) points, then apply the per-bin margin.

Plan written down beforehand in docs/THAMDO_void_neo_thang.md. Real data: the public VOID release (Intel RealSense
D435i RGB + active-stereo depth, sparse depth from the XIVO visual-inertial odometry). Sim data: the Gazebo capture
used for the existing margin (capture_flight/train). Reuses score_real / score_void / geom unchanged.

usage (repo root, CPU, low priority):
  python -m scripts.real.void_anchor predict-real --threads 8     # full-res DA2 maps for the 21 probe sequences
  python -m scripts.real.void_anchor predict-sim --threads 8      # DA2 maps for 1000 Gazebo calibration frames
  python -m scripts.real.void_anchor names > $R/names_sparse.txt  # sparse_depth + validity_map names (void_1500)
  python -m scripts.real.void_anchor analyze --out results/void_anchor_pilot.json
Predictions are cached per model (float16) so a stopped run resumes where it stopped.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from scripts.real import replay_rgb
from scripts.real import score_real as sr
from scripts.real import score_void as sv

R = sv.R
ACACHE = R / "anchor_cache"
SIM_ROOT = Path("/home/sup/data/diffdodge/capture_flight")
N_SIM = 1000


def real_frames():
    sel = json.loads((R / "selection.json").read_text())
    if sel != sv.selection():
        raise ValueError("selection.json differs from the written rule")
    return sel, sv.pairs(sel)


def sim_frames():
    """Same shuffle as scripts/v7/conformal_depth.py (seed 0), first N_SIM frames: a subset of its calibration set."""
    cal = sorted(glob.glob(f"{SIM_ROOT}/train/*/*/rgb.png"))
    random.Random(0).shuffle(cal)
    return cal[:N_SIM]


def _load(f, sha):
    if not f.is_file():
        return {}
    with np.load(f, allow_pickle=False) as z:
        if str(z["model_sha"]) != sha:
            return {}
        return dict(zip(z["keys"].tolist(), z["maps"]))


def _save(f, sha, done):
    keys = sorted(done)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, model_sha=np.str_(sha), keys=np.array(keys), maps=np.stack([done[k] for k in keys]))
    os.replace(tmp, f)


def predict(kind, threads, models=None):
    torch.set_num_threads(threads)
    ACACHE.mkdir(exist_ok=True)
    if kind == "real":
        _, ps = real_frames()
        items = [(str(p.rgb), p) for p in ps]
    else:
        items = [(f, None) for f in sim_frames()]
    for name in models or sr.MODELS:
        f = ACACHE / f"{kind}_{name}.npz"
        done = _load(f, sr.SHA[name])
        todo = [(k, p) for k, p in items if k not in done]
        print(f"{kind}/{name}: {len(items) - len(todo)}/{len(items)} cached", flush=True)
        if not todo:
            continue
        model, t0 = sr.load_da2(name), time.time()
        for i, (k, p) in enumerate(todo, 1):
            if p is not None:
                sr.verify(p.rgb, p.rgb_sha)
            with Image.open(k) as im:
                rgb = np.array(im.convert("RGB"))
            if kind == "real":
                y = replay_rgb.predict_native_rgb(model, rgb, device="cpu")
            else:
                y = infer.predict(model, rgb, device="cpu", fp16=False)[0].numpy()
            done[k] = y.astype(np.float16)
            if i % 100 == 0 or i == len(todo):
                _save(f, sr.SHA[name], done)
                print(f"{kind}/{name}: {len(done)}/{len(items)}, {(time.time() - t0) / i:.2f} s/frame", flush=True)
        del model


def names():
    sel = json.loads((R / "selection.json").read_text())
    for s, v in sel.items():
        for fr in v["frames"]:
            for kind in ("sparse_depth", "validity_map"):
                print(f"void_release/void_1500/data/{s}/{kind}/{fr}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("predict-real", "predict-sim", "names", "analyze"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/void_anchor_pilot.json")
    ap.add_argument("--models", nargs="+", choices=sr.MODELS)
    a = ap.parse_args()
    if a.cmd == "predict-real":
        predict("real", a.threads, a.models)
    elif a.cmd == "predict-sim":
        predict("sim", a.threads, a.models)
    elif a.cmd == "names":
        names()
    else:
        from scripts.real.void_anchor_analyze import analyze
        analyze(a.out)
