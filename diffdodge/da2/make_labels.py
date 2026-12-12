"""Residual labels for the bridge error model (PIPELINE C3) from the LOCKED DA2 checkpoint.

python -m diffdodge.da2.make_labels --capture $DATA/capture --split train --weights $DATA/da2/da2_locked.pt \
    --manifest $DATA/worlds/manifest.lock --out $DATA/err/labels_train.npz
Output keys follow depth_error.py: gt_m, da2_m [N,12,16] (min-pooled metres, clamped [0.3,20]), world_id,
seq_id, t, split, da2_sha, manifest_sha.
"""
import argparse
import json
import os

import numpy as np
import torch

from ..depth_proc import depth_proc, obs_to_depth
from . import BASE_SHA
from .ft import Pairs, list_frames
from .infer import file_sha256, load_model, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev"])
    ap.add_argument("--weights", default=None, help="locked DA2 state_dict; None = base model")
    ap.add_argument("--manifest", default="/home/sup/data/diffdodge/worlds/manifest.lock")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = list_frames(a.capture, a.split)
    model = load_model(a.weights, "cuda")
    dl = torch.utils.data.DataLoader(Pairs(files), batch_size=16, num_workers=4)
    gts, das = [], []
    for rgb, gt in dl:
        pred = predict(model, rgb.numpy(), "cuda")
        gts.append(obs_to_depth(depth_proc(gt.cuda(), 20))[:, 0].cpu())
        das.append(obs_to_depth(depth_proc(pred, 20))[:, 0].cpu())
    world_id = [f.split(os.sep)[-3] for f in files]
    da2_sha = file_sha256(a.weights) if a.weights else BASE_SHA
    man_sha = file_sha256(a.manifest) if os.path.exists(a.manifest) else None
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, gt_m=torch.cat(gts).numpy().astype(np.float32), da2_m=torch.cat(das).numpy().astype(np.float32),
                        world_id=np.array(world_id), seq_id=np.arange(len(files)),   # static random poses: no temporal pairs (rho from flight frames, D4)
                        t=np.array([int(f.split(os.sep)[-2]) for f in files], dtype=np.float64),
                        split=a.split, da2_sha=da2_sha, manifest_sha=man_sha or "")
    print(json.dumps(dict(n=len(files), out=a.out, da2_sha=da2_sha)))


if __name__ == "__main__":
    main()
