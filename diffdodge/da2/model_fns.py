"""Callables for ext_eval --model-fn: rgb uint8 [240,320,3] -> depth metres [240,320] (numpy).

diffdodge.da2.model_fns:base    -> Metric-Indoor-Small, untouched
diffdodge.da2.model_fns:locked  -> $DD_DA2_LOCKED (default $DATA/da2/da2_locked.pt)
"""
import os

import numpy as np

from .infer import load_model, predict

_CACHE = {}
DEV = os.environ.get("DD_DEVICE", "cuda")   # cpu while the GPU queue is busy (D6)


def _get(weights):
    if weights not in _CACHE:
        _CACHE[weights] = load_model(weights, DEV)
    return _CACHE[weights]


def base(rgb):
    return predict(_get(None), np.asarray(rgb), DEV)[0].cpu().numpy()


def locked(rgb):
    w = os.environ.get("DD_DA2_LOCKED", "/home/sup/data/diffdodge/da2/da2_locked.pt")
    return predict(_get(w), np.asarray(rgb), DEV)[0].cpu().numpy()
