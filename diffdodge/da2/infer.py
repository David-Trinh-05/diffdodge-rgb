"""Depth Anything V2 metric inference with the ONE preprocessing used everywhere (K7, PIPELINE C2).

RGB uint8 [240,320,3] -> bicubic 700x518 -> /255 -> ImageNet norm -> model -> predicted_depth [518,700] (m)
-> bilinear back to 240x320.  Used by: node (rgb_* systems), make_labels, ext_eval, ft (eval).
"""
import hashlib
import os

import numpy as np
import torch
import torch.nn.functional as F

HF_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
BASE_DIR = "/home/sup/data/diffdodge/da2/hf_base"   # v7: Metric-Indoor-Base-hf (config + safetensors), offline copy
IN_HW = (518, 700)   # D1 finding: 238x322 inflates metric scale ~1.5x (NYU AbsRel 0.52 vs 0.26)
OUT_HW = (240, 320)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(weights: str = None, device="cuda"):
    """Base HF model; `weights` = optional fine-tuned state_dict (.pt) from da2/ft.py (da2_locked.pt)."""
    os.environ.setdefault("HF_HOME", "/home/sup/data/hf")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModelForDepthEstimation
    sd = torch.load(weights, map_location="cpu") if weights else None
    # v7: ViT-B weights (hidden 768) or DD_DA2_ARCH=base select the Base model; default stays Small (ViT-S, 384)
    wide = sd is not None and any(v.ndim == 4 and v.shape[0] == 768 for k, v in sd.items() if "patch_embeddings" in k)
    m = AutoModelForDepthEstimation.from_pretrained(BASE_DIR if wide or os.environ.get("DD_DA2_ARCH") == "base" else HF_ID)
    if sd is not None:
        m.load_state_dict(sd)
    return m.to(device).eval()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess(rgb) -> torch.Tensor:
    """rgb uint8 [H,W,3] or [B,H,W,3] (numpy or tensor) -> normalised [B,3,238,322] float32 on CPU."""
    x = torch.as_tensor(np.asarray(rgb))
    if x.dim() == 3:
        x = x[None]
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if tuple(x.shape[-2:]) != OUT_HW:
        raise ValueError(f"expected 240x320 RGB, got {tuple(x.shape[-2:])}")
    x = F.interpolate(x, size=IN_HW, mode="bicubic", align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, rgb, device="cuda", fp16=True) -> torch.Tensor:
    """-> metric depth [B,240,320] (m, float32, on `device`)."""
    x = preprocess(rgb).to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and str(device).startswith("cuda")):
        y = model(pixel_values=x).predicted_depth
    y = F.interpolate(y[:, None].float(), size=OUT_HW, mode="bilinear", align_corners=False)[:, 0]
    return y
