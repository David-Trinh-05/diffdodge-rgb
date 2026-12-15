"""RGB-only replay pipeline for real-camera evaluation and HUD demo (R15 section 2.1, 2.3, 2.5).

Strictly isolated from D435 depth: accepts only an RGB directory, rejects any directory
containing depth artifacts, projects DA2 predictions onto the 90-degree policy grid via
`scripts/real/geom.py`, applies v10 split-conformal margins via `scripts/v7/conformal_depth.py`,
and evaluates the locked `v4c32_s0` policy on the two fixed 17-d states (`hover` and `cruise`).
Replaying the same RGB stream twice produces deterministic commands within <= 1e-5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc
from diffdodge.policy import Actor
from diffdodge.train_bptt import sha256_state
from scripts.real import geom
from scripts.v7.conformal_depth import BINS, apply as apply_conformal


DATA_ROOT = Path("/home/sup/data/diffdodge")
DEFAULT_DA2 = DATA_ROOT / "da2" / "ft_v3b" / "best.pt"
DEFAULT_Q_SIM = DATA_ROOT / "da2" / "conformal_ft_v3b_a02.json"
DEFAULT_POLICY = DATA_ROOT / "ckpt" / "v4c32_s0"
DEFAULT_ALPHA = "0.05"

# Fixed 17-d states following diffdodge_ros/node.py:state_vec and policy.json obs_layout:
# [v(3), goal_dir(3), dist10(1), z(1), last_a(9) / a_max] (R15 section 2.1 #3).
FIXED_STATES: dict[str, list[float]] = {
    "hover": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.5] + [0.0] * 9,
    "cruise": [2.5, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.5] + [0.0] * 9,
}

_FORBIDDEN_NAMES = {"depth", "pairs.jsonl", "calib_plane"}

# Locked SHA-256 digests for the v10 operating configuration (docs/PROTOCOL_real_v1.md section 4).
OPERATING_SHA: dict[str, str] = {
    "ft_v3b": "bc169d4c180b6573c614be0b7a7de34841b02604d665c88ad7a5a82162232291",
    "q_sim": "121f91edc69eed668d4e02dd3051da8428ff7c4a492ec9413e35bededa65f774",
    "policy_file": "cf7e8f01308a3ada13ee7162977df0d52b6aedfa1be91e251c4fdf6cf6834c3f",
    "policy_state": "2a38f3187262a34989d28a927b9cb88de32cbeb467f7721a104ea002ee2a55f0",
    "alpha": DEFAULT_ALPHA,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_within_rgb_root(path: Path, rgb_root: Path) -> Path:
    """Resolve `path` and require that its real target lies strictly inside `rgb_root`."""
    root = Path(rgb_root).resolve(strict=True)
    if path.is_symlink():
        target = path.resolve(strict=True)
        if target != root and root not in target.parents:
            raise ValueError(f"Symlink escapes RGB-only directory: {path} -> {target}")
    resolved = path.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Path escapes RGB-only directory: {path} -> {resolved}")
    return resolved


def assert_rgb_only_dir(rgb_dir: Path) -> Path:
    """Verify `rgb_dir` exists, contains no escaping symlinks, and contains no D435 depth artifacts."""
    root = Path(rgb_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RGB directory does not exist: {root}")
    for p in root.rglob("*"):
        if p.is_symlink():
            target = p.resolve(strict=True)
            if target != root and root not in target.parents:
                raise ValueError(f"Forbidden symlink escaping rgb_dir: {p} -> {target}")
        name_l = p.name.lower()
        if p.is_dir() and name_l in _FORBIDDEN_NAMES:
            raise ValueError(f"Forbidden non-RGB directory found inside rgb_dir: {p}")
        if p.is_file():
            if name_l in _FORBIDDEN_NAMES or name_l.startswith("depth_") or p.suffix.lower() == ".npy":
                raise ValueError(f"Forbidden depth/manifest artifact found inside rgb_dir: {p}")
    return root


def is_operating_summary(summary: dict[str, Any]) -> bool:
    """Return True iff `summary` proves the locked v10 operating config (DA2 ft_v3b + v4c32_s0 + q_sim a=0.05)."""
    da2 = summary.get("da2") or {}
    pol = summary.get("policy") or {}
    conf = summary.get("conformal") or {}
    return bool(
        da2.get("da2_file_sha256") == OPERATING_SHA["ft_v3b"]
        and pol.get("policy_file_sha256") == OPERATING_SHA["policy_file"]
        and pol.get("policy_state_sha256") == OPERATING_SHA["policy_state"]
        and conf.get("enabled") is True
        and conf.get("q_sha256") == OPERATING_SHA["q_sim"]
        and str(conf.get("alpha")) == OPERATING_SHA["alpha"]
    )


def load_q_table(q_path: Path, alpha: str = DEFAULT_ALPHA) -> tuple[np.ndarray, str]:
    """Load and validate a v10 split-conformal quantile table."""
    q_path = Path(q_path)
    raw = json.loads(q_path.read_text(encoding="utf-8"))
    if not np.array_equal(raw.get("bins"), BINS):
        raise ValueError(f"Bins in {q_path} do not match conformal_depth.BINS")
    if str(alpha) not in raw:
        raise KeyError(f"Alpha {alpha!r} not found in {q_path}")
    q = np.asarray(raw[str(alpha)], dtype=np.float64)
    if (
        q.shape != (len(BINS) - 1,)
        or not np.isfinite(q).all()
        or bool((q < 1.0).any())
        or bool((np.diff(q) > 1e-9).any())
        or bool((q[BINS[:-1] >= 4.0] != 1.0).any())
    ):
        raise ValueError(f"Invalid conformal margin vector for alpha={alpha} in {q_path}")
    return q, sha256_file(q_path)


def load_policy(policy_dir: Path = DEFAULT_POLICY) -> tuple[Actor, dict[str, Any]]:
    """Load and SHA-verify Actor policy matching diffdodge_ros/node.py."""
    policy_dir = Path(policy_dir)
    meta = json.loads((policy_dir / "policy.json").read_text(encoding="utf-8"))
    a_max_xy, a_max_z = map(float, meta["a_max"])
    weights_path = policy_dir / "best.pt"
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_sha = sha256_state(weights)
    if state_sha != meta["sha256"]:
        raise ValueError(f"Policy state SHA mismatch for {weights_path}")
    fs = meta.get("frame_stack") or {}
    in_ch = int(fs.get("k", 1))
    if in_ch != 1:
        raise ValueError(f"Expected single-frame policy (in_ch=1), got in_ch={in_ch}")
    actor = Actor(a_max_xy=a_max_xy, a_max_z=a_max_z, in_ch=in_ch)
    actor.load_state_dict(weights)
    actor.eval()
    info = {
        "policy_dir": str(policy_dir.resolve()),
        "policy_file_sha256": sha256_file(weights_path),
        "policy_state_sha256": state_sha,
        "a_max": [a_max_xy, a_max_z],
    }
    return actor, info


def load_da2_small(weights: Path | str | None = DEFAULT_DA2, device: str = "cpu") -> tuple[Any, dict[str, Any]]:
    """Load DA2-Small (pretrained or fine-tuned) on `device`, rejecting ViT-B."""
    if os.environ.get("DD_DA2_ARCH") == "base":
        raise ValueError("Protocol forbids DA2 ViT-B (DD_DA2_ARCH=base)")
    w_str = None if weights in (None, "", "base", "pretrained") else str(weights)
    if w_str is not None:
        sd = torch.load(w_str, map_location="cpu", weights_only=True)
        if any(v.ndim == 4 and v.shape[0] == 768 for k, v in sd.items() if "patch_embeddings" in k):
            raise ValueError(f"Protocol forbids DA2 ViT-B weights: {w_str}")
    model = infer.load_model(w_str, device=device)
    model.eval()
    info = {
        "da2_path": str(Path(w_str).resolve()) if w_str is not None else "pretrained",
        "da2_model_id": infer.HF_ID,
        "da2_file_sha256": infer.file_sha256(w_str) if w_str is not None else None,
        "da2_state_sha256": sha256_state(model.state_dict()),
    }
    return model, info


@torch.inference_mode()
def predict_native_rgb(model: Any, rgb: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Run DA2 on native 4:3 RGB crop using the exact infer.py preprocessing (no RGB padding)."""
    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError(f"Expected uint8 RGB [H,W,3], got {rgb_arr.shape}")
    if rgb_arr.shape[:2] == infer.OUT_HW:
        return infer.predict(model, rgb_arr, device=device, fp16=False)[0].cpu().numpy().astype(np.float32)
    x = torch.from_numpy(rgb_arr).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=infer.IN_HW, mode="bicubic", align_corners=False)
    x = ((x / 255.0) - infer.MEAN) / infer.STD
    y = model(pixel_values=x.to(device)).predicted_depth
    y = F.interpolate(y[:, None].float(), size=rgb_arr.shape[:2], mode="bilinear", align_corners=False)
    return y[0, 0].cpu().numpy().astype(np.float32)


def rgb_prediction_to_grid(
    pred_m: np.ndarray,
    K_real: np.ndarray,
    q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project RGB-predicted metric map onto the 12x16 policy grid and optionally apply `q`.

    Returns (grid_m, coverage, obs) where uncovered cells receive FAR_FILL_M = 20.0 m.
    Depends strictly on the RGB prediction and K_real; never uses D435 depth.
    """
    pred = np.asarray(pred_m, dtype=np.float32)
    if pred.ndim != 2 or not np.isfinite(pred).all() or bool((pred < 0).any()):
        raise ValueError("RGB prediction must be a finite, non-negative 2D metric array")
    h, w = pred.shape
    z, valid = geom.resample_to_sim(np.maximum(pred, 0.3), K_real)
    pooled, ok = geom.pool_grid(z, valid, mode="min")
    coverage = geom.cell_coverage(K_real, (w, h))
    grid_raw = geom.policy_grid(pooled, ok, coverage).astype(np.float32)
    grid_m = apply_conformal(grid_raw, q).astype(np.float32) if q is not None else grid_raw
    obs = depth_proc(torch.from_numpy(grid_m)[None], pool=1)[0, 0].numpy().astype(np.float32)
    return grid_m, coverage, obs


@torch.inference_mode()
def infer_policy_commands(
    actor: Actor,
    grid_m: np.ndarray,
    a_max: tuple[float, float] = (6.0, 3.0),
    states: dict[str, list[float]] | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Evaluate `actor` on `grid_m` for each fixed 17-d state, matching diffdodge_ros/node.py."""
    state_map = FIXED_STATES if states is None else states
    a_max_xy, a_max_z = float(a_max[0]), float(a_max[1])
    obs_t = depth_proc(torch.as_tensor(grid_m, dtype=torch.float32)[None], pool=1)
    out: dict[str, dict[str, list[float]]] = {}
    for name, svec in state_map.items():
        if len(svec) != 17:
            raise ValueError(f"State {name!r} must have 17 elements, got {len(svec)}")
        st = torch.tensor([svec], dtype=torch.float32)
        a_raw = actor(obs_t, st)[0].detach().cpu().numpy().astype(np.float64)
        a_cmd = a_raw.copy()
        xy_norm = float(np.linalg.norm(a_cmd[:2]))
        if xy_norm > a_max_xy:
            a_cmd[:2] *= a_max_xy / xy_norm
        a_cmd[2] = float(np.clip(a_cmd[2], -a_max_z, a_max_z))
        out[name] = {
            "state": [float(v) for v in svec],
            "a_raw": [float(v) for v in a_raw],
            "a_cmd": [float(v) for v in a_cmd],
        }
    return out


def discover_rgb_frames(rgb_dir: Path) -> list[dict[str, Any]]:
    """Discover RGB frames and their `camera_info.json` inside an RGB-only directory."""
    root = assert_rgb_only_dir(rgb_dir)
    items: list[dict[str, Any]] = []
    for png in sorted(root.rglob("frame_*.png")):
        real_png = resolve_within_rgb_root(png, root)
        pose_dir = png.parent
        cam_path = pose_dir / "camera_info.json"
        if not cam_path.is_file():
            raise FileNotFoundError(f"Missing camera_info.json next to {png}")
        real_cam = resolve_within_rgb_root(cam_path, root)
        cam_info = json.loads(real_cam.read_text(encoding="utf-8"))
        meta_path = png.with_suffix(".meta.json")
        meta = {}
        if meta_path.exists():
            real_meta = resolve_within_rgb_root(meta_path, root)
            meta = json.loads(real_meta.read_text(encoding="utf-8"))
        forbidden = [k for k in meta if "depth" in k.lower()]
        if forbidden:
            raise ValueError(f"Forbidden depth keys in RGB metadata {meta_path}: {forbidden}")
        items.append({
            "rgb_path": real_png,
            "rgb_relpath": str(png.relative_to(root)),
            "camera_info": cam_info,
            "meta": meta,
        })
    return items


def replay_rgb_directory(
    rgb_dir: Path,
    out_dir: Path,
    predictor: Callable[[np.ndarray], np.ndarray],
    actor: Actor,
    q: np.ndarray | None = None,
    q_meta: dict[str, Any] | None = None,
    da2_meta: dict[str, Any] | None = None,
    policy_meta: dict[str, Any] | None = None,
    a_max: tuple[float, float] = (6.0, 3.0),
    max_frames: int | None = None,
) -> tuple[Path, Path]:
    """Replay all RGB frames under `rgb_dir` and write audit `replay.jsonl` + `replay_summary.json`.

    Never accepts or accesses any D435 depth input. Raises on empty input, identity mismatch,
    or if zero frames are processed.
    """
    root = assert_rgb_only_dir(rgb_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = discover_rgb_frames(root)
    if max_frames is not None:
        items = items[: int(max_frames)]
    if not items:
        raise ValueError(f"No RGB frames (frame_*.png) found under {root}")

    log_path = out_dir / "replay.jsonl"
    summary_path = out_dir / "replay_summary.json"
    lat_total_ms: list[float] = []
    n_dropped = 0
    drop_reasons: list[str] = []
    n_processed = 0
    t_wall0 = time.monotonic()

    with log_path.open("w", encoding="utf-8") as log_f:
        for idx, item in enumerate(items):
            t0 = time.monotonic()
            png: Path = resolve_within_rgb_root(item["rgb_path"], root)
            cam = item["camera_info"]
            meta = item["meta"]
            rgb_sha = sha256_file(png)
            expected_sha = meta.get("rgb_sha256")
            if expected_sha is not None and rgb_sha != expected_sha:
                raise ValueError(
                    f"RGB SHA mismatch for {item['rgb_relpath']}: expected {expected_sha}, got {rgb_sha}"
                )
            try:
                with Image.open(png) as im:
                    rgb = np.array(im.convert("RGB"), dtype=np.uint8)
                K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
                expected_size = tuple(cam["size"])
                if (rgb.shape[1], rgb.shape[0]) != expected_size:
                    raise ValueError(f"RGB size {(rgb.shape[1], rgb.shape[0])} != camera_info size {expected_size}")
            except Exception as err:
                n_dropped += 1
                drop_reasons.append(f"{item['rgb_relpath']}: {type(err).__name__}: {err}")
                continue

            t_da0 = time.monotonic()
            pred_m = predictor(rgb)
            t_da1 = time.monotonic()
            grid_m, coverage, obs = rgb_prediction_to_grid(pred_m, K, q=q)
            t_gr1 = time.monotonic()
            cmd_map = infer_policy_commands(actor, grid_m, a_max=a_max)
            t_end = time.monotonic()

            total_ms = (t_end - t0) * 1000.0
            lat_total_ms.append(total_ms)
            n_processed += 1

            record = {
                "frame_idx": idx,
                "rgb_relpath": item["rgb_relpath"],
                "rgb_sha256": rgb_sha,
                "layout_id": meta.get("layout_id"),
                "pose_id": meta.get("pose_id"),
                "pair_id": meta.get("pair_id"),
                "rgb_stamp_ns": meta.get("rgb_stamp_ns"),
                "K": K.tolist(),
                "size": [int(rgb.shape[1]), int(rgb.shape[0])],
                "crop": cam.get("crop"),
                "profile": cam.get("profile"),
                "coverage": coverage.astype(bool).tolist(),
                "grid_m": grid_m.astype(float).tolist(),
                "obs": obs.astype(float).tolist(),
                "states": cmd_map,
                "timing_ms": {
                    "da2_ms": round((t_da1 - t_da0) * 1000.0, 3),
                    "grid_ms": round((t_gr1 - t_da1) * 1000.0, 3),
                    "policy_ms": round((t_end - t_gr1) * 1000.0, 3),
                    "total_ms": round(total_ms, 3),
                },
            }
            log_f.write(json.dumps(record, allow_nan=False) + "\n")

    if n_processed == 0:
        raise RuntimeError(
            f"Zero RGB frames processed out of {len(items)} under {root}; reasons: {drop_reasons[:5]}"
        )

    wall_s = max(time.monotonic() - t_wall0, 1e-6)
    total_seen = n_processed + n_dropped
    summary: dict[str, Any] = {
        "schema": "dd-real-replay-v1",
        "rgb_dir": str(root),
        "n_frames_total": total_seen,
        "n_frames_processed": n_processed,
        "n_frames_dropped": n_dropped,
        "drop_rate": float(n_dropped / total_seen) if total_seen else 0.0,
        "drop_reasons": drop_reasons,
        "throughput_hz": float(n_processed / wall_s) if n_processed else 0.0,
        "latency_ms": {
            "p50": float(np.percentile(lat_total_ms, 50)) if lat_total_ms else None,
            "p95": float(np.percentile(lat_total_ms, 95)) if lat_total_ms else None,
            "mean": float(np.mean(lat_total_ms)) if lat_total_ms else None,
            "max": float(np.max(lat_total_ms)) if lat_total_ms else None,
        },
        "da2": da2_meta or {},
        "policy": policy_meta or {},
        "conformal": q_meta or {"enabled": q is not None, "q": q.tolist() if q is not None else None, "bins": BINS.tolist()},
        "fixed_states": FIXED_STATES,
        "far_fill_m": float(geom.FAR_FILL_M),
        "replay_log": str(log_path.resolve()),
        "replay_log_sha256": sha256_file(log_path),
    }
    summary["is_operating_config"] = is_operating_summary(summary)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return log_path, summary_path


def compare_replay_logs(log_a: Path, log_b: Path, atol: float = 1e-5) -> dict[str, Any]:
    """Check determinism between two non-empty replay JSONL logs (Gate G5: max |da_cmd| <= 1e-5)."""
    rows_a = [json.loads(line) for line in Path(log_a).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows_b = [json.loads(line) for line in Path(log_b).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows_a or not rows_b:
        raise ValueError(f"Cannot verify determinism on empty replay log(s): {len(rows_a)} vs {len(rows_b)}")
    if len(rows_a) != len(rows_b):
        raise ValueError(f"Frame count mismatch: {len(rows_a)} vs {len(rows_b)}")

    max_grid_diff = 0.0
    max_cmd_diff = 0.0
    for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        if ra["rgb_relpath"] != rb["rgb_relpath"] or ra["rgb_sha256"] != rb["rgb_sha256"]:
            raise ValueError(f"Frame identity mismatch at index {i}")
        ga = np.asarray(ra["grid_m"], dtype=np.float64)
        gb = np.asarray(rb["grid_m"], dtype=np.float64)
        if ga.shape != geom.GRID or gb.shape != geom.GRID:
            raise ValueError(f"Invalid grid shape at index {i}: {ga.shape} vs {gb.shape}")
        if not (np.isfinite(ga).all() and np.isfinite(gb).all()):
            raise ValueError(f"Non-finite grid values at index {i}")
        g_diff = float(np.max(np.abs(ga - gb)))
        max_grid_diff = max(max_grid_diff, g_diff)
        for sname in FIXED_STATES:
            ca = np.asarray(ra["states"][sname]["a_cmd"], dtype=np.float64)
            cb = np.asarray(rb["states"][sname]["a_cmd"], dtype=np.float64)
            if ca.shape != (3,) or cb.shape != (3,):
                raise ValueError(f"Invalid command shape for {sname} at index {i}: {ca.shape} vs {cb.shape}")
            if not (np.isfinite(ca).all() and np.isfinite(cb).all()):
                raise ValueError(f"Non-finite command values for {sname} at index {i}")
            max_cmd_diff = max(max_cmd_diff, float(np.max(np.abs(ca - cb))))

    passed = bool(max_cmd_diff <= atol and max_grid_diff <= atol)
    return {
        "n_frames": len(rows_a),
        "max_grid_diff": max_grid_diff,
        "max_cmd_diff": max_cmd_diff,
        "atol": float(atol),
        "passed": passed,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rgb-dir", type=Path, required=True, help="RGB-only directory (no depth files allowed)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for replay.jsonl and replay_summary.json")
    ap.add_argument("--da2", default=str(DEFAULT_DA2), help="DA2-Small weights path or 'pretrained'")
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Policy checkpoint directory")
    ap.add_argument("--q-json", type=Path, default=DEFAULT_Q_SIM, help="Conformal margin JSON (set 'none' for raw)")
    ap.add_argument("--alpha", default=DEFAULT_ALPHA, help="Alpha key in q-json (default: 0.05)")
    ap.add_argument("--no-conformal", action="store_true", help="Run raw DA2 without q_sim margin")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device (default: cpu)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--check-determinism", action="store_true", help="Replay twice and assert command diff <= 1e-5")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)

    actor, policy_meta = load_policy(args.policy)
    model, da2_meta = load_da2_small(args.da2, device=args.device)

    q = None
    q_meta: dict[str, Any] = {"enabled": False, "q_path": None, "q_sha256": None, "alpha": None, "bins": BINS.tolist(), "q": None}
    if not args.no_conformal and str(args.q_json).lower() != "none":
        q, q_sha = load_q_table(args.q_json, alpha=args.alpha)
        # R15 section 2.3: never borrow ft_v3b's q_sim table for another DA2 model.
        if q_sha == OPERATING_SHA["q_sim"] and da2_meta.get("da2_file_sha256") != OPERATING_SHA["ft_v3b"]:
            raise ValueError(
                "Refusing to apply ft_v3b q_sim table to a different DA2 model (R15 section 2.3); "
                "pass --no-conformal or that model's own calibration JSON."
            )
        q_meta = {
            "enabled": True,
            "q_path": str(args.q_json.resolve()),
            "q_sha256": q_sha,
            "alpha": str(args.alpha),
            "bins": BINS.tolist(),
            "q": q.tolist(),
        }

    predictor = lambda rgb: predict_native_rgb(model, rgb, device=args.device)
    log1, summ1 = replay_rgb_directory(
        rgb_dir=args.rgb_dir,
        out_dir=args.out,
        predictor=predictor,
        actor=actor,
        q=q,
        q_meta=q_meta,
        da2_meta=da2_meta,
        policy_meta=policy_meta,
        a_max=tuple(policy_meta["a_max"]),
        max_frames=args.max_frames,
    )
    print(f"Wrote {log1} and {summ1}")

    if args.check_determinism:
        run2_dir = args.out / "_determinism_check"
        log2, _ = replay_rgb_directory(
            rgb_dir=args.rgb_dir,
            out_dir=run2_dir,
            predictor=predictor,
            actor=actor,
            q=q,
            q_meta=q_meta,
            da2_meta=da2_meta,
            policy_meta=policy_meta,
            a_max=tuple(policy_meta["a_max"]),
            max_frames=args.max_frames,
        )
        cmp_res = compare_replay_logs(log1, log2, atol=1e-5)
        (args.out / "determinism_check.json").write_text(
            json.dumps(cmp_res, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(cmp_res, indent=2))
        if not cmp_res["passed"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
