"""RealSense D435 RGB-D capture utility for real-world domain evaluation (R15 section 2.1-2.2).

Captures synchronized color (RGB8) and aligned depth (Z16) streams over ROS 2 Jazzy
(`realsense2_camera`), enforces strict on-disk separation between `rgb/` and `depth/`,
supports 1 m / 2 m flat-plane scale verification (<= 5% median ROI error), locks the
pre-registered cal/test layout schedule into `manifest.json`, and supports a `--synthetic`
dry-run mode for offline verification without hardware attached.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np
from PIL import Image


PROTOCOL_DEFAULT = Path(__file__).resolve().parents[2] / "docs" / "PROTOCOL_real_v1.md"

# Locked layout schedule from docs/PROTOCOL_real_v1.md section 2.4 (20 static layouts + 2 pilots).
LOCKED_LAYOUTS: dict[str, tuple[str, str]] = {
    # Pilots (discarded from analysis)
    "P01": ("pilot", "pilot"),
    "P02": ("pilot", "pilot"),
    # Group A: box (real_cal: L01-L02, real_test: L03-L05)
    "L01": ("box", "real_cal"),
    "L02": ("box", "real_cal"),
    "L03": ("box", "real_test"),
    "L04": ("box", "real_test"),
    "L05": ("box", "real_test"),
    # Group B: pole (real_cal: L06-L07, real_test: L08-L10)
    "L06": ("pole", "real_cal"),
    "L07": ("pole", "real_cal"),
    "L08": ("pole", "real_test"),
    "L09": ("pole", "real_test"),
    "L10": ("pole", "real_test"),
    # Group C: gap (real_cal: L11-L12, real_test: L13-L15)
    "L11": ("gap", "real_cal"),
    "L12": ("gap", "real_cal"),
    "L13": ("gap", "real_test"),
    "L14": ("gap", "real_test"),
    "L15": ("gap", "real_test"),
    # Group D: lowtex (real_cal: L16-L17, real_test: L18-L20)
    "L16": ("lowtex", "real_cal"),
    "L17": ("lowtex", "real_cal"),
    "L18": ("lowtex", "real_test"),
    "L19": ("lowtex", "real_test"),
    "L20": ("lowtex", "real_test"),
}

STATIC_POSES: dict[str, float] = {
    "d08": 0.8,
    "d15": 1.5,
    "d25": 2.5,
}

DEPTH_MIN_M = 0.4
DEPTH_MAX_M = 6.0
DEFAULT_DEPTH_SCALE_M = 0.001
DEFAULT_MAX_DT_MS = 15.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_layout(layout_id: str) -> tuple[str, str]:
    """Return (group, split) for a layout ID according to the locked schedule."""
    if layout_id in LOCKED_LAYOUTS:
        return LOCKED_LAYOUTS[layout_id]
    if layout_id.startswith("demo_"):
        return ("demo", "demo")
    raise ValueError(
        f"Unknown layout_id {layout_id!r}; expected P01-P02, L01-L20, or demo_*"
    )


def compute_4_3_crop(width: int, height: int) -> tuple[int, int, int, int]:
    """Return centered (x0, y0, w, h) with exact 4:3 aspect ratio (4*h == 3*w)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {(width, height)}")
    if 3 * width == 4 * height:
        return (0, 0, width, height)
    if 3 * width > 4 * height:
        # Wider than 4:3: crop width
        target_h = (height // 3) * 3
        target_w = (target_h * 4) // 3
    else:
        # Taller than 4:3: crop height
        target_w = (width // 4) * 4
        target_h = (target_w * 3) // 4
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Image too small to crop to 4:3: {(width, height)}")
    x0 = (width - target_w) // 2
    y0 = (height - target_h) // 2
    return (x0, y0, target_w, target_h)


def apply_crop_and_intrinsics(
    img: np.ndarray,
    K: np.ndarray,
    crop: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Center-crop `img` to 4:3 (or apply explicit `crop`) and shift optical center in `K`."""
    h, w = img.shape[:2]
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    if crop is None:
        crop = compute_4_3_crop(w, h)
    x0, y0, cw, ch = crop
    if x0 < 0 or y0 < 0 or x0 + cw > w or y0 + ch > h:
        raise ValueError(f"Crop {crop} out of bounds for image {(w, h)}")
    cropped = img[y0 : y0 + ch, x0 : x0 + cw].copy()
    K_arr[0, 2] -= float(x0)
    K_arr[1, 2] -= float(y0)
    return cropped, K_arr, (int(x0), int(y0), int(cw), int(ch))


def decode_ros_rgb(msg: Any) -> np.ndarray:
    """Decode ROS 2 sensor_msgs/Image into uint8 RGB [H, W, 3]."""
    enc = str(msg.encoding)
    if enc not in ("rgb8", "bgr8"):
        raise ValueError(f"Unsupported color encoding {enc!r}; expected 'rgb8' or 'bgr8'")
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    data = bytes(msg.data)
    if len(data) != h * step or step < w * 3:
        raise ValueError(f"Invalid RGB message layout: h={h}, w={w}, step={step}, bytes={len(data)}")
    arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=data, strides=(step, 3, 1)).copy()
    if enc == "bgr8":
        arr = arr[:, :, ::-1].copy()
    return arr


def decode_ros_depth_z16(msg: Any) -> np.ndarray:
    """Decode ROS 2 sensor_msgs/Image (16UC1) into raw Z16 uint16 [H, W] in millimetres."""
    enc = str(msg.encoding)
    if enc not in ("16UC1", "mono16"):
        raise ValueError(f"Unsupported depth encoding {enc!r}; expected '16UC1' (Z16)")
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    data = bytes(msg.data)
    if len(data) != h * step or step < w * 2:
        raise ValueError(f"Invalid Z16 message layout: h={h}, w={w}, step={step}, bytes={len(data)}")
    dtype = np.dtype(">u2" if getattr(msg, "is_bigendian", 0) else "<u2")
    arr = np.ndarray((h, w), dtype=dtype, buffer=data, strides=(step, 2))
    return np.ascontiguousarray(arr, dtype=np.uint16)


def ros_stamp_ns(stamp: Any) -> int:
    """Convert ROS 2 builtin_interfaces/Time to integer nanoseconds."""
    sec = int(getattr(stamp, "sec"))
    nsec = int(getattr(stamp, "nanosec", getattr(stamp, "nsec", 0)))
    return sec * 1_000_000_000 + nsec


def parse_rs_metadata(json_str: str | None) -> tuple[float | None, int | None]:
    """Extract (device_timestamp, frame_number) from realsense2_camera_msgs/Metadata json_data."""
    if not json_str:
        return None, None
    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        return None, None
    dev_ts = obj.get("frame_timestamp", obj.get("sensor_timestamp", obj.get("backend_timestamp")))
    fnum = obj.get("frame_number")
    return (float(dev_ts) if dev_ts is not None else None, int(fnum) if fnum is not None else None)


def match_one_to_one(
    rgb_buf: deque[dict[str, Any]],
    depth_buf: deque[dict[str, Any]],
    max_dt_ms: float = DEFAULT_MAX_DT_MS,
) -> tuple[dict[str, Any], dict[str, Any], float] | None:
    """Pop the closest 1-to-1 (rgb, depth) pair with |t_rgb - t_depth| <= max_dt_ms.

    Drops frames older than the matched pair so each sensor frame is used at most once.
    Returns (rgb_item, depth_item, dt_ms) or None if no valid pair exists yet.
    """
    max_dt_ns = int(round(max_dt_ms * 1_000_000.0))
    best: tuple[int, int, int] | None = None  # (abs_dt_ns, rgb_idx, depth_idx)
    for i, r in enumerate(rgb_buf):
        r_ns = int(r["stamp_ns"])
        for j, d in enumerate(depth_buf):
            dt_ns = abs(r_ns - int(d["stamp_ns"]))
            if dt_ns <= max_dt_ns:
                if best is None or dt_ns < best[0]:
                    best = (dt_ns, i, j)
    if best is None:
        return None
    dt_ns, ri, dj = best
    rgb_item = rgb_buf[ri]
    depth_item = depth_buf[dj]
    # Remove matched items and any strictly older unmatched frames to preserve monotonic 1-to-1 pairing.
    for _ in range(ri + 1):
        rgb_buf.popleft()
    for _ in range(dj + 1):
        depth_buf.popleft()
    return rgb_item, depth_item, dt_ns / 1_000_000.0


def check_plane_calibration(
    depth_z16_frames: list[np.ndarray],
    target_m: float,
    depth_scale_m: float = DEFAULT_DEPTH_SCALE_M,
    roi_frac: float = 0.20,
    min_m: float = DEPTH_MIN_M,
    max_m: float = DEPTH_MAX_M,
    max_rel_err: float = 0.05,
) -> dict[str, Any]:
    """Verify D435 scale on a flat target at `target_m` using center ROI median depth (R15 section 2.2).

    Filters Z16 directly in integer sensor units (mm for depth_scale_m=0.001) so exact boundary
    values (400 mm, 6000 mm, and exact +/-5% at 950/1050 mm or 1900/2100 mm) are never lost to
    float32 multiplication roundoff. Reports `valid_frac` descriptively without adding an extra
    ROI-fraction gate beyond requiring a non-empty valid ROI.
    """
    if target_m <= 0 or not math.isfinite(target_m):
        raise ValueError(f"target_m must be positive and finite, got {target_m}")
    if depth_scale_m <= 0 or not math.isfinite(depth_scale_m):
        raise ValueError(f"depth_scale_m must be positive and finite, got {depth_scale_m}")
    if not depth_z16_frames:
        raise ValueError("Expected at least one depth frame for plane calibration")

    use_mm = math.isclose(float(depth_scale_m), 0.001, rel_tol=0.0, abs_tol=1e-12)
    min_u = int(round(min_m / depth_scale_m))
    max_u = int(round(max_m / depth_scale_m))
    target_u = float(target_m) / float(depth_scale_m)

    roi_vals: list[np.ndarray] = []
    total_roi_px = 0
    valid_roi_px = 0
    for z16 in depth_z16_frames:
        arr = np.asarray(z16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D depth frame, got shape {arr.shape}")
        h, w = arr.shape
        rh = max(1, int(round(h * roi_frac)))
        rw = max(1, int(round(w * roi_frac)))
        y0 = (h - rh) // 2
        x0 = (w - rw) // 2
        patch = arr[y0 : y0 + rh, x0 : x0 + rw]
        total_roi_px += patch.size
        if use_mm and np.issubdtype(patch.dtype, np.integer):
            valid = (patch > 0) & (patch >= min_u) & (patch <= max_u)
            valid_roi_px += int(valid.sum())
            if valid.any():
                roi_vals.append(patch[valid].astype(np.float64))
        else:
            d_u = patch.astype(np.float64)
            valid = np.isfinite(d_u) & (d_u > 0.0) & (d_u >= min_u) & (d_u <= max_u)
            valid_roi_px += int(valid.sum())
            if valid.any():
                roi_vals.append(d_u[valid])

    valid_frac = valid_roi_px / max(1, total_roi_px)
    if not roi_vals:
        return {
            "target_m": float(target_m),
            "median_m": None,
            "median_mm": None,
            "abs_err_m": None,
            "rel_err": None,
            "max_rel_err": float(max_rel_err),
            "valid_frac": float(valid_frac),
            "n_frames": len(depth_z16_frames),
            "roi_frac": float(roi_frac),
            "passed": False,
        }
    all_valid_u = np.concatenate(roi_vals)
    median_u = float(np.median(all_valid_u))
    abs_err_u = abs(median_u - target_u)
    rel_err = abs_err_u / target_u
    median_m = median_u / 1000.0 if use_mm else median_u * float(depth_scale_m)
    abs_err_m = abs_err_u / 1000.0 if use_mm else abs_err_u * float(depth_scale_m)
    passed = bool(abs_err_u <= target_u * float(max_rel_err) + 1e-9)
    return {
        "target_m": float(target_m),
        "median_m": float(median_m),
        "median_mm": float(median_u) if use_mm else float(median_m * 1000.0),
        "abs_err_m": float(abs_err_m),
        "rel_err": float(rel_err),
        "max_rel_err": float(max_rel_err),
        "valid_frac": float(valid_frac),
        "n_frames": len(depth_z16_frames),
        "roi_frac": float(roi_frac),
        "passed": passed,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".tmp-") as tmp:
        tmp_path = Path(tmp) / path.name
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(path)


def write_camera_info(
    rgb_pose_dir: Path,
    K: np.ndarray,
    size_wh: tuple[int, int],
    crop: tuple[int, int, int, int],
    raw_size_wh: tuple[int, int],
    profile: str,
    distortion: list[float] | None = None,
    frame_id: str = "",
) -> Path:
    """Write RGB camera intrinsics/profile metadata inside the RGB tree."""
    info = {
        "K": np.asarray(K, dtype=np.float64).reshape(3, 3).tolist(),
        "size": [int(size_wh[0]), int(size_wh[1])],
        "crop": [int(v) for v in crop],
        "raw_size": [int(raw_size_wh[0]), int(raw_size_wh[1])],
        "profile": str(profile),
        "D": [float(v) for v in (distortion or [])],
        "frame_id": str(frame_id),
    }
    out = rgb_pose_dir / "camera_info.json"
    _atomic_write_json(out, info)
    return out


def write_pair(
    root: Path,
    layout_id: str,
    pose_id: str,
    pair_id: int,
    rgb: np.ndarray,
    depth_z16: np.ndarray | None,
    rgb_meta: dict[str, Any],
    depth_meta: dict[str, Any] | None = None,
    rgb_subdir: str = "rgb",
    depth_subdir: str = "depth",
) -> tuple[Path, Path | None]:
    """Write one captured frame atomically, strictly separating RGB and depth trees.

    `rgb_meta` must never contain depth paths or depth statistics.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB [H,W,3], got {rgb.shape} {rgb.dtype}")
    forbidden_keys = [k for k in rgb_meta if "depth" in k.lower()]
    if forbidden_keys:
        raise ValueError(f"RGB metadata must not contain depth keys: {forbidden_keys}")

    rgb_dir = Path(root) / rgb_subdir / layout_id / pose_id
    rgb_dir.mkdir(parents=True, exist_ok=True)
    stem = f"frame_{pair_id:04d}"
    rgb_path = rgb_dir / f"{stem}.png"
    with TemporaryDirectory(dir=rgb_dir, prefix=".tmp-") as tmp:
        tmp_png = Path(tmp) / rgb_path.name
        Image.fromarray(rgb).save(tmp_png)
        tmp_png.replace(rgb_path)

    full_rgb_meta = dict(rgb_meta)
    full_rgb_meta["pair_id"] = int(pair_id)
    full_rgb_meta["rgb_sha256"] = sha256_file(rgb_path)
    _atomic_write_json(rgb_dir / f"{stem}.meta.json", full_rgb_meta)

    depth_path: Path | None = None
    if depth_z16 is not None:
        if depth_z16.ndim != 2 or depth_z16.dtype != np.uint16:
            raise ValueError(f"Expected uint16 Z16 depth [H,W], got {depth_z16.shape} {depth_z16.dtype}")
        if depth_z16.shape != rgb.shape[:2]:
            raise ValueError(f"Aligned depth shape {depth_z16.shape} != RGB shape {rgb.shape[:2]}")
        depth_dir = Path(root) / depth_subdir / layout_id / pose_id
        depth_dir.mkdir(parents=True, exist_ok=True)
        d_stem = f"depth_{pair_id:04d}"
        depth_path = depth_dir / f"{d_stem}.npy"
        with TemporaryDirectory(dir=depth_dir, prefix=".tmp-") as tmp:
            tmp_npy = Path(tmp) / depth_path.name
            np.save(tmp_npy, depth_z16, allow_pickle=False)
            tmp_npy.replace(depth_path)
        full_depth_meta = dict(depth_meta or {})
        full_depth_meta["pair_id"] = int(pair_id)
        full_depth_meta["depth_sha256"] = sha256_file(depth_path)
        full_depth_meta.setdefault("depth_scale_m", DEFAULT_DEPTH_SCALE_M)
        full_depth_meta.setdefault("encoding", "16UC1")
        _atomic_write_json(depth_dir / f"{d_stem}.meta.json", full_depth_meta)

    return rgb_path, depth_path


def init_manifest(
    root: Path,
    protocol_path: Path = PROTOCOL_DEFAULT,
    profile: str = "640x480x30",
    depth_scale_m: float = DEFAULT_DEPTH_SCALE_M,
    overwrite: bool = False,
) -> Path:
    """Create locked dataset manifest before capture starts (R15 section 2.2)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "manifest.json"
    if mpath.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {mpath}")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")

    layouts = {
        lid: {
            "group": grp,
            "split": spl,
            "room_id": None,
            "poses": {p: {"distance_m": d, "n_pairs": 0} for p, d in STATIC_POSES.items()},
        }
        for lid, (grp, spl) in LOCKED_LAYOUTS.items()
    }
    manifest = {
        "schema": "dd-real-d435-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "profile": str(profile),
        "depth_scale_m": float(depth_scale_m),
        "valid_depth_range_m": [DEPTH_MIN_M, DEPTH_MAX_M],
        "max_pair_dt_ms": DEFAULT_MAX_DT_MS,
        "plane_calibration": {},
        "layouts": layouts,
        "demo_clips": {},
    }
    _atomic_write_json(mpath, manifest)
    return mpath


def load_manifest(root: Path) -> dict[str, Any]:
    mpath = Path(root) / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"manifest.json not found under {root}; run `record_real.py init` first")
    return json.loads(mpath.read_text(encoding="utf-8"))


def save_manifest(root: Path, manifest: dict[str, Any]) -> None:
    _atomic_write_json(Path(root) / "manifest.json", manifest)


class _SyntheticStream:
    """Deterministic synthetic RGB-D stream for dry-run verification without hardware."""

    def __init__(self, width: int = 640, height: int = 480, target_depth_m: float = 1.5, seed: int = 0):
        self.width = int(width)
        self.height = int(height)
        self.target_depth_m = float(target_depth_m)
        self.rng = np.random.default_rng(seed)
        self.idx = 0
        # Typical D435 ~69 deg HFOV at 640x480: fx ~ 460
        fx = float(width) / (2.0 * math.tan(math.radians(69.0) / 2.0))
        self.K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.D = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.frame_id = "camera_color_optical_frame"
        self.profile = f"{width}x{height}x30"

    def close(self) -> None:
        return

    def next_pair(self, require_depth: bool = True, timeout_s: float = 5.0) -> dict[str, Any]:
        del timeout_s
        self.idx += 1
        stamp_ns = 1_700_000_000_000_000_000 + self.idx * 200_000_000
        # Simple deterministic RGB gradient with subtle pattern
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        rgb = np.stack(
            [
                ((xx * 255) // max(1, self.width - 1)).astype(np.uint8),
                ((yy * 255) // max(1, self.height - 1)).astype(np.uint8),
                np.full((self.height, self.width), (self.idx * 17) % 256, dtype=np.uint8),
            ],
            axis=-1,
        )
        depth_z16 = None
        if require_depth:
            mm = int(round(self.target_depth_m * 1000.0))
            depth_z16 = np.full((self.height, self.width), mm, dtype=np.uint16)
        return {
            "rgb": rgb,
            "depth_z16": depth_z16,
            "K": self.K.copy(),
            "D": list(self.D),
            "frame_id": self.frame_id,
            "rgb_stamp_ns": stamp_ns,
            "depth_stamp_ns": stamp_ns + 1_000_000 if require_depth else None,
            "dt_ms": 1.0 if require_depth else None,
            "rgb_device_ts": float(stamp_ns) * 1e-6,
            "rgb_frame_number": self.idx,
            "depth_device_ts": float(stamp_ns + 1_000_000) * 1e-6 if require_depth else None,
            "depth_frame_number": self.idx if require_depth else None,
        }


class _Ros2RealSenseStream:
    """ROS 2 Jazzy subscriber for realsense2_camera color and aligned depth topics."""

    def __init__(
        self,
        rgb_topic: str = "/camera/camera/color/image_raw",
        rgb_info_topic: str = "/camera/camera/color/camera_info",
        depth_topic: str = "/camera/camera/aligned_depth_to_color/image_raw",
        rgb_meta_topic: str = "/camera/camera/color/metadata",
        depth_meta_topic: str = "/camera/camera/depth/metadata",
        max_dt_ms: float = DEFAULT_MAX_DT_MS,
        profile: str = "640x480x30",
    ):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image as RosImage

        self.rclpy = rclpy
        self.max_dt_ms = float(max_dt_ms)
        self.profile = str(profile)
        self.context = Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("dd_real_recorder", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.K: np.ndarray | None = None
        self.D: list[float] = []
        self.frame_id: str = ""
        self.rgb_buf: deque[dict[str, Any]] = deque(maxlen=64)
        self.depth_buf: deque[dict[str, Any]] = deque(maxlen=64)
        self.rgb_meta_by_ns: dict[int, tuple[float | None, int | None]] = {}
        self.depth_meta_by_ns: dict[int, tuple[float | None, int | None]] = {}
        self.n_rgb_rx = 0
        self.n_depth_rx = 0

        self.node.create_subscription(CameraInfo, rgb_info_topic, self._on_info, qos)
        self.node.create_subscription(RosImage, rgb_topic, self._on_rgb, qos)
        self.node.create_subscription(RosImage, depth_topic, self._on_depth, qos)
        try:
            from realsense2_camera_msgs.msg import Metadata

            self.node.create_subscription(Metadata, rgb_meta_topic, self._on_rgb_meta, qos)
            self.node.create_subscription(Metadata, depth_meta_topic, self._on_depth_meta, qos)
        except ImportError:
            pass

    def _on_info(self, msg: Any) -> None:
        self.K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        self.D = [float(v) for v in msg.d]
        self.frame_id = str(msg.header.frame_id)

    def _on_rgb_meta(self, msg: Any) -> None:
        st = ros_stamp_ns(msg.header.stamp)
        self.rgb_meta_by_ns[st] = parse_rs_metadata(msg.json_data)
        if len(self.rgb_meta_by_ns) > 128:
            del self.rgb_meta_by_ns[min(self.rgb_meta_by_ns)]

    def _on_depth_meta(self, msg: Any) -> None:
        st = ros_stamp_ns(msg.header.stamp)
        self.depth_meta_by_ns[st] = parse_rs_metadata(msg.json_data)
        if len(self.depth_meta_by_ns) > 128:
            del self.depth_meta_by_ns[min(self.depth_meta_by_ns)]

    def _on_rgb(self, msg: Any) -> None:
        self.n_rgb_rx += 1
        st = ros_stamp_ns(msg.header.stamp)
        self.rgb_buf.append({"stamp_ns": st, "img": decode_ros_rgb(msg)})

    def _on_depth(self, msg: Any) -> None:
        self.n_depth_rx += 1
        st = ros_stamp_ns(msg.header.stamp)
        self.depth_buf.append({"stamp_ns": st, "img": decode_ros_depth_z16(msg)})

    def close(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.context)

    def clear_buffers(self) -> None:
        self.rgb_buf.clear()
        self.depth_buf.clear()

    def drain(self, duration_s: float) -> None:
        """Actively spin and discard queued frames during settle windows."""
        end = time.monotonic() + max(0.0, float(duration_s))
        while time.monotonic() < end:
            self.executor.spin_once(timeout_sec=0.01)
            self.clear_buffers()
        # One final non-blocking drain pass
        for _ in range(16):
            self.executor.spin_once(timeout_sec=0.0)
        self.clear_buffers()

    def next_pair(self, require_depth: bool = True, timeout_s: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)
            if self.K is None:
                continue
            if not require_depth:
                if self.rgb_buf:
                    r = self.rgb_buf.popleft()
                    r_ts, r_fn = self.rgb_meta_by_ns.get(r["stamp_ns"], (None, None))
                    return {
                        "rgb": r["img"],
                        "depth_z16": None,
                        "K": self.K.copy(),
                        "D": list(self.D),
                        "frame_id": self.frame_id,
                        "rgb_stamp_ns": int(r["stamp_ns"]),
                        "depth_stamp_ns": None,
                        "dt_ms": None,
                        "rgb_device_ts": r_ts,
                        "rgb_frame_number": r_fn,
                        "depth_device_ts": None,
                        "depth_frame_number": None,
                    }
                continue
            matched = match_one_to_one(self.rgb_buf, self.depth_buf, max_dt_ms=self.max_dt_ms)
            if matched is not None:
                r, d, dt_ms = matched
                r_ts, r_fn = self.rgb_meta_by_ns.get(r["stamp_ns"], (None, None))
                d_ts, d_fn = self.depth_meta_by_ns.get(d["stamp_ns"], (None, None))
                return {
                    "rgb": r["img"],
                    "depth_z16": d["img"],
                    "K": self.K.copy(),
                    "D": list(self.D),
                    "frame_id": self.frame_id,
                    "rgb_stamp_ns": int(r["stamp_ns"]),
                    "depth_stamp_ns": int(d["stamp_ns"]),
                    "dt_ms": float(dt_ms),
                    "rgb_device_ts": r_ts,
                    "rgb_frame_number": r_fn,
                    "depth_device_ts": d_ts,
                    "depth_frame_number": d_fn,
                }
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for D435 pair (K={'ok' if self.K is not None else 'missing'}, "
            f"rgb_rx={self.n_rgb_rx}, depth_rx={self.n_depth_rx})"
        )


def _settle_and_drain(stream: Any, settle_s: float) -> None:
    """Wait for exposure/pose stability while draining queued sensor frames."""
    if hasattr(stream, "drain"):
        stream.drain(settle_s)
    else:
        if settle_s > 0:
            time.sleep(settle_s)
        if hasattr(stream, "clear_buffers"):
            stream.clear_buffers()


def _next_spaced_pair(
    stream: Any,
    min_rgb_stamp_ns: int | None,
    require_depth: bool,
    timeout_s: float,
) -> dict[str, Any]:
    """Pull matched pairs from `stream`, discarding stale frames until rgb_stamp_ns >= min_rgb_stamp_ns."""
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting for a pair with rgb_stamp_ns >= {min_rgb_stamp_ns}"
            )
        sample = stream.next_pair(require_depth=require_depth, timeout_s=remaining)
        stamp_ns = int(sample["rgb_stamp_ns"])
        if min_rgb_stamp_ns is None or stamp_ns >= min_rgb_stamp_ns:
            return sample


def capture_pose(
    stream: Any,
    root: Path,
    layout_id: str,
    pose_id: str,
    n_pairs: int = 10,
    interval_s: float = 0.2,
    settle_s: float = 1.0,
    require_depth: bool = True,
    room_id: str | None = None,
    timeout_s: float = 5.0,
    depth_scale_m: float = DEFAULT_DEPTH_SCALE_M,
) -> dict[str, Any]:
    """Capture `n_pairs` frames for one (layout_id, pose_id) with strict RGB/depth separation."""
    group, split = resolve_layout(layout_id)
    if split in ("real_cal", "real_test") and pose_id not in STATIC_POSES:
        raise ValueError(f"Static layout {layout_id} requires pose in {sorted(STATIC_POSES)}, got {pose_id!r}")
    if split in ("real_cal", "real_test") and not require_depth:
        raise ValueError("Static cal/test capture requires aligned depth reference")

    distance_m = STATIC_POSES.get(pose_id)
    rgb_subdir = "pilot/rgb" if split == "pilot" else "rgb"
    depth_subdir = "pilot/depth" if split == "pilot" else "depth"

    _settle_and_drain(stream, settle_s)

    interval_ns = int(round(max(0.0, float(interval_s)) * 1_000_000_000.0))
    dts_ms: list[float] = []
    rgb_stamps_ns: list[int] = []
    cam_info_written = False
    for i in range(n_pairs):
        min_stamp_ns = (rgb_stamps_ns[-1] + interval_ns) if (rgb_stamps_ns and interval_ns > 0) else None
        sample = _next_spaced_pair(
            stream,
            min_rgb_stamp_ns=min_stamp_ns,
            require_depth=require_depth,
            timeout_s=float(timeout_s) + max(0.0, float(interval_s)),
        )
        rgb_stamps_ns.append(int(sample["rgb_stamp_ns"]))
        raw_rgb = sample["rgb"]
        raw_h, raw_w = raw_rgb.shape[:2]
        rgb, K_crop, crop_box = apply_crop_and_intrinsics(raw_rgb, sample["K"])
        depth_crop = None
        if sample["depth_z16"] is not None:
            depth_crop, _, _ = apply_crop_and_intrinsics(sample["depth_z16"], sample["K"], crop=crop_box)

        if not cam_info_written:
            rgb_pose_dir = Path(root) / rgb_subdir / layout_id / pose_id
            write_camera_info(
                rgb_pose_dir=rgb_pose_dir,
                K=K_crop,
                size_wh=(rgb.shape[1], rgb.shape[0]),
                crop=crop_box,
                raw_size_wh=(raw_w, raw_h),
                profile=getattr(stream, "profile", f"{raw_w}x{raw_h}"),
                distortion=sample.get("D"),
                frame_id=sample.get("frame_id", ""),
            )
            cam_info_written = True

        rgb_meta = {
            "layout_id": layout_id,
            "group": group,
            "split": split,
            "pose_id": pose_id,
            "distance_m": distance_m,
            "room_id": room_id,
            "rgb_stamp_ns": int(sample["rgb_stamp_ns"]),
            "rgb_device_ts": sample.get("rgb_device_ts"),
            "rgb_frame_number": sample.get("rgb_frame_number"),
        }
        depth_meta = None
        if depth_crop is not None:
            dt_ms = float(sample["dt_ms"])
            dts_ms.append(dt_ms)
            depth_meta = {
                "layout_id": layout_id,
                "group": group,
                "split": split,
                "pose_id": pose_id,
                "depth_stamp_ns": int(sample["depth_stamp_ns"]),
                "rgb_stamp_ns": int(sample["rgb_stamp_ns"]),
                "dt_ms": dt_ms,
                "depth_scale_m": float(depth_scale_m),
                "encoding": "16UC1",
                "depth_device_ts": sample.get("depth_device_ts"),
                "depth_frame_number": sample.get("depth_frame_number"),
            }

        write_pair(
            root=root,
            layout_id=layout_id,
            pose_id=pose_id,
            pair_id=i,
            rgb=rgb,
            depth_z16=depth_crop,
            rgb_meta=rgb_meta,
            depth_meta=depth_meta,
            rgb_subdir=rgb_subdir,
            depth_subdir=depth_subdir,
        )

    stamp_intervals_ms = [
        (rgb_stamps_ns[k] - rgb_stamps_ns[k - 1]) / 1_000_000.0 for k in range(1, len(rgb_stamps_ns))
    ]
    summary = {
        "layout_id": layout_id,
        "group": group,
        "split": split,
        "pose_id": pose_id,
        "n_pairs": int(n_pairs),
        "max_dt_ms": max(dts_ms) if dts_ms else None,
        "median_dt_ms": float(np.median(dts_ms)) if dts_ms else None,
        "min_stamp_interval_ms": min(stamp_intervals_ms) if stamp_intervals_ms else None,
        "stamp_intervals_ms": stamp_intervals_ms,
    }
    if require_depth:
        stats_path = Path(root) / depth_subdir / layout_id / pose_id / "capture_stats.json"
        _atomic_write_json(stats_path, summary)

    mpath = Path(root) / "manifest.json"
    if mpath.is_file():
        manifest = load_manifest(root)
        if layout_id in manifest.get("layouts", {}):
            if room_id is not None:
                manifest["layouts"][layout_id]["room_id"] = room_id
            if pose_id in manifest["layouts"][layout_id]["poses"]:
                manifest["layouts"][layout_id]["poses"][pose_id]["n_pairs"] = int(n_pairs)
        elif split == "demo":
            manifest.setdefault("demo_clips", {})[layout_id] = {
                "pose_id": pose_id,
                "n_frames": int(n_pairs),
                "has_depth": bool(require_depth),
            }
        save_manifest(root, manifest)
    return summary


def run_plane_calib(
    stream: Any,
    root: Path,
    target_m: float,
    n_pairs: int = 10,
    interval_s: float = 0.2,
    settle_s: float = 1.0,
    timeout_s: float = 5.0,
    depth_scale_m: float = DEFAULT_DEPTH_SCALE_M,
) -> dict[str, Any]:
    """Capture and verify flat-plane calibration at 1.0 m or 2.0 m (R15 section 2.2)."""
    tag = f"d{int(round(target_m * 10)):02d}m" if not math.isclose(target_m, round(target_m)) else f"d{int(round(target_m))}m"
    _settle_and_drain(stream, settle_s)

    interval_ns = int(round(max(0.0, float(interval_s)) * 1_000_000_000.0))
    depths: list[np.ndarray] = []
    rgb_stamps_ns: list[int] = []
    cam_info_written = False
    for i in range(n_pairs):
        min_stamp_ns = (rgb_stamps_ns[-1] + interval_ns) if (rgb_stamps_ns and interval_ns > 0) else None
        sample = _next_spaced_pair(
            stream,
            min_rgb_stamp_ns=min_stamp_ns,
            require_depth=True,
            timeout_s=float(timeout_s) + max(0.0, float(interval_s)),
        )
        rgb_stamps_ns.append(int(sample["rgb_stamp_ns"]))
        raw_rgb = sample["rgb"]
        raw_h, raw_w = raw_rgb.shape[:2]
        rgb, K_crop, crop_box = apply_crop_and_intrinsics(raw_rgb, sample["K"])
        depth_crop, _, _ = apply_crop_and_intrinsics(sample["depth_z16"], sample["K"], crop=crop_box)
        depths.append(depth_crop)

        if not cam_info_written:
            write_camera_info(
                rgb_pose_dir=Path(root) / "calib_plane" / "rgb" / tag / "frames",
                K=K_crop,
                size_wh=(rgb.shape[1], rgb.shape[0]),
                crop=crop_box,
                raw_size_wh=(raw_w, raw_h),
                profile=getattr(stream, "profile", f"{raw_w}x{raw_h}"),
                distortion=sample.get("D"),
                frame_id=sample.get("frame_id", ""),
            )
            cam_info_written = True

        write_pair(
            root=root / "calib_plane",
            layout_id=tag,
            pose_id="frames",
            pair_id=i,
            rgb=rgb,
            depth_z16=depth_crop,
            rgb_meta={"kind": "calib_plane", "target_m": float(target_m), "rgb_stamp_ns": int(sample["rgb_stamp_ns"])},
            depth_meta={
                "kind": "calib_plane",
                "target_m": float(target_m),
                "depth_stamp_ns": int(sample["depth_stamp_ns"]),
                "rgb_stamp_ns": int(sample["rgb_stamp_ns"]),
                "dt_ms": float(sample["dt_ms"]),
                "depth_scale_m": float(depth_scale_m),
                "encoding": "16UC1",
            },
        )

    result = check_plane_calibration(depths, target_m=target_m, depth_scale_m=depth_scale_m)
    _atomic_write_json(Path(root) / "calib_plane" / tag / "summary.json", result)
    mpath = Path(root) / "manifest.json"
    if mpath.is_file():
        manifest = load_manifest(root)
        manifest.setdefault("plane_calibration", {})[tag] = result
        save_manifest(root, manifest)
    return result


def export_pairs_jsonl(root: Path, out: Path | None = None) -> tuple[Path, int]:
    """Export static real_cal/real_test pairs to JSONL compatible with `scripts/real/score_real.py`.

    Pilot and demo layouts are strictly excluded. Output is written outside the `rgb/` tree.
    """
    root = Path(root).resolve()
    out_path = Path(out).resolve() if out is not None else (root / "pairs.jsonl")
    rgb_root = (root / "rgb").resolve()
    if rgb_root in out_path.parents or out_path == rgb_root:
        raise ValueError("pairs.jsonl must be written outside the RGB-only tree")

    rows: list[str] = []
    for layout_id in sorted(LOCKED_LAYOUTS):
        _, split = LOCKED_LAYOUTS[layout_id]
        if split not in ("real_cal", "real_test"):
            continue
        for pose_id in sorted(STATIC_POSES):
            rgb_dir = root / "rgb" / layout_id / pose_id
            depth_dir = root / "depth" / layout_id / pose_id
            cam_path = rgb_dir / "camera_info.json"
            if not cam_path.is_file():
                continue
            K = json.loads(cam_path.read_text(encoding="utf-8"))["K"]
            for rgb_meta_path in sorted(rgb_dir.glob("frame_*.meta.json")):
                rmeta = json.loads(rgb_meta_path.read_text(encoding="utf-8"))
                pid = int(rmeta["pair_id"])
                rgb_file = rgb_dir / f"frame_{pid:04d}.png"
                depth_file = depth_dir / f"depth_{pid:04d}.npy"
                dmeta_path = depth_dir / f"depth_{pid:04d}.meta.json"
                if not (rgb_file.is_file() and depth_file.is_file() and dmeta_path.is_file()):
                    continue
                dmeta = json.loads(dmeta_path.read_text(encoding="utf-8"))
                row = {
                    "scene": layout_id,
                    "split": split,
                    "distance_m": float(STATIC_POSES[pose_id]),
                    "rgb": str(rgb_file.relative_to(out_path.parent)),
                    "depth": str(depth_file.relative_to(out_path.parent)),
                    "depth_scale": float(dmeta.get("depth_scale_m", DEFAULT_DEPTH_SCALE_M)),
                    "rgb_ms": float(rmeta["rgb_stamp_ns"]) / 1_000_000.0,
                    "depth_ms": float(dmeta["depth_stamp_ns"]) / 1_000_000.0,
                    "K": K,
                }
                rows.append(json.dumps(row, sort_keys=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_path.parent, prefix=".tmp-") as tmp:
        tmp_file = Path(tmp) / out_path.name
        tmp_file.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        tmp_file.replace(out_path)
    return out_path, len(rows)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize dataset directory and locked manifest.json")
    p_init.add_argument("--root", type=Path, required=True)
    p_init.add_argument("--protocol", type=Path, default=PROTOCOL_DEFAULT)
    p_init.add_argument("--profile", default="640x480x30")
    p_init.add_argument("--overwrite", action="store_true")

    def add_stream_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--rgb-topic", default="/camera/camera/color/image_raw")
        p.add_argument("--rgb-info-topic", default="/camera/camera/color/camera_info")
        p.add_argument("--depth-topic", default="/camera/camera/aligned_depth_to_color/image_raw")
        p.add_argument("--rgb-meta-topic", default="/camera/camera/color/metadata")
        p.add_argument("--depth-meta-topic", default="/camera/camera/depth/metadata")
        p.add_argument("--max-dt-ms", type=float, default=DEFAULT_MAX_DT_MS)
        p.add_argument("--profile", default="640x480x30")
        p.add_argument("--timeout", type=float, default=5.0)
        p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic stream (no D435)")

    p_cal = sub.add_parser("calib", help="Capture and verify 1 m / 2 m flat-plane depth scale (<= 5%% error)")
    add_stream_args(p_cal)
    p_cal.add_argument("--distance-m", type=float, required=True, help="Measured distance to flat board (e.g. 1.0 or 2.0)")
    p_cal.add_argument("--n", type=int, default=10)
    p_cal.add_argument("--interval", type=float, default=0.2)
    p_cal.add_argument("--settle", type=float, default=1.0)

    p_cap = sub.add_parser("capture", help="Capture one layout pose (L01-L20, P01-P02) or demo clip (demo_*)")
    add_stream_args(p_cap)
    p_cap.add_argument("--layout", required=True, help="Layout ID (L01-L20, P01-P02, or demo_*)")
    p_cap.add_argument("--pose", default="d08", help="Pose ID (d08, d15, d25 for static; clip for demo)")
    p_cap.add_argument("--n", type=int, default=10)
    p_cap.add_argument("--interval", type=float, default=0.2)
    p_cap.add_argument("--settle", type=float, default=1.0)
    p_cap.add_argument("--room-id", default=None)
    p_cap.add_argument("--rgb-only", action="store_true", help="Demo clips only: record RGB without depth")

    p_exp = sub.add_parser("export-pairs", help="Export static real_cal/real_test pairs.jsonl for score_real.py")
    p_exp.add_argument("--root", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, default=None)
    return ap


def _make_stream(args: argparse.Namespace, synthetic_depth_m: float = 1.5) -> Any:
    if args.synthetic:
        return _SyntheticStream(target_depth_m=synthetic_depth_m)
    return _Ros2RealSenseStream(
        rgb_topic=args.rgb_topic,
        rgb_info_topic=args.rgb_info_topic,
        depth_topic=args.depth_topic,
        rgb_meta_topic=args.rgb_meta_topic,
        depth_meta_topic=args.depth_meta_topic,
        max_dt_ms=args.max_dt_ms,
        profile=args.profile,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "init":
        mpath = init_manifest(args.root, protocol_path=args.protocol, profile=args.profile, overwrite=args.overwrite)
        print(f"Initialized manifest: {mpath}")
        return 0

    if args.cmd == "calib":
        stream = _make_stream(args, synthetic_depth_m=args.distance_m)
        try:
            res = run_plane_calib(
                stream,
                root=args.root,
                target_m=args.distance_m,
                n_pairs=args.n,
                interval_s=args.interval,
                settle_s=args.settle,
                timeout_s=args.timeout,
            )
        finally:
            stream.close()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2

    if args.cmd == "capture":
        _, split = resolve_layout(args.layout)
        require_depth = not (args.rgb_only and split == "demo")
        if args.rgb_only and split != "demo":
            raise SystemExit("--rgb-only is only allowed for demo_* clips")
        target_d = STATIC_POSES.get(args.pose, 1.5)
        stream = _make_stream(args, synthetic_depth_m=target_d)
        try:
            summary = capture_pose(
                stream,
                root=args.root,
                layout_id=args.layout,
                pose_id=args.pose,
                n_pairs=args.n,
                interval_s=args.interval,
                settle_s=args.settle,
                require_depth=require_depth,
                room_id=args.room_id,
                timeout_s=args.timeout,
            )
        finally:
            stream.close()
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "export-pairs":
        out_path, n = export_pairs_jsonl(args.root, out=args.out)
        print(f"Exported {n} static pairs to {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
