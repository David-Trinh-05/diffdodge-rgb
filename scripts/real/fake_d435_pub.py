"""Synthetic ROS 2 RealSense D435 publisher for dry-run verification (R15 section 2.1-2.2).

Publishes 30 Hz color (rgb8, 640x480), CameraInfo, aligned depth (16UC1, 640x480), and
realsense2_camera_msgs/Metadata on the exact default topics consumed by `scripts/real/record_real.py`.
Supports configurable RGB/depth timestamp offsets (e.g. 5 ms vs 20 ms), periodic frame drops,
and Z16 = 0 depth holes so the live ROS 2 capture path can be rehearsed end-to-end without hardware.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from typing import Any

import numpy as np


def _parse_hole_box(spec: str) -> tuple[int, int, int, int] | None:
    """Parse 'x0,y0,w,h' into a rectangle, or return None if empty/'none'."""
    text = (spec or "").strip().lower()
    if not text or text == "none":
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0 or parts[0] < 0 or parts[1] < 0:
        raise ValueError(f"Expected hole box 'x0,y0,w,h' with positive w,h, got {spec!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def build_synthetic_frames(
    width: int,
    height: int,
    frame_idx: int,
    depth_mm: int,
    hole_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic uint8 RGB [H,W,3] and uint16 Z16 depth [H,W] with optional Z16=0 hole."""
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.stack(
        [
            ((xx * 255) // max(1, width - 1)).astype(np.uint8),
            ((yy * 255) // max(1, height - 1)).astype(np.uint8),
            np.full((height, width), (frame_idx * 13) % 256, dtype=np.uint8),
        ],
        axis=-1,
    )
    depth = np.full((height, width), int(depth_mm), dtype=np.uint16)
    if hole_box is not None:
        x0, y0, hw, hh = hole_box
        depth[y0 : min(height, y0 + hh), x0 : min(width, x0 + hw)] = 0
    return np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(depth, dtype=np.uint16)


def _ns_to_ros_time(stamp_ns: int, time_cls: Any) -> Any:
    msg = time_cls()
    msg.sec = int(stamp_ns // 1_000_000_000)
    msg.nanosec = int(stamp_ns % 1_000_000_000)
    return msg


def run_publisher(args: argparse.Namespace) -> dict[str, Any]:
    """Spin the fake D435 ROS 2 publisher until duration/max-frames or signal."""
    import rclpy
    from builtin_interfaces.msg import Time as RosTime
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from realsense2_camera_msgs.msg import Metadata
    from sensor_msgs.msg import CameraInfo, Image as RosImage

    hole_box = _parse_hole_box(args.hole_box)
    width, height = int(args.width), int(args.height)
    fx, fy = float(args.fx), float(args.fy)
    cx = float(width) / 2.0 if args.cx is None else float(args.cx)
    cy = float(height) / 2.0 if args.cy is None else float(args.cy)
    fps = float(args.fps)
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError(f"fps must be positive and finite, got {fps}")
    period_s = 1.0 / fps
    offset_ns = int(round(float(args.stamp_offset_ms) * 1_000_000.0))

    prefix = args.topic_prefix.rstrip("/")
    rel = ReliabilityPolicy.RELIABLE if args.qos == "reliable" else ReliabilityPolicy.BEST_EFFORT
    qos = QoSProfile(reliability=rel, history=HistoryPolicy.KEEP_LAST, depth=10)

    context = Context()
    rclpy.init(context=context)
    node = rclpy.create_node("fake_d435_pub", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)

    pub_rgb = node.create_publisher(RosImage, f"{prefix}/color/image_raw", qos)
    pub_info = node.create_publisher(CameraInfo, f"{prefix}/color/camera_info", qos)
    pub_depth = node.create_publisher(RosImage, f"{prefix}/aligned_depth_to_color/image_raw", qos)
    pub_rgb_meta = node.create_publisher(Metadata, f"{prefix}/color/metadata", qos)
    pub_depth_meta = node.create_publisher(Metadata, f"{prefix}/depth/metadata", qos)

    stop = {"flag": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop["flag"] = True

    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)

    base_ns = time.time_ns()
    step_ns = int(round(1_000_000_000.0 / fps))
    frame_id = "camera_color_optical_frame"
    n_ticks = 0
    n_rgb_pub = 0
    n_depth_pub = 0
    t_start = time.monotonic()

    try:
        while not stop["flag"]:
            if args.duration > 0 and (time.monotonic() - t_start) >= float(args.duration):
                break
            if args.max_frames > 0 and n_ticks >= int(args.max_frames):
                break

            t_tick = time.monotonic()
            n_ticks += 1
            rgb_ns = base_ns + n_ticks * step_ns
            depth_ns = rgb_ns + offset_ns

            rgb_arr, depth_arr = build_synthetic_frames(
                width=width,
                height=height,
                frame_idx=n_ticks,
                depth_mm=int(args.depth_mm),
                hole_box=hole_box,
            )

            # Always publish CameraInfo synchronized with RGB stamp
            info = CameraInfo()
            info.header.stamp = _ns_to_ros_time(rgb_ns, RosTime)
            info.header.frame_id = frame_id
            info.width = width
            info.height = height
            info.distortion_model = "plumb_bob"
            info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
            pub_info.publish(info)

            drop_rgb = args.drop_rgb_every > 0 and (n_ticks % int(args.drop_rgb_every) == 0)
            drop_depth = args.drop_depth_every > 0 and (n_ticks % int(args.drop_depth_every) == 0)

            if not drop_rgb:
                img_msg = RosImage()
                img_msg.header.stamp = _ns_to_ros_time(rgb_ns, RosTime)
                img_msg.header.frame_id = frame_id
                img_msg.height = height
                img_msg.width = width
                img_msg.encoding = "rgb8"
                img_msg.is_bigendian = 0
                img_msg.step = width * 3
                img_msg.data = rgb_arr.tobytes()
                pub_rgb.publish(img_msg)

                rmeta = Metadata()
                rmeta.header.stamp = _ns_to_ros_time(rgb_ns, RosTime)
                rmeta.header.frame_id = frame_id
                rmeta.json_data = json.dumps({
                    "frame_number": n_ticks,
                    "frame_timestamp": float(rgb_ns) * 1e-6,
                    "backend_timestamp": float(rgb_ns) * 1e-6,
                })
                pub_rgb_meta.publish(rmeta)
                n_rgb_pub += 1

            if not drop_depth:
                d_msg = RosImage()
                d_msg.header.stamp = _ns_to_ros_time(depth_ns, RosTime)
                d_msg.header.frame_id = frame_id
                d_msg.height = height
                d_msg.width = width
                d_msg.encoding = "16UC1"
                d_msg.is_bigendian = 0
                d_msg.step = width * 2
                d_msg.data = depth_arr.tobytes()
                pub_depth.publish(d_msg)

                dmeta = Metadata()
                dmeta.header.stamp = _ns_to_ros_time(depth_ns, RosTime)
                dmeta.header.frame_id = frame_id
                dmeta.json_data = json.dumps({
                    "frame_number": n_ticks,
                    "frame_timestamp": float(depth_ns) * 1e-6,
                    "backend_timestamp": float(depth_ns) * 1e-6,
                })
                pub_depth_meta.publish(dmeta)
                n_depth_pub += 1

            executor.spin_once(timeout_sec=0.0)
            rem = period_s - (time.monotonic() - t_tick)
            if rem > 0:
                time.sleep(rem)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=context)

    return {
        "n_ticks": n_ticks,
        "n_rgb_pub": n_rgb_pub,
        "n_depth_pub": n_depth_pub,
        "fps": fps,
        "depth_mm": int(args.depth_mm),
        "stamp_offset_ms": float(args.stamp_offset_ms),
        "hole_box": hole_box,
        "elapsed_s": round(time.monotonic() - t_start, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic-prefix", default="/camera/camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fx", type=float, default=615.0)
    ap.add_argument("--fy", type=float, default=615.0)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--depth-mm", type=int, default=1500, help="Constant Z16 depth in millimetres")
    ap.add_argument("--stamp-offset-ms", type=float, default=5.0, help="depth_stamp - rgb_stamp in ms")
    ap.add_argument("--drop-rgb-every", type=int, default=0, help="Drop every N-th RGB frame (0 = none)")
    ap.add_argument("--drop-depth-every", type=int, default=0, help="Drop every N-th depth frame (0 = none)")
    ap.add_argument(
        "--hole-box",
        default="20,20,40,40",
        help="Z16=0 hole rectangle 'x0,y0,w,h' in depth image (or 'none')",
    )
    ap.add_argument("--qos", choices=("reliable", "best_effort"), default="reliable")
    ap.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until signal)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N ticks (0 = unlimited)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_publisher(args)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
