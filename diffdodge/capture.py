"""Capture paired RGB-D frames from a running dd world with a dd_cam_rig model."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from diffdodge.evaluate import _obstacle_distance


_CAMERA_TOPIC = "/dd/rgbd"
_CAMERA_OFFSET = 0.10


def _camera_xyz(pose):
    x, y, z, _, pitch, yaw = pose
    forward = np.array([math.cos(yaw) * math.cos(pitch),
                        math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    return np.array([x, y, z]) + _CAMERA_OFFSET * forward


def sample_poses(world, n, seed=0):
    """Return rig (x, y, z, roll, pitch, yaw) poses, corridor first."""
    if n < 1:
        raise ValueError("Expected at least one capture pose")
    start, goal = np.array(world["start"]), np.array(world["goal"])
    xmin, xmax, ymin, ymax, _, _ = world["bounds"]
    obstacles = world["obstacles"]
    corridor_count = (n + 1) // 2
    if n > corridor_count and not obstacles:
        raise ValueError("Near-obstacle capture requires obstacles")
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        for _ in range(1000):
            x, y, _ = start + rng.random() * (goal - start)
            y += rng.uniform(-2, 2)
            if i >= corridor_count:
                x, y = rng.uniform([xmin + 0.35, ymin + 0.35], [xmax - 0.35, ymax - 0.35])
            z = rng.uniform(0.8, 2.5)
            pose = tuple(map(float, [x, y, z, *np.deg2rad(rng.uniform([-10, -10, -20], [10, 10, 20]))]))
            camera = _camera_xyz(pose)
            rig_distance = min((_obstacle_distance(np.array(pose[:3]), o) for o in obstacles),
                               default=math.inf)
            camera_distance = min((_obstacle_distance(camera, o) for o in obstacles),
                                  default=math.inf)
            if rig_distance < 0.35:
                continue
            if i < corridor_count or 0.5 <= camera_distance <= 5.0:
                poses.append(pose)
                break
        else:
            raise RuntimeError(f"Could not sample capture pose {i} for {world['world_id']}")
    return poses


def _obstacle_anchor(o, rng):
    """A point on/near the obstacle that an approaching drone would look at (xyz)."""
    if o["type"] == "cyl":
        return np.array([*o["xy"], rng.uniform(0.8, min(2.5, o["h"]))])
    if o["type"] == "sph":
        return np.asarray(o["c"], float)
    top = o["c"][2] + o["size"][2] / 2
    z = rng.uniform(0.8, 2.5) if rng.random() < 0.6 else top + rng.uniform(-0.4, 0.4)   # v3: top-edge views
    return np.array([o["c"][0], o["c"][1], float(np.clip(z, 0.6, 3.2))])


def sample_approach_poses(world, n, seed=0, d_lo=0.4, d_hi=1.6):
    """v3: close-approach views (camera 0.4-1.6 m from an obstacle surface, looking at it, flight-like tilt).

    SITL flight logs show DA2 misses 15.8 % of near (< 1.5 m) cells in flight versus 11 % on the static
    captures, which rarely face an obstacle up close (BOARD v3)."""
    obstacles = world["obstacles"]
    if not obstacles:
        raise ValueError("Approach capture requires obstacles")
    xmin, xmax, ymin, ymax, _, _ = world["bounds"]
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        for _ in range(2000):
            o = obstacles[rng.integers(len(obstacles))]
            anchor = _obstacle_anchor(o, rng)
            heading = rng.uniform(-math.pi * 0.6, math.pi * 0.6)        # mostly approaching along +x (course)
            back = rng.uniform(0.5, 3.0)
            cam = anchor - back * np.array([math.cos(heading), math.sin(heading), 0.0])
            cam[2] = float(np.clip(anchor[2] + rng.uniform(-0.6, 0.6), 0.7, 3.2))
            if not (xmin + 0.35 <= cam[0] <= xmax - 0.35 and ymin + 0.35 <= cam[1] <= ymax - 0.35):
                continue
            look = anchor - cam
            yaw = math.atan2(look[1], look[0]) + rng.uniform(-0.45, 0.45)
            pitch = rng.uniform(-0.26, 0.26) + 0.5 * -math.atan2(look[2], np.linalg.norm(look[:2]))
            roll = rng.uniform(-0.17, 0.17)
            pose = (float(cam[0]), float(cam[1]), float(cam[2]), roll, float(pitch), float(yaw))
            camera = _camera_xyz(pose)
            rig_distance = min(_obstacle_distance(np.array(pose[:3]), q) for q in obstacles)
            cam_distance = min(_obstacle_distance(camera, q) for q in obstacles)
            if rig_distance >= 0.3 and d_lo <= cam_distance <= d_hi:
                poses.append(pose)
                break
        else:
            raise RuntimeError(f"Could not sample approach pose {i} for {world['world_id']}")
    return poses


def write_frame(directory, world, pose, stamp, K, rgb, depth):
    """Save a capture atomically. stamp is in sim nanoseconds; pose is the rig pose."""
    from PIL import Image

    if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8 or depth.shape != (240, 320):
        raise ValueError("Expected uint8 RGB [240, 320, 3] and depth [240, 320]")
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    metadata = dict(
        pose=[*_camera_xyz(pose).tolist(), *pose[3:]], rig_pose=list(pose),
        K=np.asarray(K, dtype=float).reshape(3, 3).tolist(), stamp=int(stamp),
        world_id=world["world_id"], split=world["split"],
    )
    with TemporaryDirectory(dir=directory.parent, prefix=".capture-") as tmp:
        work = Path(tmp) / "frame"
        work.mkdir()
        Image.fromarray(rgb).save(work / "rgb.png")
        np.save(work / "depth.npy", np.asarray(depth, dtype=np.float32), allow_pickle=False)
        (work / "meta.json").write_text(json.dumps(metadata, allow_nan=False) + "\n", encoding="utf-8")
        work.rename(directory)


def _set_pose(pose, timeout):
    x, y, z, roll, pitch, yaw = pose
    cr, cp, cy = (math.cos(a / 2) for a in (roll, pitch, yaw))
    sr, sp, sy = (math.sin(a / 2) for a in (roll, pitch, yaw))
    qw, qx = cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy
    qy, qz = cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy
    request = (f'name: "dd_cam_rig" position: {{ x: {x} y: {y} z: {z} }} '
               f'orientation: {{ x: {qx} y: {qy} z: {qz} w: {qw} }}')
    result = subprocess.run(
        ["gz", "service", "-s", "/world/dd/set_pose", "--reqtype", "gz.msgs.Pose",
         "--reptype", "gz.msgs.Boolean", "--timeout", str(math.ceil(timeout * 1000)), "--req", request],
        check=True, capture_output=True, text=True, timeout=timeout + 1,
    )
    if not re.search(r"\bdata:\s*true\b", result.stdout):
        raise RuntimeError(f"Gazebo rejected set_pose: {result.stdout.strip()} {result.stderr.strip()}")


def _stamp(value):
    nanos = value.nanosec if hasattr(value, "nanosec") else value.nsec
    return value.sec * 1_000_000_000 + nanos


def _decode_image(msg, depth):
    native = hasattr(msg, "pixel_format_type")
    if native:
        expected = 13 if depth else 3  # gz.msgs PixelFormatType: R_FLOAT32 and RGB_INT8
        if msg.pixel_format_type != expected:
            raise ValueError(f"Unexpected Gazebo image format {msg.pixel_format_type}")
    else:
        expected = "32FC1" if depth else "rgb8"
        if msg.encoding != expected:
            raise ValueError(f"Expected {expected}, got {msg.encoding}")
    dtype = np.dtype(">f4" if not native and msg.is_bigendian else "<f4") if depth else np.dtype("u1")
    shape = (msg.height, msg.width) if depth else (msg.height, msg.width, 3)
    strides = (msg.step, 4) if depth else (msg.step, 3, 1)
    if shape[:2] != (240, 320) or len(msg.data) != msg.height * msg.step:
        raise ValueError("Unexpected RGB-D frame dimensions or data length")
    return np.ndarray(shape, dtype=dtype, buffer=bytes(msg.data), strides=strides)


class _FrameStream:
    """Read the same three sensor topics and simulation clock over either transport."""

    def __init__(self, clock_topic):
        self.events = deque(maxlen=128)
        self.ros = None
        self.context = None
        self.subscriptions = []
        try:
            from gz.transport13 import Node
            from gz.msgs10.camera_info_pb2 import CameraInfo
            from gz.msgs10.clock_pb2 import Clock
            from gz.msgs10.image_pb2 import Image
        except ImportError:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from rosgraph_msgs.msg import Clock
            from sensor_msgs.msg import CameraInfo, Image

            self.ros = rclpy
            self.context = Context()
            rclpy.init(context=self.context)
            self.node = rclpy.create_node("diffdodge_capture", context=self.context)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

            def subscribe(message, topic, callback):
                return self.node.create_subscription(message, topic, callback, qos)
        else:
            self.node = Node()
            subscribe = self.node.subscribe

        for kind, message, topic in (
            ("clock", Clock, clock_topic),
            ("rgb", Image, f"{_CAMERA_TOPIC}/image"),
            ("depth", Image, f"{_CAMERA_TOPIC}/depth_image"),
            ("info", CameraInfo, f"{_CAMERA_TOPIC}/camera_info"),
        ):
            def receive(msg, kind=kind):
                self.events.append((kind, msg))

            subscription = subscribe(message, topic, receive)
            if subscription is False:
                self.close()
                raise RuntimeError(f"Could not subscribe to {topic}")
            self.subscriptions.append(topic)

    def close(self):
        if self.ros:
            self.executor.shutdown()
            self.node.destroy_node()
            self.ros.shutdown(context=self.context)
        else:
            for topic in self.subscriptions:
                self.node.unsubscribe(topic)

    def _next(self, deadline):
        while time.monotonic() < deadline:
            if self.events:
                return self.events.popleft()
            if self.ros:
                self.executor.spin_once(timeout_sec=0.01)
            else:
                time.sleep(0.001)
        raise TimeoutError("Timed out waiting for synchronized RGB-D and simulation clock")

    def after_pose(self, pose, timeout):
        _set_pose(pose, timeout)
        self.events.clear()
        deadline = time.monotonic() + timeout
        while True:
            kind, msg = self._next(deadline)
            if kind == "clock":
                barrier = _stamp(msg.clock if self.ros else msg.sim)
                break
        frames = {}
        remaining = 2
        while True:
            kind, msg = self._next(deadline)
            if kind == "clock":
                continue
            stamp = _stamp(msg.header.stamp)
            if stamp <= barrier:
                continue
            frame = frames.setdefault(stamp, {})
            frame[kind] = msg
            if len(frame) == 3:
                remaining -= 1
                if not remaining:
                    info = frame["info"]
                    K = info.k if self.ros else info.intrinsics.k
                    return stamp, K, _decode_image(frame["rgb"], False), _decode_image(frame["depth"], True)
                barrier = stamp
                frames = {key: value for key, value in frames.items() if key > barrier}
            elif len(frames) > 16:
                del frames[min(frames)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True, help="dd-world-v1 JSON for the running world")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--clock-topic", default="/world/dd/clock")
    parser.add_argument("--at-start", action="store_true", help="Capture at the manifest start for calibration")
    parser.add_argument("--mode", choices=["static", "approach"], default="static")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    world = json.loads(args.world.read_text(encoding="utf-8"))
    if world.get("schema") != "dd-world-v1":
        parser.error("--world must contain a dd-world-v1 manifest")
    if args.at_start:
        poses = [(*world["start"], 0.0, 0.0, 0.0)]
    elif args.mode == "approach":
        poses = sample_approach_poses(world, args.n, args.seed)
    else:
        poses = sample_poses(world, args.n, args.seed)
    stream = _FrameStream(args.clock_topic)
    print("Capture transport:", "ROS 2 via ros_gz_bridge" if stream.ros else "gz.transport13", flush=True)
    try:
        for i, pose in enumerate(poses):
            stamp, K, rgb, depth = stream.after_pose(pose, args.timeout)
            directory = args.out / world["split"] / world["world_id"] / f"{i:06d}"
            write_frame(directory, world, pose, stamp, K, rgb, depth)
    finally:
        stream.close()


if __name__ == "__main__":
    main()
