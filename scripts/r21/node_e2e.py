"""R21 SITL arm 'rgb_e2e': the DiffDodge flight node with the small height-aware network (tinygrid_h.py) in place of DA2.

diffdodge_ros/node.py is imported unchanged (it is hashed by every test lock). This module only
  - adds the system name 'rgb_e2e' (an RGB system: same camera, depth_proc and policy path; --da2 names the TinyGridH
    weights, whose folder holds a meta.json with arch == "tinygrid_h"), and
  - gives the network the camera height and tilt of the frame it looks at: the Gazebo pose (already the position source
    of every system, --pos-source gt) interpolated at the image stamp, plus the sensor error used in training
    (tilt 1 deg, height 3 %, seeded by the world id).
The stamp reaches _da2 through _maybe_save_pair, which the policy tick calls with (image, stamp) just before _da2.
Any other --system behaves exactly as diffdodge_ros.node. Per-run statistics: RUN/height_net.json.

python3 -m scripts.r21.node_e2e --system rgb_e2e --da2 NET.pt ... (other arguments as diffdodge_ros.node)
"""
import collections
import json
import os
import zlib

import numpy as np
import torch

import diffdodge.tinygrid as T
import diffdodge_ros.node as N
from scripts.r21 import tinygrid_h as th

SYSTEM = "rgb_e2e"
CAM = (0.33, 0.0, 0.26)      # camera in the frame of the logged Gazebo pose (docs/HUONG_NANG_CAP_R19.md)
H_MIN = 0.2                  # m; same lower bound as the training planes
_is_tinygrid, _load = N.is_tinygrid, T.load


def is_height_net(path):
    meta = os.path.join(os.path.dirname(path or ""), "meta.json")
    return bool(path) and os.path.exists(meta) and json.load(open(meta)).get("arch") == "tinygrid_h"


class HeightNet(torch.nn.Module):
    """TinyGridH behind the interface of diffdodge.tinygrid.predict_depth: call(rgb uint8) -> grid; .plane = ground plane of this frame."""

    def __init__(self, path, device):
        super().__init__()
        self.net = th.TinyGridH(True, pretrained=False)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.to(device).eval()
        self.device, self.plane = device, plane_tensor((0.0, 0.0, 1.0), 1.5).to(device)

    def forward(self, rgb):
        return self.net(rgb, self.plane)


def plane_tensor(up, h):
    """up = third row of the body -> world rotation, h = camera height above the ground (m) -> [1,3] (tinygrid_h.plane_of_state)."""
    return -torch.tensor(np.asarray(up, dtype=np.float32))[None] / max(float(h), H_MIN)


def up_row(x, y, z, w):
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class E2ENode(N.DodgeNode):
    _h_on = False         # class defaults: _warmup runs inside DodgeNode.__init__, before our own fields exist
    _h_stamp = None

    def __init__(self, a, world):
        if a.system == SYSTEM and (a.pos_source != "gt" or not is_height_net(a.da2)):
            raise ValueError("rgb_e2e needs --pos-source gt and --da2 = a tinygrid_h checkpoint")
        self._poses = collections.deque(maxlen=64)            # (stamp, z, quaternion x y z w), about 0.7 s
        super().__init__(a, world)
        wid = str(world.get("world_id", os.path.splitext(os.path.basename(a.world))[0]))
        self._gen = torch.Generator().manual_seed(zlib.crc32(wid.encode()))
        self._h = dict(frames=0, no_pose=0, gap_ms=[], height=[], tilt_deg=[])
        self._h_on = a.system == SYSTEM

    def _gt(self, m):
        super()._gt(m)
        for tf in m.transforms:
            if tf.child_frame_id == self.a.gt_frame:
                s, q = self._stamp(tf), tf.transform.rotation
                with self.lock:
                    if s > 0 and (not self._poses or s > self._poses[-1][0]):
                        self._poses.append((s, tf.transform.translation.z, q.x, q.y, q.z, q.w))
                return

    def _maybe_save_pair(self, img, stamp, n_pol, *args, **kwargs):
        self._h_stamp = stamp
        return super()._maybe_save_pair(img, stamp, n_pol, *args, **kwargs)

    def camera_state(self, stamp):
        """-> (up row, camera height, gap to the nearest pose in s) at an image stamp, or None without any pose."""
        with self.lock:
            P = list(self._poses)
        if not P:
            return None
        a = next((p for p in reversed(P) if p[0] <= stamp), P[0]); b = next((p for p in P if p[0] >= stamp), P[-1])
        w = (stamp - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
        up = (1 - w) * up_row(*a[2:]) + w * up_row(*b[2:]); up /= np.linalg.norm(up)
        return up, (1 - w) * a[1] + w * b[1] + float(up @ np.array(CAM)), min(abs(stamp - a[0]), abs(stamp - b[0]))

    def _da2(self, img):
        if self._h_on:
            stamp, self._h_stamp = self._h_stamp, None
            c = None if stamp is None else self.camera_state(stamp)
            self._h["frames"] += 1
            if c is None:
                self._h["no_pose"] += 1                        # keeps the plane of the previous frame
            else:
                up, h, gap = c
                self.da2.plane = th.jitter(plane_tensor(up, h), self._gen).to(self.dev)
                self._h["gap_ms"].append(1000 * gap); self._h["height"].append(h); self._h["tilt_deg"].append(float(np.degrees(np.arccos(min(up[2], 1.0)))))
        return super()._da2(img)

    def write_summary(self):
        super().write_summary()
        if not self._h_on:
            return
        q = lambda v, p: float(np.percentile(v, p)) if v else None
        s = self._h
        out = dict(system=SYSTEM, cam=CAM, noise=dict(tilt_deg=1.0, height_rel=0.03), frames=s["frames"], no_pose=s["no_pose"],
                   gap_ms_p50=q(s["gap_ms"], 50), gap_ms_p95=q(s["gap_ms"], 95), height_p50=q(s["height"], 50), height_max=q(s["height"], 100),
                   tilt_deg_p50=q(s["tilt_deg"], 50), tilt_deg_p95=q(s["tilt_deg"], 95))
        with open(os.path.join(self.a.run_dir, "height_net.json"), "w") as stream:
            json.dump(out, stream, indent=1, allow_nan=False)


def install():
    """Teach the unchanged node module about the new weights; everything else keeps its original path."""
    N.is_tinygrid = lambda path: is_height_net(path) or _is_tinygrid(path)
    T.load = lambda path, device="cuda": HeightNet(path, device) if is_height_net(path) else _load(path, device)


def main():
    install()
    N.SYSTEMS = tuple(N.SYSTEMS) + (SYSTEM,)   # read by N.main's argparse at call time
    N.DodgeNode = E2ENode                      # N.main instantiates the class it finds in its module globals
    N.main()


if __name__ == "__main__":
    main()
