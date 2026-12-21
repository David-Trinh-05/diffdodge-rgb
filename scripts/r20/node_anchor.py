"""R20 SITL arm 'rgb_anchor': the DiffDodge flight node with DA2 depth anchored to emulated VIO points.

diffdodge_ros/node.py is imported unchanged (it is hashed by every test lock). This module only
  - adds the system name 'rgb_anchor' (an RGB system: same camera, DA2, margin, depth_proc and policy path), and
  - overrides DodgeNode._da2 for that system: after DA2, the Gazebo depth frame with the same stamp (needs
    --pair-depth 1, which subscribes it) gives the anchor depths at the RGB frame's Shi-Tomasi corners
    (scripts/r20/anchor.py), and the DA2 map is aligned per frame (glob_inv) before the node applies the per-bin
    margin (--depth-conformal) exactly as for every RGB system.
The stamp reaches _da2 through _maybe_save_pair, which the policy tick calls with (image, stamp) just before _da2.
Any other --system behaves exactly as diffdodge_ros.node. Per-run anchoring statistics: RUN/vio_anchor.json.

python3 -m scripts.r20.node_anchor --system rgb_anchor --pair-depth 1 ... (other arguments as diffdodge_ros.node)
"""
import json
import os
import time

import numpy as np
import torch

import diffdodge_ros.node as N
from scripts.r20 import anchor as A

SYSTEM = "rgb_anchor"
STAMP_TOL = 0.004     # s; the RGB and depth images of the Gazebo RGB-D camera carry the same stamp
DEPTH_WAIT = 0.03     # s; the depth message of the frame may arrive just after the RGB one


class AnchorNode(N.DodgeNode):
    _vio_on = False       # class defaults: _warmup runs inside DodgeNode.__init__, before our own fields exist
    _vio_stamp = None

    def __init__(self, a, world):
        if a.system == SYSTEM and not a.pair_depth:
            raise ValueError("rgb_anchor needs --pair-depth 1: the Gazebo depth frame stands in for the VIO points")
        super().__init__(a, world)
        self._vio_on = a.system == SYSTEM
        self._vio_wid = str(world.get("world_id", os.path.splitext(os.path.basename(a.world))[0]))
        self._vio = dict(frames=0, anchored=0, few_points=0, no_depth=0, shape_mismatch=0, pts=[], wait_ms=[],
                         anchor_ms=[])

    def _maybe_save_pair(self, img, stamp, n_pol, *args, **kwargs):
        self._vio_stamp = stamp
        return super()._maybe_save_pair(img, stamp, n_pol, *args, **kwargs)

    def _vio_depth(self, stamp):
        t_end = time.monotonic() + DEPTH_WAIT
        while True:
            with self.lock:
                match = [d for d, st in self.depth_buf if abs(st - stamp) < STAMP_TOL]
            if match or time.monotonic() >= t_end:
                return match[0] if match else None
            time.sleep(0.002)

    def _da2(self, img):
        d = super()._da2(img)
        if not self._vio_on or self._vio_stamp is None:
            return d
        stamp, self._vio_stamp = self._vio_stamp, None
        st = self._vio
        st["frames"] += 1
        t0 = time.monotonic()
        depth = self._vio_depth(stamp)
        st["wait_ms"].append((time.monotonic() - t0) * 1000)
        if depth is None:
            st["no_depth"] += 1
            return d
        pred = d[0].numpy()
        if depth.shape != pred.shape or img.shape[:2] != pred.shape:
            st["shape_mismatch"] += 1
            return d
        t1 = time.monotonic()
        al, ok, n = A.anchor(pred, img, depth, f"{self._vio_wid}|{stamp:.4f}")
        st["anchor_ms"].append((time.monotonic() - t1) * 1000)
        st["pts"].append(n)
        st["anchored" if ok else "few_points"] += 1
        return torch.from_numpy(np.ascontiguousarray(al, dtype=np.float32))[None]

    def write_summary(self):
        super().write_summary()
        if not self._vio_on:
            return
        st = self._vio
        q = lambda v, p: float(np.percentile(v, p)) if v else None
        out = dict(system=SYSTEM, config=A.CONFIG, frames=st["frames"], anchored=st["anchored"],
                   few_points=st["few_points"], no_depth=st["no_depth"], shape_mismatch=st["shape_mismatch"],
                   pts_median=q(st["pts"], 50), pts_min=int(min(st["pts"])) if st["pts"] else None,
                   wait_ms_p50=q(st["wait_ms"], 50), wait_ms_p95=q(st["wait_ms"], 95),
                   anchor_ms_p50=q(st["anchor_ms"], 50), anchor_ms_p95=q(st["anchor_ms"], 95))
        with open(os.path.join(self.a.run_dir, "vio_anchor.json"), "w") as stream:
            json.dump(out, stream, indent=1, allow_nan=False)


def main():
    N.SYSTEMS = tuple(N.SYSTEMS) + (SYSTEM,)   # read by N.main's argparse at call time
    N.DodgeNode = AnchorNode                   # N.main instantiates the class it finds in its module globals
    N.main()


if __name__ == "__main__":
    main()
