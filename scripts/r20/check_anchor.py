"""Checks for the R20 SITL arm (no simulator needed).

1. scripts/r20/anchor.py equals the VOID study's definitions (scripts/real/void_anchor_analyze.py: perturb 'mod',
   thin 150, align 'glob_inv') on random inputs, bit for bit.
2. scripts/r20/eval_anchor._sitl_attempt differs from diffdodge_ros.eval._sitl_attempt only in the node module line.
3. scripts/r20/node_anchor: the anchored-depth path on real capture frames (fake ROS state, no rclpy spin).
python -m scripts.r20.check_anchor
"""
import difflib
import glob
import inspect
import random


import numpy as np
from PIL import Image
import torch

from scripts.r20 import anchor as A


def check_definitions(n=300):
    from scripts.real import void_anchor_analyze as V
    rng = np.random.default_rng(1)
    for i in range(n):
        m = int(rng.integers(0, 400))
        z = rng.uniform(0.2, 10, m).astype(np.float32)
        key = f"k{i}"
        assert np.array_equal(A.perturb(z.astype(np.float64), key), V.perturb(z, "mod", key)), "perturb"
        idx = np.arange(m)
        assert np.array_equal(A.thin(idx, key), V.thin(idx, 150, key)), "thin"
        pred = rng.uniform(0.3, 12, (24, 32)).astype(np.float32)
        ys, xs = rng.integers(0, 24, m), rng.integers(0, 32, m)
        d = pred[ys, xs]
        zz = d * rng.uniform(0.5, 2.0) * np.exp(0.05 * rng.standard_normal(m))
        if i % 7 == 0:
            zz[: m // 3] = np.nan
        a1, ok1 = A.glob_inv(pred, d, zz)
        a2, ok2 = V.align("glob_inv", pred, None, None, d, zz, ys.astype(float), xs.astype(float), 160.0)
        assert ok1 == ok2 and np.array_equal(a1, a2), "glob_inv"
    print(f"1. definitions equal the VOID study's on {n} random frames")


def check_eval_copy():
    import diffdodge_ros.eval as E0
    src0 = inspect.getsource(E0._sitl_attempt).splitlines()
    from scripts.r20 import eval_anchor
    src1 = inspect.getsource(eval_anchor._sitl_attempt).splitlines()
    norm = lambda lines: [l.split("#")[0].rstrip() for l in lines if l.split("#")[0].strip()]
    diff = [l for l in difflib.unified_diff(norm(src0), norm(src1), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    # allowed: module-qualified helpers (E.x for x) and the node module line
    def canon(l):
        return l[1:].replace("E.SCRIPTS", "SCRIPTS").replace("E._read_json", "_read_json") \
                    .replace("E._command", "_command").strip()
    minus = [canon(l) for l in diff if l.startswith("-")]
    plus = [canon(l) for l in diff if l.startswith("+")]
    rest_minus = [l for l in minus if l not in plus]
    rest_plus = [l for l in plus if l not in minus]
    assert rest_minus == ['node = [sys.executable, "-m", "diffdodge_ros.node", "--system", system, "--world", str(world_path),'], rest_minus
    assert rest_plus == ['module = "scripts.r20.node_anchor" if system == ANCHOR else "diffdodge_ros.node"',
                         'node = [sys.executable, "-m", module, "--system", system, "--world", str(world_path),'], rest_plus
    assert "rgb_anchor" in eval_anchor.E.SYSTEMS and eval_anchor.E._sitl_attempt is eval_anchor._sitl_attempt
    print("2. eval copy differs from diffdodge_ros.eval only in the node module line")


def check_node_path():
    import threading
    import diffdodge_ros.node as N
    from scripts.r20.node_anchor import AnchorNode
    from scripts.v7.conformal_depth import C
    files = sorted(glob.glob(f"{C}/dev/*/*/rgb.png"))
    random.Random(3).shuffle(files)
    fake = AnchorNode.__new__(AnchorNode)   # an instance without rclpy initialisation; only _da2's fields
    fake.lock, fake.depth_buf, fake._vio_on, fake._vio_wid, fake._vio_stamp = threading.RLock(), [], True, "w", None
    fake._vio = dict(frames=0, anchored=0, few_points=0, no_depth=0, shape_mismatch=0, pts=[], wait_ms=[],
                     anchor_ms=[])
    cur = [None]
    for k, f in enumerate(files[:20]):
        rgb = np.array(Image.open(f).convert("RGB"))
        gt = np.load(f.replace("rgb.png", "depth.npy")).astype(np.float32)
        pred = torch.from_numpy(gt * 1.3)[None]     # a mis-scaled "DA2" map
        cur[0] = pred
        fake.depth_buf = [(gt, 10.0 + k / 30), (np.zeros_like(gt), 99.0)]
        fake._vio_stamp = 10.0 + k / 30 + 0.001
        orig = N.DodgeNode._da2
        try:
            N.DodgeNode._da2 = lambda self, img: cur[0]
            out = fake._da2(rgb.copy())
        finally:
            N.DodgeNode._da2 = orig
        near = np.isfinite(gt) & (gt > 0.2) & (gt < 4)   # Gazebo depth: -inf below the near clip, +inf beyond far
        if fake._vio["anchored"] == k + 1 and near.sum() > 100:   # anchored: the global 1.3 scale must be largely removed
            ratio = float(np.median(out[0].numpy()[near] / gt[near]))
            assert 0.85 < ratio < 1.15, (f, ratio)
    st = fake._vio
    assert st["frames"] == 20 and st["no_depth"] == 0 and st["shape_mismatch"] == 0 and st["anchored"] >= 15, st
    fake._vio_stamp = 50.0   # no depth frame with that stamp -> unanchored, counted
    orig = N.DodgeNode._da2
    try:
        N.DodgeNode._da2 = lambda self, img: torch.ones(1, 240, 320)
        out = fake._da2(np.zeros((240, 320, 3), np.uint8))
    finally:
        N.DodgeNode._da2 = orig
    assert st["no_depth"] == 1 and float(out.mean()) == 1.0
    print(f"3. node path: {st['anchored']}/20 frames anchored, median {np.median(st['pts']):.0f} points, "
          f"anchoring p95 {np.percentile(st['anchor_ms'], 95):.1f} ms; missing depth frame -> unanchored")


if __name__ == "__main__":
    check_definitions()
    check_eval_copy()
    check_node_path()
