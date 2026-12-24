"""R21: offline checks of the end-to-end flight node, on real Gazebo pictures with known poses (no PX4, no ROS graph).

1. ground plane from the pose (node path) against the plane fitted on the true depth of the same picture: sign, axes, camera offset
2. grid of the node path (HeightNet -> predict_depth -> depth_proc) against the simulator path (rgb_loop.perception 'tinyh')
3. pose interpolation at the image stamp
4. baked policy against the speed-conditioned one

python -m scripts.r21.check_e2e NET.pt POLICY BAKED [V]
"""
import glob, json, math, sys, threading, types

import numpy as np
import torch
from PIL import Image

from diffdodge import tinygrid as T
from diffdodge.depth_proc import depth_proc, obs_to_depth
from diffdodge.eval_sim import load_policy
from scripts.r21 import node_e2e as E, tinygrid_h as th
from scripts.r21.rgb_loop import D


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)   # x y z w


def msg(stamp, z, q, frame="x500_diffdodge_8"):
    ns = types.SimpleNamespace
    return ns(transforms=[ns(child_frame_id=frame, header=ns(stamp=ns(sec=int(stamp), nanosec=int(round((stamp % 1) * 1e9)))),
                             transform=ns(translation=ns(x=0.0, y=0.0, z=z), rotation=ns(x=q[0], y=q[1], z=q[2], w=q[3])))])


def fake_node(net):
    """An E2ENode without ROS: only the fields its perception path touches."""
    n = object.__new__(E.E2ENode); n.lock = threading.RLock(); n._poses = E.collections.deque(maxlen=64); n._gen = torch.Generator().manual_seed(0)
    n._h = dict(frames=0, no_pose=0, gap_ms=[], height=[], tilt_deg=[]); n._h_on, n._h_stamp = True, None
    n.a = types.SimpleNamespace(gt_frame="x500_diffdodge_8"); n.gt, n.cbf, n._clk = None, None, None
    n.dev, n.tinygrid, n.da2 = net.device, True, net
    return n


def main():
    net_path, pol, baked = sys.argv[1:4]; v = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = E.HeightNet(net_path, dev); node = fake_node(net); F = sorted(glob.glob(str(D / "capture_high/dev/*/*/meta.json")))
    ref = th.TinyGridH(True, pretrained=False); ref.load_state_dict(torch.load(net_path, map_location="cpu", weights_only=True)); ref = ref.to(dev).eval()
    jit = th.jitter; ang, rel, dg = [], [], []
    for i, f in enumerate(F):
        m = json.load(open(f)); x, y, z, r, p, yaw = m["pose"]                                  # camera pose of the picture
        q = quat(r, p, yaw); up = E.up_row(*q); body_z = z - float(up @ np.array(E.CAM))       # logged Gazebo pose that puts the camera there
        rgb = np.asarray(Image.open(f.replace("meta.json", "rgb.png")).convert("RGB")); d = torch.from_numpy(np.load(f.replace("meta.json", "depth.npy")).astype(np.float32))[None]
        node._poses.clear(); node._gt(msg(10.0, body_z, q)); node._h_stamp = 10.0
        th.jitter = lambda pl, gen=None: pl                                                     # same plane on both paths
        g = depth_proc(node._da2(rgb.copy()), pool=20)
        th.jitter = jit
        up2, h2, _ = node.camera_state(10.0); pl = E.plane_tensor(up2, h2)
        fit, share = th.fit_plane(d)
        if float(share) > .1:
            a, b = pl[0].numpy(), fit[0].numpy(); ang.append(math.degrees(math.acos(min(1.0, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))))); rel.append(np.linalg.norm(b) / np.linalg.norm(a) - 1)
        with torch.no_grad():
            s = ref(torch.from_numpy(rgb.copy())[None].to(dev), pl.to(dev)).cpu()
        dg.append(float((obs_to_depth(g) / obs_to_depth(s) - 1).abs().max()))
    print(f"1. pictures {len(F)}, plane found {len(ang)}: tilt error median {np.median(ang):.3f} deg p95 {np.quantile(ang, .95):.3f}; height ratio error median {np.median(np.abs(rel)):.4f} p95 {np.quantile(np.abs(rel), .95):.4f}")
    print(f"2. grid, node path against simulator path: largest relative difference {max(dg):.2e}")
    node._poses.clear(); A, B = quat(0, 0.2, 0), quat(0, 0.4, 0)
    node._gt(msg(5.000, 2.0, A)); node._gt(msg(5.012, 2.1, B)); up, h, gap = node.camera_state(5.006); w = E.up_row(*quat(0, 0.3, 0))
    print(f"3. half-way pose: up {np.round(up, 4)} expected {np.round(w, 4)}; height {h:.4f} expected {2.05 + float(w @ np.array(E.CAM)):.4f}; gap {1000 * gap:.1f} ms")
    late = node.camera_state(5.020); print(f"   image newer than every pose: gap {1000 * late[2]:.1f} ms, uses the last pose: {np.allclose(late[0], E.up_row(*B))}")
    a, _, _, _ = load_policy(D / "ckpt" / pol, "cpu"); b, _, _, _ = load_policy(D / "ckpt" / baked, "cpu"); X, S = torch.randn(2048, 1, 12, 16), torch.randn(2048, 17)
    print("4. baked policy, largest action difference", float((b(X, S) - a(X, torch.cat([S[:, :3], S[:, 3:6] * v / 3, S[:, 6:]], 1))).abs().max().detach()))


if __name__ == "__main__":
    main()
