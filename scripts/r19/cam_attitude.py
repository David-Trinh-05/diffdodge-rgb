"""R19: does a Gazebo-faithful camera mount (offset rotated by the full body attitude, as a rigid link) reproduce the
SITL box-top failures in sim? Sim render() rotates the (0.33,0,0.02) offset by yaw only. Patch in this process only."""
import json, pathlib, sys
import torch
import diffdodge.sim as S
sys.path.insert(0, "/home/sup/DA2")
from scripts.r19 import eval_pilot as E

_orig_render = S.DodgeSim.render


@torch.no_grad()
def render_rigid(self):
    off = self.cfg.cam_offset
    if isinstance(off, (int, float)) or not any(off):
        return _orig_render(self)
    R = self.body_R()                                   # columns = forward, left, up of the (pitched) body/camera
    x, y, z = off
    self_cfg = self.cfg
    saved = self_cfg.cam_offset
    try:
        self_cfg.cam_offset = (0.0, 0.0, 0.0)           # call the original with no offset, but move the origin
        p0 = self.p
        self.p = p0 + x * R[:, :, 0] + y * R[:, :, 1] + z * R[:, :, 2]
        return _orig_render(self)
    finally:
        self.p = p0; self_cfg.cam_offset = saved


if __name__ == "__main__":
    worlds, pool = E.pool_from_dir(E.D / "worlds_devCD/dev")
    boxes = E.box_list(worlds)
    for mode in sys.argv[2:] or ["yaw_only", "rigid"]:
        S.DodgeSim.render = render_rigid if mode == "rigid" else _orig_render
        r, per = E.run(sys.argv[1], pool, boxes)
        print(json.dumps(dict(ckpt=sys.argv[1], mount=mode) | r), flush=True)
