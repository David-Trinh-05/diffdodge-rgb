"""BPTT losses, following DiffPhysDrone main_cuda.py (coefficients from its argparse defaults)."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossCfg:
    coef_v: float = 1.0            # smooth-L1 of |avg(v) - v_target|
    coef_obj_avoidance: float = 1.5  # closing-speed weighted (1 - d)^2 barrier
    coef_collide: float = 2.0      # closing-speed weighted softplus(-32 d)
    coef_d_acc: float = 0.01
    coef_d_jerk: float = 0.001
    coef_box: float = 1.0          # altitude band + lateral corridor (project addition)
    v_window: int = 30             # control steps (2 s at 15 Hz)
    z_lo: float = 0.8
    z_hi: float = 2.5
    y_half: float = 5.0
    barrier_range: float = 1.0     # DiffPhysDrone: (1 - d)^2 active below 1 m clearance
    vpt_cap: float = 1e9           # cap on the closing-speed weight
    coef_speed_floor: float = 0.0  # project addition: penalise |avg v| below speed_floor * |v_target| (anti-deadlock)
    speed_floor: float = 0.5
    col_offset: float = 0.0        # v3 soft margin: clr_hist is margin-inflated; the stiff collision term uses clr + col_offset (true contact)


def bptt_loss(v_hist, tv_hist, clr_hist, a_hist, p_hist, ctl_hz: float, substeps: int, c: LossCfg = LossCfg()):
    """v_hist/tv_hist/p_hist [T,B,3]; clr_hist [T*S,B] clearance (sdf - r_drone); a_hist [T+1,B,3] incl. initial."""
    T = v_hist.shape[0]
    W = min(c.v_window, T - 1)
    cum = torch.cat([torch.zeros_like(v_hist[:1]), v_hist.cumsum(0)], 0)
    v_avg = (cum[W:] - cum[:-W]) / W                     # [T-W+1]
    delta_v = (v_avg - tv_hist[W - 1:]).norm(dim=-1)
    loss_v = F.smooth_l1_loss(delta_v, torch.zeros_like(delta_v))
    loss_floor = (c.speed_floor * tv_hist[W - 1:].norm(dim=-1) - v_avg.norm(dim=-1)).relu().pow(2).mean()

    d = clr_hist
    with torch.no_grad():
        # DiffPhysDrone: (-diff(d) * 135).clamp_min(1) per 1/15 s; rescale for substeps
        v_to_pt = (-torch.diff(d, 1, 0) * 135.0 * substeps).clamp(1, c.vpt_cap)
    loss_obj = (v_to_pt * (1 - d[1:] / c.barrier_range).relu().pow(2)).mean()
    loss_col = (F.softplus((d[1:] + c.col_offset).mul(-32)) * v_to_pt).mean()

    jerk = a_hist.diff(1, 0) * ctl_hz
    loss_acc = a_hist.pow(2).sum(-1).mean()
    loss_jerk = jerk.pow(2).sum(-1).mean()
    z, y = p_hist[..., 2], p_hist[..., 1]
    loss_box = ((c.z_lo - z).relu().pow(2) + (z - c.z_hi).relu().pow(2) + (y.abs() - c.y_half).relu().pow(2)).mean()

    loss = (c.coef_v * loss_v + c.coef_obj_avoidance * loss_obj + c.coef_collide * loss_col
            + c.coef_d_acc * loss_acc + c.coef_d_jerk * loss_jerk + c.coef_box * loss_box
            + c.coef_speed_floor * loss_floor)
    parts = dict(floor=loss_floor, v=loss_v, obj=loss_obj, col=loss_col, acc=loss_acc, jerk=loss_jerk, box=loss_box)
    return loss, {k: float(v) for k, v in parts.items()}
