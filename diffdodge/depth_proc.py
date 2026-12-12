"""Single depth -> policy-grid function shared by every depth source (CONTRACT H3)."""
import torch
import torch.nn.functional as F

D_MIN, D_MAX, D_NEAR_CUT, D_FAR_CUT = 0.3, 20.0, 0.2, 20.0
GRID_H, GRID_W = 12, 16


def depth_proc(depth_m: torch.Tensor, pool: int) -> torch.Tensor:
    """depth_m [B,H,W] z-depth in metres (NaN/±Inf allowed) -> obs [B,1,12,16] = 3/d - 0.6."""
    if depth_m.dim() == 2:
        depth_m = depth_m[None]
    d = depth_m.float()
    d = torch.where(torch.isnan(d) | (d > D_FAR_CUT), torch.full_like(d, float("inf")), d)
    d = torch.where(d < D_NEAR_CUT, torch.full_like(d, D_MIN), d)  # includes -Inf
    B, H, W = d.shape
    assert H // pool == GRID_H and W // pool == GRID_W, (H, W, pool)
    # min-pool = -maxpool(-d); +Inf cells stay +Inf (no valid sample)
    d = -F.max_pool2d(-d[:, None], pool, pool)
    d = d.clamp(D_MIN, D_MAX)  # +Inf -> 20 m
    return 3.0 / d - 0.6


def obs_to_depth(obs: torch.Tensor) -> torch.Tensor:
    return 3.0 / (obs + 0.6)


def dilate_up(obs: torch.Tensor, rows: int = 1) -> torch.Tensor:
    """v3 RGB-only: extend near obstacles upward by `rows` grid cells (obs larger = nearer).

    Monocular depth blurs the top edge of an obstacle into the far background, so the policy
    sees free space above a box too early ('overhead' collisions on SITL dev with DA2).
    Row 0 is the top of the image; cell r takes the nearest of rows r..r+rows.
    """
    out = obs
    for k in range(1, rows + 1):
        below = torch.cat([obs[..., k:, :], obs[..., -1:, :].expand(*obs.shape[:-2], k, obs.shape[-1])], -2)
        out = torch.maximum(out, below)
    return out
