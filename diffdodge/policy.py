"""CNN + MLP actor shared by BPTT and PPO (K3, CONTRACT H5)."""
import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, state_dim: int = 17, a_max_xy: float = 6.0, a_max_z: float = 3.0, in_ch: int = 1):
        super().__init__()
        self.in_ch = in_ch   # v7: > 1 = frame stack [now, now - stride, ...] (policy.json frame_stack)
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 1, 1), nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),     # 6x8
            nn.Conv2d(64, 128, 3, 2, 1), nn.ELU(),    # 3x4
            nn.Flatten(), nn.Linear(128 * 3 * 4, 192), nn.ELU())
        self.smlp = nn.Sequential(nn.Linear(state_dim, 64), nn.ELU())
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 3))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.uniform_(self.head[-1].weight, -1e-3, 1e-3)
        self.register_buffer("a_scale", torch.tensor([a_max_xy, a_max_xy, a_max_z]))

    def forward(self, depth_obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.cnn(depth_obs), self.smlp(state)], -1)
        return torch.tanh(self.head(h)) * self.a_scale


def widen_input(sd: dict, in_ch: int) -> dict:
    """v7: a 1-channel Actor state dict -> in_ch channels; the extra channels start at zero (same outputs)."""
    w = sd["cnn.0.weight"]
    if w.shape[1] == in_ch:
        return sd
    pad = torch.zeros(w.shape[0], in_ch - w.shape[1], *w.shape[2:], dtype=w.dtype)
    return dict(sd, **{"cnn.0.weight": torch.cat([w, pad], 1)})


def stack_frames(frames: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    """frames [T,1,H,W] of one flight in policy-tick order -> [T,k,H,W], channel j = frame t - j*stride (clamped at 0)."""
    T = frames.shape[0]
    t = torch.arange(T, device=frames.device)
    idx = torch.stack([(t - j * stride).clamp(min=0) for j in range(k)], 1)   # [T,k]
    return frames[idx, 0]
