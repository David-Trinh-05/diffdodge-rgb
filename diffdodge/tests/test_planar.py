"""v6 planar flight: PD altitude hold in the sim, shared law with the node, inference-time escape."""
import torch

from diffdodge.escape import Escape
from diffdodge.sim import DodgeSim, SimCfg, altitude_hold


def _sim(planar, B=4):
    sim = DodgeSim(B, SimCfg(planar=planar, dr=False, render_hw=(12, 16)), device="cpu", seed=0)
    start = torch.tensor([[1.0, 0.0, 1.0]] * B)
    goal = torch.tensor([[26.0, 0.0, 1.5]] * B)
    sim.reset(torch.zeros(B, 1, 8), start, goal)
    return sim


def test_planar_holds_goal_altitude_and_ignores_policy_az():
    sim = _sim(True)
    a = torch.tensor([[1.0, 0.5, 3.0]] * 4)          # policy asks to climb at full a_max_z
    for _ in range(60):                               # 4 s
        sim.step(a)
    assert torch.allclose(sim.p[:, 2], torch.full((4,), 1.5), atol=0.05)
    assert sim.p[0, 0] > 3.0 and sim.p[0, 1] > 1.0   # horizontal command still applied


def test_non_planar_unchanged():
    sim = _sim(False)
    for _ in range(30):
        sim.step(torch.tensor([[0.0, 0.0, 1.0]] * 4))
    assert sim.p[0, 2] > 2.0


def test_altitude_hold_float_and_tensor_agree():
    t = altitude_hold(torch.tensor([1.5]), torch.tensor([1.2]), torch.tensor([0.1]), 3.0, 2.5, 3.0)
    f = altitude_hold(1.5, 1.2, 0.1, 3.0, 2.5, 3.0)
    assert abs(float(t) - f) < 1e-6 and abs(f - 0.65) < 1e-9
    assert altitude_hold(1.5, -10.0, 0.0, 3.0, 2.5, 3.0) == 3.0


def test_escape_rotates_goal_towards_open_side_after_stall():
    esc = Escape(1, "cpu", ctl_hz=15.0, t_stall=0.2, t_hold=0.4, angle_deg=90)
    obs = torch.full((1, 1, 12, 16), 3.0 / 1.0 - 0.6)   # 1 m everywhere
    obs[..., :8] = 3.0 / 8.0 - 0.6                      # left half open (8 m)
    state = torch.zeros(1, 17)
    state[0, 3] = 1.0                                   # goal straight ahead (+x)
    state[0, 6] = 1.0                                   # 10 m away
    outs = [esc(obs, state) for _ in range(5)]
    assert torch.allclose(outs[0][0, 3:5], torch.tensor([1.0, 0.0]))
    assert torch.allclose(outs[-1][0, 3:5], torch.tensor([0.0, 1.0]), atol=1e-6)   # +y = left


def test_frame_stack_widen_keeps_outputs_and_stacks_history():
    from diffdodge.policy import Actor, stack_frames, widen_input
    torch.manual_seed(0)
    a1 = Actor()
    a3 = Actor(in_ch=3)
    a3.load_state_dict(widen_input(a1.state_dict(), 3))
    frames = torch.randn(7, 1, 12, 16)
    st = torch.randn(7, 17)
    x = stack_frames(frames, 3, 2)
    assert x.shape == (7, 3, 12, 16)
    assert torch.equal(x[5, 1], frames[3, 0]) and torch.equal(x[1, 2], frames[0, 0])
    assert torch.allclose(a1(frames, st), a3(x, st), atol=1e-6)
