"""R21 pilot: does the faster policy survive dynamics that differ from the calibrated model? (true depth, dev worlds)

python -m scripts.r21.robust devF,devG,devH,devI NAME=CKPT[*VCMD] ...
"""
import json, sys, time

import numpy as np
import torch

from diffdodge import train_bptt
from diffdodge.eval_sim import load_policy
from diffdodge.sim import DodgeSim
from diffdodge.worlds import to_tensor
from scripts.r21.rgb_loop import CAM, D, load_worlds

CASES = {                                   # change on top of the calibrated model
    "nominal": {}, "delay +50 ms": dict(delay=0.05), "delay +100 ms": dict(delay=0.10), "lag x2": dict(tau=2.0),
    "thrust -20 %": dict(K=0.8), "thrust +20 %": dict(K=1.2), "drag x2": dict(drag=0.30), "side push 0.5 m/s2": dict(bias=0.5),
    "all worse": dict(delay=0.05, tau=1.5, K=0.9, drag=0.30, bias=0.3)}
BIAS = [0.0]
_reset = DodgeSim.reset


def reset(self, *a):
    _reset(self, *a); self.bias[:, 1] = BIAS[0] * (1 - 2 * (torch.arange(self.B, device=self.dev) % 2).float())   # half the worlds pushed left, half right


DodgeSim.reset = reset
W = [w for s in sys.argv[1].split(",") for w in load_worlds(s)]
obs = to_tensor(W); st, go = (torch.tensor([w[k] for w in W], dtype=torch.float32) for k in ("start", "goal"))
log = open(D / "runs/r21/robust.jsonl", "a")
for arm in sys.argv[2:]:
    name, _, spec = arm.partition("="); ck, _, v = spec.partition("*"); v = float(v or 3)
    for case, ch in CASES.items():
        actor, cfg, _, _ = load_policy(D / "ckpt" / ck, "cuda"); t0 = time.time()
        cfg.cam_offset = CAM; cfg.tau = tuple(x * ch.get("tau", 1) for x in cfg.tau); cfg.K = tuple(x * ch.get("K", 1) for x in cfg.K)
        cfg.delay_s = tuple(x + ch.get("delay", 0) for x in cfg.delay_s); cfg.drag = ch.get("drag", cfg.drag); BIAS[0] = ch.get("bias", 0.0)
        pol = lambda x, s: actor(x, torch.cat([s[:, :3], s[:, 3:6] * (v / 3.0), s[:, 6:]], 1))
        with torch.no_grad():
            ev = train_bptt.evaluate(pol, obs.cuda(), st, go, "cuda", sim_cfg=cfg)
        o = ev["outcomes"]; sp = [25.0 / t for x, t in zip(o, ev["t_end"]) if x == "success"]
        r = dict(name=name, v_cmd=v, case=case, n=len(o), success=o.count("success"), collision=o.count("collision"), timeout=o.count("timeout"), speed=round(float(np.median(sp)), 2))
        print(json.dumps(r), f"{time.time() - t0:.0f} s", flush=True); log.write(json.dumps(dict(r, per_world=dict(zip([w["world_id"] for w in W], o)))) + "\n"); log.flush()
