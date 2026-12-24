"""R21: turn the speed-conditioned policy into an ordinary checkpoint for one commanded speed (no change to the flight node).

The policy was trained with goal_dir * (v / 3) in its state. The state enters through one linear layer, so multiplying the three
goal_dir columns of that layer by v / 3 gives the same action from the unscaled state the node sends.
python -m scripts.r21.bake_speed r21_speed_s0 5 r21_speed_s0_v5
"""
import json, sys

import torch

from diffdodge.eval_sim import load_policy
from diffdodge.train_bptt import sha256_state
from scripts.r21.rgb_loop import D

src, v, dst = sys.argv[1], float(sys.argv[2]), D / "ckpt" / sys.argv[3]
actor, cfg, meta, ck = load_policy(D / "ckpt" / src, "cpu")
sd = {k: t.clone() for k, t in actor.state_dict().items()}
sd["smlp.0.weight"][:, 3:6] *= v / 3.0
dst.mkdir(exist_ok=True); torch.save(sd, dst / "best.pt"); sd = torch.load(dst / "best.pt", map_location="cpu", weights_only=True)
meta = dict(meta, sha256=sha256_state(sd), v_cruise=v, r21=dict(baked_from=src, source_sha256=meta["sha256"], v_cmd=v))
(dst / "policy.json").write_text(json.dumps(meta, indent=1))
b, _, _, _ = load_policy(dst, "cpu"); x, s = torch.randn(4096, 1, 12, 16), torch.randn(4096, 17)
t = torch.cat([s[:, :3], s[:, 3:6] * (v / 3.0), s[:, 6:]], 1)
print(dst, "max action difference", float((b(x, s) - actor(x, t)).abs().max()))
