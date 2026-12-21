"""R19 pilot (sim only, dev worlds): fine-tune v4c32 with one vertical lever, everything else = v9ft recipe.

--vcap DZ : training-only 'capsule' body: obstacle clearance = min(sdf(p), sdf(p - DZ*z_hat)) while the
            training margin is active (cfg.r_margin > 0). evaluate() forces r_margin = 0, so dev selection and all
            later evaluation use the standard r = 0.30 sphere. Purpose: more clearance over box tops only
            (box/cylinder walls are vertical, so lateral clearance is unchanged).
Everything else is passed straight to diffdodge.train_bptt (e.g. --z-ceil-train 3.8 for the ceiling lever).
No repository module is modified; the patch lives in this process only.
"""
import sys
import torch
import diffdodge.sim as S
from diffdodge import train_bptt

dz = 0.0
if "--vcap" in sys.argv:
    i = sys.argv.index("--vcap"); dz = float(sys.argv[i + 1]); del sys.argv[i:i + 2]
if dz > 0:
    _orig_sdf, _on = S.obstacle_sdf, [False]

    def sdf_capsule(p, obs):
        d = _orig_sdf(p, obs)
        return torch.minimum(d, _orig_sdf(p - p.new_tensor([0.0, 0.0, dz]), obs)) if _on[0] else d

    S.obstacle_sdf = sdf_capsule
    _orig_step = S.DodgeSim.step

    def step(self, a_cmd):
        _on[0] = self.cfg.r_margin > 0
        try:
            return _orig_step(self, a_cmd)
        finally:
            _on[0] = False

    S.DodgeSim.step = step
    print(f"[r19] training-only vertical capsule dz={dz} m", flush=True)
train_bptt.main()
