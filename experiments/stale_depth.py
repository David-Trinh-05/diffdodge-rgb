"""Development stress test with stale rendered depth and current proprioception."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

import torch

from diffdodge.eval_sim import load_policy
from diffdodge.train_bptt import evaluate
from experiments.distill import tensors
from experiments.replay_student import DATA, development, load_student


class DepthDelay:
    def __init__(self, frames):
        if frames < 0:
            raise ValueError("negative delay")
        self.history = deque(maxlen=frames + 1)

    def __call__(self, image, _sim):
        self.history.append(image.clone())
        return self.history[0]


def measure(device, teacher_dir=None):
    reference = json.loads((DATA / "distill.json").read_text())
    from diffdodge.sim import SimCfg
    cfg = SimCfg(**reference["config"])
    policies = {k+"_0":load_student(DATA / (k+".npz"), device) for k in ("teacher_only", "aggregate")}
    if teacher_dir is not None:
        teacher, _, meta, _ = load_policy(teacher_dir, device)
        if meta["sha256"] != reference["teacher_sha"]:
            raise ValueError("different teacher")
        policies["teacher"] = teacher
    pool = development()
    result = dict(worlds=pool["ids"], hz=cfg.ctl_hz, runs={})
    for name, actor in policies.items():
        by_age = {}
        for lag in (0, 1, 2, 3):
            r = evaluate(actor, *tensors(pool, slice(None)), device, sim_cfg=cfg, obs_fn=DepthDelay(lag))
            labels = r["outcomes"]
            by_age[str(lag)] = dict(counts=dict(Counter(labels)), outcomes=labels)
            print(name, lag, by_age[str(lag)]["counts"], flush=True)
        result["runs"][name] = by_age
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(1)
    report = measure(args.device, args.teacher)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
