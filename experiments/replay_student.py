"""Run the two seed-zero student policies without access to training checkpoints."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from diffdodge.sim import SimCfg
from diffdodge.worlds import generate, SEEDS, to_tensor
from experiments.distill import Student, trials

DATA = Path(__file__).resolve().parents[1] / "results/replay"


def load_student(path, device):
    net = Student()
    with np.load(path, allow_pickle=False) as source:
        state = {k: torch.from_numpy(source[k]) for k in source.files}
    if not all(t.isfinite().all() for t in state.values()) or not torch.equal(state["scale"], net.scale):
        raise ValueError("invalid student parameters or acceleration limits")
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)


def development(limit=100):
    worlds = [generate(seed, "dev", "normal", "medium") for seed in SEEDS["dev"][:limit]]
    return dict(ids=[w["world_id"] for w in worlds], obstacles=to_tensor(worlds),
                start=torch.tensor([w["start"] for w in worlds]),
                goal=torch.tensor([w["goal"] for w in worlds]))


def cpu_block(request):
    # Small batches keep the ray casting working set within cache.
    name, pool, cfg = request
    torch.set_num_threads(1)
    net = load_student(DATA / (name+".npz"), "cpu")
    return trials(net, pool, cfg, "cpu")["outcomes"]


def replay(device, limit, strict, jobs):
    torch.set_num_threads(1)
    report = json.loads((DATA / "distill.json").read_text())
    pool = development(limit)
    if pool["ids"] != report["worlds"][:limit]:
        raise ValueError("development world order differs")
    cfg = SimCfg(**report["config"])
    for name in ("teacher_only", "aggregate"):
        if device == "cpu":
            blocks = [(name, {k:v[i:i+2] for k,v in pool.items()}, cfg) for i in range(0, limit, 2)]
            if jobs == 1:
                groups = list(map(cpu_block, blocks))
            else:
                with ProcessPoolExecutor(jobs) as workers:
                    groups = list(workers.map(cpu_block, blocks))
            labels = [x for group in groups for x in group]
            run = dict(outcomes=labels, counts=dict(Counter(labels)))
        else:
            net = load_student(DATA / (name+".npz"), device)
            run = trials(net, pool, cfg, device)
        expected = report["runs"][name+"_0"]["outcomes"][:limit]
        changed = [w for w, a, b in zip(pool["ids"], run["outcomes"], expected, strict=True) if a != b]
        print(name, run["counts"], "changed worlds vs training machine", changed, flush=True)
        if strict and changed:
            raise SystemExit("closed-loop outcomes changed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--strict", action="store_true", help="fail on any changed outcome")
    ap.add_argument("--jobs", type=int, default=1, help="CPU workers")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    if not 1 <= args.limit <= 100:
        ap.error("--limit must be in 1..100")
    replay(args.device, args.limit, args.strict, args.jobs)
