"""Check the three divergent development cases at the same batch size on two devices."""
import json

import torch

from diffdodge.sim import SimCfg
from experiments.distill import trials
from experiments.replay_student import DATA, development, load_student


def main():
    torch.set_num_threads(1)
    reference = json.loads((DATA / "distill.json").read_text())
    cfg = SimCfg(**reference["config"])
    pool = development()
    for mode, index in (("teacher_only", 11), ("aggregate", 5), ("aggregate", 47)):
        start = index - index % 2
        batch = {k: v[start:start+2] for k,v in pool.items()}
        results = {"gpu_100": reference["runs"][mode+"_0"]["outcomes"][index]}
        for device in ("cuda", "cpu"):
            if device == "cuda" and not torch.cuda.is_available():
                continue
            net = load_student(DATA / (mode + ".npz"), device)
            results[device+"_2"] = trials(net, batch, cfg, device)["outcomes"][index-start]
        print(mode, pool["ids"][index], results, flush=True)


if __name__ == "__main__":
    main()
