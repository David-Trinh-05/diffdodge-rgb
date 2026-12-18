"""Matched teacher-only and student-visited imitation on generated worlds."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from diffdodge.eval_sim import load_policy, pool_ids
from diffdodge.train_bptt import evaluate

ROUNDS = 3
WORLDS = 192
UPDATES = 1200
BATCH = 512


class Student(nn.Module):
    """One depth grid and the same 17 state features as Actor."""
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1), nn.ELU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(24*3*4, 96), nn.ELU())
        self.state = nn.Sequential(nn.Linear(17, 32), nn.ELU())
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 96),
                                  nn.ELU(), nn.Linear(96, 3), nn.Tanh())
        self.register_buffer("scale", torch.tensor([6., 6., 3.]))

    def forward(self, image, state):
        return self.head(torch.cat((self.visual(image), self.state(state)), dim=-1)) * self.scale


def tensors(pool, selection):
    return tuple(pool[k][selection] for k in ("obstacles", "start", "goal"))


def valid_steps(t_end, steps, hz):
    """Include the action that ended each episode, discard all padded steps."""
    lengths = (t_end * hz).round().long()
    return torch.arange(steps, device=t_end.device)[:, None] < lengths


def collect(teacher, driver, worlds, cfg, device):
    records = []

    def act(x, s):
        target = teacher(x, s)
        records.append(torch.cat((x.flatten(1), s, target), dim=1))
        return target if driver is teacher else driver(x, s)

    result = evaluate(act, *worlds, device, sim_cfg=cfg)
    keep = valid_steps(torch.tensor(result["t_end"], device=device), len(records), cfg.ctl_hz)
    return torch.stack(records)[keep]


def fit(net, optimizer, visits, gen):
    data = torch.cat(visits)
    for _ in range(UPDATES):
        ids = torch.randint(len(data), (BATCH,), generator=gen, device=data.device)
        images, state, targets = data[ids].split([192, 17, 3], dim=1)
        pred = net(images.reshape(-1, 1, 12, 16), state)
        loss = ((pred - targets) / net.scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite distillation loss")


def trials(model, dev, cfg, device):
    run = evaluate(model, *tensors(dev, slice(None)), device, sim_cfg=cfg)
    return dict(counts=dict(Counter(run["outcomes"])), outcomes=run["outcomes"],
                parameters=sum(p.numel() for p in model.parameters()))


def speed(models, example):
    """Interleave models to spread CPU frequency changes across configurations."""
    x, state, _ = example[:1100].cpu().split([192, 17, 3], dim=1)
    x = x.reshape(-1, 1, 12, 16)
    for model in models.values():
        model.cpu().eval()
    samples = {key: [] for key in models}
    keys = list(models)
    with torch.inference_mode():
        for i in range(1100):
            args = x[i:i+1], state[i:i+1]
            k = i % len(keys)
            for key in keys[k:] + keys[:k]:
                start = time.perf_counter_ns()
                models[key](*args)
                elapsed = time.perf_counter_ns() - start
                if i >= 100:
                    samples[key].append(elapsed / 1000)
    return {key: np.percentile(times, [50, 95]).tolist() for key, times in samples.items()}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(data, output, device):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    teacher, cfg, meta, _ = load_policy(data / "ckpt/v4c32_s0", device)
    if meta["a_max"] != [6., 3.] or teacher.in_ch != 1:
        raise ValueError("student requires the single-frame v4c32 actor")
    train_path = data / "worlds/train_medium_pool.pt"
    dev_path = data / "worlds/dev_pool.pt"
    train, dev = (torch.load(p, map_location="cpu", weights_only=True) for p in (train_path, dev_path))
    ids, _ = pool_ids(dev, "dev")
    if len(ids) != 100 or train["ids"][:ROUNDS*WORLDS] != [f"train_{i:04}" for i in range(ROUNDS*WORLDS)]:
        raise ValueError("unexpected development or training IDs")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(torch=torch.__version__, config=asdict(cfg), teacher_sha=meta["sha256"],
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                  train_sha=hash_file(train_path), dev_sha=hash_file(dev_path), worlds=ids,
                  rounds=ROUNDS, worlds_per_round=WORLDS, updates_per_round=UPDATES, batch=BATCH)
    models = {"teacher": teacher}
    runs = {"teacher": trials(teacher, dev, cfg, device)}
    print("teacher", runs["teacher"]["counts"], flush=True)
    batches = [tensors(train, slice(i*WORLDS, (i+1)*WORLDS)) for i in range(ROUNDS)]
    demonstrations = [collect(teacher, teacher, batch, cfg, device) for batch in batches]
    for seed in range(3):
        for mode in ("teacher_only", "aggregate"):
            torch.manual_seed(seed)
            gen = torch.Generator(device=device).manual_seed(seed)
            net = Student().to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
            visits = []
            for i, batch in enumerate(batches):
                data_i = (demonstrations[i] if mode == "teacher_only" or i == 0
                          else collect(teacher, net, batch, cfg, device))
                visits.append(data_i)
                fit(net, optimizer, visits, gen)
            key = f"{mode}_{seed}"
            runs[key] = dict(**trials(net, dev, cfg, device), samples=[len(v) for v in visits])
            print(key, runs[key]["counts"], runs[key]["samples"], flush=True)
            if seed == 0:
                models[key] = net
                np.savez_compressed(output / f"{mode}.npz",
                                    **{k: v.cpu().numpy() for k, v in net.state_dict().items()})
    report.update(runs=runs, cpu_us_p50_p95=speed(models, demonstrations[0]))
    report["cpu"] = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name"))
    (output / "distill.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["cpu_us_p50_p95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(args.data, args.out, args.device)
