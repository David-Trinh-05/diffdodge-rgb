"""Build ErrorModel label files from in-flight DA2/GT pairs (node --pair-depth 1) for bridge v3 (D6).

python -m diffdodge_ros.flight_labels --runs RUN... --holdout dev_0008,dev_0009,dev_0010,dev_0011 \
    --static-train $DATA/err/labels_train.npz --out-train X_train.npz --out-dev X_dev.npz

Train file = static capture train labels + flight frames from non-holdout worlds (split="train").
Dev file   = flight frames from holdout worlds only (split="dev"), so calibrate() reports IN-FLIGHT parity.
seq_id = one id per run (frames are a time series, so fit_rho gets real lag pairs); t = node time.
Flight worlds are dev worlds: the test split stays sealed.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_run(run_dir, max_dt):
    gt, da, t = [], [], []
    for line in open(Path(run_dir) / "policy_io.jsonl"):
        r = json.loads(line)
        if "da2_m" in r and abs(r.get("pair_dt", 1.0)) <= max_dt:
            gt.append(np.asarray(r["gt_m"], np.float32).reshape(12, 16))
            da.append(np.asarray(r["da2_m"], np.float32).reshape(12, 16))
            t.append(r["t"])
    return gt, da, t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--holdout", required=True, help="comma-separated world ids for the in-flight dev file")
    ap.add_argument("--static-train", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-dev", required=True)
    ap.add_argument("--max-dt", type=float, default=0.04)
    a = ap.parse_args(argv)
    hold = set(a.holdout.split(","))
    S = np.load(a.static_train)
    meta = dict(da2_sha=str(S["da2_sha"]), manifest_sha=str(S["manifest_sha"]))
    parts = {"train": dict(gt=[S["gt_m"]], da=[S["da2_m"]], w=[S["world_id"]], s=[S["seq_id"]], t=[S["t"]]),
             "dev": dict(gt=[], da=[], w=[], s=[], t=[])}
    seq0 = int(S["seq_id"].max()) + 1
    counts = {"train": 0, "dev": 0}
    for k, run in enumerate(sorted(a.runs)):
        world = Path(run).name[:8]           # dev_0000_rgb_clean -> dev_0000
        gt, da, t = read_run(run, a.max_dt)
        if not gt:
            continue
        split = "dev" if world in hold else "train"
        P = parts[split]
        P["gt"].append(np.stack(gt)); P["da"].append(np.stack(da))
        P["w"].append(np.array([f"flight_{world}"] * len(gt))); P["s"].append(np.full(len(gt), seq0 + k))
        P["t"].append(np.asarray(t, np.float64))
        counts[split] += len(gt)
    for split, out in (("train", a.out_train), ("dev", a.out_dev)):
        P = parts[split]
        np.savez_compressed(out, gt_m=np.concatenate(P["gt"]), da2_m=np.concatenate(P["da"]),
                            world_id=np.concatenate(P["w"]).astype("<U32"), seq_id=np.concatenate(P["s"]),
                            t=np.concatenate(P["t"]), split=np.array(split), **{k: np.array(v) for k, v in meta.items()})
    print(json.dumps(dict(flight_train_frames=counts["train"], flight_dev_frames=counts["dev"],
                          static_train_frames=int(len(S["gt_m"])))))


if __name__ == "__main__":
    main()
