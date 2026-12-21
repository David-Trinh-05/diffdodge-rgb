"""R19 pilot: load paired DA2/GT policy grids + GT pose from DAgger flights (train worlds only, ft_v3b)."""
import glob, json, sys
import numpy as np

R = "/home/sup/data/diffdodge/runs/v7"
OUT = "/home/sup/data/diffdodge/runs/r19/ticks.npz"


def load_flight(pio, trace):
    T = [json.loads(l) for l in open(trace)]
    ts = np.array([t["t_sim"] for t in T]); P = np.array([t["p_gt"] for t in T]); V = np.array([t["v"] for t in T])
    rows = []
    for l in open(pio):
        d = json.loads(l)
        if "da2_m" not in d:
            continue
        rows.append(d)
    if len(rows) < 5 or len(ts) < 10:
        return None
    st = np.array([r["stamp"] for r in rows])
    p = np.stack([np.interp(st, ts, P[:, k]) for k in range(3)], 1)
    v = np.stack([np.interp(st, ts, V[:, k]) for k in range(3)], 1)
    return dict(stamp=st, gt_stamp=np.array([r["gt_stamp"] for r in rows]),
                da2=np.array([r["da2_m"] for r in rows], np.float32).reshape(-1, 12, 16),
                gt=np.array([r["gt_m"] for r in rows], np.float32).reshape(-1, 12, 16),
                a=np.array([r["a_raw"] for r in rows], np.float32), p=p, v=v)


flights = []
for rnd in ["r0", "r1", "r2", "r3", "r4"]:
    for pio in sorted(glob.glob(f"{R}/{rnd}/*/runs/*/attempt_*/policy_io.jsonl")):
        tr = pio.replace("policy_io.jsonl", "trace.jsonl")
        f = load_flight(pio, tr)
        if f is None:
            continue
        world = pio.split("/runs/")[1].split("__")[0]
        f.update(rnd=rnd, world=world, path=pio)
        flights.append(f)
print("flights", len(flights), "ticks", sum(len(f["stamp"]) for f in flights))
dt = np.concatenate([f["stamp"] - f["gt_stamp"] for f in flights])
print("pair_dt quantiles", np.round(np.quantile(dt, [0, .05, .25, .5, .75, .95, 1]), 4), "frac |dt|<=0.01:", np.mean(np.abs(dt) <= 0.01).round(3))
np.save(OUT.replace(".npz", ".npy"), np.array(flights, dtype=object), allow_pickle=True)
