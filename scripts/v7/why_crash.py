"""v7: on DAgger flights that collided, compare the flown (student, DA2) action with the teacher (GT) action and
the DA2 vs GT nearest depth in the central rows over the last 1 s. python scripts/v7/why_crash.py RUN_ROOT..."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diffdodge.eval_sim import load_policy
T, _, _, _ = load_policy(Path("/home/sup/data/diffdodge/ckpt/v4c32_s0"), "cpu")
rows = []
for root in sys.argv[1:]:
    for res in glob.glob(f"{root}/*/results/*.json"):
        r = json.load(open(res))
        if r["outcome"] not in ("collision", "safety_abort"):
            continue
        run = Path(res).parent.parent / r["run_dir"]
        t0 = json.load(open(run / "node_summary.json")).get("t0_sim")
        L = [json.loads(l) for l in open(run / "policy_io.jsonl")]
        L = [f for f in L if "gt_m" in f and r["t_sim"] - 1.0 <= f["t"] - t0 <= r["t_sim"]]
        if len(L) < 3:
            continue
        g = torch.tensor([f["grid"] for f in L]).view(-1, 1, 12, 16)
        gt = torch.tensor([f["gt_m"] for f in L]).view(-1, 1, 12, 16)
        st = torch.tensor([f["state"] for f in L])
        a_s = torch.tensor([f["a_raw"] for f in L])
        with torch.no_grad():
            a_t = T(3.0 / gt.clamp(min=1e-3) - 0.6, st)
            a_tt = T(g, st)
        dxy = (a_t - a_s)[:, :2].norm(dim=-1).mean().item()
        da2_min = (3.0 / (g[:, 0, 3:9] + 0.6)).flatten(1).min(1).values
        gt_min = gt[:, 0, 3:9].flatten(1).min(1).values
        rows.append(dict(run=r["run_id"], o=r["outcome"], dxy=dxy, gt_min=gt_min.min().item(),
                         ratio=float(np.median((da2_min / gt_min).numpy())), clr=r.get("min_clearance")))
d = np.array([x["dxy"] for x in rows]); rat = np.array([x["ratio"] for x in rows])
print(len(rows), "crash flights | mean |a_teacher - a_flown|_xy last 1 s: median %.2f, p75 %.2f m/s^2" % (np.median(d), np.percentile(d, 75)))
print("teacher disagrees > 1.5 m/s^2 in %d/%d" % ((d > 1.5).sum(), len(d)))
print("median DA2/GT nearest-depth ratio (central rows) last 1 s: median %.2f, frac > 1.2: %.2f, frac < 0.8: %.2f" % (np.median(rat), (rat > 1.2).mean(), (rat < 0.8).mean()))
for x in sorted(rows, key=lambda x: -x["dxy"])[:8]:
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})
