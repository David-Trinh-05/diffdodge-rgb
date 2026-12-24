"""R21: how well does each version of the simulator predict the logged PX4 flights, world by world? (devI, logs only)

Takes the last simulator run of every (system, motion model) from runs/r21/rgb_loop.jsonl and the PX4 outcomes of runs/r19/devI
and, once their 100 worlds are flown, of the R21 systems (runs/r21/sitl_devI_*). The R21 flights came after the simulator was fixed: they test it.
Both sides: flying above 4 m = not a success. python -m scripts.r21.sim_vs_px4"""
import json
from pathlib import Path

import numpy as np

from scripts.r19.analyze_devI import D, label, load

ARMS = {"v4c32_s0:gt": ("oracle_x", "old policy, true depth"), "r19_camz26c38_s0:gt": ("oracle", "current policy, true depth"),
        "v4c32_s0:da2:0.05": ("rgb_gauss", "old policy, RGB"), "r19_camz26c38_s0:da2:0.1": ("rgb_ppo", "current policy, RGB")}

A3 = "sitl_devI_A3_merged" if (D / "runs/r21/sitl_devI_A3_merged").is_dir() else "sitl_devI_A3"          # with the second pass of the runs the machine spoiled (merge_rerun.py)
NEW = {"r21_e2e_s0*5:tinyh@{D}/ckpt/r21_e2e_s0/net.pt": ("sitl_devI_B_r21_e2e_s0", "rgb_e2e", "end-to-end pair (pilot), RGB"), "r21_speed_s0*5:da2:0.1": ("sitl_devI_A", "rgb_ppo", "speed policy + DA2, RGB"),
       "r21_e2e3_s0*5:tinyh@{D}/ckpt/r21_e2e3_s0/net.pt": ("sitl_devI_B_r21_e2e3_s0", "rgb_e2e", "end-to-end pair (trained further), RGB"), "r21_speed3_s0*5:da2:0.1": (A3, "rgb_ppo", "speed policy (trained further) + DA2, RGB")}


def px4():
    out = {}; new = {spec.replace("{D}", str(D)): v for spec, v in NEW.items()}
    for root, arms in [("runs/r19/devI", None)] + [("runs/r21/" + r, {a: spec}) for spec, (r, a, _) in new.items() if (D / "runs/r21" / r / "results").is_dir()]:
        for arm, R in load(D / root).items():
            if arms is not None and (arm not in arms or len(R) < 100): continue
            key = arm if arms is None else arms[arm]
            out[key] = {w: "infra_error" if r["outcome"] == "infra_error" else label(D / root, r) for w, r in R.items()}
            if arms is not None: ARMS[key] = (key, new[key][2])
    return out


def main():
    P = px4(); rows = [json.loads(l) for l in open(D / "runs/r21/rgb_loop.jsonl")]; last = {}                             # px4() adds the flown R21 systems to ARMS
    for r in rows:
        if r["set"] == "devI" and r["n"] == 100 and r["spec"] in ARMS: last[r["spec"], r.get("dyn", 1)] = r
    for spec, (arm, name) in ARMS.items():
        p = P[arm]; ok = [w for w in p if p[w] != "infra_error"]; c = lambda d, k: sum(d[w] == k for w in ok)
        print(f"\n{name}: PX4 {c(p, 'success')} success, {c(p, 'collision')} collisions of {len(ok)}")
        for d in (1, 2, 3):
            r = last.get((spec, d))
            if not r: continue
            s = r["per_world"]; a = np.array([s[w] == "success" for w in ok]); b = np.array([p[w] == "success" for w in ok]); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            print(f"  model {d}: {a.sum()} success, {c(s, 'collision')} collisions | same outcome {po:.2f}, kappa {(po - pe) / (1 - pe):.2f} | simulator only {int((a & ~b).sum())}, PX4 only {int((b & ~a).sum())}")


if __name__ == "__main__":
    main()
