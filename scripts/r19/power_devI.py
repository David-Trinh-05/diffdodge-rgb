"""R19: power of the devI SITL test if SITL behaved like the sim. Worlds are bootstrapped with their paired sim
outcomes: H1 (oracle CAND > oracle v4c32) from the Gazebo-camera eval (eval_pilot.jsonl); H2 (rgb CAND > rgb v4c32,
v4c32 at conformal a 0.05, CAND at R19_H2_ALPHA) from the conformal-shrink proxy (conf_proxy.jsonl).
Scenario "alt": a CAND oracle success whose sim max altitude exceeds 3.76 m (= 4 m rule - SITL p90 overshoot) fails.
usage: python -m scripts.r19.power_devI [CAND]   (env R19_N = comma list of world counts, default 80,100,120)"""
import json, os, sys
import numpy as np
from scipy.stats import binomtest
from scripts.r19.eval_pilot import D
CAND = sys.argv[1] if len(sys.argv) > 1 else "r19_camz26c38_s0"
NS = [int(x) for x in os.environ.get("R19_N", "80,100,120").split(",")]
A2 = os.environ.get("R19_H2_ALPHA", "0.05")  # conformal alpha of the CAND rgb arm in H2 (baseline: v4c32 at 0.05)
SETS = ("devB", "devCD", "devE", "devF", "devG", "devH")
ev = {}
for r in map(json.loads, open(D / "runs/r19/eval_pilot.jsonl")):
    if r.get("cam") == [0.33, 0.0, 0.26] and r["set"] in SETS:
        ev.setdefault(r["ckpt"], {}).update({f"{r['set']}/{k}": v for k, v in r["per_world"].items()})
px = {(r["ckpt"], r.get("alpha", "0.05")): r["per_world"] for r in map(json.loads, open(D / "runs/r19/conf_proxy.jsonl"))}
zmax = json.loads((D / f"runs/r19/zmax_{CAND}.json").read_text())
def p1(w, l):
    return binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else 1.0
rng = np.random.default_rng(0)
for label, prefixes in (("all 480", SETS), ("devF-H", ("devF", "devG", "devH"))):
    keys = [k for k in ev["v4c32_s0"] if k.split("/")[0] in prefixes]
    b1 = np.array([ev["v4c32_s0"][k] == "success" for k in keys])
    wid = [k.split("/", 1)[1] for k in keys]
    a2 = np.array([px[(CAND, A2)][w] == "success" for w in wid]); b2 = np.array([px[("v4c32_s0", "0.05")][w] == "success" for w in wid])
    for scen in ("sim", "alt"):
        a1 = np.array([ev[CAND][k] == "success" and (scen == "sim" or zmax[k] <= 3.76) for k in keys])
        for n in NS:
            alone = h1 = h2 = 0; B = 2000
            for _ in range(B):
                i = rng.integers(0, len(keys), n)
                q1 = p1(int((a1[i] & ~b1[i]).sum()), int((b1[i] & ~a1[i]).sum()))
                q2 = p1(int((a2[i] & ~b2[i]).sum()), int((b2[i] & ~a2[i]).sum()))
                alone += q1 <= 0.05
                lo, hi = sorted([(q1, 1), (q2, 2)])
                rej = {lo[1]} | ({hi[1]} if hi[0] <= 0.05 else set()) if lo[0] <= 0.025 else set()
                h1 += 1 in rej; h2 += 2 in rej
            print(f"H2 a={A2} {label:8s} {scen:3s} n={n:3d}: H1 alone {alone / B:.2f} | Holm H1 {h1 / B:.2f}, H2 {h2 / B:.2f}"
                  f"   (effect H1 {100 * (a1.mean() - b1.mean()):+.1f} pt, H2 {100 * (a2.mean() - b2.mean()):+.1f} pt)", flush=True)
