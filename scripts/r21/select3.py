"""R21: apply the selection rule written on 2026-12-23 00:26 (docs/BOARD_DiffDodge.md), before any R21 outcome on PX4 devI was read.

A version trained further in the corrected simulator (R21_DYN=3) replaces the flown version of its rung only if it has more successes in the
RGB simulator with R21_DYN=3, command 5 m/s, on the same 440 worlds (100 of worlds/dev + 340 of devF-I). A tie keeps the flown version.
The replacement must then pass the PX4 devI gate itself (gate_devI.py).

python -m scripts.r21.select3"""
import json

D = "/home/sup/data/diffdodge"; SETS = {"worlds/dev": 100, "devF": 80, "devG": 80, "devH": 80, "devI": 100}
tiny = lambda p: f"{p}*5:tinyh@{D}/ckpt/{p}/net.pt"
RUNGS = {"A (speed policy + DA2 + margin 0.1)": ("r21_speed_s0*5:da2:0.1", "r21_speed3_s0*5:da2:0.1"), "B (end-to-end pair)": (tiny("r21_e2e_s0"), tiny("r21_e2e3_s0"))}


def main():
    R = {}
    for r in map(json.loads, open(f"{D}/runs/r21/rgb_loop.jsonl")):
        if r.get("dyn", 1) == 3 and SETS.get(r["set"]) == r["n"]: R[r["set"], r["spec"]] = r
    for rung, (flown, new) in RUNGS.items():
        miss = [(n, s) for n, spec in (("flown", flown), ("further", new)) for s in SETS if (s, spec) not in R]
        if miss: print(f"rung {rung}: missing {miss}"); continue
        n = {k: [R[s, spec]["success"] for s in SETS] for k, spec in (("flown", flown), ("further", new))}
        c = {k: sum(R[s, spec]["collision"] for s in SETS) for k, spec in (("flown", flown), ("further", new))}
        a = {(s, w): o == "success" for s in SETS for w, o in R[s, flown]["per_world"].items()}; b = {(s, w): o == "success" for s in SETS for w, o in R[s, new]["per_world"].items()}
        assert a.keys() == b.keys() and len(a) == 440
        print(f"rung {rung}: flown {sum(n['flown'])}/440 {n['flown']} ({c['flown']} collisions); further {sum(n['further'])}/440 {n['further']} ({c['further']} collisions); "
              f"only further {sum(b[k] and not a[k] for k in a)}, only flown {sum(a[k] and not b[k] for k in a)}")
        print("  ->", "the further-trained version replaces the flown one if it passes the PX4 devI gate" if sum(n["further"]) > sum(n["flown"]) else "keep the flown version")


if __name__ == "__main__":
    main()
