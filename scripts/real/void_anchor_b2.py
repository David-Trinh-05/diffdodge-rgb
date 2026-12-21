"""R20 step 2 (confirmatory): the configurations frozen in docs/THAMDO_void_neo_thang_b2.md, run once on the 35 VOID
sequences that no earlier analysis read. Margins come only from step-1 data: q_real from the 8 real_cal sequences,
q_sim from the Gazebo capture. Same scorer as the probe (score_void.screen + score_real.metrics/decision).

usage (repo root):
  python -m scripts.real.void_anchor_b2 select                 # names only -> $R/names_b2.txt
  python -m scripts.real.void_zip fetch $R/index.json $R/names_b2.txt $R/raw
  python -m scripts.real.void_anchor_b2 predict --threads 8
  python -m scripts.real.void_anchor_b2 score --out results/void_anchor_b2.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from scripts.real import replay_rgb
from scripts.real import score_real as sr
from scripts.real import score_void as sv
from scripts.real import void_anchor as va
from scripts.real import void_anchor_analyze as A
from scripts.v7.conformal_depth import apply, fit

R = sv.R
ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "docs/THAMDO_void_neo_thang_b2.md"
PILOT = ROOT / "results/void_anchor_pilot.json"
# H-V1: the step-1 selection rule (R-1 and R-2); H-V2: the step-2 protocol's secondary rule (R-1 only)
CONFIGS = {"H-V1": ("ft_v3b", "glob_inv", 150), "H-V2": ("ft_mix", "local_s", 150)}


def secondary(pilot):
    """Density 150, noise 'mod', R-1 PASS at 'mod' and 'none' (pool min): smallest R-1 over-shrink."""
    c = []
    for m, mr in pilot["models"].items():
        for name, r in mr["rows"].items():
            if name == "raw":
                continue
            meth, dens, lvl = name.split("/")
            if dens == "150" and lvl == "mod" and r["min"]["R1"] == "PASS" and \
                    mr["rows"][f"{meth}/150/none"]["min"]["R1"] == "PASS":
                c.append((r["min"]["metrics"]["q_real"]["shrink"]["estimate"], m, meth))
    return (min(c)[1], min(c)[2], 150)


def frozen():
    pilot = json.loads(PILOT.read_text())
    s = pilot["selection"]
    if (s["model"], s["method"], int(s["density"])) != CONFIGS["H-V1"] or secondary(pilot) != CONFIGS["H-V2"]:
        raise ValueError("configurations differ from the step-1 rules")
    text = PROTO.read_text()
    for h, (m, meth, d) in CONFIGS.items():
        if f"`{h}: model={m}, method={meth}, density={d}`" not in text:
            raise ValueError(f"protocol does not freeze {h}")
    return CONFIGS


def selection2():
    used = set(json.loads((R / "selection.json").read_text()))
    frames = defaultdict(list)
    for m in json.loads((R / "index.json").read_text())["members"]:
        p = m["name"].split("/")
        if len(p) == 6 and p[1] == "void_1500" and p[2] == "data" and p[4] == "image" and p[5].endswith(".png"):
            frames[p[3]].append(p[5])
    sel = {}
    for seq in sorted(frames):
        if seq in used:
            continue
        names = sorted(frames[seq], key=lambda f: float(f[:-4]))
        idx = np.round(np.linspace(0, len(names) - 1, sv.N_FRAMES)).astype(int)
        sel[seq] = dict(split="fresh", frames=[names[k] for k in idx])
    return sel


def cmd_select():
    sel = selection2()
    (R / "selection_b2.json").write_text(json.dumps(sel, indent=1) + "\n")
    names = [f"void_release/void_1500/data/{s}/{kind}/{f}" for s, v in sel.items() for f in v["frames"]
             for kind in ("image", "ground_truth", "sparse_depth", "validity_map")]
    (R / "names_b2.txt").write_text("\n".join(names) + "\n")
    print(f"{len(sel)} sequences, {len(names)} files -> {R / 'names_b2.txt'}")


def pairs2():
    sel = json.loads((R / "selection_b2.json").read_text())
    if sel != selection2():
        raise ValueError("selection_b2.json differs from the written rule")
    return sel, sv.pairs(sel)


def cmd_predict(threads):
    torch.set_num_threads(threads)
    _, ps = pairs2()
    for model_name in sorted({m for m, _, _ in frozen().values()}):
        f = va.ACACHE / f"b2_{model_name}.npz"
        done = va._load(f, sr.SHA[model_name])
        todo = [p for p in ps if str(p.rgb) not in done]
        print(f"b2/{model_name}: {len(ps) - len(todo)}/{len(ps)} cached", flush=True)
        if not todo:
            continue
        model, t0 = sr.load_da2(model_name), time.time()
        for i, p in enumerate(todo, 1):
            sr.verify(p.rgb, p.rgb_sha)
            with Image.open(p.rgb) as im:
                rgb = np.array(im.convert("RGB"))
            done[str(p.rgb)] = replay_rgb.predict_native_rgb(model, rgb, device="cpu").astype(np.float16)
            if i % 100 == 0 or i == len(todo):
                va._save(f, sr.SHA[model_name], done)
                print(f"b2/{model_name}: {len(done)}/{len(ps)}, {(time.time() - t0) / i:.2f} s/frame", flush=True)
        del model


def cmd_score(out):
    torch.set_num_threads(1)
    configs = frozen()
    _, ps1 = va.real_frames()
    coh1, _ = sv.screen(ps1)
    setup1 = A.real_setup([p for p in ps1 if p.split == "real_cal"])
    sim = A.sim_setup()
    _, ps2 = pairs2()
    coh2, audit2 = sv.screen(ps2)
    setup2 = A.real_setup(ps2)
    npts = np.array([len(s["pts"][2]) for s in setup2.values()])
    rep = dict(protocol_sha256=infer.file_sha256(PROTO), pilot_sha256=infer.file_sha256(PILOT),
               selection_b2_sha256=infer.file_sha256(R / "selection_b2.json"), audit=audit2,
               anchors_per_frame=dict(median=float(np.median(npts)), min=int(npts.min())),
               configs={h: dict(model=m, method=meth, density=d) for h, (m, meth, d) in configs.items()},
               hypotheses={})
    for h, (model, method, dens) in configs.items():
        cfgs = [("raw", None, None)] + [(method, dens, lvl) for lvl in A.NOISE]
        g1, _ = A.real_grids(model, setup1, cfgs)
        g2, f2 = A.grids_from_maps(va._load(va.ACACHE / f"b2_{model}.npz", sr.SHA[model]), setup2, cfgs)
        P, G, _ = A.sim_grids(model, sim, [("raw", None)] + [(method, lvl) for lvl in A.NOISE])
        rows_h = {}
        for mode in sr.MODES:
            cal = [r for r in coh1[mode] if r.pair.split == "real_cal"]
            ev = coh2[mode]
            gc, ge = np.stack([r.g for r in cal]), np.stack([r.g for r in ev])
            for c in cfgs:
                pc = np.stack([g1[c][str(r.pair.rgb)] for r in cal])
                pe = np.stack([g2[c][str(r.pair.rgb)] for r in ev])
                q_real = fit(pc, gc, A.ALPHA)
                sc = ("raw", None) if c[0] == "raw" else (c[0], c[2])
                q_sim = fit(P[sc], G, A.ALPHA)
                rows = {"anchor": sr.metrics(ev, pe, ge), "q_real": sr.metrics(ev, apply(pe, q_real), ge),
                        "q_sim": sr.metrics(ev, apply(pe, q_sim), ge)}
                if c[0] == "raw" and model == "ft_v3b":   # the project's current method: stored Gazebo margin
                    rows["q_sim_stored"] = sr.metrics(ev, apply(pe, sr.sim_table()), ge)
                name = "raw" if c[0] == "raw" else f"{c[0]}/{c[1]}/{c[2]}"
                rows_h.setdefault(name, {})[mode] = dict(
                    R1=sr.decision(rows["q_real"], .90), R2=sr.decision(rows["q_sim"], .85),
                    q_real=q_real.tolist(), q_sim=q_sim.tolist(), unanchored=f2[c],
                    metrics={k: A.brief(v) for k, v in rows.items()},
                    by_setup={k: dict(coverage=rows[k]["coverage"]["by_setup"], shrink=rows[k]["shrink"]["by_setup"])
                              for k in ("q_real", "q_sim")})
        main = rows_h[f"{method}/{dens}/mod"]["min"]
        verdict = (main["R1"], main["R2"]) if h == "H-V1" else (main["R1"],)
        rep["hypotheses"][h] = dict(rows=rows_h, verdict="PASS" if all(v == "PASS" for v in verdict) else "FAIL",
                                    tested=["R1", "R2"] if h == "H-V1" else ["R1"],
                                    sensitivity_p5={k: rows_h[f"{method}/{dens}/mod"]["p5"][k] for k in ("R1", "R2")})
    Path(out).write_text(json.dumps(rep, indent=1, allow_nan=False) + "\n")
    summary(rep)


def summary(rep):
    f = lambda v: "  —  " if v is None else f"{v:.3f}"
    print(f"anchors/frame median {rep['anchors_per_frame']['median']:.0f}")
    for h, x in rep["hypotheses"].items():
        c = rep["configs"][h]
        print(f"\n== {h}: {c['model']}/{c['method']}/{c['density']}  verdict {x['verdict']} (tests {x['tested']}, "
              f"p5 {x['sensitivity_p5']})")
        for name, r in x["rows"].items():
            m = r["min"]["metrics"]
            extra = ""
            if "q_sim_stored" in m:
                extra = f"  stored-q {f(m['q_sim_stored']['coverage']['estimate'])}/{f(m['q_sim_stored']['shrink']['estimate'])}"
            print(f"{name:22s} anchor {f(m['anchor']['coverage']['estimate'])}/{f(m['anchor']['shrink']['estimate'])}"
                  f" rel {f(m['anchor']['absrel_0_4']['estimate'])} | q_real {f(m['q_real']['coverage']['estimate'])}/"
                  f"{f(m['q_real']['shrink']['estimate'])} {r['min']['R1']} | q_sim {f(m['q_sim']['coverage']['estimate'])}/"
                  f"{f(m['q_sim']['shrink']['estimate'])} {r['min']['R2']}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("select", "predict", "score"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/void_anchor_b2.json")
    a = ap.parse_args()
    {"select": cmd_select, "predict": lambda: cmd_predict(a.threads), "score": lambda: cmd_score(a.out)}[a.cmd]()
