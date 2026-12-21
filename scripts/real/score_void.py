"""Exploratory D435i transfer check on public VOID data, written down beforehand in docs/THAMDO_real_void.md.
Reuses the locked scorer's pieces (scripts/real/score_real.py, geom.py) unchanged; only the data layout differs:
21 VOID sequences (8 real_cal / 13 real_test), 30 frames each, three consecutive blocks of 10 = pseudo-poses.

usage: python -m scripts.real.score_void select                 # names list for void_zip fetch (names only)
       python -m scripts.real.void_zip fetch $R/index.json $R/names_frames.txt $R/raw
       python -m scripts.real.score_void score --out results/real_void.json
Run on CPU like score_real (the GPU belongs to the SITL batches): OMP_NUM_THREADS=N nice -n 19 ... --threads N.
Predictions are cached per model in $R/cache, so a stopped run resumes where it stopped.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from scripts.real import geom
from scripts.real import score_real as sr
from scripts.real import replay_rgb
from scripts.v7.conformal_depth import apply

R = Path("/home/sup/data/diffdodge/real_void")
RAW = R / "raw/void_release/void_1500/data"
CACHE = R / "cache"
NOTE = Path(__file__).resolve().parents[2] / "docs/THAMDO_real_void.md"
N_FRAMES, N_POSE = 30, 3


def selection():
    """docs/THAMDO_real_void.md §2: one sequence per scene type, split by SHA-256 of the type name."""
    frames = defaultdict(list)
    for m in json.loads((R / "index.json").read_text())["members"]:
        p = m["name"].split("/")
        if len(p) == 6 and p[1] == "void_1500" and p[2] == "data" and p[4] == "image" and p[5].endswith(".png"):
            frames[p[3]].append(p[5])
    types = defaultdict(list)
    for s in frames:
        types[re.sub(r"\d+$", "", s)].append(s)

    def num(s):
        m = re.search(r"(\d+)$", s)
        return int(m.group(1)) if m else -1

    pick = {t: min(v, key=num) for t, v in types.items()}
    order = sorted(pick, key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    sel = {}
    for i, t in enumerate(order):
        seq = pick[t]
        names = sorted(frames[seq], key=lambda f: float(f[:-4]))
        idx = np.round(np.linspace(0, len(names) - 1, N_FRAMES)).astype(int)
        sel[seq] = dict(split="real_cal" if i < 8 else "real_test", frames=[names[k] for k in idx])
    return dict(sorted(sel.items()))


def cmd_select():
    sel = selection()
    (R / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    names = [f"void_release/void_1500/data/{s}/{kind}/{f}" for s, v in sel.items() for f in v["frames"]
             for kind in ("image", "ground_truth")]
    (R / "names_frames.txt").write_text("\n".join(names) + "\n")
    n = {sp: sum(v["split"] == sp for v in sel.values()) for sp in ("real_cal", "real_test")}
    print(f"{len(sel)} sequences {n}, {len(names)} files -> {R / 'names_frames.txt'}")


def void_depth(p):
    """VOID ground truth: uint16 PNG / 256 = metres. Round to integer mm like Z16; 0 stays invalid."""
    z = np.array(Image.open(p.depth), dtype=np.float32) / 256.0
    if z.shape[::-1] != tuple(p.size):
        raise ValueError(f"depth/RGB size mismatch: {p.depth}")
    mm = np.where(z > 0, np.round(z * 1000.0), 0.0)
    return (mm / 1000.0).astype(np.float32)


def pairs(sel):
    out = []
    for seq, v in sel.items():
        K = np.loadtxt(RAW / seq / "K.txt").tolist()
        for i, f in enumerate(v["frames"]):
            rgb, dep = RAW / seq / "image" / f, RAW / seq / "ground_truth" / f
            with Image.open(rgb) as im:
                size = im.size
            out.append(sr.Pair(seq, v["split"], float(i // (N_FRAMES // N_POSE)), rgb, dep, 0, K, size,
                               infer.file_sha256(rgb), infer.file_sha256(dep)))
    return out


def screen(ps):
    """score_real.screen with pseudo-poses 0/1/2 instead of the protocol distances; references only."""
    cands = {m: defaultdict(list) for m in sr.MODES}
    audit = {m: {} for m in sr.MODES}
    for p in ps:
        cov = geom.cell_coverage(p.K, p.size)
        d = void_depth(p)
        z, valid = geom.resample_to_sim(d, p.K, geom.d435_valid(d))
        for mode in sr.MODES:
            depth, ok = geom.pool_grid(z, valid, mode)
            g = np.where(cov & ok, depth, np.nan)
            a = audit[mode].setdefault(p.scene, dict(split=p.split, total=0, fov_cells=int(cov.sum()), invalid=0,
                                                     near_rejected=0, by_pose=defaultdict(int)))
            a["total"] += 1
            a["invalid"] += int((cov & ~ok).sum())
            if (g < 4).sum() < 4:
                a["near_rejected"] += 1
                continue
            a["by_pose"][p.distance_m] += 1
            cands[mode][p.scene].append(sr.Reference(p, g))
    cohorts = {}
    for mode in sr.MODES:
        cohorts[mode] = []
        for scene, a in audit[mode].items():
            a["eligible"] = all(a["by_pose"][float(k)] >= 8 for k in range(N_POSE))
            a["by_pose"] = {str(int(k)): v for k, v in sorted(a["by_pose"].items())}
            a["invalid_fraction"] = a["invalid"] / (a["fov_cells"] * a["total"])
            if a["eligible"]:
                cohorts[mode].extend(cands[mode][scene])
    return cohorts, audit


def _save_cache(f, name, done):
    keys = sorted(done)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, model_sha=np.str_(sr.SHA[name]), paths=np.array(keys), grids=np.stack([done[k] for k in keys]))
    os.replace(tmp, f)


def predict_all_cached(cohorts):
    """sr.predict_all (same checks, same model calls, same outputs) plus an on-disk cache per model in $R/cache, so a
    stopped run resumes instead of starting over. The cache is ignored if its model hash differs from score_real.SHA."""
    frames = {r.pair.rgb: r for refs in cohorts.values() for r in refs}
    predictions = {key: {} for key in frames}
    metadata = {}
    if not frames:
        return predictions, metadata
    CACHE.mkdir(exist_ok=True)
    for name in sr.MODELS:
        f = CACHE / f"{name}.npz"
        done = {}
        if f.is_file():
            with np.load(f, allow_pickle=False) as z:
                if str(z["model_sha"]) == sr.SHA[name]:
                    done = dict(zip(z["paths"].tolist(), z["grids"]))
        todo = [p for p in frames if str(p) not in done]
        print(f"{name}: {len(frames) - len(todo)}/{len(frames)} frames cached", flush=True)
        model = sr.load_da2(name) if todo else None
        t0 = time.time()
        for path, ref in frames.items():
            sr.verify(path, ref.pair.rgb_sha)
        for i, path in enumerate(todo, 1):
            ref = frames[path]
            with Image.open(path) as image:
                if image.size != ref.pair.size:
                    raise ValueError(f"RGB/depth crop mismatch: {path}")
                rgb = np.array(image.convert("RGB"))
            done[str(path)] = sr.rgb_grid(model, rgb, ref.pair.K)
            if i % 50 == 0 or i == len(todo):
                _save_cache(f, name, done)
                print(f"{name}: {len(done)}/{len(frames)} frames, {(time.time() - t0) / i:.2f} s/frame", flush=True)
        metadata[name] = dict(model_id=infer.HF_ID, file_sha256=sr.SHA[name])
        for path in frames:
            predictions[path][name] = done[str(path)]
        del model
    return predictions, metadata


def cmd_score(out, threads=2):
    torch.set_num_threads(threads)
    sel = json.loads((R / "selection.json").read_text())
    if sel != selection():
        raise ValueError("selection.json differs from the written rule")
    cohorts, audit = screen(pairs(sel))
    q05 = sr.sim_table()
    q10, _ = replay_rgb.load_q_table(sr.Q_SIM, "0.1")
    actor, policy_sha = sr.load_policy()
    predictions, models = predict_all_cached(cohorts)
    report = dict(note_sha256=infer.file_sha256(NOTE), source="VOID void_1500 (RealSense D435i), exploratory",
                  selection_sha256=infer.file_sha256(R / "selection.json"), audit=audit, models=models,
                  policy_state_sha256=policy_sha, q_sim=q05.tolist(), q_sim_a01=q10.tolist(),
                  sampling="One nearest pixel per sim ray; pseudo-poses = consecutive 10-frame blocks.")
    for mode in sr.MODES:
        rep = sr.score(cohorts[mode], predictions, q05, actor)
        ev = [r for r in cohorts[mode] if r.pair.split == "real_test"]
        if ev:
            p = np.stack([predictions[r.pair.rgb]["ft_v3b"] for r in ev])
            rep["R3"]["ft_v3b/q_sim_a01"] = sr.metrics(ev, apply(p, q10), np.stack([r.g for r in ev]))
        report[mode] = rep
    report["sensitivity"] = sr.sensitivity(report["min"], report["p5"])
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print_summary(report)


def print_summary(rep):
    f = lambda x: "—" if x is None else f"{x:.3f}"
    for mode in sr.MODES:
        r = rep[mode]
        print(f"\n[{mode}] cal sequences {r['cal_setups']}, test sequences {r['test_setups']}, "
              f"R-1 {r['R1']}, R-2 {r['R2']}")
        print(f"{'variant':22s} {'coverage':>22s} {'shrink':>8s} {'absrel04':>9s} {'miss':>7s} {'frames':>6s}")
        for k, m in r["R3"].items():
            c = m["coverage"]
            ci = "" if c["ci95"] is None else f" [{c['ci95'][0]:.3f}; {c['ci95'][1]:.3f}]"
            print(f"{k:22s} {f(c['estimate']) + ci:>22s} {f(m['shrink']['estimate']):>8s} "
                  f"{f(m['absrel_0_4']['estimate']):>9s} {f(m['miss']['estimate']):>7s} {c['frames']:>6d}")
        if r.get("q_real"):
            for k, q in r["q_real"].items():
                print(f"q_real {k:8s} " + " ".join(f"{x:.2f}" for x in q))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("select", "score"))
    ap.add_argument("--out", default="results/real_void.json")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    cmd_select() if a.cmd == "select" else cmd_score(a.out, a.threads)
