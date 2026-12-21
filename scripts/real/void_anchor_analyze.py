"""R20 pilot analysis: anchor DA2 depth to sparse VIO points on VOID (RealSense D435i), then the per-bin margin.

Plan: docs/THAMDO_void_neo_thang.md (hashed before any sparse file was read). Changes decided before this analysis
first ran: docs/THAMDO_void_neo_thang_sai_lech.md. Entry point: python -m scripts.real.void_anchor analyze.
The scorer is the probe's (score_void.screen + score_real.metrics/decision), unchanged.
"""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from diffdodge.depth_proc import depth_proc, obs_to_depth
from scripts.real import geom
from scripts.real import score_real as sr
from scripts.real import score_void as sv
from scripts.real import void_anchor as va
from scripts.v7.conformal_depth import apply, fit

ALPHA = 0.05
ALIGNERS = ("glob_s", "glob_inv", "local_s")
DENSITIES = ("all", 500, 150)
# assumed VIO error (VOID's sparse values are the D435 depth itself): per-point log-normal sigma, outlier fraction
# (factor log-uniform in [0.5, 2]), per-frame common scale error (log-normal sigma)
NOISE = {"none": (0.0, 0.0, 0.0), "mod": (0.05, 0.05, 0.03), "heavy": (0.10, 0.10, 0.05)}
MIN_PTS, ZMIN, ZMAX = 10, 0.2, 10.0
SIGMA_RAD = 48.0 / 514.0  # 48 px at the VOID focal length, kept as an angle so the sim camera gets the same width
LAMBDA, COARSE = 1.0, 8
SIM_MAXC = 385
DOCS = Path(__file__).resolve().parents[2] / "docs"
NOTE, DEV = DOCS / "THAMDO_void_neo_thang.md", DOCS / "THAMDO_void_neo_thang_sai_lech.md"


def seed(*parts):
    """Stable seed per frame, so models and aligners see the same noisy points (common random numbers)."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def perturb(z, level, key):
    sig, rho, beta = NOISE[level]
    if not (sig or rho or beta):
        return z.copy()
    rng = np.random.default_rng(seed("noise", level, key))
    out = z * np.exp(sig * rng.standard_normal(len(z)))
    bad = rng.random(len(z)) < rho
    out[bad] = z[bad] * np.exp(rng.uniform(np.log(.5), np.log(2.), int(bad.sum())))
    return out * np.exp(beta * rng.standard_normal())


def thin(idx, n, key):
    if n == "all" or len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed("thin", n, key)).choice(idx, n, replace=False))


def irls_inv(d, z):
    """Huber IRLS for 1/z = a/d + b."""
    x, y = 1.0 / d, 1.0 / z
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    for _ in range(20):
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ sol
        k = 1.345 * (1.4826 * np.median(np.abs(r)) + 1e-9)
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
    return sol


def align(method, pq, qy, qx, d, z, py, px, f_px):
    """pq: prediction at the query pixels (2-D), qy/qx: their image coordinates; d, z, py, px: anchors.
    Uses only anchor depths z, never the reference depth. Returns (aligned, anchored?)."""
    ok = np.isfinite(d) & (d > .05) & np.isfinite(z)
    d, z, py, px = d[ok], z[ok], py[ok], px[ok]
    if len(z) < MIN_PTS:
        return pq, False
    lg = float(np.log(np.median(z / d)))
    if method == "glob_s":
        return pq * np.exp(lg), True
    if method == "glob_inv":
        a, b = irls_inv(d, z)
        if not a > 0:
            return pq * np.exp(lg), True
        inv = a / pq + b
        return np.where(inv > 1 / 50., 1 / np.maximum(inv, 1e-6), 50.).astype(np.float32), True
    h, w = pq.shape
    cy = qy[COARSE // 2::COARSE, COARSE // 2::COARSE]
    cx = qx[COARSE // 2::COARSE, COARSE // 2::COARSE]
    l = np.log(z / d)
    d2 = (cy.reshape(-1, 1) - py[None]) ** 2 + (cx.reshape(-1, 1) - px[None]) ** 2
    wt = np.exp(-d2 / (2 * (SIGMA_RAD * f_px) ** 2))
    ls = ((wt @ l + LAMBDA * lg) / (wt.sum(1) + LAMBDA)).reshape(cy.shape).astype(np.float32)
    return pq * np.exp(cv2.resize(ls, (w, h), interpolation=cv2.INTER_LINEAR)), True


# ---------------------------------------------------------------- real (VOID)
def ray_index(K, size):
    """The pixel each sim ray reads in geom.resample_to_sim."""
    w, h = size
    scale, offset = geom._projection(K)
    x = np.floor(scale[0] * np.arange(geom.SIM_W) + offset[0] + .5).astype(int)
    y = np.floor(scale[1] * np.arange(geom.SIM_H) + offset[1] + .5).astype(int)
    inside = ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]
    return y.clip(0, h - 1), x.clip(0, w - 1), inside


def grid_from_rays(z_rays, inside, coverage):
    """Same steps as replay_rgb.rgb_prediction_to_grid after the ray lookup."""
    z = np.maximum(z_rays, 0.3)
    ok = inside & np.isfinite(z) & (z > 0)
    pooled, okc = geom.pool_grid(np.where(ok, z, np.nan), ok, mode="min")
    return geom.policy_grid(pooled, okc, coverage).astype(np.float32)


def real_points(p):
    f = Path(p.rgb).name
    S = np.array(Image.open(sv.RAW / p.scene / "sparse_depth" / f)).astype(np.float32) / 256.0
    V = np.array(Image.open(sv.RAW / p.scene / "validity_map" / f))
    ys, xs = np.nonzero((V > 0) & (S > 0))
    z = S[ys, xs]
    k = (z >= ZMIN) & (z <= ZMAX)
    return ys[k], xs[k], z[k]


def real_setup(ps):
    out = {}
    for p in ps:
        yy, xx, inside = ray_index(p.K, p.size)
        out[str(p.rgb)] = dict(yy=yy, xx=xx, inside=inside, cov=geom.cell_coverage(p.K, p.size),
                               pts=real_points(p), f=float(np.asarray(p.K)[0][0]))
    return out


def real_grids(model, setup, configs):
    """-> {config: {rgb_path: grid}}, {config: unanchored frame count}."""
    return grids_from_maps(va._load(va.ACACHE / f"real_{model}.npz", sr.SHA[model]), setup, configs)


def grids_from_maps(maps, setup, configs):
    grids = {c: {} for c in configs}
    fails = {c: 0 for c in configs}
    for key, s in setup.items():
        full = maps[key].astype(np.float32)
        pq = full[np.ix_(s["yy"], s["xx"])]
        qy = np.broadcast_to(s["yy"][:, None], pq.shape).astype(np.float64)
        qx = np.broadcast_to(s["xx"][None, :], pq.shape).astype(np.float64)
        ys, xs, z = s["pts"]
        noisy = {lvl: perturb(z, lvl, key) for lvl in NOISE}
        for c in configs:
            method, dens, lvl = c
            if method == "raw":
                grids[c][key] = grid_from_rays(pq, s["inside"], s["cov"])
                continue
            k = thin(np.arange(len(z)), dens, key)
            al, ok = align(method, pq, qy, qx, full[ys[k], xs[k]], noisy[lvl][k], ys[k].astype(float),
                           xs[k].astype(float), s["f"])
            fails[c] += not ok
            grids[c][key] = grid_from_rays(al, s["inside"], s["cov"])
    return grids, fails


# ---------------------------------------------------------------- sim (Gazebo capture)
def sim_setup():
    out = []
    for f in va.sim_frames():
        gt = np.load(f.replace("rgb.png", "depth.npy")).astype(np.float32)
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        c = cv2.goodFeaturesToTrack(gray, maxCorners=SIM_MAXC, qualityLevel=0.01, minDistance=3)
        xy = np.zeros((0, 2), int) if c is None else np.rint(c[:, 0, :]).astype(int)
        xs, ys = xy[:, 0].clip(0, geom.SIM_W - 1), xy[:, 1].clip(0, geom.SIM_H - 1)
        z = gt[ys, xs]
        k = np.isfinite(z) & (z >= ZMIN) & (z <= ZMAX)
        g = obs_to_depth(depth_proc(torch.from_numpy(gt)[None], geom.CELL))[0, 0].numpy()
        out.append(dict(key=f, ys=ys[k], xs=xs[k], z=z[k], g=g))
    return out


def sim_grids(model, setup, configs):
    maps = va._load(va.ACACHE / f"sim_{model}.npz", sr.SHA[model])
    qy, qx = np.meshgrid(np.arange(geom.SIM_H, dtype=float), np.arange(geom.SIM_W, dtype=float), indexing="ij")
    P = {c: [] for c in configs}
    fails = {c: 0 for c in configs}
    for s in setup:
        pred = maps[s["key"]].astype(np.float32)
        for c in configs:
            method, lvl = c
            if method == "raw":
                al = pred
            else:
                al, ok = align(method, pred, qy, qx, pred[s["ys"], s["xs"]], perturb(s["z"], lvl, s["key"]),
                               s["ys"].astype(float), s["xs"].astype(float), 160.0)
                fails[c] += not ok
            P[c].append(obs_to_depth(depth_proc(torch.from_numpy(np.ascontiguousarray(al))[None], geom.CELL))
                        [0, 0].numpy())
    G = np.stack([s["g"] for s in setup])
    return {c: np.stack(v) for c, v in P.items()}, G, fails


# ---------------------------------------------------------------- scoring
def brief(m):
    return {k: dict(estimate=v["estimate"], ci95=v["ci95"], n=v["n"], setups=v["setups"]) for k, v in m.items()}


RCFG = [("raw", None, None)] + [(m, d, l) for m in ALIGNERS for d in DENSITIES for l in NOISE]
SCFG = [("raw", None)] + [(m, l) for m in ALIGNERS for l in NOISE]


def context():
    _, ps = va.real_frames()
    cohorts, _ = sv.screen(ps)
    return cohorts, real_setup(ps), sim_setup()


def model_report(model):
    """One model, run in its own process (1 thread). Returns (model, rows, regression)."""
    torch.set_num_threads(1)
    t0 = time.time()
    cohorts, setup, sim = context()
    grids, rfail = real_grids(model, setup, RCFG)
    P, G, sfail = sim_grids(model, sim, SCFG)
    qs = {c: fit(P[c], G, ALPHA) for c in SCFG}
    mrep = dict(q_sim_raw_refit=qs[("raw", None)].tolist(), rows={})
    # regression: the probe's cached grids reproduce results/real_void.json; our float16 maps nearly so
    with np.load(sv.CACHE / f"{model}.npz", allow_pickle=False) as z:
        probe = dict(zip(z["paths"].tolist(), z["grids"]))
    reg = dict(max_abs_grid_diff_m=max(float(np.abs(probe[k] - grids[RCFG[0]][k]).max()) for k in probe))
    for mode in sr.MODES:
        refs = cohorts[mode]
        cal = [r for r in refs if r.pair.split == "real_cal"]
        ev = [r for r in refs if r.pair.split == "real_test"]
        gc, ge = np.stack([r.g for r in cal]), np.stack([r.g for r in ev])
        pprobe = np.stack([probe[str(r.pair.rgb)] for r in ev])
        reg[mode] = brief(sr.metrics(ev, pprobe, ge))
        if model == "ft_v3b":   # the probe's R-2 row: stored Gazebo margin (2500 frames), no anchoring
            reg[mode + "_q_sim_stored"] = brief(sr.metrics(ev, apply(pprobe, sr.sim_table()), ge))
        for c in RCFG:
            pcal = np.stack([grids[c][str(r.pair.rgb)] for r in cal])
            pev = np.stack([grids[c][str(r.pair.rgb)] for r in ev])
            q_real = fit(pcal, gc, ALPHA)
            sc = ("raw", None) if c[0] == "raw" else (c[0], c[2])
            rows = {"anchor": sr.metrics(ev, pev, ge), "q_real": sr.metrics(ev, apply(pev, q_real), ge),
                    "q_sim": sr.metrics(ev, apply(pev, qs[sc]), ge)}
            name = "raw" if c[0] == "raw" else f"{c[0]}/{c[1]}/{c[2]}"
            mrep["rows"].setdefault(name, {})[mode] = dict(
                R1=sr.decision(rows["q_real"], .90), R2=sr.decision(rows["q_sim"], .85),
                q_real=q_real.tolist(), q_sim=qs[sc].tolist(), unanchored_real=rfail[c],
                unanchored_sim=sfail.get(sc, 0), metrics={k: brief(v) for k, v in rows.items()})
    print(f"{model} done, {time.time() - t0:.0f} s", flush=True)
    return model, mrep, reg


def analyze(out):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    torch.set_num_threads(1)
    with ProcessPoolExecutor(len(sr.MODELS), mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(model_report, sr.MODELS))
    _, setup, sim = context()
    npts = np.array([len(s["pts"][2]) for s in setup.values()])
    nsim = np.array([len(s["z"]) for s in sim])
    report = dict(note_sha256=infer.file_sha256(NOTE), deviations_sha256=infer.file_sha256(DEV),
                  source="VOID void_1500 (RealSense D435i) + Gazebo capture_flight/train, exploratory",
                  selection_sha256=infer.file_sha256(sv.R / "selection.json"), noise=NOISE,
                  anchors_per_frame=dict(real_median=float(np.median(npts)), real_min=int(npts.min()),
                                         sim_median=float(np.median(nsim)), sim_min=int(nsim.min())),
                  q_sim_stored=sr.sim_table().tolist(),
                  regression={m: reg for m, _, reg in results}, models={m: r for m, r, _ in results})
    report["selection"] = choose(report)
    Path(out).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    summary(report)


def choose(rep):
    """docs/THAMDO_void_neo_thang.md §5 as amended in the deviations file: rank on noise level 'mod', pool min."""
    order = {"150": 0, "500": 1, "all": 2}
    ok = []
    for model, m in rep["models"].items():
        for name, r in m["rows"].items():
            if name == "raw":
                continue
            method, dens, lvl = name.split("/")
            x = r["min"]
            if lvl == "mod" and x["R1"] == "PASS" and x["R2"] == "PASS" and \
                    m["rows"][f"{method}/{dens}/none"]["min"]["R1"] == "PASS" and \
                    m["rows"][f"{method}/{dens}/none"]["min"]["R2"] == "PASS":
                ok.append((order[dens], x["metrics"]["q_sim"]["shrink"]["estimate"], model, method, dens))
    if not ok:
        return None
    ok.sort()
    return dict(model=ok[0][2], method=ok[0][3], density=ok[0][4], candidates=len(ok))


def summary(rep):
    f = lambda v: "  —  " if v is None else f"{v:.3f}"
    for model, m in rep["models"].items():
        print(f"\n== {model}   regression max |grid diff| {rep['regression'][model]['max_abs_grid_diff_m']:.4f} m")
        print(f"{'config':24s} {'cov':>6s} {'shr':>6s} {'rel':>6s} | {'cov_R1':>6s} {'shr_R1':>6s} R1   | "
              f"{'cov_R2':>6s} {'shr_R2':>6s} R2   | unanch")
        for name, r in m["rows"].items():
            x = r["min"]["metrics"]
            a, q1, q2 = x["anchor"], x["q_real"], x["q_sim"]
            print(f"{name:24s} {f(a['coverage']['estimate'])} {f(a['shrink']['estimate'])} "
                  f"{f(a['absrel_0_4']['estimate'])} | {f(q1['coverage']['estimate'])} {f(q1['shrink']['estimate'])} "
                  f"{r['min']['R1']:4s} | {f(q2['coverage']['estimate'])} {f(q2['shrink']['estimate'])} "
                  f"{r['min']['R2']:4s} | {r['min']['unanchored_real']}")
    print("\nselection:", rep["selection"])
