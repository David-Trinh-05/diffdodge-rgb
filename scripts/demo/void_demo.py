"""Defense demo: the system's depth perception replayed on real Intel RealSense D435i frames (public VOID release).

Per frame of one VOID sequence (every second frame, about 15 Hz, the policy's rate) the video shows:
  1. the RGB frame and the VIO points used for anchoring;
  2. the D435i reference grid (scoring only: the system never reads D435i depth);
  3. the 12x16 policy grid from the RGB frame alone + the project's stored Gazebo margin (current method);
  4. the same grid anchored to at most 150 VIO points + the Gazebo margin fitted for anchored maps.
Everything is computed as in the VOID step-2 study (scripts/real/void_anchor_b2.py, configuration H-V1: ft_v3b,
glob_inv, 150 points, assumed VIO noise 'mod'; margins q_sim_stored and q_sim as in results/void_anchor_b2.json).
VOID's sparse values are the D435i depth at the VIO feature locations, so the assumed noise is added, as in the study.

Sequence rule, fixed before any frame was rendered: among the 35 step-2 sequences recorded at about 30 Hz, the one whose
four per-sequence results (coverage and over-shrink, without and with anchoring, Gazebo margin) are closest to the
medians of the 35 (sum of absolute differences): a typical sequence, not a favourable one.

usage (repo root; CPU, low priority, like the study):
  python -m scripts.demo.void_demo names > $R/names_demo.txt
  python -m scripts.real.void_zip fetch $R/index.json $R/names_demo.txt $R/raw
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 python -m scripts.demo.void_demo predict --threads 4
  nice -n 19 python -m scripts.demo.void_demo render [--frames N] [--no-video]
VOID data and the rendered frames stay under $R (research use only, never in the public repository).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.real import geom
from scripts.real import score_real as sr
from scripts.real import score_void as sv
from scripts.real import void_anchor as va
from scripts.real import void_anchor_analyze as A
from scripts.v7.conformal_depth import apply

ROOT = Path(__file__).resolve().parents[2]
R = sv.R
B2 = ROOT / "results/void_anchor_b2.json"
ASSETS = ROOT / "docs/bao_ve/assets"
OUT_JSON = ROOT / "results/demo_d435_void.json"
NAME = "demo_d435_void"
CACHE, FRAMES = R / "demo_cache", R / "demo_frames"
STRIDE, FPS = 2, 15
MODEL, METHOD, DENS, LVL = "ft_v3b", "glob_inv", 150, "mod"
KINDS = ("image", "ground_truth", "sparse_depth", "validity_map")


# ---------------------------------------------------------------- data
def b2_rows():
    rows = json.loads(B2.read_text())["hypotheses"]["H-V1"]["rows"]
    return rows["raw"]["min"], rows[f"{METHOD}/{DENS}/{LVL}"]["min"]


def sequence_frames():
    """void_1500 image names per sequence, in time order (central directory index of the VOID zip)."""
    fr = defaultdict(list)
    for m in json.loads((R / "index.json").read_text())["members"]:
        p = m["name"].split("/")
        if len(p) == 6 and p[1] == "void_1500" and p[2] == "data" and p[4] == "image" and p[5].endswith(".png"):
            fr[p[3]].append(p[5])
    return {s: sorted(v, key=lambda f: float(f[:-4])) for s, v in fr.items()}


def pick():
    raw, anc = b2_rows()
    by_r, by_a = raw["by_setup"]["q_sim"], anc["by_setup"]["q_sim"]
    seqs = sorted(by_a["coverage"])
    vals = {s: np.array([by_r["coverage"][s], by_r["shrink"][s], by_a["coverage"][s], by_a["shrink"][s]])
            for s in seqs}
    med = np.median(np.stack([vals[s] for s in seqs]), 0)
    frames = sequence_frames()
    hz = {s: 1.0 / float(np.median(np.diff([float(f[:-4]) for f in frames[s]]))) for s in seqs}
    cand = [s for s in seqs if hz[s] > 25]
    dist = {s: float(np.abs(vals[s] - med).sum()) for s in cand}
    best = min(cand, key=dist.get)
    info = dict(rule="step-2 sequence at ~30 Hz closest to the medians of the 35 (sum of |differences| over "
                     "coverage and over-shrink, without and with anchoring, Gazebo margin)",
                medians=dict(zip(("cov_raw", "shrink_raw", "cov_anchor", "shrink_anchor"), med.round(4).tolist())),
                chosen=dict(zip(("cov_raw", "shrink_raw", "cov_anchor", "shrink_anchor"), vals[best].round(4).tolist())),
                distance=round(dist[best], 4), runner_up=sorted(dist, key=dist.get)[1], candidates=len(cand))
    return best, info


def clip(seq):
    return sequence_frames()[seq][::STRIDE]


def cmd_names():
    seq, _ = pick()
    for f in clip(seq):
        for kind in KINDS:
            print(f"void_release/void_1500/data/{seq}/{kind}/{f}")


def cmd_predict(threads):
    import torch
    from scripts.real import replay_rgb
    torch.set_num_threads(threads)
    seq, _ = pick()
    names = clip(seq)
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{seq}_{MODEL}.npz"
    done = va._load(f, sr.SHA[MODEL])
    todo = [n for n in names if n not in done]
    print(f"{seq}: {len(names) - len(todo)}/{len(names)} cached", flush=True)
    if not todo:
        return
    model, t0 = sr.load_da2(MODEL), time.time()
    for i, n in enumerate(todo, 1):
        with Image.open(sv.RAW / seq / "image" / n) as im:
            rgb = np.array(im.convert("RGB"))
        done[n] = replay_rgb.predict_native_rgb(model, rgb, device="cpu").astype(np.float16)
        if i % 50 == 0 or i == len(todo):
            va._save(f, sr.SHA[MODEL], done)
            print(f"{seq}: {len(done)}/{len(names)}, {(time.time() - t0) / i:.2f} s/frame", flush=True)


# ---------------------------------------------------------------- one frame, as in the study
class Frames:
    def __init__(self, seq):
        self.seq = seq
        self.K = np.loadtxt(sv.RAW / seq / "K.txt")
        with Image.open(sv.RAW / seq / "image" / clip(seq)[0]) as im:
            self.size = im.size
        self.yy, self.xx, self.inside = A.ray_index(self.K, self.size)
        self.cov = geom.cell_coverage(self.K, self.size)
        shape = (geom.SIM_H, geom.SIM_W)
        self.qy = np.broadcast_to(self.yy[:, None], shape).astype(np.float64)
        self.qx = np.broadcast_to(self.xx[None, :], shape).astype(np.float64)
        self.maps = va._load(CACHE / f"{seq}_{MODEL}.npz", sr.SHA[MODEL])
        self.q_stored = sr.sim_table()
        self.q_anchor = np.array(b2_rows()[1]["q_sim"])

    def get(self, n):
        rgb_path = sv.RAW / self.seq / "image" / n
        p = SimpleNamespace(rgb=rgb_path, scene=self.seq, depth=sv.RAW / self.seq / "ground_truth" / n, size=self.size)
        key = str(rgb_path)
        full = self.maps[n].astype(np.float32)
        pq = full[np.ix_(self.yy, self.xx)]
        raw = A.grid_from_rays(pq, self.inside, self.cov)
        ys, xs, z = A.real_points(p)
        noisy = A.perturb(z, LVL, key)
        k = A.thin(np.arange(len(z)), DENS, key)
        al, ok = A.align(METHOD, pq, self.qy, self.qx, full[ys[k], xs[k]], noisy[k], ys[k].astype(float),
                         xs[k].astype(float), float(self.K[0, 0]))
        anc = A.grid_from_rays(al, self.inside, self.cov)
        d = sv.void_depth(p)
        zr, valid = geom.resample_to_sim(d, self.K, geom.d435_valid(d))
        gg, okg = geom.pool_grid(zr, valid, "min")
        with Image.open(rgb_path) as im:
            rgb = np.array(im.convert("RGB"))
        return dict(rgb=rgb, pts=(ys[k], xs[k]), anchored=bool(ok), g=np.where(self.cov & okg, gg, np.nan),
                    invalid=self.cov & ~okg, a_raw=apply(raw, self.q_stored), a_anc=apply(anc, self.q_anchor))


# ---------------------------------------------------------------- drawing
W, H = 1280, 720
INK, MUTED, RULE, SURF = "#16202c", "#5b6676", "#d9e0ea", "#ffffff"
GREY, BLUE = "#9a9a9a", "#257de0"          # the two variants, as in fig_r20_slide.png
BAD, WARN = "#d32f2f", "#f2a900"           # status: closer than truth is the margin's job; farther is the danger
RAMP = ("#1f0a4d", "#4c1d95", "#7c3aed", "#a78bfa", "#ddd6fe")   # one hue (violet), near = dark, even lightness steps
D_NEAR, D_FAR, NEAR_M = 0.5, 4.0, 4.0
PW, PH = 392, 294
X1, X2, XR = 16, 420, 836
Y1, Y2 = 80, 410
FONT_DIR = ASSETS


def rgb_of(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


RAMP_RGB = np.array([rgb_of(h) for h in RAMP], float)


def ramp(d):
    t = np.clip(np.log(np.maximum(np.asarray(d, float), 1e-3) / D_NEAR) / np.log(D_FAR / D_NEAR), 0, 1)
    t = t * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    f = (t - i)[..., None]
    return RAMP_RGB[i] * (1 - f) + RAMP_RGB[i + 1] * f


def vn(x, nd=0):
    return f"{x:.{nd}f}".replace(".", ",")


def T(s):
    return unicodedata.normalize("NFC", s)


class Painter:
    def __init__(self, fr):
        self.f = {(w, s): ImageFont.truetype(str(FONT_DIR / f"NotoSans-{w}.ttf"), s)
                  for w in ("Regular", "Bold") for s in (14, 15, 16, 17, 19, 24)}
        scale, offset = geom._projection(fr.K)
        k = PW / fr.size[0]
        self.k = k
        self.xe = (scale[0] * (np.arange(0, geom.SIM_W + 1, geom.CELL) - .5) + offset[0]) * k
        self.ye = (scale[1] * (np.arange(0, geom.SIM_H + 1, geom.CELL) - .5) + offset[1]) * k
        self.cells = [(r, c) for r in range(geom.GRID[0]) for c in range(geom.GRID[1]) if fr.cov[r, c]]
        self.shape = (len({r for r, _ in self.cells}), len({c for _, c in self.cells}))
        hatch = (np.add.outer(np.arange(PH), np.arange(PW)) % 7) < 1
        self.hatch = hatch

    def font(self, size, bold=False):
        return self.f[("Bold" if bold else "Regular", size)]

    def text(self, d, xy, s, size, bold=False, fill=INK, anchor="la"):
        d.text(xy, T(s), font=self.font(size, bold), fill=fill, anchor=anchor)

    def wrap(self, d, x, y, s, size, width, fill=MUTED, gap=4):
        words, line, f = T(s).split(), "", self.font(size)
        for w in words:
            t = (line + " " + w).strip()
            if f.getlength(t) > width and line:
                d.text((x, y), line, font=f, fill=fill)
                y += size + gap
                line = w
            else:
                line = t
        if line:
            d.text((x, y), line, font=f, fill=fill)
            y += size + gap
        return y

    def box(self, c, r):
        return self.xe[c], self.ye[r], self.xe[c + 1], self.ye[r + 1]

    def base(self, rgb):
        small = np.asarray(Image.fromarray(rgb).resize((PW, PH), Image.LANCZOS), float)
        return small

    def grid_panel(self, small, val, invalid, g, mark_cell, tag):
        gray = small @ np.array([.299, .587, .114])
        img = np.repeat((255 - (255 - gray) * .55)[..., None], 3, 2)
        for r, c in self.cells:
            x0, y0, x1, y1 = (int(round(v)) for v in self.box(c, r))
            reg = img[y0:y1, x0:x1]
            if invalid is not None and invalid[r, c]:
                reg[:] = reg * .25 + np.array(rgb_of("#eceef2")) * .75
                reg[self.hatch[y0:y1, x0:x1]] = rgb_of("#9aa3ad")
            elif np.isfinite(val[r, c]):
                reg[:] = reg * .15 + ramp(val[r, c]) * .85
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        rows = sorted({r for r, _ in self.cells})
        cols = sorted({c for _, c in self.cells})
        for c in cols + [cols[-1] + 1]:
            x = self.xe[c]
            d.line([(x, self.ye[rows[0]]), (x, self.ye[rows[-1] + 1])], fill=SURF, width=2)
        for r in rows + [rows[-1] + 1]:
            y = self.ye[r]
            d.line([(self.xe[cols[0]], y), (self.xe[cols[-1] + 1], y)], fill=SURF, width=2)
        if g is not None:
            for r, c in self.cells:
                if not (np.isfinite(g[r, c]) and g[r, c] < NEAR_M):
                    continue
                x0, y0, x1, y1 = self.box(c, r)
                cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0) * .26
                if val[r, c] > g[r, c]:
                    self.cross(d, cx, cy, h)
                elif val[r, c] < .5 * g[r, c]:
                    self.tri(d, cx, cy, h)
        if mark_cell is not None:
            r, c = mark_cell
            x0, y0, x1, y1 = self.box(c, r)
            d.rectangle([x0, y0, x1, y1], outline=INK, width=3)
            v = val[r, c]
            if np.isfinite(v):
                s = T(f"{tag}: {vn(v, 2)} m")
                f = self.font(15, True)
                tw = f.getlength(s)
                d.rounded_rectangle([3, 2, 3 + 18 + tw + 10, 22], 4, fill=SURF, outline=RULE, width=1)
                d.rectangle([8, 7, 18, 17], outline=INK, width=2)
                d.text((24, 12), s, font=f, fill=INK, anchor="lm")
        return im

    @staticmethod
    def cross(d, cx, cy, h):
        for w, col in ((7, SURF), (3, BAD)):
            d.line([(cx - h, cy - h), (cx + h, cy + h)], fill=col, width=w)
            d.line([(cx - h, cy + h), (cx + h, cy - h)], fill=col, width=w)

    @staticmethod
    def tri(d, cx, cy, h):
        pts = [(cx - h, cy - h * .75), (cx + h, cy - h * .75), (cx, cy + h)]
        d.polygon(pts, fill=WARN, outline=INK, width=2)

    def chip(self, d, x, y, col):
        d.rounded_rectangle([x, y, x + 14, y + 14], 3, fill=col)

    def frame(self, f, info, i, n, acc):
        im = Image.new("RGB", (W, H), SURF)
        d = ImageDraw.Draw(im)
        self.text(d, (X1, 10), "Ảnh camera RealSense D435i thật · bộ dữ liệu công khai VOID", 24, True)
        t, tot = i / FPS, n / FPS
        self.text(d, (W - 16, 16), f"{int(t // 60)}:{int(t % 60):02d} / {int(tot // 60)}:{int(round(tot) % 60):02d}",
                  17, fill=MUTED, anchor="ra")
        d.rectangle([X1, 46, W - 16, 48], fill=RULE)
        d.rectangle([X1, 46, X1 + (W - 32) * (i + 1) / n, 48], fill=MUTED)

        small = self.base(f["rgb"])
        # panel 1: RGB + VIO points
        p1 = Image.fromarray(small.astype(np.uint8))
        d1 = ImageDraw.Draw(p1)
        for y, x in zip(*f["pts"]):
            px, py = x * self.k, y * self.k
            d1.ellipse([px - 3, py - 3, px + 3, py + 3], fill=SURF, outline=INK, width=1)
        g = f["g"]
        mark = None
        if np.isfinite(g).any():
            r, c = np.unravel_index(np.nanargmin(g), g.shape)
            mark = (int(r), int(c))
        panels = [(X1, Y1, p1, None, f"Ảnh màu + {len(f['pts'][0])} điểm VIO (đầu vào)"),
                  (X2, Y1, self.grid_panel(small, g, f["invalid"], None, mark, "vật gần nhất"), None,
                   "Đáp án: độ sâu D435i đo"),
                  (X1, Y2, self.grid_panel(small, f["a_raw"], None, g, mark, "hệ đoán"), GREY, "Chỉ ảnh màu (chưa neo)"),
                  (X2, Y2, self.grid_panel(small, f["a_anc"], None, g, mark, "hệ đoán"), BLUE,
                   "Ảnh màu + điểm VIO (neo)" if f["anchored"] else "Ảnh màu + điểm VIO (khung này không neo được)")]
        for x, y, p, col, title in panels:
            tx = x
            if col:
                self.chip(d, x, y - 23, col)
                tx += 22
            self.text(d, (tx, y - 28), title, 19, True)
            im.paste(p, (x, y))
            d.rectangle([x - 1, y - 1, x + PW, y + PH], outline=RULE, width=1)
        self.side(d, acc)
        return im

    def side(self, d, acc):
        x, w = XR, W - 16 - XR
        y = 56
        self.text(d, (x, y), "Cách đọc", 19, True)
        y = self.wrap(d, x, y + 30, "Mỗi ô là một hướng nhìn trong lưới 12×16 mà mạng điều khiển đọc; màu là "
                                    "khoảng cách tới vật gần nhất theo hướng đó. Chỉ vẽ "
                                    f"{self.shape[1]}×{self.shape[0]} ô nằm trong khung hình D435i.", 16, w, fill=INK)
        # ramp bar
        y += 6
        bw = w - 8
        xs = np.linspace(0, 1, bw)
        dist = D_NEAR * (D_FAR / D_NEAR) ** xs
        bar = ramp(dist)[None].repeat(16, 0).astype(np.uint8)
        d._image.paste(Image.fromarray(bar), (x, y))
        d.rectangle([x, y, x + bw, y + 16], outline=RULE, width=1)
        for m in (0.5, 1, 2, 3, 4):
            tx = x + bw * np.log(m / D_NEAR) / np.log(D_FAR / D_NEAR)
            d.line([(tx, y + 16), (tx, y + 21)], fill=MUTED, width=1)
            lab = vn(m, 1) if m < 1 else f"{m:g}"
            self.text(d, (tx, y + 23), lab + (" m" if m == 4 else ""), 15, fill=MUTED,
                      anchor="ra" if m == 4 else ("la" if m == 0.5 else "ma"))
        y += 50
        rows = (("cross", "Đoán xa hơn thật: nguy hiểm"), ("tri", "Đoán gần hơn quá nửa: quá rụt rè"),
                ("hatch", "D435i không đo được"))
        for kind, lab in rows:
            cx, cy = x + 11, y + 11
            if kind == "cross":
                d.rectangle([x, y, x + 22, y + 22], fill=tuple(int(v) for v in ramp(1.5)))
                self.cross(d, cx, cy, 6)
            elif kind == "tri":
                d.rectangle([x, y, x + 22, y + 22], fill=tuple(int(v) for v in ramp(1.5)))
                self.tri(d, cx, cy, 7)
            else:
                d.rectangle([x, y, x + 22, y + 22], fill="#eceef2")
                for o in range(-22, 23, 7):
                    d.line([(x + max(0, o), y + max(0, -o)), (x + min(22, 22 + o), y + min(22, 22 - o))],
                           fill="#9aa3ad", width=1)
            self.text(d, (x + 32, y + 11), lab, 17, anchor="lm")
            y += 30
        y = self.wrap(d, x, y + 2, "Từ 4 m trở lên cùng màu; chỉ chấm ô có vật trong 4 m.", 15, w)

        y += 14
        d.line([(x, y), (x + w, y)], fill=RULE, width=1)
        y += 12
        self.text(d, (x, y), "Cộng dồn trên đoạn video", 19, True)
        y += 34
        for lab, key in (("Độ phủ an toàn: ô gần đoán không xa hơn thật", "cov"), ("Ô gần bị co quá nửa", "shrink")):
            self.text(d, (x, y), lab, 17)
            y += 27
            for name, col, arm in (("Chưa neo", GREY, "raw"), ("Neo VIO", BLUE, "anc")):
                v = acc[arm][key] / max(acc["near"], 1)
                self.text(d, (x, y + 8), name, 16, anchor="lm")
                bx, bl = x + 92, w - 92 - 64
                d.rounded_rectangle([bx, y, bx + bl, y + 16], 4, fill="#f1f3f6")
                if v > 0:
                    d.rounded_rectangle([bx, y, bx + max(10, bl * v), y + 16], 4, fill=col)
                self.text(d, (x + w, y + 8), f"{vn(100 * v)} %", 17, True, anchor="rm")
                y += 26
            y += 10
        y += 2
        d.line([(x, y), (x + w, y)], fill=RULE, width=1)
        y += 12
        for s in ("Hệ chỉ nhận ảnh màu và điểm VIO; D435i chỉ dùng để chấm.",
                  "VOID lấy giá trị điểm VIO từ chính D435i, nên đã cộng nhiễu giả định như trong báo cáo.",
                  "Chuỗi printers1 không dùng để chỉnh biên; kết quả của nó gần trung vị 35 chuỗi kiểm."):
            y = self.wrap(d, x, y, s, 15, w) + 4


def cmd_render(frames=None, video=True):
    seq, info = pick()
    names = clip(seq)
    fr = Frames(seq)
    missing = [n for n in names if n not in fr.maps]
    if missing:
        raise SystemExit(f"{len(missing)} frames not predicted yet: run predict first")
    names = names[:frames] if frames else names
    pa = Painter(fr)
    out_dir = FRAMES / seq
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    acc = dict(near=0, raw=dict(cov=0, shrink=0), anc=dict(cov=0, shrink=0))
    n_anchor, npts, t0 = 0, [], time.time()
    for i, n in enumerate(names):
        f = fr.get(n)
        g = f["g"]
        near = np.isfinite(g) & (g < NEAR_M)
        acc["near"] += int(near.sum())
        for arm, a in (("raw", f["a_raw"]), ("anc", f["a_anc"])):
            acc[arm]["cov"] += int((a[near] <= g[near]).sum())
            acc[arm]["shrink"] += int((a[near] < .5 * g[near]).sum())
        n_anchor += f["anchored"]
        npts.append(len(f["pts"][0]))
        pa.frame(f, info, i, len(names), acc).save(out_dir / f"{i:04d}.png", compress_level=1)
        if (i + 1) % 50 == 0 or i + 1 == len(names):
            print(f"{i + 1}/{len(names)} frames, {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)
    last = out_dir / f"{len(names) - 1:04d}.png"
    summary = dict(source="VOID void_1500 (Intel RealSense D435i), research use only; data and frames stay outside "
                          "the repository", sequence=seq, selection=info, stride=STRIDE, fps=FPS,
                   frames=len(names), first=names[0], last=names[-1], model=MODEL,
                   model_sha256=sr.SHA[MODEL], config=dict(method=METHOD, points=DENS, noise=LVL),
                   q_stored=fr.q_stored.tolist(), q_anchor=fr.q_anchor.tolist(),
                   anchored_frames=int(n_anchor), points_median=float(np.median(npts)),
                   near_cells=acc["near"],
                   coverage=dict(unanchored=acc["raw"]["cov"] / acc["near"], anchored=acc["anc"]["cov"] / acc["near"]),
                   over_shrink=dict(unanchored=acc["raw"]["shrink"] / acc["near"],
                                    anchored=acc["anc"]["shrink"] / acc["near"]),
                   note="pooled over near cells (D435i reference < 4 m) of all clip frames; the study's numbers "
                        "(results/void_anchor_b2.json) average per frame and sequence over 35 sequences")
    print(json.dumps({k: summary[k] for k in ("sequence", "frames", "anchored_frames", "points_median",
                                              "near_cells", "coverage", "over_shrink")}, indent=1))
    if not video:
        return
    Image.open(last).convert("RGB").save(ASSETS / f"{NAME}.jpg", quality=90)
    pattern = str(out_dir / "%04d.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", pattern, "-c:v", "libx264",
                    "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart",
                    str(ASSETS / f"{NAME}.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", pattern, "-c:v", "libvpx-vp9",
                    "-b:v", "0", "-crf", "34", "-row-mt", "1", "-threads", "4", "-pix_fmt", "yuv420p",
                    str(ASSETS / f"{NAME}.webm")], check=True)
    OUT_JSON.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"-> {ASSETS / NAME}.mp4/.webm/.jpg, {OUT_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pick", "names", "predict", "render"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    if a.cmd == "pick":
        print(json.dumps(pick(), indent=1))
    elif a.cmd == "names":
        cmd_names()
    elif a.cmd == "predict":
        cmd_predict(a.threads)
    else:
        cmd_render(a.frames, not a.no_video)
