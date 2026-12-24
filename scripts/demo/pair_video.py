"""Defense demo: two PX4 SITL flights of the same dev world, side by side, rebuilt from their logs.

Per flight: the camera view (scripts/r21/rgb_render.py at the logged position; attitude rebuilt from the measured
acceleration, as in capture_high.py), and the 12x16 grid the policy really received (policy_io.jsonl). Below: map and
side view with both paths. The view is therefore a reconstruction, and the video says so; the paths, the grids and the
outcomes are the logged ones.

World rule, fixed on 2026-12-22 before any R21 flight on PX4: among the worlds of the set where BASE collided and NEW
succeeded (4 m rule), the lowest world id. It illustrates the difference; it is not a typical or an average flight.

  python -m scripts.demo.pair_video --root $D/runs/r21/sitl_devI_A --base-root $D/runs/r19/devI --base rgb_ppo --new rgb_ppo \
      --set devI --names "Hệ hiện tại" "Hệ mới" --out $D/runs/r21/video/A [--world ID] [--still T]
CPU only (CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19). Output: OUT.mp4, OUT.webm, OUT.jpg.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from diffdodge.evaluate import swept_collision
from diffdodge.worlds import to_tensor
from scripts.r19.analyze_devI import label, load
from scripts.r21 import rgb_render as rr
from scripts.r21.fit_shade import load_shade

D = Path("/home/sup/data/diffdodge")
CAM = np.array([0.33, 0.0, 0.26])
W, H, FPS = 1280, 720, 15
INK, INK2, PANEL, BG = "#191919", "#555555", "#f4f5f7", "#ffffff"
COL = ("#8c8c8c", "#f47230")                    # base grey, new orange: same entities as the report figures
BAD, GOOD = "#c62828", "#1b7f4b"
FONT = "/usr/share/fonts/truetype/noto/NotoSans-{}.ttf"
END = {"success": ("TỚI ĐÍCH", GOOD), "collision": ("VA CHẠM", BAD), "timeout": ("HẾT GIỜ", BAD),
       "ceiling": ("VƯỢT TRẦN 4 m", BAD), "safety_abort": ("DỪNG AN TOÀN", BAD)}


def font(size, bold=False):
    return ImageFont.truetype(FONT.format("Bold" if bold else "Regular"), size)


def flight(root, row, world):
    """Everything of one run that the video needs, on the clock of the policy phase (t = 0 at the first policy output)."""
    A = Path(root) / row["run_dir"]
    T = [t for t in map(json.loads, open(A / "trace.jsonl")) if t.get("p_gt") is not None and t.get("v") is not None]
    P = [json.loads(l) for l in open(A / "policy_io.jsonl")]
    mode = [t["mode"] for t in T]
    i0 = mode.index("policy")
    t, p, v = (np.array([r[k] for r in T], float) for k in ("t_sim", "p_gt", "v"))
    keep = np.r_[True, np.diff(t) > 0]
    t, p, v = t[keep], p[keep], v[keep]
    t0 = T[i0]["t_sim"]
    end = t0 + (row["t_sim"] or 0)                  # t_sim of the result = duration of the scored flight
    end = min(max(end, t0 + 1), t[-1])
    if row["outcome"] == "collision":               # the scorer's own first contact, not the tumble after it
        k = np.flatnonzero(t >= t0); hit, first, _ = swept_collision(p[k], world)
        if hit:
            end = float(np.interp(first, np.arange(len(k)), t[k]))
    acc = np.zeros_like(v)
    for i in range(len(t)):
        k = (t > t[i] - .08) & (t < t[i] + .08)
        if k.sum() > 2 and np.ptp(t[k]) > .05:
            acc[i] = np.polyfit(t[k] - t[i], v[k], 1)[0]
    f = np.clip(acc, [-8, -8, -6], [8, 8, 6]) + [0, 0, 9.81]
    z = f / np.linalg.norm(f, axis=1, keepdims=True)
    y = np.cross(z, [1.0, 0, 0]); y /= np.linalg.norm(y, axis=1, keepdims=True)
    R = np.stack([np.cross(y, z), y, z], -1)        # columns forward, left, up; yaw 0 (DodgeSim.body_R)
    st = np.array([q["stamp"] for q in P])
    return dict(t=t - t0, p=p, v=v, R=R, end=end - t0, stamp=st - t0, grid=np.array([q["grid"] for q in P]).reshape(-1, 12, 16),
                label=label(root, row), world=world)


def at(F, x, name):
    return np.array([np.interp(x, F["t"], F[name][:, k]) for k in range(F[name].shape[1])])


def views(F, times, shade):
    """Camera pictures of one flight at the video times, frozen after its end."""
    w = to_tensor([F["world"]]); m = rr.mats([F["world"]]); out, last = [], None
    for x in times:
        x = min(x, F["end"])
        if last is not None and last[0] == x:
            out.append(last[1]); continue
        i = int(np.clip(np.searchsorted(F["t"], x), 0, len(F["t"]) - 1)); R = F["R"][i]
        o = at(F, x, "p") + R @ CAM
        rgb, _ = rr.render(torch.tensor(o[None], dtype=torch.float32), torch.tensor(R[None], dtype=torch.float32), w, m, shade)
        last = (x, rgb[0].numpy()); out.append(last[1])
    return out


def grid_picture(g, size):
    """Policy grid as a picture: near = dark orange, far = white (one hue, light to dark)."""
    d = 3 / (g + 0.6)                               # diffdodge.depth_proc: 3/d - 0.6
    k = np.clip((6 - d) / 5.5, 0, 1)[..., None]     # 6 m and beyond white, 0.5 m darkest
    lo, hi = np.array([255, 255, 255.0]), np.array([152, 52, 4.0])
    return Image.fromarray((lo + (hi - lo) * k ** 0.8).astype(np.uint8)).resize(size, Image.NEAREST)


def draw_world(dr, world, X, Y, Z, top):
    """Map (x, y) and side view (x, z) of the obstacles; X, Y, Z map metres to pixels; obstacles below the paths."""
    for o in sorted(world["obstacles"], key=lambda o: top(o)):
        c, tp = (o["c"] if "c" in o else [*o["xy"], 0]), top(o)
        shade = int(214 - 70 * min(tp, 4) / 4)      # taller = darker
        fill = (shade, shade, shade + 6 if shade < 249 else 255)
        if o["type"] == "box":
            sx, sy, sz = o["size"]; a = o.get("yaw", 0.0); ca, sa = math.cos(a), math.sin(a)
            q = [(c[0] + ca * u * sx / 2 - sa * w * sy / 2, c[1] + sa * u * sx / 2 + ca * w * sy / 2) for u, w in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            dr.polygon([(X(u), Y(w)) for u, w in q], fill=fill, outline="#9aa0a8")
            hx = abs(ca) * sx / 2 + abs(sa) * sy / 2; dr.rectangle((X(c[0] - hx), Z(c[2] + sz / 2), X(c[0] + hx), Z(max(c[2] - sz / 2, 0))), outline="#b9bec6", fill="#e9ebee")
        else:
            r = max(o["r"], 0.05)
            dr.ellipse((X(c[0] - r), Y(c[1] + r), X(c[0] + r), Y(c[1] - r)), fill=fill, outline="#9aa0a8")
            dr.rectangle((X(c[0] - r), Z(tp), X(c[0] + r), Z(0)), outline="#b9bec6", fill="#e9ebee")


def top_of(o):
    return o["c"][2] + o["size"][2] / 2 if o["type"] == "box" else o["h"]


def compose(F, V, names, world, wid, times, out, still=None):
    big, mid, small = font(22, True), font(17), font(14)
    x0, x1 = -0.5, 27.0
    s = (W - 80) / (x1 - x0); X = lambda x: 50 + (x - x0) * s
    Y = lambda y: 512 - y * 15.0; Z = lambda z: 700 - z * 24.0
    base = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(base)
    draw_world(dr, world, X, Y, Z, top_of)
    dr.text((8, 440), "nhìn\ntừ trên", font=font(12), fill=INK2); dr.text((8, 628), "nhìn\nngang", font=font(12), fill=INK2)
    gx, gy, gz = world["goal"]
    for u, v in ((X(gx), Y(gy)), (X(gx), Z(gz))):
        dr.ellipse((u - 9, v - 9, u + 9, v + 9), outline=GOOD, width=3)
    for z in (3, 4):
        dr.line((X(x0), Z(z), X(x1), Z(z)), fill="#c62828" if z == 4 else "#9aa0a8", width=1)
        dr.text((X(x1) - 34, Z(z) - 17), f"{z} m", font=font(12), fill="#c62828" if z == 4 else INK2)
    frames = []
    for n, x in enumerate(times):
        im = base.copy(); dr = ImageDraw.Draw(im)
        for j, f in enumerate(F):
            left = 24 + j * 628; xx = min(x, f["end"])
            dr.rectangle((left, 8, left + 604, 420), fill=PANEL)
            dr.rectangle((left, 8, left + 8, 40), fill=COL[j]); dr.text((left + 16, 9), names[j], font=big, fill=INK)
            im.paste(Image.fromarray(V[j][n]).resize((432, 324), Image.BILINEAR), (left + 10, 46))
            g = f["grid"][int(np.clip(np.searchsorted(f["stamp"], xx, side="right") - 1, 0, len(f["grid"]) - 1))]
            im.paste(grid_picture(g, (144, 108)), (left + 452, 46)); dr.rectangle((left + 452, 46, left + 596, 154), outline="#9aa0a8")
            dr.text((left + 452, 158), "khoảng cách drone\nđọc được (đậm = gần)", font=small, fill=INK2)
            p, v = at(f, xx, "p"), at(f, xx, "v")
            vn = lambda q: f"{q:.1f}".replace(".", ",")
            dr.text((left + 452, 220), f"tốc độ  {vn(np.linalg.norm(v))} m/s", font=mid, fill=INK)
            dr.text((left + 452, 246), f"độ cao  {vn(p[2])} m", font=mid, fill=INK)
            dr.text((left + 452, 272), f"thời gian {vn(max(xx, 0))} s", font=mid, fill=INK)
            if x >= f["end"]:
                txt, c = END.get(f["label"], (f["label"], BAD)); w = dr.textlength(txt, font=big)
                dr.rectangle((left + 226 - w / 2 - 12, 190, left + 226 + w / 2 + 12, 226), fill=c); dr.text((left + 226 - w / 2, 192), txt, font=big, fill="#ffffff")
            k = (f["t"] >= 0) & (f["t"] <= xx); q = f["p"][k]
            if len(q) > 1:
                dr.line([(X(a[0]), Y(a[1])) for a in q], fill=COL[j], width=4, joint="curve"); dr.line([(X(a[0]), Z(a[2])) for a in q], fill=COL[j], width=4, joint="curve")
            for yy in (Y(p[1]), Z(p[2])):
                e = x >= f["end"] and f["label"] != "success"; c = BAD if e else COL[j]
                dr.ellipse((X(p[0]) - 7, yy - 7, X(p[0]) + 7, yy + 7), fill=c, outline="#ffffff", width=2)
        dr.text((34, 384), f"World {wid.removeprefix('dev_')}. Đường bay, lưới khoảng cách và kết cục lấy từ log PX4 SITL; ảnh camera dựng lại từ vị trí đã ghi.", font=small, fill=INK2)
        frames.append(im)
    if still is not None:
        frames[int(np.argmin(np.abs(np.array(times) - still)))].save(f"{out}.jpg", quality=90)
    return frames


def pick(new_root, new, base_root, base):
    N, B = load(new_root)[new], load(base_root)[base]
    W_ = sorted(w for w in set(N) & set(B) if label(base_root, B[w]) == "collision" and label(new_root, N[w]) == "success")
    if not W_:
        raise SystemExit("no world where the base system collided and the new one succeeded")
    return W_[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--base-root", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--set", default="devI"); ap.add_argument("--world"); ap.add_argument("--names", nargs=2, default=("Hệ hiện tại", "Hệ mới"))
    ap.add_argument("--out", required=True); ap.add_argument("--still", type=float); ap.add_argument("--still-only", action="store_true")
    a = ap.parse_args(); torch.set_grad_enabled(False)
    wid = a.world or pick(a.root, a.new, a.base_root, a.base)
    world = json.loads((D / f"worlds_{a.set}/dev/{wid}.json").read_text())
    F = [flight(r, load(r)[s][wid], world) for r, s in ((a.base_root, a.base), (a.root, a.new))]
    end = max(f["end"] for f in F); still = a.still if a.still is not None else min(f["end"] for f in F)
    times = [still] if a.still_only else np.arange(0, end + 2.0, 1 / FPS).tolist()
    print(wid, [(f["label"], round(f["end"], 2)) for f in F], len(times), "frames", flush=True)
    shade = load_shade("cpu")
    frames = compose(F, [views(f, times, shade) for f in F], a.names, world, wid, times, a.out, still)
    if a.still_only:
        return
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(frames):
            im.save(f"{tmp}/{i:05d}.png", compress_level=1)
        src = ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/%05d.png"]
        subprocess.run(src + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium", "-threads", "3", "-movflags", "+faststart", f"{a.out}.mp4"], check=True)
        subprocess.run(src + ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "34", "-b:v", "0", "-threads", "3", "-cpu-used", "4", f"{a.out}.webm"], check=True)


if __name__ == "__main__":
    main()
