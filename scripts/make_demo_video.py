"""Side-by-side replay video of SITL flights on one world, from logged traces (no GPU, no Gazebo GUI needed).

python scripts/make_demo_video.py WORLD.json OUT.mp4 LABEL=RUN_DIR [LABEL=RUN_DIR ...]
RUN_DIR holds attempt_*/trace.jsonl and ../../results/<run_id>.json (outcome).
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, patches
import numpy as np

FPS, SPEED = 25, 1.0
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def load_run(run_dir):
    trace = sorted(Path(run_dir).glob("attempt_*/trace.jsonl"))[-1]
    rows = [json.loads(line) for line in trace.open() if '"mode": "policy"' in line]
    t = np.array([r["t_sim"] for r in rows]); t -= t[0]
    p = np.array([r["p_gt"] for r in rows])
    result = Path(run_dir).parents[1] / "results" / f"{Path(run_dir).name}.json"
    outcome = json.loads(result.read_text())["outcome"] if result.is_file() else "?"
    if outcome == "success" and p[:, 2].max() > 4.0:
        outcome = "above 4 m ceiling"
    return t, p, outcome


def draw_world(ax, world):
    for o in world["obstacles"]:
        top = o.get("h", 0) if o["type"] == "cyl" else o["c"][2] + o.get("size", [0, 0, 2 * o.get("r", 0)])[2] / 2
        shade = plt.cm.Greys(0.35 + 0.15 * min(top, 4.0))
        if o["type"] == "cyl":
            ax.add_patch(patches.Circle(o["xy"], o["r"], color=shade))
        elif o["type"] == "box":
            sx, sy = o["size"][:2]
            rect = patches.Rectangle((-sx / 2, -sy / 2), sx, sy, color=shade)
            rect.set_transform(matplotlib.transforms.Affine2D().rotate(o["yaw"]).translate(*o["c"][:2]) + ax.transData)
            ax.add_patch(rect)
        else:
            ax.add_patch(patches.Circle(o["c"][:2], o["r"], color=shade))
    ax.plot(*world["start"][:2], "k^", ms=8)
    ax.add_patch(patches.Circle(world["goal"][:2], 1.0, fill=False, ls="--", color="k"))


def main():
    world = json.loads(Path(sys.argv[1]).read_text())
    runs = [(arg.split("=", 1)[0], *load_run(arg.split("=", 1)[1])) for arg in sys.argv[3:]]
    fig, (top, side) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw=dict(height_ratios=[2.2, 1]))
    draw_world(top, world)
    top.set(xlim=(0, 28), ylim=(-6, 6), aspect="equal", title=f"{world['world_id']} — top view (darker obstacles are taller)")
    side.axhline(4.0, color="r", lw=1); side.text(0.2, 4.05, "4 m ceiling", color="r", fontsize=8)
    side.axhspan(0.8, 2.5, color="g", alpha=0.08); side.text(0.2, 2.55, "altitude band 0.8–2.5 m", color="g", fontsize=8)
    side.set(xlim=(0, 28), ylim=(0, 6), xlabel="x (m)", ylabel="z (m)")
    lines = []
    for i, (label, t, p, outcome) in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        lines.append((top.plot([], [], color=c, lw=2, label=label)[0], top.plot([], [], "o", color=c)[0],
                      side.plot([], [], color=c, lw=2)[0], t, p,
                      top.text(*p[-1, :2] + [0.3, 0.3 + 0.45 * i], "", color=c, fontsize=9, weight="bold"), outcome))
    top.legend(loc="lower right", fontsize=8)
    clock = top.text(0.5, 5.2, "", fontsize=10)
    t_end = max(r[1][-1] for r in runs)
    frames = int(math.ceil(t_end / SPEED * FPS)) + FPS

    def update(k):
        now = k * SPEED / FPS
        clock.set_text(f"t = {now:4.1f} s")
        for trail, dot, zline, t, p, note, outcome in lines:
            note.set_text(outcome if now >= t[-1] else "")
            n = max(1, np.searchsorted(t, now))
            trail.set_data(p[:n, 0], p[:n, 1]); dot.set_data(p[n - 1:n, 0], p[n - 1:n, 1])
            zline.set_data(p[:n, 0], p[:n, 2])
        return []

    fig.tight_layout()
    animation.FuncAnimation(fig, update, frames=frames).save(sys.argv[2], writer=animation.FFMpegWriter(fps=FPS, bitrate=2400))
    print("wrote", sys.argv[2], frames, "frames")


if __name__ == "__main__":
    main()
