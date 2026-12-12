#!/usr/bin/env python3
"""Vẽ F0–F6 từ log và kết quả DiffDodge đã lưu, chạy trên CPU."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import EngFormatter, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from diffdodge.evaluate import DEPTH_LADDER, _system, iter_table_inputs, swept_collision, wilson


D1_RUNS = ("probe_s99", "probe2_s98", "probe3_s97", "v1_guide", "v2_noguide", "sA", "sB")
SYSTEM_LABELS = {
    "b1": "B1", "oracle": "Oracle",
    "bptt_clean": "BPTT sạch", "bptt_gauss": "BPTT Gauss", "bptt_bridge": "BPTT cầu nối",
    "rgb_clean": "RGB-clean", "rgb_gauss": "RGB-Gauss", "rgb_bridge": "RGB-cầu nối",
}
DATASET_LABELS = {"ibims1": "iBims-1", "nyuv2": "NYUv2"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A training process can still be writing the final record.
                    if line.endswith("\n"):
                        raise


def empty(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, "chưa chấm", transform=ax.transAxes, ha="center", va="center", color="0.4")


def rate_axis(ax):
    ax.set_ylim(-0.035, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2, zorder=0)


def d1_config(path):
    meta = read_json(path) if path.is_file() else {}
    loss = meta.get("loss_cfg", {})
    config = []
    for key, label in (("coef_v", "wᵥ"), ("barrier_range", "barrier"), ("vpt_cap", "vpt_cap")):
        if key in loss:
            config.append(f"{label}={loss[key]:g}")
    if "guide" in meta:
        config.append(f"guide={meta['guide']}")
    if "seed" in meta:
        config.append(f"seed={meta['seed']}")
    return ", ".join(config) or "thiếu metadata cấu hình"


def plot_d1(data):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set(title="F0 · Thử cấu hình loss D1", xlabel="Update", ylabel="Tỉ lệ thành công trên dev")
    rate_axis(ax)
    for name in D1_RUNS:
        run = data / "runs" / "d1" / name
        points = [(r["u"], r["dev_rate"]) for r in read_jsonl(run / "log.jsonl") if "dev_rate" in r]
        if points:
            ax.plot(*zip(*points), ".-", lw=1.2, ms=3, label=f"{name} · {d1_config(run / 'policy.json')}")
    if ax.lines:
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    else:
        empty(ax)
    return fig


def plot_ladder(results):
    counts = defaultdict(Counter)
    for row in results:
        env, system = row["environment"], _system(row)
        if system not in DEPTH_LADDER.get(env, ()) or row["outcome"] == "infra_error":
            continue
        seed = row["train_seed"] if env == "sim" and system != "b1" else None
        counts[row["split"], row.get("cohort", ""), env, system, seed][row["outcome"]] += 1
    groups = sorted({key[:2] for key in counts}) or [(None, "")]
    fig, axes = plt.subplots(len(groups), 2, squeeze=False, figsize=(11, 3.25 * len(groups)),
                             layout="constrained")
    fig.suptitle("F1 · Thang nguồn độ sâu — Wilson 95%")
    for (split, cohort), panels in zip(groups, axes):
        for (env, ladder), ax in zip(DEPTH_LADDER.items(), panels):
            title = " · ".join(filter(None, (env.upper(), split, cohort)))
            ax.set(title=title,
                   ylabel="Tỉ lệ thành công")
            rate_axis(ax)
            ax.set_ylim(-0.13, 1.06)
            ax.set_xticks(range(len(ladder)), [SYSTEM_LABELS[s] for s in ladder], fontsize=9)
            ax.set_xlim(-0.5, len(ladder) - 0.5)
            group = split, cohort, env
            seeds = sorted({key[-1] for key in counts if key[:3] == group and key[-1] is not None})
            offsets = np.linspace(-0.28, 0.28, len(seeds)) if len(seeds) > 1 else np.zeros(len(seeds))
            for x, system in enumerate(ladder):
                for seed, offset in [(None, 0), *zip(seeds, offsets)]:
                    outcomes = counts.get((*group, system, seed))
                    if not outcomes:
                        continue
                    k, n = outcomes["success"], sum(outcomes.values())
                    lo, hi = wilson(k, n)
                    p = k / n
                    color = "C0" if seed is None else f"C{seeds.index(seed) % 10}"
                    ax.errorbar(x + offset, p, yerr=[[max(0, p - lo)], [max(0, hi - p)]],
                                fmt="o", capsize=3, color=color)
                    ax.text(x + offset, -0.055, f"{k}/{n}", color=color, ha="center", va="top", fontsize=7)
            if not ax.has_data():
                empty(ax)
            elif seeds:
                for i, seed in enumerate(seeds):
                    ax.plot([], [], "o", color=f"C{i % 10}", label=f"Seed {seed}")
                ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=len(seeds), fontsize=8)
    return fig


def plot_failure_frame():
    fig, axes = plt.subplots(3, 3, figsize=(10, 5.2), layout="constrained")
    fig.suptitle("F2 · E3 × E7 — RGB-clean và RGB-cầu nối")
    for ax, title in zip(axes[0], ("Sai số độ sâu gần của DA2", "Độ lệch lệnh Δa", "Vị trí va chạm")):
        ax.set_title(title)
    for panels, group in zip(axes, ("Trụ mảnh", "Mặt đơn sắc", "Biên che khuất")):
        panels[0].set_ylabel(group)
        for ax in panels:
            empty(ax)
    return fig


def plot_training(data):
    fig, (wall, transitions) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("F3 · Đường học BPTT và PPO")
    wall.set(title="BPTT và PPO", xlabel="Wall-time (phút)", ylabel="Tỉ lệ thành công trên dev")
    transitions.set(title="PPO", xlabel="Transitions")
    transitions.xaxis.set_major_formatter(EngFormatter())
    for path in sorted((data / "ckpt").glob("*/log.jsonl")):
        points = [r for r in read_jsonl(path) if "dev_rate" in r and "t" in r]
        if not points:
            continue
        ppo = [r for r in points if "transitions" in r]
        method = "PPO" if ppo else "BPTT"
        line, = wall.plot([r["t"] / 60 for r in points], [r["dev_rate"] for r in points],
                          "o--" if ppo else "o-", lw=1.2, ms=3, label=f"{method} · {path.parent.name}")
        if ppo:
            transitions.plot([r["transitions"] for r in ppo], [r["dev_rate"] for r in ppo],
                             "o--", lw=1.2, ms=3, color=line.get_color(), label=path.parent.name)
    for ax in (wall, transitions):
        rate_axis(ax)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            empty(ax)
    return fig


def sitl_runs(records):
    """Yield only scored SITL attempts, with run_dir relative to their batch."""
    for path, row in records:
        if (row["environment"] != "sitl" or row["outcome"] == "infra_error"
                or not row.get("run_dir")):
            continue
        batch = next(parent.parent for parent in path.parents if parent.name == "results")
        yield batch, row, batch / row["run_dir"]


def latency_samples(run):
    summary_path = run / "node_summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    values = summary.get("latency_ms")
    if values is None:
        values = [r.get("latency_ms") for r in read_jsonl(run / "trace.jsonl")]
    return [v for v in values if type(v) in (int, float) and math.isfinite(v) and v >= 0]


def plot_latency(runs):
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.set(title="F4 · Từ nhận ảnh đến setpoint mới", xlabel="Độ trễ (ms)", ylabel="Xác suất tích lũy")
    rate_axis(ax)
    by_system = defaultdict(list)
    for _, row, run in runs:
        values = latency_samples(run)
        if values:
            by_system[row["split"], _system(row)].extend(values)
    splits = {key[0] for key in by_system}
    for (split, system), values in sorted(by_system.items()):
        samples = np.sort(values)
        label = SYSTEM_LABELS.get(system, system)
        if len(splits) > 1:
            label += f" · {split}"
        ax.step(np.r_[0, samples], np.arange(len(samples) + 1) / len(samples), where="post",
                label=f"{label} (n={len(samples):,})")
    if by_system:
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(left=0)
    else:
        empty(ax)
    return fig


def flight_path(run, duration):
    trace = list(read_jsonl(run / "trace.jsonl"))
    if not trace:
        return None
    times = np.asarray([r["t_sim"] for r in trace], dtype=float)
    poses = np.asarray([r["p_gt"] for r in trace], dtype=float)
    if (poses.shape != (len(times), 3) or not np.isfinite(poses).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError(f"{run}: cần t_sim tăng dần và p_gt[3] hữu hạn")
    path = run / "node_summary.json"
    t0 = read_json(path).get("t0_sim") if path.is_file() else None
    if t0 is None:
        t0 = next((r["t_sim"] for r in trace if r.get("mode") == "policy"), None)
    if t0 is None or t0 > times[-1]:
        return None
    end = min(t0 + duration, times[-1])
    window = np.unique(np.r_[t0, times[(times > t0) & (times < end)], end])
    return np.column_stack([np.interp(window, times, axis) for axis in poses.T])


def world_outline(ax, world):
    for ob in world["obstacles"]:
        if ob["type"] == "box":
            center, size = np.array(ob["c"][:2]), np.array(ob["size"][:2])
            patch = Rectangle(center - size / 2, *size, angle=math.degrees(ob["yaw"]),
                              rotation_point="center", facecolor="0.84", edgecolor="0.55")
        else:
            xy = ob["xy"] if ob["type"] == "cyl" else ob["c"][:2]
            patch = Circle(xy, ob["r"], facecolor="0.84", edgecolor="0.55")
        ax.add_patch(patch)
    ax.scatter(*world["start"][:2], c="black", s=26, marker="o", label="Start", zorder=4)
    ax.scatter(*world["goal"][:2], c="black", s=35, marker="*", label="Goal", zorder=4)
    if bounds := world.get("bounds"):
        ax.set(xlim=bounds[:2], ylim=bounds[2:4])
    ax.set_aspect("equal")


def plot_trajectories(data, runs, world_id):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.set(title="F5 · Quỹ đạo nhìn từ trên xuống", xlabel="Đông (m)", ylabel="Bắc (m)")
    worlds = defaultdict(list)
    for batch, row, run in runs:
        if world_id is None or row["world_id"] == world_id:
            if row.get("cohort") == "pha test" and batch.parent.name == "sitl":
                batch = batch.parent
            worlds[batch, row["split"], row["world_id"]].append((row, run))
    system_counts = {key: len({_system(row) for row, _ in rows}) for key, rows in worlds.items()}
    best = []
    for key in sorted(worlds, key=lambda key: (-system_counts[key], key)):
        if system_counts[key] <= len(best):
            break
        _, split, wid = key
        path = data / "worlds" / split / f"{wid}.json"
        if not path.is_file():
            continue
        curves = {}
        for row, run in worlds[key]:
            xyz = flight_path(run, row["t_sim"])
            if xyz is not None:
                curves.setdefault(_system(row), (row, xyz))
        if len(curves) > len(best):
            best, world = curves, read_json(path)
            world_id = wid
    if not best:
        empty(ax)
        return fig
    ax.set_title(f"F5 · Quỹ đạo trên {world_id}")
    world_outline(ax, world)
    for system, (row, xyz) in sorted(best.items()):
        line, = ax.plot(*xyz[:, :2].T, ".-", lw=1.5, ms=2, label=SYSTEM_LABELS.get(system, system))
        if row["outcome"] == "collision":
            hit, index, _ = swept_collision(xyz, world)
            if hit:
                xy = [np.interp(index, np.arange(len(xyz)), axis) for axis in xyz[:, :2].T]
                ax.plot(*xy, "x", color=line.get_color(), ms=9, mew=2)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return fig


def gazebo_histogram(labels_path):
    import torch
    from diffdodge.depth_error import HIST_EDGES, residual_labels

    with np.load(labels_path, allow_pickle=False) as labels:
        gt, da2 = (torch.from_numpy(labels[key]) for key in ("gt_m", "da2_m"))
        residual, _, valid = residual_labels(gt, da2)
        hist = np.histogram(residual[valid].numpy(), HIST_EDGES)[0]
        locks = {key: str(labels[key].item()) for key in ("da2_sha", "manifest_sha") if key in labels}
    return HIST_EDGES, hist, locks


def plot_residuals(data, artifacts):
    fig, (ax, coverage) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained",
                                       gridspec_kw={"width_ratios": [3, 2]})
    fig.suptitle("F6 · Residual Gazebo và ảnh thật")
    ax.set(xlabel="log(độ sâu DA2 / độ sâu chuẩn)", ylabel="Mật độ xác suất")
    coverage.set(title="Độ phủ của mô hình cầu nối", xlabel="Tỉ lệ ô có |r − μ| ≤ kσ")
    coverage.xaxis.set_major_formatter(PercentFormatter(1))
    coverage.set_xlim(0, 1)
    reference, histograms = None, []
    labels_path = data / "err" / "labels_dev.npz"
    if labels_path.is_file():
        edges, counts, locks = gazebo_histogram(labels_path)
        err_path = labels_path.with_name("err.json")
        err = read_json(err_path) if err_path.is_file() else {}
        if not locks or any(not value or err.get(key) != value for key, value in locks.items()):
            err = {}
        reference = ("Gazebo dev", edges, counts, err)
    for path, row in sorted(artifacts.items()):
        if row.get("environment") != "ext" or not row.get("residual_histogram"):
            continue
        hist = row["residual_histogram"]
        dataset = row.get("dataset", path.stem)
        label = DATASET_LABELS.get(dataset, dataset)
        if model := row.get("model_fn"):
            label += f" · {model.rsplit(':', 1)[-1]}"
        if row.get("limit") is not None:
            label += f" · smoke ({row['images']} ảnh)"
        if reference is None and "gazebo" in hist:
            reference = (f"Gazebo ({label})", hist["edges"], hist["gazebo"], {})
        histograms.append((label, hist["edges"], hist["ext"], row.get("error_model") or {}))
    if reference is not None:
        histograms.insert(0, reference)

    y_ticks, y_labels = [], []
    for i, (label, edges, counts, metrics) in enumerate(histograms):
        counts = np.asarray(counts)
        color = f"C{i % 10}"
        if counts.sum() > 0:
            ax.stairs(counts / (counts.sum() * np.diff(edges)), edges, color=color, label=label)
        for sigma, marker, shift in ((1, "o", 0.14), (2, "s", -0.14)):
            if (value := metrics.get(f"coverage_{sigma}sigma")) is not None:
                coverage.plot(value, -i + shift, marker, color=color, ms=5, clip_on=False)
        y_ticks.append(-i)
        y_labels.append(label)
    if ax.has_data():
        ax.legend(fontsize=8)
    else:
        empty(ax)
    if coverage.has_data():
        coverage.set_yticks(y_ticks, y_labels, fontsize=8)
        coverage.set_ylim(-len(y_ticks) + 0.5, 0.55)
        coverage.grid(axis="x", alpha=0.2)
        coverage.plot([], [], "ko", ms=5, label="1σ")
        coverage.plot([], [], "ks", ms=5, label="2σ")
        coverage.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
        for y, (_, _, _, metrics) in zip(y_ticks, histograms):
            if all(metrics.get(f"coverage_{sigma}sigma") is None for sigma in (1, 2)):
                coverage.text(0.5, y, "chưa chấm", ha="center", va="center", fontsize=8, color="0.4")
    else:
        empty(coverage)
    return fig


def make_figures(data, out, world_id=None):
    records, artifacts = [], {}
    for path, row in iter_table_inputs(data / "runs"):
        if row.get("schema") == "dd-result-v1":
            if not row.get("dry_run"):
                records.append((path, row))
        else:
            artifacts[path] = row
    for directory in (data / "runs" / "ext_eval", data / "ext_eval"):
        for path in directory.glob("*.json"):
            artifacts[path] = read_json(path)

    results = [row for _, row in records]
    runs = list(sitl_runs(records))
    out.mkdir(parents=True, exist_ok=True)
    figures = (
        (plot_d1, (data,)),
        (plot_ladder, (results,)),
        (plot_failure_frame, ()),
        (plot_training, (data,)),
        (plot_latency, (runs,)),
        (plot_trajectories, (data, runs, world_id)),
        (plot_residuals, (data, artifacts)),
    )
    for i, (plot, args) in enumerate(figures):
        fig = plot(*args)
        try:
            fig.savefig(out / f"F{i}.png", dpi=200)
            fig.savefig(out / f"F{i}.svg")
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.environ.get("DATA", "/home/sup/data/diffdodge"))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fig")
    parser.add_argument("--world-id", help="World cần vẽ trong F5")
    args = parser.parse_args()
    try:
        make_figures(args.data, args.out, args.world_id)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
