"""R15 §2.1–2.4: offline D435 scoring, never an input to RGB replay.

Run from repo root: python -m scripts.real.score_real DATA_ROOT/pairs.jsonl --out report.json
See PROTOCOL_real_v1 §7. --audit-only reads metadata and references only.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from diffdodge.da2 import infer
from scripts.real import geom, replay_rgb
from scripts.v7.conformal_depth import BINS, apply, fit

DATA = Path("/home/sup/data/diffdodge")
DA2 = DATA / "da2"
Q_SIM = DA2 / "conformal_ft_v3b_a02.json"
MODELS = ("ft_v3b", "small", "ft_mix")
ALPHA = .05
POSES = {"d08": .8, "d15": 1.5, "d25": 2.5}
DISTANCES = tuple(POSES.values())
PROTOCOL = Path(__file__).resolve().parents[2] / "docs/PROTOCOL_real_v1.md"
SHA = {
    "ft_v3b": "bc169d4c180b6573c614be0b7a7de34841b02604d665c88ad7a5a82162232291",
    "ft_mix": "972909ecaedff88eb0d404bce3c85438dd185d59a644430c6769e29ad1fbe7d5",
    "small": "e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3",
    "q": "121f91edc69eed668d4e02dd3051da8428ff7c4a492ec9413e35bededa65f774",
    "policy": "cf7e8f01308a3ada13ee7162977df0d52b6aedfa1be91e251c4fdf6cf6834c3f",
}
MODES = ("min", "p5")


@dataclass
class Pair:
    scene: str
    split: str
    distance_m: float
    rgb: Path
    depth: Path
    dt_ns: int
    K: list
    size: tuple
    rgb_sha: str
    depth_sha: str


@dataclass
class Reference:
    pair: Pair
    g: np.ndarray  # NaN outside coverage or below the valid-pixel threshold


def verify(path, digest):
    if infer.file_sha256(path) != digest:
        raise ValueError(f"SHA mismatch for {path}")


def plane_passed(plane, distance):
    """Compare inclusive endpoints directly to avoid subtraction error at 5%."""
    median = plane.get("median_m")
    return (plane.get("passed") is True and plane.get("n_frames", 0) >= 10
            and plane.get("target_m") == distance and median is not None
            and .95 * distance <= median <= 1.05 * distance)


def read_pairs(index, *, require_complete=False):
    """Verify schedule, metadata and original stamps, including partial capture audits.

    The scoring CLI also requires both plane checks and a complete layout roster.
    """
    root = index.parent
    exported = {}
    for line in index.read_text().splitlines():
        row = json.loads(line)
        if row["rgb"] in exported:
            raise ValueError("Repeated index entry")
        exported[row["rgb"]] = row
    manifest = json.loads((root / "manifest.json").read_text())
    verify(PROTOCOL, manifest["protocol_sha256"])
    if (manifest["schema"] != "dd-real-d435-v1" or manifest["depth_scale_m"] != .001
            or manifest["valid_depth_range_m"] != [.4, 6.] or manifest["max_pair_dt_ms"] != 15):
        raise ValueError("Manifest constants differ from protocol")
    if require_complete:
        for distance in (1, 2):
            plane = manifest["plane_calibration"].get(f"d{distance}m", {})
            if not plane_passed(plane, distance):
                raise ValueError(f"Missing or failed {distance} m plane check")
    rows = []
    seen = set()
    for i in range(1, 21):
        scene = f"L{i:02d}"
        split = "real_cal" if (i - 1) % 5 < 2 else "real_test"
        group = ("box", "pole", "gap", "lowtex")[(i - 1) // 5]
        layout = manifest["layouts"][scene]
        if (layout["split"], layout["group"]) != (split, group):
            raise ValueError(f"Unexpected manifest split/group for {scene}")
        for pose, distance in POSES.items():
            expected = layout["poses"][pose]
            rgb_dir = root / "rgb" / scene / pose
            depth_dir = root / "depth" / scene / pose
            if expected["distance_m"] != distance:
                raise ValueError(f"Unexpected distance for {scene}/{pose}")
            if not rgb_dir.exists():
                if expected["n_pairs"]:
                    raise ValueError(f"Missing recorded pose: {rgb_dir}")
                continue
            info = json.loads((rgb_dir / "camera_info.json").read_text())
            size = tuple(info["size"])
            if size[0] * 3 != size[1] * 4 or tuple(info["crop"][2:]) != size:
                raise ValueError(f"Expected matching 4:3 crop in {rgb_dir}")
            files = sorted(rgb_dir.glob("frame_*.meta.json"))
            if len(files) > 10 or expected["n_pairs"] != len(files):
                raise ValueError(f"Unexpected pair count for {rgb_dir}: found {len(files)}, "
                                 f"manifest {expected['n_pairs']}, maximum 10")
            for path in files:
                rgb = json.loads(path.read_text())
                idx = rgb["pair_id"]
                stem = depth_dir / f"depth_{idx:04d}"
                ref = json.loads(stem.with_suffix(".meta.json").read_text())
                if (path.name != f"frame_{idx:04d}.meta.json"
                        or (rgb["split"], rgb["group"], rgb["distance_m"]) != (split, group, distance)
                        or any((m["layout_id"], m["pose_id"], m["pair_id"]) != (scene, pose, idx)
                               for m in (rgb, ref)) or ref["rgb_stamp_ns"] != rgb["rgb_stamp_ns"]
                        or ref.get("split", split) != split
                        or ref["depth_scale_m"] != .001 or ref["encoding"] != "16UC1"):
                    raise ValueError(f"Protocol or pair mismatch: {path}")
                for key in ("rgb_stamp_ns", "depth_stamp_ns"):
                    if (key, ref[key]) in seen:
                        raise ValueError(f"Repeated frame: {path}")
                    seen.add((key, ref[key]))
                color = rgb_dir / f"frame_{idx:04d}.png"
                depth = stem.with_suffix(".npy")
                key = str(color.relative_to(root))
                expected_row = dict(scene=scene, split=split, distance_m=distance, rgb=key,
                                    depth=str(depth.relative_to(root)), depth_scale=.001, K=info["K"],
                                    rgb_ms=float(ref["rgb_stamp_ns"]) / 1e6,
                                    depth_ms=float(ref["depth_stamp_ns"]) / 1e6)
                if exported.pop(key, None) != expected_row:
                    raise ValueError(f"Index mismatch: {key}")
                rows.append(Pair(scene, split, distance, color, depth,
                                 abs(ref["rgb_stamp_ns"] - ref["depth_stamp_ns"]),
                                 info["K"], size, rgb["rgb_sha256"], ref["depth_sha256"]))
    if exported:
        raise ValueError("Unexpected index entries")
    if require_complete:
        missing = {f"L{i:02d}" for i in range(1, 21)}
        missing -= {p.scene for p in rows}
        if missing and not (missing == {"L02", "L07", "L12", "L17"}
                            and sorted(missing) == sorted(manifest.get("dropped_layouts", []))):
            raise ValueError(f"Undocumented missing layouts: {sorted(missing)}")
    return rows


def load_depth(p):
    verify(p.depth, p.depth_sha)
    d = np.load(p.depth, allow_pickle=False)
    if d.shape[::-1] != p.size or d.dtype != np.uint16:
        raise ValueError(f"Expected aligned Z16: {p.depth}")
    # Integer millimetres: avoid rounding 6000 * float32(.001) above 6 m.
    return d.astype(np.float32) / 1000


def screen(pairs, reader=load_depth):
    """Freeze both reference cohorts before any RGB prediction or model loading."""
    candidates = {mode: defaultdict(list) for mode in MODES}
    audits = {mode: {} for mode in MODES}
    for p in pairs:
        cov = geom.cell_coverage(p.K, p.size)
        covered = int(cov.sum())
        for audit in audits.values():
            s = audit.setdefault(p.scene, dict(split=p.split, total=0, timing_rejected=0,
                                 fov_cells_by_pose={}, covered=0, invalid=0, near_rejected=0, by_pose=Counter()))
            s["fov_cells_by_pose"][p.distance_m] = covered
            s["total"] += 1
        if p.dt_ns > 15_000_000:
            for audit in audits.values():
                audit[p.scene]["timing_rejected"] += 1
            continue
        d = reader(p)
        z, valid = geom.resample_to_sim(d, p.K, geom.d435_valid(d))
        for mode in MODES:
            depth, ok = geom.pool_grid(z, valid, mode)
            g = np.where(cov & ok, depth, np.nan)
            s = audits[mode][p.scene]
            s["covered"] += covered
            s["invalid"] += int((cov & ~ok).sum())
            if (g < 4).sum() < 4:
                s["near_rejected"] += 1
                continue
            s["by_pose"][p.distance_m] += 1
            candidates[mode][p.scene].append(Reference(p, g))

    cohorts = {}
    for mode, audit in audits.items():
        cohorts[mode] = []
        for scene, s in audit.items():
            s["invalid_fraction"] = s["invalid"] / s["covered"] if s["covered"] else None
            s["eligible"] = all(s["by_pose"][d] >= 8 for d in DISTANCES)
            kept = candidates[mode][scene] if s["eligible"] else []
            s["discard_fraction"] = 1 - len(kept) / s["total"]
            cohorts[mode].extend(kept)
    return cohorts, audits


def rgb_grid(model, rgb, K):
    """No reference input. Keep the raw grid for all post-hoc comparisons."""
    prediction = replay_rgb.predict_native_rgb(model, rgb, device="cpu")
    raw, _, _ = replay_rgb.rgb_prediction_to_grid(prediction, K)
    return raw


def load_da2(name):
    if os.getenv("DD_DA2_ARCH") == "base":
        raise ValueError("The protocol requires Small")
    os.environ.setdefault("HF_HOME", "/home/sup/data/hf")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    path = (DA2 / name / "best.pt" if name != "small" else
            hf_hub_download(infer.HF_ID, "model.safetensors", local_files_only=True))
    verify(path, SHA[name])
    model = infer.load_model(None if name == "small" else path, device="cpu")
    if model.config.backbone_config.hidden_size != 384:
        raise ValueError("Unexpected backbone")
    return model


def predict_all(cohorts):
    frames = {r.pair.rgb: r for refs in cohorts.values() for r in refs}
    predictions = {key: {} for key in frames}
    metadata = {}
    if not frames:
        return predictions, metadata
    for name in MODELS:
        model = load_da2(name)
        metadata[name] = dict(model_id=infer.HF_ID, file_sha256=SHA[name])
        for path, ref in frames.items():
            verify(path, ref.pair.rgb_sha)
            with Image.open(path) as image:
                if image.size != ref.pair.size:
                    raise ValueError(f"RGB/depth crop mismatch: {path}")
                rgb = np.array(image.convert("RGB"))
            predictions[path][name] = rgb_grid(model, rgb, ref.pair.K)
    return predictions, metadata


def sim_table():
    verify(Q_SIM, SHA["q"])
    q, _ = replay_rgb.load_q_table(Q_SIM, str(ALPHA))
    return q


def summarize(refs, values, mask):
    """Equal-weight valid cells -> frames -> poses -> setups, then cluster bootstrap."""
    poses = defaultdict(list)
    for ref, v, m in zip(refs, values, mask, strict=True):
        if m.any():
            poses[ref.pair.scene, ref.pair.distance_m].append(float(v[m].mean(dtype=float)))
    setups = defaultdict(list)
    for (scene, _), frames in poses.items():
        setups[scene].append(np.mean(frames))
    means = {scene: float(np.mean(setups[scene])) for scene in sorted(setups)}
    result = dict(n=int(mask.sum()), frames=sum(map(len, poses.values())), poses=len(poses),
                  setups=len(means), by_setup=means, estimate=None, ci95=None)
    if means:
        x = np.array(list(means.values()))
        boot = np.random.default_rng(15).choice(x, size=(10_000, len(x))).mean(axis=1)
        result.update(estimate=float(x.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())
    return result


def metrics(refs, d, g):
    near, close = g < 4, g < 2
    rel = np.abs(d - g) / g
    return {name: summarize(refs, values, mask) for name, values, mask in (
        ("coverage", d <= g, near), ("shrink", d < .5*g, near),
        ("absrel_0_2", rel, close), ("absrel_0_4", rel, near),
        ("miss", d >= 4, close), ("shrink_4_6", d < .5*g, (g >= 4) & (g <= 6)))}


def decision(scores, threshold):
    if not scores or scores["coverage"]["setups"] < 10:
        return "N/A"
    # Correct for roundoff in the nested means at inclusive thresholds.
    cov, shrink = (scores[k]["estimate"] for k in ("coverage", "shrink"))
    return "PASS" if cov >= threshold - 1e-15 and shrink <= .2 + 1e-15 else "FAIL"


def load_policy():
    path = DATA / "ckpt/v4c32_s0"
    verify(path / "best.pt", SHA["policy"])
    actor, info = replay_rgb.load_policy(path)
    return actor, info["policy_state_sha256"]


def axis_agreement(rgb_actions, gt_actions):
    result = {}
    for j, axis in enumerate("xyz"):
        mask = np.abs(gt_actions[:, j]) > 1.5
        matches = np.sign(gt_actions[mask, j]) == np.sign(rgb_actions[mask, j])
        result[axis] = dict(n=int(mask.sum()), matches=int(matches.sum()),
                            estimate=float(matches.mean()) if mask.any() else None)
    return result


@torch.inference_mode()
def offline_agreement(actor, d, g):
    """R-4 only. Make local copies with identical holes, never mutate replay inputs."""
    present = np.isfinite(g)
    commands = []
    for source in (d, g):
        filled = np.where(present, source, geom.FAR_FILL_M)
        commands.append([replay_rgb.infer_policy_commands(actor, grid) for grid in filled])
    out = {}
    for label in replay_rgb.FIXED_STATES:
        actions = np.array([[frame[label]["a_cmd"] for frame in branch] for branch in commands])
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite policy command")
        out[label] = axis_agreement(*actions)
    return out


def score(refs, predictions, q_sim, actor):
    """Each row uses the same D435 masks. Only real_cal can enter fit()."""
    cal = [r for r in refs if r.pair.split == "real_cal"]
    evaluation = [r for r in refs if r.pair.split == "real_test"]
    n_cal = len({r.pair.scene for r in cal})
    n_eval = len({r.pair.scene for r in evaluation})
    rows, tables = {}, {}
    report = dict(cal_setups=n_cal, test_setups=n_eval, q_real=tables, R3=rows,
                  R1="N/A", R2="N/A", R4=None)
    if not evaluation:
        return report
    g = np.stack([r.g for r in evaluation])
    for name in MODELS:
        def stack(group):
            grid = np.stack([predictions[r.pair.rgb][name] for r in group])
            if grid.shape != (len(group), *geom.GRID) or not np.isfinite(grid).all():
                raise ValueError("Predictions cannot exclude cells")
            return grid

        p = stack(evaluation)
        variants = {"raw": p}
        if cal:
            q = fit(stack(cal), np.stack([r.g for r in cal]), ALPHA)
            tables[name] = q.tolist()
            variants["q_real"] = apply(p, q)
        if name == "ft_v3b":
            variants.update(q_sim=apply(p, q_sim), delta=p - .1)
            if actor is not None:
                report["R4"] = offline_agreement(actor, variants["q_sim"], g)
        for variant, d in variants.items():
            rows[f"{name}/{variant}"] = metrics(evaluation, d, g)
    report["R1"] = decision(rows.get("ft_v3b/q_real"), .90)
    report["R2"] = decision(rows["ft_v3b/q_sim"], .85)
    return report


def sensitivity(primary, secondary):
    return {key: ("N/A" if "N/A" in (primary[key], secondary[key]) else
                  "sensitive" if primary[key] != secondary[key] else "stable")
            for key in ("R1", "R2")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    cohorts, audits = screen(read_pairs(args.index, require_complete=not args.audit_only))
    report = dict(protocol_sha256=infer.file_sha256(PROTOCOL),
                  manifest_sha256=infer.file_sha256(args.index.parent / "manifest.json"),
                  index_sha256=infer.file_sha256(args.index), audit=audits,
                  grid_cells=int(np.prod(geom.GRID)),
                  sampling="One nearest pixel per sim ray. Thin features between rays may be missed.",
                  missing_value="null estimate means N/A; n is the denominator")
    if not args.audit_only:
        q = sim_table()
        actor, policy_sha = load_policy()
        predictions, models = predict_all(cohorts)
        report.update(models=models, policy_state_sha256=policy_sha, q_sim_sha256=infer.file_sha256(Q_SIM),
                      bins=BINS.tolist(), alpha=ALPHA, q_sim=q.tolist(),
                      sim_comparison="Descriptive only. Pooled sim cells have different weights.")
        for mode in MODES:
            report[mode] = score(cohorts[mode], predictions, q, actor)
        report["sensitivity"] = sensitivity(report["min"], report["p5"])
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
