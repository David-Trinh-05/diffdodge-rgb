"""Classify scored SITL failures using the recorded trajectory and world geometry."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .evaluate import _markdown_table, swept_collision
from .frames import enu_yaw_to_ned
from .geometry import obstacle_sdf

CLASSES = ("ground", "overhead", "side_unseen", "side_seen", "frontal", "timeout")
CAMERA_SDF = Path(__file__).parent / "gz/models/x500_diffdodge/model.sdf"
FAILURES = {"collision", "timeout"}
SUMMARY_OUTCOMES = {"collision": "collision", "t_max": "timeout", "goal": "success"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def camera_geometry(path=CAMERA_SDF):
    sensor = ET.parse(path).find(".//sensor[@name='rgbd_camera']")
    return float(sensor.findtext("camera/horizontal_fov")), tuple(map(float, sensor.findtext("pose").split()[:3]))


def _primitives(obstacles):
    shapes = []
    for kind, x, y, z, sx, sy, sz, yaw in obstacles.tolist():
        if kind == 1:
            shapes.append(dict(type="cyl", xy=[x, y], r=sx, h=2 * sy))
        elif kind == 2:
            shapes.append(dict(type="box", c=[x, y, z], size=[2 * sx, 2 * sy, 2 * sz], yaw=yaw))
        elif kind == 3:
            shapes.append(dict(type="sph", c=[x, y, z], r=sx))
        elif kind != 0:
            raise ValueError(f"Unknown obstacle type {kind}")
    return shapes


def _interp(t, stamps, values):
    return np.stack([np.interp(t, stamps, axis) for axis in values.T], axis=-1)


def _yaw_at_trace(run, trace, stamps):
    if all(row.get("yaw_enu") is not None for row in trace):
        return np.unwrap([row["yaw_enu"] for row in trace]), "trace.yaw_enu"
    logs = sorted(run.glob("sitl/px4_i*/log/*/*.ulg"))
    if len(logs) == 1:
        try:
            from pyulog import ULog
        except ImportError:
            pass
        else:
            log = ULog(str(logs[0]), ["vehicle_attitude_groundtruth"])
            for data in log.data_list:
                if data.name != "vehicle_attitude_groundtruth":
                    continue
                samples = data.data
                ts = samples["timestamp_sample"] * 1e-6
                if len(ts) > 1 and np.all(np.diff(ts) > 0) and ts[0] <= stamps[0] and ts[-1] >= stamps[-1]:
                    w, x, y, z = (samples[f"q[{i}]"] for i in range(4))
                    yaw_ned = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                    # PX4 timestamps share the Gazebo simulation clock in these SITL runs.
                    return np.interp(stamps, ts, np.unwrap(math.pi / 2 - yaw_ned)), "px4.vehicle_attitude_groundtruth"
    return np.full(len(stamps), enu_yaw_to_ned(math.pi / 2)), "commanded_yaw"


def _camera_origin(p, yaw, offset):
    x, y, z = offset
    c, s = np.cos(yaw), np.sin(yaw)
    return p + np.stack((c * x - s * y, s * x + c * y, np.full_like(c, z)), axis=-1)


def _closest_point(p, obstacle):
    """Project onto a solid primitive, preserving points already inside it."""
    kind, *values = obstacle.tolist()
    center = np.asarray(values[:3])
    sx, sy, sz, yaw = values[3:]
    q = p - center
    if kind == 3:
        radius = np.linalg.norm(q, axis=-1, keepdims=True)
        return center + q * (sx / np.maximum(radius, sx))
    if kind == 1:
        radial = np.linalg.norm(q[..., :2], axis=-1, keepdims=True)
        xy = q[..., :2] * (sx / np.maximum(radial, sx))
        return center + np.concatenate((xy, q[..., 2:].clip(-sy, sy)), axis=-1)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    half = np.array([sx, sy, sz])
    return center + (q @ rotation).clip(-half, half) @ rotation.T


def _bearing(yaw, vector):
    angle = np.arctan2(vector[..., 1], vector[..., 0]) - yaw
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _seen_in_range(origins, yaws, obstacle, hfov):
    relative = _closest_point(origins, obstacle) - origins
    distance = np.linalg.norm(relative, axis=1)
    if ((distance <= 5) & ((abs(_bearing(yaws, relative)) <= hfov / 2) | (distance == 0))).any():
        return True

    # If the closest point is outside the wedge, the closest visible point
    # lies on one of its two vertical boundary half-planes.
    near = distance <= 5
    kind, x, y, z, sx, sy, sz, ob_yaw = obstacle.tolist()
    delta = np.array([x, y, z]) - origins[near]
    for heading in (yaws[near] - hfov / 2, yaws[near] + hfov / 2):
        rays = np.stack((np.cos(heading), np.sin(heading)), axis=1)
        if kind == 2:
            c, s = math.cos(ob_yaw), math.sin(ob_yaw)
            rotation = np.array([[c, -s], [s, c]])
            direction, center = rays @ rotation, delta[:, :2] @ rotation
            half = np.array([sx, sy])
            parallel = abs(direction) < 1e-12
            divisor = np.where(parallel, 1, direction)
            a, b = (center - half) / divisor, (center + half) / divisor
            entry = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
            exit = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
            intersects = (entry <= exit) & ~((abs(center) > half) & parallel).any(axis=1)
            separation = np.hypot(entry, np.maximum(0, abs(delta[:, 2]) - sz))
        else:
            along = (rays * delta[:, :2]).sum(axis=1)
            perpendicular = delta[:, 0] * rays[:, 1] - delta[:, 1] * rays[:, 0]
            section = np.sqrt(np.maximum(0, sx**2 - perpendicular**2))
            intersects = (abs(perpendicular) <= sx) & (along + section >= 0)
            if kind == 1:
                separation = np.hypot(np.maximum(0, along - section), np.maximum(0, abs(delta[:, 2]) - sy))
            else:
                # A sphere cuts a disk in the plane. If its center is behind
                # the camera, the closest point on the half-plane is at t=0.
                edge = np.sqrt(np.maximum(0, section**2 - along**2))
                separation = np.where(along >= 0, np.hypot(along, delta[:, 2]) - section, abs(delta[:, 2]) - edge)
        if (intersects & (separation <= 5)).any():
            return True
    return False


def _command_stats(trace, stamps, start, end):
    duration = np.diff(stamps, append=end)
    weights = np.minimum(stamps + duration, end) - np.maximum(stamps, max(start, end - 1))
    indices = np.flatnonzero(weights > 0)
    valid = [i for i in indices if trace[i].get("a_cmd") is not None]
    if not valid:
        return dict(mean_accel_mps2=None, saturated=None, saturation_fraction=None, accel_window_s=0.0)
    commands = np.asarray([trace[i]["a_cmd"] for i in valid])
    weights = weights[valid]
    saturated = (np.linalg.norm(commands[:, :2], axis=1) >= 5.9) | (abs(commands[:, 2]) >= 2.95)
    return dict(mean_accel_mps2=float(np.average(np.linalg.norm(commands, axis=1), weights=weights)),
                saturated=bool(saturated.any()), saturation_fraction=float(np.average(saturated, weights=weights)),
                accel_window_s=float(weights.sum()))


def analyze_run(run, summary, outcome, obstacles, hfov, cam_offset, duration=20.0):
    with (run / "trace.jsonl").open(encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream if line.strip()]
    stamps = np.asarray([row["t_sim"] for row in trace], dtype=float)
    poses = np.asarray([row["p_gt"] for row in trace], dtype=float)
    if (len(trace) < 2 or poses.shape != (len(trace), 3) or not np.isfinite(poses).all()
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)):
        raise ValueError(f"{run}: expected increasing trace times and finite XYZ poses")
    start, stop = float(summary["t0_sim"]), min(float(summary["t0_sim"]) + duration, stamps[-1])
    if not stamps[0] <= start < stop:
        raise ValueError(f"{run}: trace has no control window")

    t = stop
    label = "timeout"
    ground_contact = False
    if outcome == "collision":
        times = np.r_[start, stamps[(stamps > start) & (stamps < stop)], stop]
        xyz = _interp(times, stamps, poses)
        hit, index, _ = swept_collision(xyz, {"obstacles": _primitives(obstacles)})
        if not hit:
            raise ValueError(f"{run}: scored collision cannot be located in the control trace")
        t = float(np.interp(index, np.arange(len(times)), times))
        below = np.flatnonzero(xyz[:, 2] < 0.1)
        if below.size:
            i = int(below[0])
            ground_index = 0.0 if not i else i - 1 + (0.1 - xyz[i - 1, 2]) / (xyz[i, 2] - xyz[i - 1, 2])
            ground_contact = math.isclose(index, ground_index, abs_tol=1e-8)
        label = None

    p = _interp(t, stamps, poses)
    if outcome == "collision" and (ground_contact or p[2] < 0.3):
        label = "ground"
    yaw_samples, yaw_source = _yaw_at_trace(run, trace, stamps)
    yaw = float(np.interp(t, stamps, yaw_samples))
    v_samples = [(s, row["v"]) for s, row in zip(stamps, trace) if row.get("v") is not None]
    if v_samples and v_samples[0][0] <= t <= v_samples[-1][0]:
        v_times, velocities = zip(*v_samples)
        v = _interp(t, v_times, np.asarray(velocities))
        velocity_source = "trace.v"
    else:
        i = int(np.clip(np.searchsorted(stamps, t), 1, len(stamps) - 1))
        v = (poses[i] - poses[i - 1]) / (stamps[i] - stamps[i - 1])
        velocity_source = "p_gt_difference"
    result = dict(outcome=outcome, t_sim=t, elapsed_s=t - start, p_gt=p.tolist(), z_m=float(p[2]),
                  yaw_enu_deg=math.degrees(math.remainder(yaw, 2 * math.pi)),
                  yaw_source=yaw_source, velocity_source=velocity_source, vz_mps=float(v[2]),
                  horizontal_speed_mps=float(np.linalg.norm(v[:2])), ground_contact=ground_contact,
                  obstacle_index=None, obstacle_type=None, obstacle_sdf_m=None, obstacle_top_m=None,
                  contact_point=None, bearing_deg=None, in_fov=None, seen_prior=None)
    indices = torch.where(obstacles[:, 0] != 0)[0]
    if len(indices):
        # Giving each primitive its own batch entry obtains every SDF through the shared geometry.
        distances = obstacle_sdf(torch.as_tensor(p, dtype=obstacles.dtype).expand(len(indices), 3),
                                 obstacles[indices, None, :])
        i = int(indices[distances.argmin()])
        ob = obstacles[i]
        kind = int(ob[0])
        top = float(ob[3] + ob[{1: 5, 2: 6, 3: 4}[kind]])
        result.update(obstacle_index=i, obstacle_type={1: "cyl", 2: "box", 3: "sph"}[kind],
                      obstacle_sdf_m=float(distances.min()), obstacle_top_m=top)
        if outcome == "collision" and not ground_contact:
            contact = _closest_point(p, ob)
            # Bearing of the threat from the body at first contact. The camera
            # nose offset can already lie past a head-on contact point.
            bearing = _bearing(yaw, contact - p)
            in_fov = bool(abs(bearing) <= hfov / 2)
            history = (stamps >= t - 2) & (stamps < t)
            past_origin = _camera_origin(poses[history], yaw_samples[history], cam_offset)
            seen = _seen_in_range(past_origin, yaw_samples[history], ob, hfov)
            result.update(contact_point=contact.tolist(), bearing_deg=math.degrees(bearing),
                          in_fov=in_fov, seen_prior=seen)
            if label is None:
                label = ("overhead" if p[2] > top - 0.3 else "frontal" if in_fov
                         else "side_seen" if seen else "side_unseen")
    if label is None:
        raise ValueError(f"{run}: collision has neither ground contact nor an obstacle")
    return result | {"class": label} | _command_stats(trace, stamps, start, t)


def _trials(root):
    # Batch evaluator outputs point to the selected attempt. Legacy smoke batches
    # have one directory per trial and record their end reason in the node summary.
    if (root / "node_summary.json").is_file():
        candidates = [root]
    else:
        records = [_json(path) for path in sorted((root / "results").glob("*.json"))]
        if records:
            for row in records:
                if row.get("outcome") in FAILURES:
                    yield root / row["run_dir"], row
            return
        candidates = sorted(path.parent for path in root.rglob("node_summary.json"))
    for run in candidates:
        if (run / "result.json").is_file():
            row = _json(run / "result.json")
        else:
            summary = _json(run / "node_summary.json")
            world, _, _ = run.name.rpartition("_" + summary["system"])
            row = dict(world_id=summary.get("world_id", world), system=summary["system"],
                       outcome=SUMMARY_OUTCOMES.get(summary["end_reason"]) if not summary.get("safety_abort") else "safety_abort",
                       outcome_source="node_summary")
        if row["outcome"] in FAILURES:
            yield run, row


def _markdown(report):
    fields = ("batch", "run_id", "world_id", "system", "class", "obstacle_index", "obstacle_type",
              "obstacle_sdf_m", "bearing_deg", "in_fov", "seen_prior", "z_m", "vz_mps",
              "horizontal_speed_mps", "mean_accel_mps2", "saturated", "saturation_fraction", "yaw_source")
    def display(value):
        if value is None:
            return "—"
        return f"{value:.3f}" if isinstance(value, float) else value

    runs = _markdown_table(fields, ([display(row[field]) for field in fields] for row in report["runs"]))
    totals = _markdown_table(("system", *CLASSES),
                             ([system, *(counts[mode] for mode in CLASSES)] for system, counts in report["totals"].items()))
    return ("# SITL failure modes\n\n"
            f"Horizontal FOV {report['horizontal_fov_deg']:.2f}°. Impact bearing uses body position and camera yaw. "
            "Prior visibility checks whether any part of the obstacle lies within the horizontal FOV and 5 m of "
            "the camera in the preceding 2 s, using geometry without occlusion. Command values cover up to 1 s "
            "of policy control. Saturation thresholds are 5.9 m/s² horizontally and 2.95 m/s² vertically.\n\n"
            "## Runs\n\n" + (runs or "No collision or timeout.") +
            "\n\n## Totals\n\n" + (totals or "No collision or timeout.") + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--md", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        pool = torch.load(args.pool, map_location="cpu", weights_only=True)
        worlds = dict(zip(pool["ids"], pool["obstacles"], strict=True))
        hfov, offset = camera_geometry()
        rows = []
        for root in args.run_dirs:
            if not root.is_dir():
                raise ValueError(f"Missing run directory {root}")
            for run, row in _trials(root):
                world_id, outcome = row["world_id"], row["outcome"]
                summary = _json(run / "node_summary.json")
                duration = row.get("config", {}).get("t_max", 20.0)
                result = analyze_run(run, summary, outcome, worlds[world_id], hfov, offset, duration)
                rows.append(dict(batch=root.name if root != run else root.parent.name,
                                 run_id=row.get("run_id", run.name), run_dir=str(run), world_id=world_id,
                                 system=row["system"], outcome_source=row.get("outcome_source", "scored_result")) | result)
        counts = Counter((row["system"], row["class"]) for row in rows)
        report = dict(horizontal_fov_deg=math.degrees(hfov), camera_offset_m=offset, runs=rows,
                      totals={system: {mode: counts[system, mode] for mode in CLASSES}
                              for system in sorted({row["system"] for row in rows})})
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        args.md.write_text(_markdown(report), encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
