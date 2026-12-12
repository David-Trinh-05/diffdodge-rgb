"""Score DiffDodge flight traces and summarize locked dd-result-v1 runs."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


_OUTCOMES = ("success", "collision", "timeout", "safety_abort", "infra_error")
_METRICS = ("t_sim", "t_wall", "min_clearance", "path_len", "lat_p50", "lat_p95")
_RATES = ("img", "policy", "pub")
DEPTH_LADDER = {
    "sim": ("b1", "bptt_clean", "bptt_gauss", "bptt_bridge"),
    "sitl": ("b1", "oracle", "rgb_clean", "rgb_gauss", "rgb_bridge"),
}
ABLATION_PAIRS = {
    "sim": (("bptt_clean", "bptt_gauss"), ("bptt_clean", "bptt_bridge"), ("bptt_gauss", "bptt_bridge")),
    "sitl": (("rgb_clean", "rgb_gauss"), ("rgb_clean", "rgb_bridge"), ("rgb_gauss", "rgb_bridge")),
}
LADDER_PAIRS = ABLATION_PAIRS | {"sitl": (("oracle", "rgb_clean"), *ABLATION_PAIRS["sitl"])}
E1_PAIRS = {"sim": (("bptt_clean", "ppo"), ("bptt_clean", "b1"))}
SITL_DEV_REPEATS = (
    ("rgb_clean", "sitl_dev12_clean_s0f", "sitl_pair_clean_s0f"),
    ("rgb_bridge", "sitl_dev12_bridge2_s0", "sitl_pair_bridge2_s0"),
)
SITL_DEV_BATCHES = ("sitl_dev12_clean_s0f", "sitl_dev12_bridge2_s0",
                    "sitl_pair_clean_s0f", "sitl_pair_bridge2_s0")
PAIR_METHOD = (
    "McNemar exact hai phía cho SITL. Bootstrap cặp theo world (10.000 lượt, seed 0) cho CI 95% "
    "và p hai phía dưới giả thuyết không của sim. Cột b/c đếm lượt chỉ một hệ thành công. "
    "Δ tính hệ đầu trừ hệ sau."
)


def wilson(k, n, z=1.96):
    """Return the lower and upper Wilson score bounds, or (None, None) for n=0."""
    if not 0 <= k <= n:
        raise ValueError("Expected 0 <= k <= n")
    if n == 0:
        return None, None
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def mcnemar_exact(pairs):
    """Return (first-only successes, second-only successes, two-sided p, complete pairs)."""
    counts = Counter((bool(a), bool(b)) for a, b in pairs if a is not None and b is not None)
    b, c = counts[True, False], counts[False, True]
    n = b + c
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return b, c, min(1.0, 2 * tail / (1 << n)), sum(counts.values())


def _system(row):
    return row["system"].lower().replace("-", "_")


def _trial_key(row):
    # SITL locks one checkpoint per system, which can come from different seeds.
    seed = None if row.get("environment") == "sitl" else row["train_seed"]
    return row["split"], row["world_id"], seed


def _runs_by_system(results):
    systems = defaultdict(dict)
    for row in results:
        if row["outcome"] == "infra_error":
            continue
        key = _trial_key(row)
        trials = systems[_system(row)]
        if key in trials and row.get("environment") != "sitl":
            raise ValueError(f"Duplicate scored run for {row['system']} at {key}")
        trials.setdefault(key, row["outcome"] == "success")
    return systems


def _world_bootstrap(a, b, n=10000, seed=0):
    by_world = defaultdict(list)
    for key in sorted(a.keys() & b.keys()):
        by_world[key[:2]].append(int(a[key]) - int(b[key]))
    if not by_world:
        return None, (None, None), None
    differences = np.array([np.mean(values) for values in by_world.values()])
    delta = float(differences.mean())
    rng = np.random.default_rng(seed)
    sampled = rng.choice(differences, size=(n, len(differences))).mean(axis=1)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    # Center the bootstrap under the null before counting two-sided extremes.
    p = ((1 + np.count_nonzero(abs(sampled - delta) >= abs(delta) - 1e-12)) / (n + 1)
         if len(differences) > 1 else None)
    return delta, (float(lo), float(hi)), p


def bootstrap_by_world(results, n=10000, seed=0):
    """Return a 95% paired world bootstrap CI in alphabetical system order."""
    results = list(results)
    names = sorted({_system(row) for row in results})
    if len(names) != 2 or n < 1:
        raise ValueError("Expected two systems and a positive number of bootstrap draws")
    systems = _runs_by_system(results)
    return _world_bootstrap(*(systems[name] for name in names), n=n, seed=seed)[1]


def holm_adjust(p_values):
    """Return Holm-adjusted p-values in input order."""
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _report_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["environment"], row["split"], row.get("cohort", "")].append(row)
    return groups


def _paired_tests(rows, pairs, environment):
    systems = _runs_by_system(rows)
    failed = defaultdict(set)
    for row in rows:
        if row["outcome"] == "infra_error":
            failed[_system(row)].add(_trial_key(row))
    tests = {}
    for first, second in pairs:
        a, b = systems[first], systems[second]
        both = a.keys() & b.keys()
        infra = (failed[first] | failed[second]) - both
        missing = (a.keys() ^ b.keys()) - infra
        delta, ci, bootstrap_p = _world_bootstrap(a, b)
        x, y, exact_p, n = mcnemar_exact((a[key], b[key]) for key in both)
        tests[first, second] = dict(n=n, worlds=len({key[:2] for key in both}), missing=len(missing),
                                    infra=len(infra), b=x, c=y, delta=delta, ci=ci,
                                    p=(bootstrap_p if environment == "sim" else exact_p) if n else None,
                                    holm=None)
    available = [row for row in tests.values() if row["p"] is not None]
    for row, p in zip(available, holm_adjust([row["p"] for row in available]), strict=True):
        row["holm"] = p
    return tests


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_result(result: dict):
    """Validate a result record, raising ValueError for missing or invalid fields."""
    if not isinstance(result, dict) or result.get("schema") != "dd-result-v1":
        raise ValueError("Expected schema dd-result-v1")
    for field in ("run_id", "git", "world_id", "split", "system", "cmd_mode", "manifest_sha", "config_sha"):
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    for field in ("policy_sha", "da2_sha"):
        if field not in result or (result[field] is not None and not isinstance(result[field], str)):
            raise ValueError(f"{field} must be a string or null")
    for field in ("train_seed", "infra_retries"):
        if type(result.get(field)) is not int or result[field] < 0:
            raise ValueError(f"{field} must be a non-negative integer")
    if result.get("outcome") not in _OUTCOMES:
        raise ValueError("Invalid outcome")
    if not isinstance(result.get("hz"), dict):
        raise ValueError("hz must contain img, policy, and pub rates")
    for field, source in [(name, result) for name in _METRICS] + [(name, result["hz"]) for name in _RATES]:
        if field not in source:
            raise ValueError(f"Missing metric {field}")
        value = source[field]
        if value is None and result["outcome"] == "infra_error":
            continue
        if not _finite_number(value) or (field != "min_clearance" and value < 0):
            raise ValueError(f"Invalid metric {field}")
    return result


def check_locks(results):
    """Raise ValueError on policy or DA2 lock violations."""
    policy_systems = ("oracle", "rgb_clean")
    policies = defaultdict(lambda: {system: defaultdict(set) for system in policy_systems})
    checkpoints = defaultdict(set)
    da2 = set()
    for row in results:
        system = _system(row)
        environment = row.get("environment", "unspecified")
        seed = None if environment == "sitl" else row["train_seed"]
        if environment in ("sim", "sitl") and row.get("policy_sha"):
            checkpoints[environment, system, seed].add(row["policy_sha"])
        if system in policy_systems:
            if not row.get("policy_sha"):
                raise ValueError(f"Missing policy_sha for {system}")
            policies[environment][system][seed].add(row["policy_sha"])
        if system.startswith("rgb_") or system == "rgb":
            if not row.get("da2_sha"):
                raise ValueError(f"Missing da2_sha for {system}")
            da2.add(row["da2_sha"])
    if len(da2) > 1:
        raise ValueError("RGB branches have different da2_sha locks")
    for environment, systems in policies.items():
        oracle, clean = systems.values()
        for seed in oracle.keys() | clean.keys():
            if len(oracle.get(seed, set()) | clean.get(seed, set())) > 1:
                raise ValueError(f"Oracle and RGB-clean policy_sha lock mismatch in {environment}, seed {seed}")
        if oracle and clean and not oracle.keys() & clean.keys():
            if len(set().union(*oracle.values(), *clean.values())) > 1:
                raise ValueError("Oracle and RGB-clean have no common policy_sha lock")
    for key, hashes in checkpoints.items():
        if len(hashes) > 1:
            raise ValueError(f"Conflicting policy_sha locks for {key}")


def _obstacle_distance(points, obstacle):
    """Signed Euclidean distance from XYZ points to a solid primitive."""
    if obstacle["type"] == "sph":
        return np.linalg.norm(points - obstacle["c"], axis=-1) - obstacle["r"]
    if obstacle["type"] == "cyl":
        radial = np.linalg.norm(points[..., :2] - obstacle["xy"], axis=-1) - obstacle["r"]
        height = obstacle["h"] / 2
        vertical = abs(points[..., 2] - height) - height
        offsets = np.stack((radial, vertical), axis=-1)
    elif obstacle["type"] == "box":
        x, y, z = np.moveaxis(points - obstacle["c"], -1, 0)
        c, s = math.cos(obstacle["yaw"]), math.sin(obstacle["yaw"])
        local = np.stack((c * x + s * y, -s * x + c * y, z), axis=-1)
        offsets = abs(local) - np.asarray(obstacle["size"]) / 2
    else:
        raise ValueError(f"Unknown obstacle type {obstacle['type']}")
    return np.linalg.norm(np.maximum(offsets, 0), axis=-1) + np.minimum(offsets.max(axis=-1), 0)


def _segment_minima(start, delta, obstacle):
    if obstacle["type"] == "sph":
        length2 = (delta * delta).sum(axis=1)
        projection = ((obstacle["c"] - start) * delta).sum(axis=1)
        fraction = np.clip(projection / np.where(length2 == 0, 1, length2), 0, 1)
        return fraction, _obstacle_distance(start + delta * fraction[:, None], obstacle)

    # The signed distance of a convex solid is convex along each segment.
    lo, hi = np.zeros(len(start)), np.ones(len(start))
    for _ in range(64):
        left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        go_left = (_obstacle_distance(start + left[:, None] * delta, obstacle)
                   <= _obstacle_distance(start + right[:, None] * delta, obstacle))
        hi = np.where(go_left, right, hi)
        lo = np.where(go_left, lo, left)
    fraction = (lo + hi) / 2
    return fraction, _obstacle_distance(start + fraction[:, None] * delta, obstacle)


def _poses_array(poses):
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("poses must have shape [T, 3] with T >= 1 and finite coordinates")
    return poses


def swept_collision(poses, world: dict, r=0.30):
    """Return (hit, fractional sample index of first contact or None, min clearance in m)."""
    poses = _poses_array(poses)
    if not math.isfinite(r) or r < 0:
        raise ValueError("Expected a finite non-negative collision radius")
    starts = poses[:-1] if len(poses) > 1 else poses
    ends = poses[1:] if len(poses) > 1 else poses
    delta = ends - starts

    clearance = float(poses[:, 2].min() - 0.1)
    first = math.inf
    below = np.flatnonzero(poses[:, 2] < 0.1)
    if below.size:
        i = int(below[0])
        first = 0.0 if i == 0 else i - 1 + (0.1 - poses[i - 1, 2]) / delta[i - 1, 2]

    tolerance = 1e-10
    for obstacle in world["obstacles"]:
        fraction, distance = _segment_minima(starts, delta, obstacle)
        start_distance = _obstacle_distance(starts, obstacle)
        end_distance = _obstacle_distance(ends, obstacle)
        fraction = np.where(start_distance <= distance, 0.0, fraction)
        distance = np.minimum(distance, start_distance)
        fraction = np.where(end_distance < distance, 1.0, fraction)
        distance = np.minimum(distance, end_distance) - r
        clearance = min(clearance, float(distance.min()))
        colliding = np.flatnonzero(distance <= tolerance)
        if not colliding.size or colliding[0] >= first:
            continue
        i = int(colliding[0])
        if start_distance[i] <= r + tolerance:
            first = min(first, float(i))
            continue
        lo, hi = 0.0, float(fraction[i])
        for _ in range(45):
            mid = (lo + hi) / 2
            if _obstacle_distance(starts[i] + mid * delta[i], obstacle) <= r:
                hi = mid
            else:
                lo = mid
        first = min(first, i + hi)

    hit = math.isfinite(first)
    return hit, float(first) if hit else None, clearance


def _goal_time(t, poses, goal, radius, hold, deadline):
    """Find the first continuous hold interval through a piecewise-linear trace."""
    relative = poses - goal
    entered = None
    if np.linalg.norm(relative[0]) <= radius:
        entered = t[0]
        if hold == 0:
            return entered
    for i, (point, delta) in enumerate(zip(relative, np.diff(relative, axis=0))):
        dt = t[i + 1] - t[i]
        length2 = float(delta @ delta)
        if length2 == 0:
            if entered is not None and entered < deadline and t[i + 1] + 1e-12 >= entered + hold:
                return entered + hold
            continue
        mid = -float(point @ delta) / length2
        closest = point + mid * delta
        half_sq = (radius * radius - float(closest @ closest)) / length2
        if half_sq < 0:
            entered = None
            continue
        half = math.sqrt(half_sq)
        left, right = max(0.0, mid - half), min(1.0, mid + half)
        if right < left:
            entered = None
            continue
        if entered is None or left > 1e-12:
            entered = t[i] + left * dt
        if entered < deadline and t[i] + right * dt + 1e-12 >= entered + hold:
            return entered + hold
        if right < 1 - 1e-12:
            entered = None
    return math.inf


def outcome_from_trace(t, poses, world, r=0.30, goal_r=1.0, hold=0.3, t_max=20):
    """Return success, collision, or timeout using elapsed time from the first pose."""
    poses = _poses_array(poses)
    t = np.asarray(t, dtype=float)
    if t.shape != (len(poses),) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected one strictly increasing finite timestamp per pose")
    if not math.isfinite(goal_r) or not math.isfinite(hold) or not math.isfinite(t_max):
        raise ValueError("Goal parameters must be finite")
    if goal_r <= 0 or hold < 0 or t_max <= 0:
        raise ValueError("Expected a positive goal radius and deadline, and a non-negative hold")
    t = t - t[0]
    stop = int(np.searchsorted(t, t_max, side="right"))
    if stop < len(t) and t[stop - 1] < t_max:
        fraction = (t_max - t[stop - 1]) / (t[stop] - t[stop - 1])
        poses = np.vstack((poses[:stop], poses[stop - 1] + fraction * (poses[stop] - poses[stop - 1])))
        t = np.append(t[:stop], t_max)
    else:
        poses, t = poses[:stop], t[:stop]

    hit, sample, _ = swept_collision(poses, world, r)
    collision = float(np.interp(sample, np.arange(len(t)), t)) if hit else math.inf
    reached = _goal_time(t, poses, np.asarray(world["goal"]), goal_r, hold, t_max)
    if hit and collision <= reached + 1e-10:
        return "collision"
    if reached <= t_max:
        return "success"
    return "timeout"


def _interval(bounds):
    if bounds[0] is None:
        return "—"
    return f"[{bounds[0]:.1%}, {bounds[1]:.1%}]"


def _pct(x):
    return "—" if x is None else f"{x:.1%}"


def _table(results, nested=False, comparisons=None, selected_pairs=None):
    lines = [] if nested else ["# DiffDodge evaluation", "", PAIR_METHOD, ""]
    heading = "###" if nested else "##"
    for key, rows in sorted(_report_groups(results).items()):
        environment, split, cohort = key
        condition = " (sai số tổng hợp)" if nested and environment == "sim" else ""
        if nested and environment == "sitl":
            condition = " (DA2 thật cho các hệ RGB)"
        if cohort:
            condition += f" · {cohort}"
        repeat_col = " | SITL repeats" if environment == "sitl" else ""
        lines.extend([
            f"{heading} {environment} / {split}{condition}", "",
            f"| System | Seed | Success | Collision | Timeout | Safety abort | Infra error | Success rate | Wilson 95%{repeat_col} |",
            f"|---|---:|---:|---:|---:|---:|---:|---:|---{'|---:' if repeat_col else ''}|",
        ])
        by_system_seed = defaultdict(Counter)
        seen = set()
        repeats = Counter()
        for row in rows:
            system_seed = _system(row), row["train_seed"]
            trial = system_seed, row["world_id"]
            if environment == "sitl" and row["outcome"] != "infra_error":
                if trial in seen:
                    repeats[system_seed] += 1
                    continue
                seen.add(trial)
            by_system_seed[system_seed][row["outcome"]] += 1
        by_system_rates = defaultdict(list)
        for (system, seed), counts in sorted(by_system_seed.items()):
            n = sum(counts[name] for name in _OUTCOMES[:-1])
            k = counts["success"]
            if n:
                by_system_rates[system].append(k / n)
            cells = [system, seed, *(counts[name] for name in _OUTCOMES),
                     _pct(k / n if n else None), _interval(wilson(k, n))]
            if repeat_col:
                cells.append(repeats[system, seed])
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines.append("")
        for system, rates in sorted(by_system_rates.items()):
            if len(rates) > 1:
                lines.append(f"- {system} across {len(rates)} seeds "
                             f"{np.mean(rates):.1%} ± {np.std(rates, ddof=1):.1%} (mean ± SD)")
        lines.extend([
            "| First | Second | Pairs | Missing | b | c | p | Holm p | Δ | World bootstrap 95% | Worlds | Infra error |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ])
        if comparisons is None:
            pairs = list(combinations(sorted({_system(row) for row in rows}), 2))
            tests = _paired_tests(rows, pairs, environment)
        else:
            pairs = selected_pairs.get(environment, ())
            tests = comparisons[key]
        for first, second in pairs:
            test = tests[first, second]
            p, holm = (f"{test[name]:.6g}" if test[name] is not None else "—" for name in ("p", "holm"))
            cells = (first, second, test["n"], test["missing"], test["b"], test["c"], p, holm,
                     _pct(test["delta"]), _interval(test["ci"]), test["worlds"], test["infra"])
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines.append("")
    return "\n".join(lines)


def _result_record(row, path, directory):
    try:
        validate_result(row)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    parts = (directory.name, *path.relative_to(directory).parts[:-1])
    environment = next((kind for part in reversed(parts) for kind in ("sim", "sitl")
                        if part == kind or part.startswith(kind + "_")), "unspecified")
    row.setdefault("environment", environment)
    relative = path.relative_to(directory).parts
    if relative[:2] == ("test", "sim") and len(relative) >= 5:
        row.setdefault("cohort", f"pha test · {relative[3]}")
    if relative[:2] == ("test", "sitl"):
        row.setdefault("cohort", "pha test")
    if batch := next((part for part in parts if part in SITL_DEV_BATCHES), None):
        row.setdefault("batch", batch)
        row.setdefault("cohort", "dev12 clean / bridge2")
    if not isinstance(row["environment"], str) or not row["environment"]:
        raise ValueError(f"{path}: invalid environment")
    if not isinstance(row.get("cohort", ""), str):
        raise ValueError(f"{path}: invalid cohort")
    return row


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _read_results(directory):
    for path in sorted(directory.rglob("*.json")):
        yield _result_record(_read_json(path), path, directory)


def iter_table_inputs(directory):
    """Yield source paths and records from the report's results directories."""
    for path in sorted(directory.rglob("*.json")):
        if "results" not in path.relative_to(directory).parts[:-1]:
            continue
        row = _read_json(path)
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected a JSON object")
        if row.get("schema") == "dd-result-v1" or {"outcome", "world_id"} <= row.keys():
            row = _result_record(row, path, directory)
        yield path, row


def _read_table_inputs(directory):
    results, artifacts = [], []
    for _, row in iter_table_inputs(directory):
        if not row.get("dry_run"):
            (results if row.get("schema") == "dd-result-v1" else artifacts).append(row)
    batches = {row.get("batch") for row in results}
    for batch in SITL_DEV_BATCHES:
        if batch not in batches:
            results.extend(_smoke_dev_results(directory, batch))
    results.sort(key=lambda row: (row.get("batch") or "").startswith("sitl_pair_"))
    return results, artifacts


def _smoke_dev_results(directory, batch):
    """Read the historical dev smoke layout, which predates dd-result-v1."""
    from diffdodge_ros.eval import _score

    data = directory.parent
    for run in sorted((directory / "d2" / batch).glob("dev_*")):
        summary_path, trace = run / "node_summary.json", run / "trace.jsonl"
        if not summary_path.is_file() or not trace.is_file():
            continue
        world_id, system = run.name[:8], run.name[9:]
        if system not in ("oracle", "rgb_clean", "rgb_bridge") or not world_id[4:].isdigit():
            continue
        world = _read_json(data / "worlds" / "dev" / f"{world_id}.json")
        summary = _read_json(summary_path)
        lock = {field: summary[field] for field in ("policy_sha", "da2_sha")} | {"system": system}
        stats = _score(run, world, lock, "acceleration", 20)
        yield validate_result(dict(schema="dd-result-v1", environment="sitl", git="unknown", split="dev",
                                   run_id=run.name, world_id=world_id, world_seed=world["seed"], system=system,
                                   train_seed=0, cohort="dev12 clean / bridge2", batch=batch, manifest_sha="unknown",
                                   config_sha=batch, t_wall=max(0, summary_path.stat().st_mtime - trace.stat().st_mtime),
                                   infra_retries=0) | stats)


def _markdown_table(headers, rows):
    rows = list(rows)
    if not rows:
        return ""
    line = lambda cells: "| " + " | ".join(str(x if x is not None else "chưa chấm")
                                         .replace("|", r"\|").replace("\n", "<br>") for x in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def _train_table(rows):
    training = {}
    show_cohort = any(row.get("cohort") for row in rows)
    for row in rows:
        if info := row.get("training"):
            key = (row.get("cohort", ""), _system(row), row["train_seed"])
            if key in training and training[key] != info:
                raise ValueError(f"Conflicting training summaries for {key}")
            training[key] = info
    values = []
    for key, info in sorted(training.items()):
        rate = info.get("best_dev_rate")
        time_to_80 = info.get("t80_s")
        if time_to_80 is None and rate is not None and rate < 0.8:
            time_to_80 = "chưa chạm"
        values.append((*(key if show_cohort else key[1:]), info.get("budget_min"), info.get("wall_s"), info.get("transitions"),
                       _pct(rate) if rate is not None else None, time_to_80, info.get("transitions_to_80")))
    return _markdown_table(
        (*(("Cohort",) if show_cohort else ()), "Hệ", "Seed", "Ngân sách (phút)", "Wall-time (s)", "Transition", "Dev tốt nhất", "Tới 80% (s)",
         "Transition tới 80%"),
        values,
    )


def _gazebo_table(artifacts):
    rows = []
    for value in artifacts:
        if "base_dev" in value and "best_dev" in value:
            evaluations = [("DA2 gốc", value["base_dev"]), ("DA2 tinh chỉnh", value["best_dev"])]
        elif "split" in value and "absrel_0_5" in value:
            evaluations = [(value.get("weights") or "DA2 gốc", value)]
        else:
            continue
        for model, metrics in evaluations:
            bands = sorted(key.removeprefix("absrel_") for key in metrics if key.startswith("absrel_"))
            for band in bands:
                rows.append((model, value.get("split", "dev"), band.replace("_", "–"),
                             metrics[f"absrel_{band}"], metrics.get(f"delta1_{band}"),
                             metrics.get("near_f1"), metrics.get("ms_per_frame")))
    return _markdown_table(("Mô hình", "Split", "Dải (m)", "AbsRel", "δ1", "F1 ô gần", "ms/khung (p50)"), rows)


def _sitl_repeat_table(results):
    rows = []
    for system, before, after in SITL_DEV_REPEATS:
        trials = defaultdict(dict)
        for row in results:
            batch = row.get("batch")
            if (batch in (before, after) and row["split"] == "dev" and row["environment"] == "sitl"
                    and _system(row) == system and row["outcome"] != "infra_error"):
                key = row["world_id"], row["train_seed"], row["policy_sha"], row["da2_sha"]
                trials[batch][key] = row["outcome"]
        first, second = trials[before], trials[after]
        paired = first.keys() & second.keys()
        changed = sum(first[key] != second[key] for key in paired)
        n = len(paired)
        rows.append((system, before, after, n, changed, _pct(changed / n if n else None),
                     _interval(wilson(changed, n))))
    return _markdown_table(("Hệ", "Batch gốc", "Batch lặp", "World ghép được", "World đổi kết cục",
                            "Tỉ lệ đổi", "Wilson 95%"), rows)


def _flight_parity_table(runs):
    rows, notes = [], []

    def add(label, band, metrics):
        lo, hi = band["bin"]
        rows.append((label, f"{lo:g}–{hi:g}", band["n"], f"{metrics['mean']:.3f}", f"{metrics['sd']:.3f}",
                     _pct(metrics["miss"]), _pct(metrics["phantom"])))

    flight_path = runs / "d2" / "flight_parity_dev12.json"
    flight = _read_json(flight_path) if flight_path.is_file() else {}
    for band in flight.get("flight", ()):
        add("DA2 khi bay · dev12", band, band)
    if flight:
        notes.append(f"Mẫu bay dev12 gồm {flight['n_frames']} khung từ {flight['n_runs']} lượt. "
                     f"ρ lag-1 đo khi bay là {flight['lag1_rho_flight']:.3f}.")
    for name, label in (("err_v2", "Ảnh tĩnh dev"), ("err_v3w", "Tập dev giữ lại")):
        path = runs.parent / name / "err.json"
        err = _read_json(path) if path.is_file() else {}
        for band in err.get("parity_dev", ()):
            add(f"{name} · {label} · DA2", band, band["real"])
            add(f"{name} · {label} · mô phỏng", band, band["bridge"])
        if name == "err_v2" and not err.get("parity_dev"):
            for key, source in (("static_dev", "DA2"), ("bridge_v2", "mô phỏng")):
                for band in flight.get(key, ()):
                    add(f"{name} · {label} · {source}", band, band)
        if err.get("rho_split"):
            notes.append(f"ρ fit trên {err['rho_split']} của {name} là {err['rho']:.3f}.")
    if flight.get("bridge_rho_assumed") is not None:
        notes.append(f"Thống kê bridge v2 dùng giả định ρ = {flight['bridge_rho_assumed']:g}.")
    table = _markdown_table(("Nguồn", "Dải GT (m)", "Số ô", "Mean log-ratio", "SD log-ratio", "Miss", "Phantom"), rows)
    return "\n\n".join(filter(None, (" ".join(notes), table)))


def _external_table(artifacts):
    rows = []
    for value in artifacts:
        if value.get("environment") != "ext" or "pixel_bands" not in value:
            continue
        err = value.get("error_model") or {}
        for band, metric in value["pixel_bands"].items():
            rows.append((value.get("dataset"), value.get("model_fn"), band, metric.get("abs_rel"),
                         metric.get("delta1"), value.get("near_f1"), err.get("coverage_1sigma"),
                         err.get("coverage_2sigma"), value.get("residual_w1")))
    return _markdown_table(("Bộ ảnh", "Mô hình", "Dải (m)", "AbsRel", "δ1", "F1 ô gần",
                            "Phủ 1σ", "Phủ 2σ", "W1 so với Gazebo"), rows)


def _check_report_locks(results):
    cohorts = defaultdict(list)
    for row in results:
        cohorts[row.get("cohort", "")].append(row)
    for rows in cohorts.values():
        check_locks(rows)


def _protocol_tables(results, artifacts, runs=None):
    _check_report_locks(results)
    comparisons = {}
    for key, rows in _report_groups(results).items():
        environment = key[0]
        pairs = (*LADDER_PAIRS.get(environment, ()), *E1_PAIRS.get(environment, ()))
        comparisons[key] = _paired_tests(rows, pairs, environment)
    clean, gauss, bridge = "bptt_clean", "bptt_gauss", "bptt_bridge"
    depth_ladder = [r for r in results if _system(r) in
                    DEPTH_LADDER.get(r["environment"], ())]
    e1 = [r for r in results if r["environment"] == "sim" and _system(r) in {clean, "ppo", "b1"}]
    ablation = [r for r in depth_ladder if _system(r) in {clean, gauss, bridge, "rgb_clean", "rgb_gauss", "rgb_bridge"}]
    inventory = _markdown_table(
        ("Module", "File", "Dòng tự viết", "Giấy phép", "Thay đổi"),
        ((row.get("module"), row.get("file"), row.get("own_lines"), row.get("license"), row.get("changes"))
         for row in artifacts if row.get("schema") == "dd-inventory-v1"),
    )
    e1_body = "\n\n".join(filter(None, (_train_table(e1),
                                       _table(e1, nested=True, comparisons=comparisons, selected_pairs=E1_PAIRS))))
    sections = [
        ("Thang nguồn độ sâu", _table(depth_ladder, nested=True, comparisons=comparisons, selected_pairs=LADDER_PAIRS)),
        ("BPTT, PPO và B1", e1_body),
        ("DA2 gốc và DA2 tinh chỉnh trên Gazebo", _gazebo_table(artifacts)),
        ("Phần dùng sẵn và phần tự làm", inventory),
        ("Ablation sạch / Gauss / cầu nối", _table(ablation, nested=True, comparisons=comparisons,
                                                  selected_pairs=ABLATION_PAIRS)),
        ("Gazebo so với ảnh thật", _external_table(artifacts)),
    ]
    lines = ["# Kết quả DiffDodge-RGB", ""]
    if results:
        lines += [PAIR_METHOD, "", "Holm hiệu chỉnh các p tính được trong T1 và T2 theo môi trường, split và cohort. "
                  "T5 dùng lại kết quả T1.", ""]
    for i, (title, body) in enumerate(sections, start=1):
        lines.extend([f"## T{i}. {title}", "", body.strip() or "chưa chấm", ""])
        if runs is not None and i == 1:
            lines.extend(["### Phương sai giữa các lần chạy SITL trên dev", "",
                          "Cột SITL repeats đếm lượt chấm được ngoài lượt đầu mỗi world/hệ/seed. "
                          "Tỉ lệ thành công, CI và McNemar của T1 dùng lượt hợp lệ đầu tiên. "
                          "Bảng phụ ghép các lượt cùng world và cùng checkpoint, rồi đếm thay đổi giữa các kết cục.", "",
                          _sitl_repeat_table(results), ""])
        if runs is not None and i == 3:
            lines.extend(["## T3b. Parity sai số DA2 khi bay", "", _flight_parity_table(runs) or "chưa chấm", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", action="store_true", help="Build T1–T6 from run results directories")
    args = parser.parse_args(argv)
    try:
        if args.tables:
            report = _protocol_tables(*_read_table_inputs(args.runs), args.runs)
        else:
            results = list(_read_results(args.runs))
            if not results:
                raise ValueError(f"No result JSON files under {args.runs}")
            _check_report_locks(results)
            report = _table(results)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
