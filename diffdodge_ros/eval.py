"""Run a blocked DiffDodge SITL batch and write one dd-result-v1 JSON per trial."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

from diffdodge.baseline import BASELINES
from diffdodge.da2 import BASE_SHA
from diffdodge.evaluate import check_locks, outcome_from_trace, swept_collision, validate_result
from diffdodge.experiment_lock import file_sha256, verify_test_lock
from diffdodge import lock_test4
from diffdodge.worlds import sha256_world

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "diffdodge_ros" / "scripts"
LOCK_PATH = ROOT / "results" / "LOCK.json"


def _verify_test3_lock(path, manifest_sha, da2, policies, systems):
    """docs/PROTOCOL_test3.md: every policy / DA2 file used must be one sealed in LOCK_test3.json."""
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    if lock.get("schema") != "dd-lock-test3-v1" or lock["test_manifest_sha"] != manifest_sha:
        raise ValueError("LOCK_test3 schema or test3 manifest mismatch")
    if da2 is not None and file_sha256(Path(da2)) not in lock["da2_sha"].values():
        raise ValueError(f"DA2 {da2} not sealed in LOCK_test3")
    sealed = set(lock["policy_sha"].values())
    for system in systems:
        if system in ("b1", "b2"):
            continue
        policy = policies.get(system, policies.get("rgb_clean"))
        if policy is None or file_sha256(Path(policy) / "best.pt") not in sealed:
            raise ValueError(f"policy for {system} not sealed in LOCK_test3")


SYSTEMS = ("oracle", "b1", "b2", "rgb_clean", "rgb_gauss", "rgb_bridge", "rgb_ppo", "oracle_x")  # oracle_x: v8 dev-only second GT-depth label
RATES = ("img", "policy", "pub")


class LockError(ValueError):
    """The node reported an identity or command mode different from the batch lock."""


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _locked_worlds(manifest, split, limit, dry_run):
    locks = _read_json(manifest)
    if not isinstance(locks, dict) or not locks:
        raise ValueError("Expected a nonempty manifest.lock mapping world_id to SHA-256")
    prefix = f"{split}_" if split != "calib" else ""
    expected = {key for key in locks if key.startswith(prefix)}
    candidates = sorted((manifest.parent / split).glob("*.json"))
    paths = [path for path in candidates if path.stem in locks]
    if split != "calib" and expected - {path.stem for path in paths}:
        raise ValueError(f"Missing world JSON files for manifest split {split}")
    if not paths:
        raise ValueError(f"No locked {split} worlds under {manifest.parent}")
    worlds = []
    for path in paths[:limit]:
        world = _read_json(path)
        if (world.get("schema") != "dd-world-v1" or world.get("split") != split
                or world.get("world_id") != path.stem or locks[path.stem] != sha256_world(world)):
            raise ValueError(f"World lock mismatch: {path}")
        if not dry_run and not path.with_suffix(".sdf").is_file():
            raise ValueError(f"Missing SDF: {path.with_suffix('.sdf')}")
        worlds.append((path, world))
    return worlds


def _locked_systems(systems, policies, da2, dry_run, da2_for=None):
    sha_of = lambda d: BASE_SHA if d == "base" else file_sha256(d) if d is not None else "stub-da2"
    da2_sha = sha_of(da2)
    rows = {}
    for system in systems:
        policy = policies.get(system)
        policy_sha, train_seed = BASELINES[system][0] if system in BASELINES else None, 0
        if system not in BASELINES:
            if policy is not None:
                meta = _read_json(policy / "policy.json")
                policy_sha, train_seed = meta["sha256"], meta["seed"]
                if (not isinstance(policy_sha, str) or not policy_sha
                        or type(train_seed) is not int or train_seed < 0):
                    raise ValueError(f"Invalid policy lock in {policy / 'policy.json'}")
                if not dry_run and not (policy / "best.pt").is_file():
                    raise ValueError(f"Missing checkpoint: {policy / 'best.pt'}")
            elif dry_run:
                policy_sha = "stub-clean" if system in ("oracle", "rgb_clean") else f"stub-{system}"
            else:
                raise ValueError(f"Missing --policy for {system}")
        rows[system] = dict(environment="sitl", system=system, train_seed=train_seed,
                            policy_sha=policy_sha, da2_sha=(sha_of(da2_for[system]) if da2_for and system in da2_for
                                                            else da2_sha) if system.startswith("rgb_") else None)
    if not da2_for:   # v7 --da2-for (dev/train only) compares DA2 weights in one batch: one-DA2 rule waived
        check_locks(rows.values())
    return rows


def _command(argv, log_path, timeout=None):
    if timeout is not None:
        argv = ["timeout", f"{timeout:g}", *argv]
    setup = ('set +u; source /opt/ros/jazzy/setup.bash && source ~/ws_px4/install/setup.bash || exit; '
             'set -u; export ROS_DOMAIN_ID=78; exec "$@"')
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(["bash", "-c", setup, "diffdodge-sitl", *argv], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def _sitl_attempt(args, system, policy, world_path, run):
    sitl = run / "sitl"
    down = ["bash", str(SCRIPTS / "sitl_down.sh"), "--run-dir", str(sitl)]
    try:
        x, y, _ = _read_json(world_path)["start"]
        up = ["bash", str(SCRIPTS / "sitl_up.sh"), "--world", str(world_path.with_suffix(".sdf")),
              "--pose", f"{x},{y},0.25,0,0,0", "--run-dir", str(sitl)]
        pair = system.startswith("rgb_") and getattr(args, "pair_depth", 0)
        if system.startswith("rgb_") and not pair:
            up.append("--no-depth-bridge")
        _command(up, run / "sitl_up.log")
        node = [sys.executable, "-m", "diffdodge_ros.node", "--system", system, "--world", str(world_path),
                "--policy", str(policy), "--da2", str(args.da2_for.get(system, args.da2)), "--run-dir", str(run),
                "--t-max", f"{args.t_max:g}"]
        for flag, value, default in (("--log-io", args.log_io, 1), ("--ekf-settle", args.ekf_settle, 2.0),
                                     ("--cmd-mode", args.cmd_mode, "acceleration")):
            if value != default:
                node.extend([flag, str(value)])
        if system in args.depth_xform_for:   # v8 dev-only test-time depth bias
            node.extend(["--depth-xform", *map(str, args.depth_xform_for[system])])
        if system in args.depth_conformal_for:   # v10 dev-only conformal depth margin
            node.extend(["--depth-conformal", args.depth_conformal_for[system]])
        if pair:   # v7 DAgger data: GT depth alongside DA2 in policy_io.jsonl (train worlds only)
            node.extend(["--pair-depth", "1"])
        try:
            _command(node, run / "node.log", args.timeout)
        except subprocess.CalledProcessError:
            summary = run / "node_summary.json"
            # The smoke path scores completed logs even when native teardown returns nonzero.
            if not summary.is_file():
                raise
    finally:
        _command(down, Path("/dev/null"))


def _stub_attempt(world, run, lock, cmd_mode, t_max):
    """Write a complete 50 Hz trace without starting subprocesses."""
    t0 = 2.0
    start, goal = np.asarray(world["start"]), np.asarray(world["goal"])
    travel = max(0.02, t_max / 2)
    with (run / "trace.jsonl").open("w", encoding="utf-8") as trace:
        for step in range(-1, math.ceil(t_max * 50) + 1):
            elapsed = step / 50
            progress = np.clip(elapsed / travel, 0, 1)
            sample = dict(t_sim=t0 + elapsed, p_gt=(start + progress * (goal - start)).tolist(),
                          v=[0, 0, 0], a_cmd=[0, 0, 0], img_age=0, inf_age=0, mode=cmd_mode)
            trace.write(json.dumps(sample) + "\n")
    _write_json(run / "node_summary.json",
                dict(policy_sha=lock["policy_sha"], da2_sha=lock["da2_sha"], cmd_mode=cmd_mode,
                     lat_p50=0.0, lat_p95=0.0, hz=dict(img=30, policy=15, pub=30),
                     safety_abort=False, t0_sim=t0))


def _score(run, world, lock, cmd_mode, t_max):
    summary = _read_json(run / "node_summary.json")
    if type(summary["safety_abort"]) is not bool:
        raise ValueError("Expected a boolean safety_abort in node_summary.json")
    if not summary["safety_abort"] and summary.get("end_reason") not in (None, "goal", "collision", "t_max"):
        raise ValueError(f"Node ended with {summary['end_reason']}")
    for field in ("policy_sha", "da2_sha"):
        if summary[field] != lock[field]:
            raise LockError(f"{run}: node reported a different {field} from the batch lock")
    if summary.get("system", lock.get("system")) != lock.get("system"):
        raise LockError(f"{run}: node reported a different system from the batch lock")
    if cmd_mode and summary["cmd_mode"] != cmd_mode:
        raise LockError(f"{run}: node reported a different cmd_mode from the batch lock")

    with (run / "trace.jsonl").open(encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream if line.strip()]
    if not trace:
        raise ValueError("The node trace is empty")
    stamps = np.asarray([row["t_sim"] for row in trace], dtype=float)
    poses = np.asarray([row["p_gt"] for row in trace], dtype=float)
    if (stamps.shape != (len(trace),) or poses.shape != (len(trace), 3) or not np.isfinite(stamps).all()
            or not np.isfinite(poses).all() or np.any(np.diff(stamps) <= 0)):
        raise ValueError("Expected finite, strictly increasing t_sim and finite p_gt[3]")
    t0_sim = summary["t0_sim"]
    if summary["safety_abort"]:
        t0 = stamps[-1] if t0_sim is None else min(float(t0_sim), stamps[-1])
    else:
        t0 = float(t0_sim)
    if not math.isfinite(t0) or t0 > stamps[-1]:
        raise ValueError("Trace ends before the control start")
    end = min(t0 + t_max, stamps[-1])
    # Include exactly the portion swept between the control start and deadline.
    interior = (stamps > t0) & (stamps < end)
    times = np.unique(np.r_[t0, stamps[interior], end])
    xyz = np.column_stack([np.interp(times, stamps, axis) for axis in poses.T])
    outcome = ("safety_abort" if summary["safety_abort"]
               else outcome_from_trace(times - t0, xyz, world, t_max=t_max))
    _, _, clearance = swept_collision(xyz, world)
    return {key: summary[key] for key in ("policy_sha", "da2_sha", "cmd_mode", "lat_p50", "lat_p95", "hz")} | dict(
        outcome=outcome, t_sim=float(end - t0), min_clearance=clearance,
        path_len=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()))


def _resume(run_root, result_path, row, world, lock, args):
    previous = None
    try:
        previous = validate_result(_read_json(result_path))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if previous and any(previous.get(key) != value for key, value in row.items()):
        raise ValueError(f"Batch settings changed for {result_path}. Use a new --out directory.")
    if previous and args.split == "test4" and previous["outcome"] == "infra_error":
        return previous, 0   # PROTOCOL_test4 §5: an exhausted infra_error is final, never retried on resume
    attempts = sorted((int(path.name.removeprefix("attempt_")), path)
                      for path in run_root.glob("attempt_*")
                      if path.is_dir() and path.name.removeprefix("attempt_").isdigit())
    for attempt, run in reversed(attempts):
        run_dir = str(run.relative_to(args.out))
        try:
            stats = _score(run, world, lock, args.cmd_mode, args.t_max)
            if previous and previous["run_dir"] == run_dir and all(previous[key] == value for key, value in stats.items()):
                return previous, 0
            summary_time = (run / "node_summary.json").stat().st_mtime
            trace_time = (run / "trace.jsonl").stat().st_mtime
            started = (run / "attempt.json").stat().st_mtime if (run / "attempt.json").is_file() else trace_time
            recovered = row | stats | dict(t_wall=max(0.0, summary_time - started), infra_retries=attempt,
                                           run_dir=run_dir, t_wall_estimated=True, infra_errors=[])
            return validate_result(recovered), 0
        except LockError:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None, attempts[-1][0] + 1 if attempts else 0


def _trial(args, policy, world_path, world, lock, row, result_path):
    run_root = args.out / "runs" / row["run_id"]
    run_root.mkdir(parents=True, exist_ok=args.resume)
    config_path = run_root / "config.json"
    if config_path.exists():
        if _read_json(config_path) != row["config_sha"]:
            raise ValueError(f"Batch settings changed for {run_root}. Use a new --out directory.")
    else:
        _write_json(config_path, row["config_sha"])
    first = 0
    if args.resume:
        recovered, first = _resume(run_root, result_path, row, world, lock, args)
        if recovered is not None:
            return recovered
    began = time.monotonic()
    errors = []
    stop = lock_test4.RULES["max_attempts"] if args.split == "test4" else first + 3
    if first >= stop:   # test4: attempts already used up by interrupted runs
        attempt, run = first - 1, run_root / f"attempt_{first - 1}"
        errors.append("attempt budget exhausted before this resume")
    for attempt in range(first, stop):
        run = run_root / f"attempt_{attempt}"
        run.mkdir()
        _write_json(run / "attempt.json", dict(attempt=attempt))
        try:
            if args.dry_run:
                _stub_attempt(world, run, lock, args.cmd_mode, args.t_max)
            else:
                _sitl_attempt(args, lock["system"], policy, world_path, run)
            stats = _score(run, world, lock, args.cmd_mode, args.t_max)
            validate_result(row | stats | dict(t_wall=0.0, infra_retries=attempt))
            break
        except LockError:
            raise
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            errors.append(f"{type(error).__name__}: {error}")
    else:
        stats = dict(outcome="infra_error", t_sim=0.0, min_clearance=None, path_len=None,
                     lat_p50=None, lat_p95=None, hz=dict.fromkeys(RATES))
    result = row | stats | dict(t_wall=time.monotonic() - began, infra_retries=attempt,
                                run_dir=str(run.relative_to(args.out)), infra_errors=errors)
    return validate_result(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev", "test", "test2", "test3", "test4", "ood", "calib"), required=True)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--policy", action="append", default=[], metavar="SYSTEM=DIR")
    parser.add_argument("--da2", metavar="FILE|base")
    parser.add_argument("--da2-for", action="append", default=[], metavar="SYSTEM=FILE",
                        help="v7 dev/train only: per-system DA2 weights (compare DA2 models in one batch)")
    parser.add_argument("--depth-xform-for", action="append", default=[], metavar="SYSTEM=A,DELTA",
                        help="v8 dev/train only: policy depth = A*d - DELTA for SYSTEM")
    parser.add_argument("--depth-conformal-for", action="append", default=[], metavar="SYSTEM=FILE:ALPHA",
                        help="v10: per-bin depth margin for SYSTEM (dev/train; test4 only as sealed in LOCK_test4)")
    parser.add_argument("--only-worlds", type=Path, metavar="FILE",
                        help="test4/dev: run only the world IDs listed in FILE (PROTOCOL_test4 §6 overload reruns)")
    parser.add_argument("--err-model", type=Path, help="Artifact to verify against LOCK.json on test")
    parser.add_argument("--err-dir", type=Path, help="Error-model directory to verify (default: from LOCK.json)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="System order seed")
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=30, help="Maximum worlds from the split, sorted by world ID")
    parser.add_argument("--t-max", type=float, default=20.0, help="Control deadline in simulated seconds")
    parser.add_argument("--timeout", type=float, default=200.0, help="Node wall-time timeout")
    parser.add_argument("--cmd-mode", choices=("acceleration", "velocity"), default="acceleration")
    parser.add_argument("--log-io", type=int, choices=(0, 1), default=1)
    parser.add_argument("--ekf-settle", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--unseal-test", action="store_true")
    parser.add_argument("--pair-depth", type=int, choices=(0, 1), default=0,
                        help="v7 DAgger data collection: bridge GT depth and log it next to DA2 (RGB systems)")
    args = parser.parse_args(argv)
    lock_path = (LOCK_PATH.with_name(f"LOCK_{args.split}.json") if args.split in ("test2", "test3", "test4")
                 else LOCK_PATH)
    if args.split in ("test", "test2", "test3", "test4") and (not args.unseal_test or not lock_path.is_file()):
        parser.error(f"Test split is sealed. Requires --unseal-test and a valid {lock_path}")
    if (len(set(args.systems)) != len(args.systems) or min(args.block_size, args.limit) <= 0
            or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.t_max))
            or not math.isfinite(args.ekf_settle) or args.ekf_settle < 0):
        parser.error("Use unique systems, positive limits and timeouts, and a nonnegative --ekf-settle")
    if not args.dry_run and args.da2 is None:
        parser.error("--da2 is required for SITL")
    args.out = args.out.resolve()
    if args.da2 not in (None, "base"):
        args.da2 = Path(args.da2).resolve()
    da2_for = {}
    for entry in args.da2_for:
        system, sep, path = entry.partition("=")
        if not sep or system not in SYSTEMS or not system.startswith("rgb_"):
            parser.error(f"Expected --da2-for rgb_SYSTEM=FILE, got {entry!r}")
        da2_for[system] = Path(path).resolve()
    if da2_for and args.split not in ("dev", "train"):
        parser.error("--da2-for is for dev/train exploration only")
    args.da2_for = da2_for
    xform = {}
    for entry in args.depth_xform_for:
        system, sep, val = entry.partition("=")
        try:
            a, delta = map(float, val.split(","))
        except ValueError:
            a = None
        if not sep or system not in SYSTEMS or a is None or not 0 < a <= 2 or not -1 < delta < 1:
            parser.error(f"Expected --depth-xform-for SYSTEM=A,DELTA, got {entry!r}")
        xform[system] = (a, delta)
    if xform and args.split not in ("dev", "train"):
        parser.error("--depth-xform-for is for dev/train exploration only")
    args.depth_xform_for = xform
    conformal = {}
    for entry in args.depth_conformal_for:
        system, sep, val = entry.partition("=")
        path, sep2, alpha = val.rpartition(":")
        if not sep or not sep2 or system not in SYSTEMS or not Path(path).is_file():
            parser.error(f"Expected --depth-conformal-for SYSTEM=FILE:ALPHA with an existing FILE, got {entry!r}")
        conformal[system] = f"{Path(path).resolve()}:{alpha}"
    if conformal and args.split not in ("dev", "train", "test4"):
        parser.error("--depth-conformal-for is for dev/train exploration (or the sealed test4 arm) only")
    if args.only_worlds is not None and args.split not in ("dev", "test4"):
        parser.error("--only-worlds is for test4 overload reruns (or dev) only")
    args.depth_conformal_for = conformal
    if "oracle_x" in args.systems and args.split not in ("dev", "train"):
        parser.error("oracle_x is a dev/train exploration label")
    try:
        policies = {}
        for entry in args.policy:
            system, sep, path = entry.partition("=")
            if not sep or system not in SYSTEMS or not path or system in policies:
                raise ValueError(f"Expected a unique --policy SYSTEM=DIR, got {entry!r}")
            policies[system] = Path(path).resolve()
        manifest = args.manifest.resolve()
        manifest_sha = file_sha256(manifest)
        only = set(args.only_worlds.read_text(encoding="utf-8").split()) if args.only_worlds is not None else None
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if args.split == "test3":
            _verify_test3_lock(lock_path, manifest_sha, args.da2, policies, args.systems)
        elif args.split == "test4":
            extra = [name for name, used in (("--da2-for", da2_for), ("--depth-xform-for", xform),
                                             ("--pair-depth", args.pair_depth), ("--dry-run", args.dry_run))
                     if used]
            lock_test4.verify_run(_read_json(lock_path), manifest_sha=manifest_sha, systems=args.systems,
                                  policies=policies, da2=args.da2, margins=conformal, extra=extra,
                                  out=args.out, only_worlds=only,
                                  run=dict(t_max=args.t_max, timeout=args.timeout, cmd_mode=args.cmd_mode,
                                           ekf_settle=args.ekf_settle, log_io=args.log_io,
                                           block_size=args.block_size, seed=args.seed, limit=args.limit))
        elif args.split in ("test", "test2"):
            verify_test_lock(lock_path, git, manifest_sha, args.da2,
                             args.err_model, policies, args.systems, err_dir=args.err_dir)
        worlds = _locked_worlds(manifest, args.split, args.limit, args.dry_run)
        if only is not None:
            if not only or only - {world["world_id"] for _, world in worlds}:
                raise ValueError(f"--only-worlds lists IDs outside the locked {args.split} worlds")
            worlds = [(path, world) for path, world in worlds if world["world_id"] in only]
        locks = _locked_systems(args.systems, policies, args.da2, args.dry_run, da2_for)
        if not args.dry_run and any(not (SCRIPTS / f"sitl_{name}.sh").is_file() for name in ("up", "down")):
            raise ValueError(f"Missing SITL scripts under {SCRIPTS}")
        config = dict(git=git, manifest_sha=manifest_sha, seed=args.seed, split=args.split, dry_run=args.dry_run,
                      systems=list(locks.values()), block_size=args.block_size, limit=args.limit,
                      t_max=args.t_max, timeout=args.timeout, cmd_mode=args.cmd_mode,
                      log_io=args.log_io, ekf_settle=args.ekf_settle,
                      **({"pair_depth": 1} if args.pair_depth else {}),
                      **({"da2_for": {k: str(v) for k, v in sorted(da2_for.items())}} if da2_for else {}),
                      **({"depth_xform_for": dict(sorted(xform.items()))} if xform else {}),
                      **({"depth_conformal_for": dict(sorted(conformal.items()))} if conformal else {}),
                      **({"only_worlds": sorted(world["world_id"] for _, world in worlds)}
                         if args.only_worlds is not None else {}))
        config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        rng = random.Random(args.seed)
        results = args.out / "results"
        results.mkdir(parents=True, exist_ok=args.resume)
        for index, (world_path, world) in enumerate(worlds):
            systems = list(args.systems)
            rng.shuffle(systems)
            for order, system in enumerate(systems):
                lock = locks[system]
                row = lock | dict(schema="dd-result-v1", git=git, run_id=f"{world['world_id']}__{system}",
                                  world_id=world["world_id"], world_seed=world["seed"], split=args.split,
                                  eval_seed=args.seed, block=index // args.block_size, block_order=order,
                                  manifest_sha=manifest_sha, config_sha=config_sha,
                                  cmd_mode=args.cmd_mode, dry_run=args.dry_run)
                policy = policies.get(system, policies.get("rgb_clean", ROOT))
                result_path = results / f"{row['run_id']}.json"
                result = _trial(args, policy, world_path, world, lock, row, result_path)
                _write_json(result_path, result)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
