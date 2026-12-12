"""Score the locked CPU sim matrix, stage SITL jobs, and regenerate the report."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from diffdodge.experiment_lock import SEEDS, file_sha256, validate_lock, verify_artifacts, verify_policy

LOCK_PATH = ROOT / "results" / "LOCK.json"
SIM_POLICIES = {"bptt_clean": "rgb_clean", "bptt_gauss": "rgb_gauss", "bptt_bridge": "rgb_bridge",
                "ppo": "ppo", "b1": "rgb_clean"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", type=int, default=1, metavar="N", help="Parallel CPU sim jobs (1–6)")
    parser.add_argument("--data", type=Path, default=os.environ.get("DATA", "/home/sup/data/diffdodge"))
    parser.add_argument("--lock", type=Path, default=LOCK_PATH, help="Override LOCK for dry runs or dev")
    parser.add_argument("--split", choices=("test", "dev"), default="test",
                        help="test includes OOD and SITL staging; dev scores five worlds with seed 0")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them or writing files")
    args = parser.parse_args(argv)
    if not 1 <= args.j <= 6:
        parser.error("-j must be between 1 and 6")
    dev = args.split == "dev"
    if not (dev or args.dry_run) and args.lock.resolve() != LOCK_PATH:
        parser.error(f"The test phase requires {LOCK_PATH}")

    data = args.data.resolve()
    manifest = data / "worlds" / "manifest.lock"
    da2 = data / "da2" / "da2_locked.pt"
    seeds = SEEDS[:1] if dev else SEEDS
    python = sys.executable
    cpu = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"),
                        str(6 // args.j)) | {"CUDA_VISIBLE_DEVICES": ""}
    env = os.environ | cpu | {"DATA": str(data), "PY": python,
                              "PYTHONPATH": str(ROOT) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    cpu_prefix = ["env", *(f"{key}={value}" for key, value in cpu.items())]

    try:
        lock = validate_lock(json.loads(args.lock.read_text(encoding="utf-8")))
        dirs, err = lock["policy_dirs"], lock["err_dir"]
        if not args.dry_run:
            git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            verify_artifacts(lock, git, file_sha256(manifest), da2, Path(err))
            for system, paths in dirs.items():
                for seed in seeds:
                    verify_policy(lock, system, Path(paths[seed]), seed)
            if not dev:
                ids = json.loads(manifest.read_text(encoding="utf-8"))
                if sorted(wid for wid in ids if wid.startswith("test_"))[:30] != [f"test_{i:04d}" for i in range(30)]:
                    raise ValueError("Expected test_0000–test_0029 as the first 30 locked test IDs")

        sim = []
        for split in (("dev",) if dev else ("test", "ood")):
            pool = data / "worlds" / f"{split}_pool.pt"
            for system, policy in SIM_POLICIES.items():
                inputs = ("clean", "bridge", "gauss") if system == "bptt_gauss" else ("clean", "bridge")
                for seed in (SEEDS[:1] if system == "b1" else seeds):
                    for noise in inputs:
                        out = data / "runs" / "test" / "sim" / split / noise / system / f"s{seed}" / "results"
                        cmd = [python, "-m", "diffdodge.eval_sim", "--split", split, "--pool", str(pool),
                               "--manifest", str(manifest), "--system", system, "--train-seed", seed,
                               "--policy", dirs[policy][seed], "--device", "cpu", "--noise", noise,
                               "--out", str(out)]
                        if noise != "clean":
                            cmd += ["--err-dir", err]
                        sim.append(cmd + (["--limit", "5"] if dev else ["--unseal"]))

        jobs = {}
        queue = data / "queue_staged" / "test"
        if not dev:
            for system in ("oracle", "b1", "rgb_clean", "rgb_gauss", "rgb_bridge"):
                policy = "rgb_clean" if system == "b1" else system
                path = queue / f"{system}.job"
                jobs[path] = [python, "-m", "diffdodge_ros.eval", "--split", "test", "--unseal-test", "--resume",
                              "--manifest", str(manifest), "--systems", system, "--policy",
                              f"{policy}={dirs[policy]['0']}", "--da2", str(da2), "--err-dir", err,
                              "--limit", "30", "--t-max", "20", "--timeout", "200",
                              "--out", str(data / "runs" / "test" / "sitl" / system)]

        report = ["bash", str(ROOT / "scripts" / "evaluate_all.sh")]
        if args.dry_run:
            for cmd in sim:
                print(shlex.join(cpu_prefix + cmd))
            if jobs:
                print(shlex.join(["mkdir", "-p", str(queue)]))
            for path, cmd in jobs.items():
                print(f"printf '%s\\n' {shlex.quote(shlex.join(cmd))} > {shlex.quote(str(path))}")
            print(shlex.join(cpu_prefix + [f"DATA={data}", f"PY={python}", *report]))
            return

        def score(cmd):
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

        with ThreadPoolExecutor(max_workers=args.j) as workers:
            list(workers.map(score, sim))
        if jobs:
            queue.mkdir(parents=True, exist_ok=True)
        for path, cmd in jobs.items():
            pending = path.with_suffix(".tmp")
            pending.write_text(shlex.join(cmd) + "\n", encoding="utf-8")
            pending.replace(path)
        score(report)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
