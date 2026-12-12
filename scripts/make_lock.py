#!/usr/bin/env python3
"""Create results/LOCK.json from the completed DiffDodge experiment artifacts."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from diffdodge.experiment_lock import POLICY_DIRS, SCHEMA, SEEDS, bridge_version, file_sha256, validate_lock


def make_lock(data, bridge_pattern=POLICY_DIRS["rgb_bridge"], err_dir=None, manifest=None, split="test", ppo_pattern=None):
    manifest = manifest or data / "worlds" / "manifest.lock"
    if not any(key.startswith(f"{split}_") for key in json.loads(manifest.read_text(encoding="utf-8"))):
        raise ValueError(f"No {split} worlds in {manifest}")
    hashes = {}
    policies = {}
    policy_dirs = {}
    err_dir = (err_dir or data / "err").resolve()
    for system, pattern in (POLICY_DIRS | {"rgb_bridge": bridge_pattern, "ppo": ppo_pattern or POLICY_DIRS["ppo"]}).items():
        policies[system] = {}
        policy_dirs[system] = {}
        for seed in SEEDS:
            policy = (data / "ckpt" / pattern.format(seed=seed)).resolve()
            if policy not in hashes:
                meta = json.loads((policy / "policy.json").read_text(encoding="utf-8"))
                if type(meta["seed"]) is not int:
                    raise ValueError(f"Unexpected seed in {policy / 'policy.json'}")
                hashes[policy] = (meta["seed"], file_sha256(policy / "best.pt"))
            actual_seed, policies[system][seed] = hashes[policy]
            if actual_seed != int(seed):
                raise ValueError(f"Unexpected seed in {policy / 'policy.json'}")
            policy_dirs[system][seed] = str(policy)
    return validate_lock(dict(schema=SCHEMA, policy_sha=policies, policy_dirs=policy_dirs,
                              da2_sha=file_sha256(data / "da2" / "da2_locked.pt"),
                              err_dir=str(err_dir), bridge_version=bridge_version(err_dir),
                              err_model_sha=file_sha256(err_dir / "err_model.pt"),
                              err_json_sha=file_sha256(err_dir / "err.json"),
                              test_manifest_sha=file_sha256(manifest),
                              git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                              locked_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("DATA", "/home/sup/data/diffdodge")))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "LOCK.json")
    parser.add_argument("--bridge-pattern", default=POLICY_DIRS["rgb_bridge"], help="Bridge directory pattern under ckpt")
    parser.add_argument("--err-dir", type=Path, help="Error-model directory (default: DATA/err)")
    parser.add_argument("--manifest", type=Path, help="Manifest holding the sealed split (default: DATA/worlds/manifest.lock)")
    parser.add_argument("--split", default="test", choices=("test", "test2"))
    parser.add_argument("--ppo-pattern", help="PPO directory pattern under ckpt (default: ppo_s{seed})")
    args = parser.parse_args(argv)
    try:
        payload = json.dumps(make_lock(args.data, args.bridge_pattern, args.err_dir, args.manifest, args.split, args.ppo_pattern), indent=2) + "\n"
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, ValueError, TypeError, LookupError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
