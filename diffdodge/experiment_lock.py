"""Hash and validate the inputs required to open the SITL test split."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
import re

SCHEMA = "dd-lock-v1"
POLICY_DIRS = {
    "oracle": "clean_s{seed}f",
    "rgb_clean": "clean_s{seed}f",
    "rgb_gauss": "gauss_s{seed}",
    "rgb_bridge": "bridge_s{seed}",
    "ppo": "ppo_s{seed}",
}
SEEDS = ("0", "1", "2")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bridge_version(err_dir):
    # v1 predates the version field.
    return json.loads((err_dir / "err.json").read_text(encoding="utf-8")).get("bridge_version", 1)


def validate_lock(lock):
    def hex_digest(value, length):
        return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value)

    if not isinstance(lock, dict) or lock.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA}")
    def absolute_path(value):
        return isinstance(value, str) and Path(value).is_absolute()

    for field in ("da2_sha", "err_model_sha", "err_json_sha", "test_manifest_sha"):
        if not hex_digest(lock.get(field), 64):
            raise ValueError(f"Invalid {field}")
    if not hex_digest(lock.get("git"), 40) and not hex_digest(lock.get("git"), 64):
        raise ValueError("Invalid git revision")
    locked_at = datetime.fromisoformat(lock["locked_at"])
    if locked_at.utcoffset() is None:
        raise ValueError("locked_at must include its UTC offset")
    if not absolute_path(lock.get("err_dir")):
        raise ValueError("Invalid err_dir")
    if type(lock.get("bridge_version")) is not int or lock["bridge_version"] < 1:
        raise ValueError("Invalid bridge_version")
    for field, valid in (("policy_sha", lambda value: hex_digest(value, 64)), ("policy_dirs", absolute_path)):
        policies = lock.get(field)
        if not isinstance(policies, dict) or set(policies) != POLICY_DIRS.keys():
            raise ValueError(f"Expected {field} for all learned systems")
        for system, seeds in policies.items():
            if (not isinstance(seeds, dict) or set(seeds) != set(SEEDS)
                    or not all(valid(value) for value in seeds.values())):
                raise ValueError(f"Invalid {field} for {system}")
        if policies["oracle"] != policies["rgb_clean"]:
            raise ValueError(f"Oracle and RGB-clean must lock the same {field} per seed")
    return lock


def verify_artifacts(lock, git, manifest_sha, da2, err_dir):
    if da2 in (None, "base"):
        raise ValueError("--da2 must point to the locked weights file for the sealed test")
    if err_dir.resolve() != Path(lock["err_dir"]):
        raise ValueError("err_dir does not match the sealed input")
    for field, value in (("git", git), ("test_manifest_sha", manifest_sha),
                         ("da2_sha", file_sha256(da2)),
                         ("err_model_sha", file_sha256(err_dir / "err_model.pt")),
                         ("err_json_sha", file_sha256(err_dir / "err.json"))):
        if lock[field] != value:
            raise ValueError(f"{field} does not match the sealed input")
    if lock["bridge_version"] != bridge_version(err_dir):
        raise ValueError("bridge_version does not match the sealed input")


def verify_policy(lock, system, policy, expected_seed=None):
    meta = json.loads((policy / "policy.json").read_text(encoding="utf-8"))
    seed = str(meta["seed"])
    if type(meta["seed"]) is not int or seed not in SEEDS or expected_seed not in (None, seed):
        raise ValueError(f"Invalid policy seed for {system}")
    if Path(lock["policy_dirs"][system][seed]) != policy.resolve():
        raise ValueError(f"policy_dirs does not match the sealed input for {system} seed {seed}")
    if lock["policy_sha"][system][seed] != file_sha256(policy / "best.pt"):
        raise ValueError(f"policy_sha does not match the sealed input for {system} seed {seed}")


def verify_test_lock(path, git, manifest_sha, da2, err_model, policies, systems, *, err_dir=None):
    try:
        lock = validate_lock(json.loads(path.read_text(encoding="utf-8")))
        if err_model is not None:
            if err_model.name != "err_model.pt" or (err_dir is not None and err_model.parent.resolve() != err_dir.resolve()):
                raise ValueError("--err-model must point to err_model.pt in err_dir")
            err_dir = err_model.parent
        verify_artifacts(lock, git, manifest_sha, da2, err_dir or Path(lock["err_dir"]))
        for system in systems:
            if system not in ("b1", "b2"):
                # rgb_ppo = the locked sim PPO policy run on DA2 depth in SITL
                verify_policy(lock, "ppo" if system == "rgb_ppo" else system, policies[system])
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Test split is sealed: invalid {path}: {error}") from error
