"""Sealed test4 lock (R15 §3; docs/PROTOCOL_test4.md §4, §6, §7).

Gate G1 freezes the protocol text (results/PROTOCOL_test4.sha256) before the worlds exist. Gate G2 builds
results/LOCK_test4.json once: the arm -> eval-label mapping, each arm's policy (weights and policy.json) / DA2 /
per-bin depth-margin table (file hash, alpha and the q values of that alpha), the run parameters, the protocol
and scorer hashes, and the hash of a sha256 list of the code that drives SITL. `verify_run` refuses any batch
whose command line, output directory or world list differs from what the protocol allows.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "dd-lock-test4-v2"
PROTOCOL = Path("docs/PROTOCOL_test4.md")
PROTOCOL_FROZEN = Path("results/PROTOCOL_test4.sha256")
SCORER = Path("scripts/v7/analyze_test4.py")
CODE_LIST = Path("results/LOCK_test4.code.sha256")
# arm (report name) -> eval.py system label; fixed by PROTOCOL_test4.md §4
ARMS = {"rgb_raw": "rgb_clean", "rgb_conf": "rgb_gauss", "oracle": "oracle"}
LABEL = {label: arm for arm, label in ARMS.items()}
RGB = ("rgb_raw", "rgb_conf")
ALPHA = "0.05"
RUN = dict(t_max=20.0, timeout=200.0, cmd_mode="acceleration", ekf_settle=2.0, log_io=1, block_size=10, seed=0,
           limit=100)
RULES = dict(z_ceil=4.0, lat_p95_rgb_ms=100.0, lat_p95_oracle_ms=30.0, alpha_test=0.05, n_worlds=100,
             max_attempts=3)
WORLD_IDS = tuple(f"test4_{i:04d}" for i in range(RULES["n_worlds"]))
# output directory name -> the eval labels that batch must run (PROTOCOL_test4 §6)
BATCHES = {"main": {"rgb_clean", "rgb_gauss", "oracle"}, "rerun_rgb": {"rgb_clean", "rgb_gauss"},
           "rerun_oracle": {"oracle"}}
# node.py / infer.py read these dev-only switches from the environment; v10 dev batches ran with none of them
FORBIDDEN_ENV = ("DD_CBF", "DD_ALT_SHIELD", "DD_DEVICE", "DD_SAVE_PAIRS", "DD_DA2_ARCH")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------- G1: protocol freeze
def freeze_protocol(root=ROOT):
    root = Path(root)
    out = root / PROTOCOL_FROZEN
    if out.exists():
        raise ValueError(f"{PROTOCOL_FROZEN} exists; the protocol is frozen once")
    out.write_text(f"{sha(root / PROTOCOL)}  {PROTOCOL.as_posix()}\n", encoding="utf-8")
    return out


def check_protocol_frozen(root=ROOT):
    root = Path(root)
    frozen = root / PROTOCOL_FROZEN
    if not frozen.is_file():
        raise ValueError(f"{PROTOCOL_FROZEN} missing: freeze the protocol (gate G1) before generating worlds")
    digest = frozen.read_text(encoding="utf-8").split()[0]
    if sha(root / PROTOCOL) != digest:
        raise ValueError(f"{PROTOCOL} changed after the G1 freeze")
    return digest


# ---------------------------------------------------------------- code list
def code_files(root=ROOT):
    """Code that drives a test4 batch: every .py under diffdodge/, diffdodge_ros/, scripts/ (minus scripts/real/,
    tests and caches) plus the SITL / runner shell scripts."""
    root = Path(root)
    files = []
    for top in ("diffdodge", "diffdodge_ros", "scripts"):
        for path in (root / top).rglob("*.py"):
            rel = path.relative_to(root)
            parts = rel.parts
            if "tests" in parts or "__pycache__" in parts or parts[:2] == ("scripts", "real"):
                continue
            files.append(rel)
    for pattern in ("scripts/v3/*.sh", "scripts/v7/run_test4.sh", "diffdodge_ros/scripts/*.sh"):
        files.extend(p.relative_to(root) for p in root.glob(pattern))
    return sorted(set(files))


def code_list_text(root=ROOT):
    root = Path(root)
    return "".join(f"{sha(root / rel)}  {rel.as_posix()}\n" for rel in code_files(root))


def check_code_list(root=ROOT, expected_sha=None):
    """Raise unless the code list is nonempty, names exactly code_files(), matches every file, and (when given)
    hashes to the value recorded in LOCK_test4.json."""
    root = Path(root)
    path = root / CODE_LIST
    if expected_sha is not None and sha(path) != expected_sha:
        raise ValueError(f"{CODE_LIST} differs from the one sealed in LOCK_test4")
    listed, bad = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        listed.add(rel)
        target = root / rel
        if not target.is_file() or sha(target) != digest:
            bad.append(rel)
    current = {rel.as_posix() for rel in code_files(root)}
    if not listed:
        raise ValueError(f"{CODE_LIST} is empty")
    bad += sorted(current - listed)   # new code files in frozen directories
    if bad:
        raise ValueError(f"code changed since LOCK_test4: {', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")


def check_sealed(root=ROOT, lock_path=None):
    """Full re-check used before every stage: frozen protocol, lock hashes of protocol / scorer / code list."""
    root = Path(root)
    lock = json.loads((root / "results/LOCK_test4.json" if lock_path is None else Path(lock_path))
                      .read_text(encoding="utf-8"))
    errors = _static_errors(lock, root)
    if errors:
        raise ValueError("LOCK_test4 refused: " + "; ".join(errors))
    return lock


# ---------------------------------------------------------------- G2: build the lock
def _policy_entry(policy_dir):
    policy_dir = Path(policy_dir).resolve()
    meta = json.loads((policy_dir / "policy.json").read_text(encoding="utf-8"))
    return dict(policy_dir=str(policy_dir), policy_file_sha=sha(policy_dir / "best.pt"),
                policy_json_sha=sha(policy_dir / "policy.json"), policy_state_sha=meta["sha256"],
                train_seed=meta["seed"])


def _margin_entry(path, alpha):
    path = Path(path).resolve()
    table = json.loads(path.read_text(encoding="utf-8"))
    q = [float(x) for x in table[alpha]]
    if len(q) != len(table["bins"]) - 1 or any(b > a + 1e-9 for a, b in zip(q, q[1:])) or any(x < 1 for x in q):
        raise ValueError("depth margins must be >= 1, non-increasing and one per bin")
    return dict(file=str(path), file_sha=sha(path), alpha=alpha, bins=[float(b) for b in table["bins"]], q=q)


def build_lock(*, policy_dir, da2, margins, manifest, root=ROOT, git=None, code_list_sha=None):
    """Return the LOCK_test4 dict (pure: writes nothing). Needs the frozen protocol; code_list_sha defaults to the
    hash of the code list on disk."""
    root = Path(root)
    protocol_sha = check_protocol_frozen(root)
    world_ids = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if sorted(world_ids) != list(WORLD_IDS):
        raise ValueError("manifest must hold exactly test4_0000..test4_0099")
    da2 = Path(da2).resolve()
    policy = _policy_entry(policy_dir)
    rgb = dict(da2=str(da2), da2_sha=sha(da2))
    arms = {
        "rgb_raw": dict(label=ARMS["rgb_raw"], **policy, **rgb, margin=None),
        "rgb_conf": dict(label=ARMS["rgb_conf"], **policy, **rgb, margin=_margin_entry(margins, ALPHA)),
        "oracle": dict(label=ARMS["oracle"], **policy, da2=None, da2_sha=None, margin=None),
    }
    if git is None:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return dict(schema=SCHEMA, arms=arms, arm_map_sha=canonical_sha(arms), run=dict(RUN), rules=dict(RULES),
                protocol_sha=protocol_sha, scorer_sha=sha(root / SCORER),
                code_list_sha=code_list_sha or sha(root / CODE_LIST), test_manifest_sha=sha(manifest),
                test_manifest=str(Path(manifest).resolve()), git=git,
                locked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


# ---------------------------------------------------------------- result rows and §6 rerun lists
def load_rows(root, labels=None, lock=None):
    """{arm: {world_id: row}} for one eval output dir. Refuses foreign rows and duplicate keys; with `lock`, also
    rows whose manifest, policy or DA2 identity differs from LOCK_test4."""
    out = {arm: {} for arm in ARMS}
    arms = {arm["label"]: arm for arm in lock["arms"].values()} if lock else {}
    for path in sorted(Path(root).glob("results/*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        label, world = row.get("system"), row.get("world_id")
        if row.get("split") != "test4" or label not in LABEL or world not in WORLD_IDS \
                or (labels is not None and label not in labels) or path.stem != f"{world}__{label}":
            raise ValueError(f"{path}: not a row of this test4 batch")
        if lock is not None and (row.get("manifest_sha") != lock["test_manifest_sha"]
                                 or row.get("policy_sha") != arms[label]["policy_state_sha"]
                                 or row.get("da2_sha") != arms[label]["da2_sha"]):
            raise ValueError(f"{path}: manifest / policy / DA2 of this row differ from LOCK_test4")
        if world in out[LABEL[label]]:
            raise ValueError(f"{path}: duplicate result for {world} / {label}")
        out[LABEL[label]][world] = row
    return out


def check_complete(rows, worlds, labels):
    missing = [f"{w}/{label}" for label in sorted(labels) for w in sorted(worlds) if w not in rows[LABEL[label]]]
    if missing:
        raise ValueError(f"incomplete batch: {len(missing)} rows missing (e.g. {', '.join(missing[:3])})")


def overloaded(arm, row):
    """§6 overload flag; infra_error rows are never 'overloaded' (they are excluded instead)."""
    limit = RULES["lat_p95_oracle_ms"] if arm == "oracle" else RULES["lat_p95_rgb_ms"]
    lat = row.get("lat_p95")
    return row["outcome"] != "infra_error" and (lat is None or lat > limit)


def rerun_lists(main):
    """§6 from a complete first pass, using latency / infra status only. An RGB pair with an infra_error row is
    excluded (never rerun); otherwise it is rerun if either run is overloaded."""
    rgb = sorted(w for w in WORLD_IDS
                 if not any(main[a][w]["outcome"] == "infra_error" for a in RGB)
                 and any(overloaded(a, main[a][w]) for a in RGB))
    oracle = sorted(w for w in WORLD_IDS if overloaded("oracle", main["oracle"][w]))
    return rgb, oracle


def expected_batch(out, lock):
    """The labels and world list the protocol allows for output dir `out` (siblings: main, rerun_*)."""
    out = Path(out)
    if out.name not in BATCHES:
        raise ValueError(f"test4 output dir must be named one of {sorted(BATCHES)}, got {out.name!r}")
    if out.name == "main":
        return BATCHES["main"], set(WORLD_IDS)
    main = load_rows(out.parent / "main", BATCHES["main"], lock)
    check_complete(main, WORLD_IDS, BATCHES["main"])
    rgb, oracle = rerun_lists(main)
    worlds = set(rgb if out.name == "rerun_rgb" else oracle)
    if not worlds:
        raise ValueError(f"{out.name}: the first pass needs no rerun")
    return BATCHES[out.name], worlds


# ---------------------------------------------------------------- verification
def _static_errors(lock, root):
    errors = []
    if lock.get("schema") != SCHEMA:
        errors.append("schema")
    if canonical_sha(lock.get("arms")) != lock.get("arm_map_sha"):
        errors.append("arm map edited after locking")
    if {name: arm["label"] for name, arm in lock.get("arms", {}).items()} != ARMS:
        errors.append("arm -> label mapping differs from PROTOCOL_test4 §4")
    try:
        if check_protocol_frozen(root) != lock.get("protocol_sha"):
            errors.append("protocol differs from the G1 freeze")
    except (OSError, ValueError) as error:
        errors.append(str(error))
    for key, rel in (("scorer_sha", SCORER), ("code_list_sha", CODE_LIST)):
        if not (root / rel).is_file() or sha(root / rel) != lock.get(key):
            errors.append(f"{rel} changed")
    if not errors:
        try:
            check_code_list(root, lock["code_list_sha"])
        except (OSError, ValueError) as error:
            errors.append(str(error))
    return errors


def verify_run(lock, *, manifest_sha, systems, policies, da2, margins, run, out, only_worlds=None,
               root=ROOT, env=None, extra=None):
    """Refuse a test4 batch unless it matches the lock and the protocol exactly.

    systems: eval labels of this batch; policies: label -> policy dir; da2: --da2 path; margins: label ->
    "FILE:ALPHA" (--depth-conformal-for); run: dict with every RUN key; out: --out (main / rerun_rgb /
    rerun_oracle); only_worlds: world IDs of --only-worlds or None; extra: other dev-only options in use.
    """
    root = Path(root)
    env = os.environ if env is None else env
    errors = _static_errors(lock, root)
    arms = {arm["label"]: arm for arm in lock.get("arms", {}).values()}
    if lock.get("test_manifest_sha") != manifest_sha:
        errors.append("test4 manifest")
    try:
        labels, worlds = expected_batch(out, lock)
        if set(systems) != labels or len(systems) != len(set(systems)):
            errors.append(f"{Path(out).name} must run {sorted(labels)}, got {sorted(systems)}")
        if Path(out).name == "main" and only_worlds is not None:
            errors.append("the first pass runs every world (no --only-worlds)")
        if Path(out).name != "main" and set(only_worlds or ()) != worlds:
            errors.append(f"{Path(out).name}: --only-worlds must list exactly the §6 rerun worlds")
    except (OSError, ValueError, KeyError) as error:
        errors.append(str(error))
    for label in systems:
        arm = arms.get(label)
        if arm is None:
            continue
        policy = policies.get(label)
        if policy is None or Path(policy).resolve() != Path(arm["policy_dir"]) \
                or sha(Path(policy) / "best.pt") != arm["policy_file_sha"] \
                or sha(Path(policy) / "policy.json") != arm["policy_json_sha"]:
            errors.append(f"{label}: policy")
        if arm["da2_sha"] is not None and (da2 is None or not Path(da2).is_file() or sha(da2) != arm["da2_sha"]):
            errors.append(f"{label}: DA2")
        want, got = arm["margin"], margins.get(label)
        if want is None:
            if got is not None:
                errors.append(f"{label}: depth margin not in lock")
        else:
            path, _, alpha = (got or "").rpartition(":")
            if not got or Path(path).resolve() != Path(want["file"]) or alpha != want["alpha"]:
                errors.append(f"{label}: depth margin file / alpha")
            elif sha(path) != want["file_sha"]:
                errors.append(f"{label}: depth margin file content")
            else:
                table = json.loads(Path(path).read_text(encoding="utf-8"))
                if [float(x) for x in table[alpha]] != want["q"] or [float(b) for b in table["bins"]] != want["bins"]:
                    errors.append(f"{label}: depth margin values")
    if set(margins) - set(systems):
        errors.append("depth margin for a system outside this batch")
    for key, value in lock.get("run", {}).items():
        if key not in run or run[key] != value:
            errors.append(f"run parameter {key}={run.get(key)!r} (lock {value!r})")
    if extra:
        errors.append(f"dev-only options on test4: {', '.join(sorted(extra))}")
    for key in FORBIDDEN_ENV:
        if env.get(key):
            errors.append(f"{key} is set")
    if env.get("DD_DILATE_UP", "0") not in ("", "0"):
        errors.append("DD_DILATE_UP is set")
    if errors:
        raise ValueError("LOCK_test4 refused: " + "; ".join(errors))
