"""test5 lock (docs/PROTOCOL_test5.md, G1 and G2).

  python -m scripts.r19.lock_test5 --freeze-protocol   # G1, once, before devI results and before the worlds
  python -m scripts.r19.lock_test5 --check-protocol    # G1 still holds (make_test5 calls it)
  python -m scripts.r19.lock_test5 --lock              # G2, once, after the worlds, before the first run
  python -m scripts.r19.lock_test5 --check             # everything still matches LOCK_test5.json
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
D = Path("/home/sup/data/diffdodge")
PROTOCOL = Path("docs/PROTOCOL_test5.md")
FROZEN = Path("results/PROTOCOL_test5.sha256")
LOCK = Path("results/LOCK_test5.json")
MANIFEST = D / "worlds_test5/manifest.lock"
POLICIES = {"v4c32_s0": D / "ckpt/v4c32_s0", "r19_camz26c38_s0": D / "ckpt/r19_camz26c38_s0"}
DA2 = D / "da2/ft_v3b/best.pt"
MARGINS = D / "da2/conformal_ft_v3b_a02.json"
ARMS = {"oracle_x": ("v4c32_s0", "gazebo", None), "oracle": ("r19_camz26c38_s0", "gazebo", None),
        "rgb_gauss": ("v4c32_s0", "da2", "0.05"), "rgb_ppo": ("r19_camz26c38_s0", "da2", "0.1")}
RUN = dict(t_max=20.0, timeout=200.0, cmd_mode="acceleration", ekf_settle=2.0, log_io=1, block_size=10, seed=0,
           limit=100, split="dev")
RULES = dict(z_ceil=4.0, lat_p95_rgb_ms=100.0, lat_p95_oracle_ms=30.0, family_alpha=0.05, holm=True, n_worlds=100)
EXTRA = ("scripts/v3/sitl_dev.sh", "scripts/analyze_test2.py", "scripts/v7/analyze_test4.py",
         "scripts/r19/analyze_devI.py", "scripts/r19/lock_test5.py", "scripts/r19/make_test5.py",
         "scripts/r19/sitl_test5.sh", "scripts/r19/rerun_test5.sh", "scripts/r19/run_set.sh",
         "scripts/r19/gated_batch.sh", "scripts/r19/ext_cpu.py", "scripts/r19/rerun_lists.py")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files():
    files = set()
    for top in ("diffdodge", "diffdodge_ros"):
        for p in (ROOT / top).rglob("*.py"):
            rel = p.relative_to(ROOT)
            if "tests" not in rel.parts and "__pycache__" not in rel.parts:
                files.add(rel.as_posix())
    files |= {p.relative_to(ROOT).as_posix() for p in ROOT.glob("diffdodge_ros/scripts/*.sh")}
    files |= set(EXTRA)
    return sorted(files)


def check_protocol():
    if not (ROOT / FROZEN).is_file():
        raise SystemExit(f"{FROZEN} missing: freeze the protocol first (G1)")
    want = (ROOT / FROZEN).read_text().split()[0]
    if sha(ROOT / PROTOCOL) != want:
        raise SystemExit(f"{PROTOCOL} differs from the frozen hash in {FROZEN}")
    return want


def build():
    margins = json.loads(MARGINS.read_text())
    return dict(
        schema="dd-lock-test5-v1",
        protocol_sha=check_protocol(),
        manifest_sha=sha(MANIFEST),
        policies={k: dict(best_pt=sha(v / "best.pt"), policy_json=sha(v / "policy.json"),
                          weights_sha=json.loads((v / "policy.json").read_text())["sha256"]) for k, v in POLICIES.items()},
        da2_sha=sha(DA2),
        margins=dict(file_sha=sha(MARGINS), q={a: margins[a] for a in ("0.05", "0.1")}, bins=margins["bins"]),
        arms={k: dict(policy=p, depth=d, alpha=a) for k, (p, d, a) in ARMS.items()},
        run=RUN, rules=RULES,
        code={rel: sha(ROOT / rel) for rel in code_files()},
    )


def compare(lock, now):
    bad = []
    for key in sorted(set(lock) | set(now)):
        if key in ("code", "created", "git"):
            continue
        if lock.get(key) != now.get(key):
            bad.append(key)
    lc, nc = lock.get("code", {}), now.get("code", {})
    bad += [f"code:{f}" for f in sorted(set(lc) | set(nc)) if lc.get(f) != nc.get(f)]
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze-protocol", action="store_true")
    g.add_argument("--check-protocol", action="store_true")
    g.add_argument("--lock", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.freeze_protocol:
        if (ROOT / FROZEN).exists():
            raise SystemExit(f"{FROZEN} exists; the protocol is frozen once")
        (ROOT / FROZEN).write_text(f"{sha(ROOT / PROTOCOL)}  {PROTOCOL.as_posix()}\n", encoding="utf-8")
        print((ROOT / FROZEN).read_text().strip())
    elif a.check_protocol:
        print("protocol frozen:", check_protocol())
    elif a.lock:
        if (ROOT / LOCK).exists():
            raise SystemExit(f"{LOCK} exists; the lock is built once")
        lock = build()
        lock["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        lock["git"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
        (ROOT / LOCK).write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{LOCK} sha256 {sha(ROOT / LOCK)} ({len(lock['code'])} code files)")
    else:
        if not (ROOT / LOCK).is_file():
            raise SystemExit(f"{LOCK} missing (G2 not done)")
        bad = compare(json.loads((ROOT / LOCK).read_text()), build())
        if bad:
            raise SystemExit("LOCK_test5 mismatch: " + ", ".join(bad[:10]))
        print("LOCK_test5 ok")


if __name__ == "__main__":
    sys.exit(main())
