"""test6 lock (docs/PROTOCOL_test6.md, G1 and G2); same mechanics as scripts/r19/lock_test5.py.

  python -m scripts.r20.lock_test6 --freeze-protocol   # G1, once, before any SITL run of the new arm and the worlds
  python -m scripts.r20.lock_test6 --check-protocol    # G1 still holds (make_test6 calls it)
  python -m scripts.r20.lock_test6 --lock              # G2, once, after the worlds, before the first test6 run
  python -m scripts.r20.lock_test6 --check             # everything still matches LOCK_test6.json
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
PROTOCOL = Path("docs/PROTOCOL_test6.md")
FROZEN = Path("results/PROTOCOL_test6.sha256")
LOCK = Path("results/LOCK_test6.json")
MANIFEST = D / "worlds_test6/manifest.lock"
POLICIES = {"r19_camz26c38_s0": D / "ckpt/r19_camz26c38_s0"}
DA2 = D / "da2/ft_v3b/best.pt"
MARGINS = {"stored": D / "da2/conformal_ft_v3b_a02.json", "anchor": D / "da2/conformal_ft_v3b_anchor150.json"}
ARMS = {"rgb_ppo": ("r19_camz26c38_s0", "da2", "stored", "0.1"),
        "rgb_anchor": ("r19_camz26c38_s0", "da2+vio_anchor", "anchor", "0.1")}
RUN = dict(t_max=20.0, timeout=200.0, cmd_mode="acceleration", ekf_settle=2.0, log_io=1, block_size=10, seed=0,
           limit=200, split="dev", pair_depth=1)
RULES = dict(z_ceil=4.0, lat_p95_rgb_ms=100.0, ni_margin=0.10, superiority_alpha=0.05, fixed_sequence=True,
             n_worlds=200, seeds=[820000, 820200])
EXTRA = ("scripts/analyze_test2.py", "scripts/v7/analyze_test4.py", "scripts/v7/conformal_depth.py",
         "scripts/r19/analyze_devI.py", "scripts/r19/ext_cpu.py", "scripts/real/void_anchor_analyze.py",
         "scripts/r20/anchor.py", "scripts/r20/node_anchor.py", "scripts/r20/eval_anchor.py",
         "scripts/r20/calib_anchor.py", "scripts/r20/check_anchor.py", "scripts/r20/lock_test6.py",
         "scripts/r20/make_test6.py", "scripts/r20/rerun_lists6.py", "scripts/r20/analyze_test6.py",
         "scripts/r20/sitl_anchor.sh", "scripts/r20/gated_batch.sh", "scripts/r20/run_test6.sh",
         "docs/PROTOCOL_test6_sai_lech.md")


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
    from scripts.r20.anchor import CONFIG
    margins = {k: json.loads(v.read_text()) for k, v in MARGINS.items()}
    return dict(
        schema="dd-lock-test6-v1",
        protocol_sha=check_protocol(),
        manifest_sha=sha(MANIFEST),
        policies={k: dict(best_pt=sha(v / "best.pt"), policy_json=sha(v / "policy.json"),
                          weights_sha=json.loads((v / "policy.json").read_text())["sha256"]) for k, v in POLICIES.items()},
        da2_sha=sha(DA2),
        margins={k: dict(file_sha=sha(MARGINS[k]), q=m["0.1"], bins=m["bins"]) for k, m in margins.items()},
        anchor=CONFIG,
        arms={k: dict(policy=p, depth=d, margins=m, alpha=a) for k, (p, d, m, a) in ARMS.items()},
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
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (ROOT / FROZEN).write_text(f"{sha(ROOT / PROTOCOL)}  {PROTOCOL.as_posix()}  frozen {stamp}\n", encoding="utf-8")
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
            raise SystemExit("LOCK_test6 mismatch: " + ", ".join(bad[:10]))
        print("LOCK_test6 ok")


if __name__ == "__main__":
    sys.exit(main())
