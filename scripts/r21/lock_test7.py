"""test7 lock (docs/PROTOCOL_test7.md, G1 and G2); same mechanics as scripts/r20/lock_test6.py.

  python -m scripts.r21.lock_test7 --freeze-protocol   # G1, once, after the dev gates and before the worlds
  python -m scripts.r21.lock_test7 --check-protocol    # G1 still holds (make_test7 calls it)
  python -m scripts.r21.lock_test7 --lock              # G2, once, after the worlds, before the first test7 run
  python -m scripts.r21.lock_test7 --check             # everything still matches LOCK_test7.json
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
PROTOCOL = Path("docs/PROTOCOL_test7.md")
FROZEN = Path("results/PROTOCOL_test7.sha256")
LOCK = Path("results/LOCK_test7.json")
MANIFEST = D / "worlds_test7/manifest.lock"
POLICIES = {"r19_camz26c38_s0": D / "ckpt/r19_camz26c38_s0", "r21_A_v5": D / "ckpt/r21_A_v5", "r21_B_v5": D / "ckpt/r21_B_v5"}
NETS = {"da2_ft_v3b": D / "da2/ft_v3b/best.pt", "r21_B": D / "da2/r21_B/best.pt"}
MARGIN = D / "da2/conformal_ft_v3b_a02.json"
ARMS = {"rgb_ppo": ("r19_camz26c38_s0", "da2_ft_v3b", "0.1"),     # current RGB system
        "rgb_gauss": ("r21_A_v5", "da2_ft_v3b", "0.1"),           # rung A: speed policy baked at 5 m/s, same network and margin
        "rgb_e2e": ("r21_B_v5", "r21_B", None)}                   # rung B: picture -> acceleration trained end to end, no margin
RUN = dict(t_max=20.0, timeout=200.0, cmd_mode="acceleration", ekf_settle=2.0, log_io=1, block_size=10, seed=0,
           limit=200, split="dev", pair_depth=0)
RULES = dict(z_ceil=4.0, lat_p95_rgb_ms=100.0, family_alpha=0.05, correction="holm", n_worlds=200, seeds=[830000, 830200])
EXTRA = ("scripts/analyze_test2.py", "scripts/v7/analyze_test4.py", "scripts/v7/conformal_depth.py",
         "scripts/r19/analyze_devI.py", "scripts/r19/ext_cpu.py", "scripts/r21/ext_load.py", "scripts/r21/last_lat.py",
         "scripts/r21/tinygrid_h.py", "scripts/r21/node_e2e.py", "scripts/r21/eval_e2e.py", "scripts/r21/bake_speed.py",
         "scripts/r21/lock_test7.py", "scripts/r21/make_test7.py", "scripts/r21/rerun_lists7.py", "scripts/r21/analyze_test7.py",
         "scripts/r21/sitl_e2e.sh", "scripts/r21/gated_batch.sh", "scripts/r21/run_test7.sh", "docs/PROTOCOL_test7_sai_lech.md")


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
    margin = json.loads(MARGIN.read_text())
    return dict(
        schema="dd-lock-test7-v1",
        protocol_sha=check_protocol(),
        manifest_sha=sha(MANIFEST),
        policies={k: dict(best_pt=sha(v / "best.pt"), policy_json=sha(v / "policy.json"),
                          weights_sha=json.loads((v / "policy.json").read_text())["sha256"]) for k, v in POLICIES.items()},
        nets={k: dict(weights=sha(v), meta=sha(v.parent / "meta.json") if (v.parent / "meta.json").is_file() else None) for k, v in NETS.items()},
        margin=dict(file_sha=sha(MARGIN), q=margin["0.1"], bins=margin["bins"]),
        arms={k: dict(policy=p, net=n, alpha=a) for k, (p, n, a) in ARMS.items()},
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
            raise SystemExit("LOCK_test7 mismatch: " + ", ".join(bad[:10]))
        print("LOCK_test7 ok")


if __name__ == "__main__":
    sys.exit(main())
