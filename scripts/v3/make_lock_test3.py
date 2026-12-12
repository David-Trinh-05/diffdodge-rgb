#!/usr/bin/env python3
"""results/LOCK_test3.json (docs/PROTOCOL_test3.md): deployed-seed selection on dev + hashes of every artifact used."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deployed(ckpt, pattern):
    """Protocol rule: seed with the highest best_dev_rate on dev, ties -> lowest seed."""
    rows = []
    for seed in (0, 1, 2):
        d = ckpt / pattern.format(seed=seed)
        meta = json.loads((d / "policy.json").read_text())
        assert meta["seed"] == seed, d
        rows.append((-float(meta["best_dev_rate"]), seed, d))
    rows.sort()
    return rows[0][2], {r[1]: -r[0] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/home/sup/data/diffdodge"))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "LOCK_test3.json")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; the lock is created once")
    ck = a.data / "ckpt"
    bptt, bptt_dev = deployed(ck, "bptt3_s{seed}")
    ppo, ppo_dev = deployed(ck, "ppo3off_s{seed}")
    dirs = {f"bptt3_s{s}": ck / f"bptt3_s{s}" for s in (0, 1, 2)} | {f"ppo3off_s{s}": ck / f"ppo3off_s{s}" for s in (0, 1, 2)}
    dirs |= {"deployed_bptt": bptt, "deployed_ppo": ppo, "rgb_v2_clean_s0f": ck / "clean_s0f"}
    lock = dict(schema="dd-lock-test3-v1",
                protocol_sha=sha(ROOT / "docs" / "PROTOCOL_test3.md"),
                policy_dirs={k: str(v) for k, v in dirs.items()},
                policy_sha={k: sha(v / "best.pt") for k, v in dirs.items()},
                best_dev_rate=dict(bptt=bptt_dev, ppo=ppo_dev),
                da2_sha={"ft_v3b": sha(a.data / "da2" / "ft_v3b" / "best.pt"), "locked": sha(a.data / "da2" / "da2_locked.pt")},
                test_manifest_sha=sha(a.manifest),
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                locked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    a.out.write_text(json.dumps(lock, indent=1) + "\n")
    print(json.dumps(lock, indent=1))


if __name__ == "__main__":
    main()
