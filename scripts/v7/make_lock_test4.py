#!/usr/bin/env python3
"""Sealed test4 gates (R15 §3; docs/PROTOCOL_test4.md §7).

G1, before any test4 world exists:  python scripts/v7/make_lock_test4.py --freeze-protocol
G2, after the worlds are generated: python scripts/v7/make_lock_test4.py --manifest $D/worlds_t4/manifest.lock
Before every later stage:           python scripts/v7/make_lock_test4.py --check
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diffdodge import lock_test4  # noqa: E402

D = Path("/home/sup/data/diffdodge")


def _publish(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-protocol", action="store_true", help="G1: record the protocol hash (once)")
    ap.add_argument("--check", action="store_true", help="verify protocol freeze, lock hashes and code list")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--policy", type=Path, default=D / "ckpt" / "v4c32_s0")
    ap.add_argument("--da2", type=Path, default=D / "da2" / "ft_v3b" / "best.pt")
    ap.add_argument("--margins", type=Path, default=D / "da2" / "conformal_ft_v3b_a02.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "LOCK_test4.json")
    a = ap.parse_args(argv)
    try:
        if a.freeze_protocol:
            print(lock_test4.freeze_protocol(ROOT).read_text(encoding="utf-8"), end="")
            return
        if a.check:
            lock_test4.check_sealed(ROOT, a.out)
            print("protocol, scorer and code unchanged since LOCK_test4")
            return
        if a.manifest is None:
            ap.error("--manifest is required")
        if a.out.exists():
            raise ValueError(f"{a.out} exists; the lock is created once")
        # validate every input before writing anything; the lock is published last
        text = lock_test4.code_list_text(ROOT)
        lock = lock_test4.build_lock(policy_dir=a.policy, da2=a.da2, margins=a.margins, manifest=a.manifest,
                                     code_list_sha=hashlib.sha256(text.encode()).hexdigest())
        _publish(ROOT / lock_test4.CODE_LIST, text)
        _publish(a.out, json.dumps(lock, indent=1) + "\n")
        lock_test4.check_sealed(ROOT, a.out)
        print(json.dumps(lock, indent=1))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"make_lock_test4: {error}")


if __name__ == "__main__":
    main()
