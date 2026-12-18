"""Replay the scoring decisions from compact test4 SITL records."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from diffdodge.lock_test4 import ARMS, RGB, RULES, WORLD_IDS, overloaded, rerun_lists, sha
from scripts.v7.analyze_test4 import final_rows, load_all, summarize, z_max

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/replay"
COLLISIONS = {"frontal", "overhead", "side_seen", "side_unseen", "ground"}


def extract(root, lock_path, failure_path):
    """Read existing scored attempts only. Never schedule or modify flights."""
    lock = json.loads(lock_path.read_text())
    if sha(ROOT / "scripts/v7/analyze_test4.py") != lock["scorer_sha"] or lock["rules"] != RULES:
        raise ValueError("scorer or rules differ from the recorded study")
    paths = [root / key for key in ("main", "rerun_rgb", "rerun_oracle")]
    main, _, _, reruns = load_all(*paths, lock)
    labels, _, _ = final_rows(*paths, lock)
    failure = {(r["batch"], r["run_id"]): r for r in json.loads(failure_path.read_text())["runs"]}
    records = []
    for batch, rows in [(paths[0], main), *reruns.values()]:
        for arm, by_world in rows.items():
            for world, r in by_world.items():
                event = failure.get((batch.name, r["run_id"]))
                if r["outcome"] in ("timeout", "collision"):
                    if not event or event["outcome"] != r["outcome"]:
                        raise ValueError(f"missing failure record for {world}")
                records.append(dict(batch=batch.name, world=world, arm=arm, outcome=r["outcome"],
                                    lat_p95=r.get("lat_p95"), max_z=z_max(batch, r),
                                    category=event["class"] if event else None,
                                    end_z=event["z_m"] if event else None,
                                    speed_xy=event["horizontal_speed_mps"] if event else None))
    if score(records)["labels"] != labels:
        raise ValueError("compact and original scorers disagree")
    return records


def label(r):
    if r["outcome"] == "success":
        return "success" if r["max_z"] is not None and r["max_z"] <= RULES["z_ceil"] else "ceiling"
    return r["outcome"]


def score(records):
    by_key = {}
    for row in records:
        key = row["batch"], row["world"], row["arm"]
        if key in by_key:
            raise ValueError("duplicate record")
        if row["outcome"] not in ("success", "collision", "timeout", "infra_error", "safety_abort"):
            raise ValueError("unknown outcome")
        expected = {"collision": COLLISIONS, "timeout": {"timeout"}}.get(row["outcome"], {None})
        if row["category"] not in expected:
            raise ValueError("invalid failure category")
        for metric in ("lat_p95", "max_z", "end_z", "speed_xy"):
            if row[metric] is not None and not math.isfinite(row[metric]):
                raise ValueError("nonfinite metric")
        if row["outcome"] == "timeout" and None in (row["speed_xy"], row["end_z"]):
            raise ValueError("missing timeout diagnostics")
        by_key[key] = row
    keys = {("main", w, a) for w in WORLD_IDS for a in ARMS}
    if not keys.issubset(by_key):
        raise ValueError("missing first pass")
    main = {a: {w: by_key["main", w, a] for w in WORLD_IDS} for a in ARMS}
    rgb, oracle = rerun_lists(main)
    keys.update(("rerun_rgb", w, a) for w in rgb for a in RGB)
    keys.update(("rerun_oracle", w, "oracle") for w in oracle)
    if keys != set(by_key):
        raise ValueError("reruns must match latency flags")
    labels = {w: {} for w in WORLD_IDS}
    selected = []
    first = {}
    for w in WORLD_IDS:
        if all(main[a][w]["outcome"] != "infra_error" for a in RGB):
            first[w] = {a: label(main[a][w]) for a in RGB}
        for arms, reruns, name in ((RGB, rgb, "rerun_rgb"), (("oracle",), oracle, "rerun_oracle")):
            group = [by_key[name if w in reruns else "main", w, a] for a in arms]
            if any(r["outcome"] == "infra_error" or overloaded(r["arm"], r) for r in group):
                continue
            for r in group:
                labels[w][r["arm"]] = label(r)
                selected.append(r)
    pairs = [e for e in labels.values() if "rgb_raw" in e]
    changes = Counter(e["rgb_raw"] + " -> " + e["rgb_conf"] for e in pairs)
    diagnostics = {}
    for arm in ARMS:
        flights = [r for r in selected if r["arm"] == arm]
        timeouts = [r for r in flights if r["category"] == "timeout"]
        diagnostics[arm] = dict(collisions=Counter(r["category"] for r in flights if r["category"] in COLLISIONS),
                                slow_high=sum(r["end_z"] >= 2.5 and r["speed_xy"] < 0.25 for r in timeouts),
                                timeouts=len(timeouts))
    common = [e for e in labels.values() if len(e) == 3]
    return dict(labels=labels, primary=summarize(labels), first=summarize(first),
                reruns=dict(rgb=rgb, oracle=oracle), transitions=changes, diagnostics=diagnostics,
                common=dict(n=len(common), **{a: sum(e[a]=="success" for e in common) for a in ARMS}))


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", nargs=3, type=Path, metavar=("RUNS", "LOCK", "FAILURES"))
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    rows = args.out / "flights.jsonl"
    expected = args.out / "paired.json"
    if args.extract:
        records = extract(*args.extract)
        args.out.mkdir(exist_ok=True, parents=True)
        rows.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in records))
        write_json(expected, score(records))
    result = score(read_rows(rows))
    if json.loads(json.dumps(result)) != json.loads(expected.read_text()):
        raise SystemExit("saved summary differs from the scored records")
    print(json.dumps({k:v for k,v in result.items() if k not in ("labels", "reruns")}, indent=2))
