"""Paired non-inferiority of system B vs reference A in one batch (BOARD 13/12 14:00, devH).

Success = outcome success and max z <= 4 m (same rule as paired_filtered.py). Pairs where either run has
lat_p95 > 100 ms are reported separately (load rule). Difference d = p_B - p_A; the one-sided 95 % lower
bound uses the Tango score interval for paired proportions (Wald shown for reference). B is non-inferior
when the lower bound > -margin.

python scripts/v7/noninf.py RUN_DIR LABEL_A LABEL_B [--margin 0.10]
"""
import argparse, glob, json, sys
from math import sqrt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_test2 import sitl_trace_z  # noqa: E402

Z95 = 1.6448536269514722  # one-sided 95 %


def load(root):
    r = {}
    for f in glob.glob(f"{root}/results/*.json"):
        d = json.load(open(f))
        if d["outcome"] == "infra_error":
            continue
        s = sorted(glob.glob(f"{root}/runs/{d['run_id']}/attempt_*/node_summary.json"))
        lat = json.load(open(s[-1]))["lat_p95"] if s else float("inf")
        z, _ = sitl_trace_z(Path(root) / "runs" / d["run_id"])
        ok = d["outcome"] == "success" and z is not None and z <= 4
        r[(d["world_id"], d["system"])] = (ok, lat, d["outcome"])
    return r


def tango_z(b, c, n, delta):
    """Score statistic for H0: p_B - p_A = delta; b = only-B successes, c = only-A successes."""
    A = 2 * n
    B = -b - c + (2 * n - b + c) * delta
    C = -c * delta * (1 - delta)
    p21 = (-B + sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A)
    var = n * (2 * p21 + delta * (1 - delta))
    return (b - c - n * delta) / sqrt(var) if var > 0 else float("inf")


def tango_lower(b, c, n, z=Z95):
    """Smallest delta not rejected by the one-sided score test (statistic decreasing in delta)."""
    lo, hi = -1 + 1e-12, (b - c) / n
    if tango_z(b, c, n, lo) <= z:
        return -1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if tango_z(b, c, n, mid) > z:
            lo = mid
        else:
            hi = mid
    return hi


def wald_lower(b, c, n, z=Z95):
    d = (b - c) / n
    se = sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return d - z * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--margin", type=float, default=0.10)
    a = ap.parse_args()
    r = load(a.root)
    for name, keep in (("all pairs", lambda x, y: True),
                       ("both lat_p95 <= 100 ms", lambda x, y: x[1] <= 100 and y[1] <= 100)):
        ws = sorted(w for w, s in r if s == a.A and (w, a.B) in r and keep(r[(w, a.A)], r[(w, a.B)]))
        n = len(ws)
        if not n:
            print(f"{name}: no pairs"); continue
        ka = sum(r[(w, a.A)][0] for w in ws); kb = sum(r[(w, a.B)][0] for w in ws)
        b = sum(r[(w, a.B)][0] and not r[(w, a.A)][0] for w in ws)
        c = sum(r[(w, a.A)][0] and not r[(w, a.B)][0] for w in ws)
        lt, lw = tango_lower(b, c, n), wald_lower(b, c, n)
        verdict = "NON-INFERIOR" if lt > -a.margin else "not shown"
        print(f"{name}: {n} pairs | {a.A} {ka}/{n} ({ka/n:.1%}) | {a.B} {kb}/{n} ({kb/n:.1%}) | "
              f"only {a.B} {b}, only {a.A} {c} | d = {(b-c)/n:+.3f} | 95% one-sided lower: "
              f"Tango {lt:+.3f}, Wald {lw:+.3f} | margin -{a.margin:.2f} -> {verdict}")


if __name__ == "__main__":
    main()
