"""Diagnose SITL trace timing, policy observations and actions from saved run logs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

GAP_S = 0.1
GRID_SHAPE = (12, 16)
REF_KEYS = ("grid_frac_le031", "abs_da", "az_sign_flips_per_s")


def _jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _numbers(rows, key):
    return np.asarray([row.get(key) for row in rows], dtype=float)


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _stats(values, tail):
    values = values[np.isfinite(values)]
    return ({key: float(value) for key, value in
             zip(("p50", f"p{tail}", "max"), (*np.percentile(values, (50, tail)), values.max()))}
            if values.size else dict.fromkeys(("p50", f"p{tail}", "max")))


def _timing(trace):
    gt = _numbers(trace, "t_sim")
    now = _numbers(trace, "t_now")
    use_now = now.size >= 2 and np.isfinite(now).all()
    stamps = now if use_now else gt
    dt = np.diff(stamps)
    gt_dt = np.diff(gt)
    dw = np.diff(_numbers(trace, "wall"))
    rtf = np.full_like(dt, np.nan)
    np.divide(dt, dw, out=rtf, where=(dw > 0) & (dt > 0))
    regular = rtf[(dt > 0) & (dt <= GAP_S) & np.isfinite(rtf)]
    baseline = float(np.median(regular)) if regular.size else 1.0
    gaps = []
    for i in np.flatnonzero(dt > GAP_S + 1e-9):
        kind = None
        if np.isfinite(dw[i]) and dw[i] > 0:
            # A wall gap can be shorter at the usual pace of a faster-than-real-time sim.
            kind = "stall" if dw[i] >= GAP_S / max(1.0, baseline) else "clockjump"
        gaps.append(dict(t_sim=float(stamps[i + 1]), dt_sim=float(dt[i]), dt_gt=_finite(gt_dt[i]),
                         dt_wall=_finite(dw[i]), rtf=_finite(rtf[i]), kind=kind))
    kinds = {gap["kind"] for gap in gaps}
    verdict = "stall" if "stall" in kinds else None if None in kinds else "clockjump" if gaps else "ok"
    return dict(sim_source="t_now" if use_now else "t_sim", dt_sim=_stats(dt, 99),
                dt_gt=_stats(gt_dt, 99), gt_gap_count=int(np.count_nonzero(gt_dt > GAP_S + 1e-9)),
                gap_count=len(gaps), gaps=gaps, rtf_median=_stats(rtf, 99)["p50"], verdict=verdict)


def _altitude(trace, io, times, ned_ref):
    gt_t = _numbers(trace, "t_sim")
    gt_z = np.asarray([row["p_gt"][2] for row in trace], dtype=float)
    ekf_z = np.asarray([row["state"][7] for row in io], dtype=float)
    paired = np.zeros(len(io), dtype=bool)
    if gt_t.size:
        paired = (times >= gt_t[0]) & (times <= gt_t[-1]) & np.isfinite(ekf_z)
    result = dict(n=int(paired.sum()), slope=None, offset_m=None, residual_rmse_m=None,
                  mean_ekf_minus_gt_m=None, ned_ref=ned_ref)
    if paired.any():
        gt_z = np.interp(times[paired], gt_t, gt_z)
        ekf_z = ekf_z[paired]
        result["mean_ekf_minus_gt_m"] = float(np.mean(ekf_z - gt_z))
        if len(gt_z) >= 2 and np.ptp(gt_z) > 0:
            slope, offset = np.polynomial.polynomial.polyfit(gt_z, ekf_z, 1)[::-1]
            rmse = np.sqrt(np.mean((ekf_z - (slope * gt_z + offset)) ** 2))
            result.update(slope=float(slope), offset_m=float(offset), residual_rmse_m=float(rmse))
    return result


def _grid(run, io):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    grid = np.asarray([row["grid"] for row in io], dtype=float).reshape(-1, *GRID_SHAPE)
    near = grid >= 9.3
    heat = near.mean(axis=0) if io else np.full(GRID_SHAPE, np.nan)
    figure = Figure(figsize=(6, 4))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    plot = ax.imshow(heat, vmin=0, vmax=1, cmap="magma", interpolation="nearest")
    ax.set(xlabel="Column", ylabel="Row", title="Fraction of cells ≤ 0.31 m" if io else "No policy frames")
    figure.colorbar(plot, ax=ax)
    figure.savefig(run / "diag_grid.png", dpi=150, bbox_inches="tight")
    return dict(grid_frac_le031=float(near.mean()) if io else None,
                grid_frac_lt1=float((grid > 2.4).mean()) if io else None,
                grid_frac_sky=float((grid == -0.45).mean()) if io else None)


def _actions(io, duration):
    actions = np.asarray([row["a_raw"] for row in io], dtype=float).reshape(-1, 3)
    diffs = np.abs(np.diff(actions, axis=0))
    xy = np.linalg.norm(actions[:, :2], axis=1)
    z = actions[:, 2]
    signs = np.sign(z[z != 0])
    return dict(abs_a=np.abs(actions).mean(axis=0).tolist() if io else None,
                abs_da=diffs.mean(axis=0).tolist() if diffs.size else None,
                saturation_frac=float(((xy >= 5.9) | (np.abs(z) >= 2.95)).mean()) if io else None,
                az_sign_flips_per_s=float(np.count_nonzero(np.diff(signs)) / duration) if duration > 0 else None)


def analyze_run(run, sim_ref=None):
    trace = _jsonl(run / "trace.jsonl")
    io = _jsonl(run / "policy_io.jsonl")
    path = run / "node_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    times = _numbers(io, "t")
    duration = float(times[-1] - times[0]) if times.size >= 2 else 0.0
    end_reason = summary.get("end_reason")
    before = None
    if end_reason == "watchdog":
        sample = next((row for row in reversed(trace) if row.get("mode") in ("policy", "ready_policy")),
                      trace[-1] if trace else None)
        if sample is not None:
            before = {key: sample.get(key) for key in ("t_sim", "t_now", "inf_age", "img_age")}
    policy = dict(n=len(io), hz=(len(io) - 1) / duration if duration > 0 else None,
                  dt_max=_finite(np.diff(times).max()) if times.size >= 2 else None,
                  inf_age=_stats(_numbers(trace, "inf_age"), 95), img_age=_stats(_numbers(trace, "img_age"), 95),
                  end_reason=end_reason, before_watchdog=before)
    result = dict(run=str(run), timing=_timing(trace), policy=policy,
                  altitude=_altitude(trace, io, times, summary.get("ned_ref"))) | _grid(run, io) | _actions(io, duration)
    if sim_ref is not None:
        result["sim_delta"] = {
            key: np.subtract(result[key], sim_ref[key]).tolist()
            if result[key] is not None and sim_ref[key] is not None else None for key in REF_KEYS
        }
    return result


def _cell(*values, scale=1, digits=3):
    return "/".join("—" if value is None else f"{value * scale:.{digits}f}" for value in values)


def print_table(results):
    headers = ["Run", "Δsim p50/p99/max ms", "Gaps >100 ms", "Gap wall ms", "RTF median [gaps]",
               "Verdict", "Policy Hz / max ms", "Inf age p50/p95/max ms", "Img age p50/p95/max ms",
               "End / before watchdog",
               "Z slope/offset/RMSE", "NED ref", "Grid ≤.31/<1/sky %", "Mean abs(a) x/y/z",
               "Mean abs(Δa) x/y/z", "Sat %", "z flips/s"]
    compare = bool(results and "sim_delta" in results[0])
    if compare:
        headers.append("Δ vs sim, grid pp / abs(Δa) / flips/s")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in results:
        t, p, z = (row[key] for key in ("timing", "policy", "altitude"))
        gaps = t["gaps"]
        end = p["end_reason"] or "—"
        if before := p["before_watchdog"]:
            clock = before["t_now"] if before["t_now"] is not None else before["t_sim"]
            end += f" @{_cell(clock)} s, {_cell(before['inf_age'], before['img_age'], scale=1000, digits=0)} ms"
        path = Path(row["run"])
        values = [
            f"{path.parent.name}/{path.name}", _cell(*t["dt_sim"].values(), scale=1000, digits=0),
            str(t["gap_count"]),
            ", ".join(_cell(gap["dt_wall"], scale=1000, digits=0) for gap in gaps) if
            any(gap["dt_wall"] is not None for gap in gaps) else "—",
            _cell(t["rtf_median"], digits=2) + (" [" + ", ".join(_cell(gap["rtf"], digits=2) for gap in gaps)
                                                + "]" if any(gap["rtf"] is not None for gap in gaps) else ""),
            t["verdict"] or "—", f"{_cell(p['hz'], digits=2)} / {_cell(p['dt_max'], scale=1000, digits=0)}",
            _cell(*p["inf_age"].values(), scale=1000, digits=0), _cell(*p["img_age"].values(), scale=1000, digits=0),
            end, _cell(z["slope"], z["offset_m"], z["residual_rmse_m"]),
            _cell(*(z["ned_ref"] or [None])),
            _cell(*(row[key] for key in ("grid_frac_le031", "grid_frac_lt1", "grid_frac_sky")), scale=100, digits=1),
            _cell(*(row["abs_a"] or [None])), _cell(*(row["abs_da"] or [None])),
            _cell(row["saturation_frac"], scale=100, digits=1), _cell(row["az_sign_flips_per_s"], digits=2),
        ]
        if compare:
            delta = row["sim_delta"]
            values.append(", ".join((_cell(delta["grid_frac_le031"], scale=100, digits=1),
                                     _cell(*(delta["abs_da"] or [None])), _cell(delta["az_sign_flips_per_s"], digits=2))))
        print("| " + " | ".join(values) + " |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--json", type=Path, metavar="OUT")
    parser.add_argument("--sim-ref", type=Path, metavar="FILE")
    args = parser.parse_args(argv)
    try:
        if args.sim_ref and args.json and args.sim_ref.resolve() == args.json.resolve():
            raise ValueError("--json must differ from the read-only --sim-ref")
        ref = json.loads(args.sim_ref.read_text(encoding="utf-8")) if args.sim_ref else None
        if ref is not None:
            for key, shape in zip(REF_KEYS, ((), (3,), ())):
                if ref[key] is not None:
                    values = np.asarray(ref[key], dtype=float)
                    if values.shape != shape or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {key} in {args.sim_ref}")
                    ref[key] = values
        results = [analyze_run(run, ref) for run in args.runs]
        if args.json:
            args.json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print_table(results)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
