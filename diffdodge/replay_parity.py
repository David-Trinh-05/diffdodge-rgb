"""CPU replay of a dd-calib-v1 acceleration log through the nominal DodgeSim."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import torch

from .frames import enu_ned
from .sim import DodgeSim, SimCfg

HORIZONS_S = (0.5, 1.0, 2.0)
POSITION_LIMIT_M = 0.3
WARMUP_S = 1.0


@torch.no_grad()
def replay(samples, phases, cfg=None):
    samples = np.asarray(samples, dtype=float)
    if (samples.ndim != 2 or samples.shape[1] != 14 or len(samples) < 2
            or len(samples) != len(phases) or not all(isinstance(phase, str) for phase in phases)):
        raise ValueError("Expected an [N,14] calibration array and one phase string per sample")
    times = samples[:, 0]
    if not np.isfinite(samples).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Calibration samples must be finite with strictly increasing times")

    cfg = replace(SimCfg() if cfg is None else cfg, dr=False)
    commands = np.stack(enu_ned(samples[:, 1:4].T), axis=-1)
    actions = torch.tensor(commands, dtype=torch.float32)
    measured = np.column_stack((*enu_ned(samples[:, 4:7].T), *enu_ned(samples[:, 7:10].T)))
    xy_norm = actions[:, :2].norm(dim=1).numpy()
    abs_z = actions[:, 2].abs().numpy()
    over_limit = (xy_norm > cfg.a_max_xy) | (abs_z > cfg.a_max_z)
    # Calibration sends raw commands, including damping above the policy bounds.
    # Widen only the action guards so DodgeSim receives those commands intact.
    replay_cfg = replace(cfg, ctl_hz=cfg.ctl_hz * cfg.substeps, substeps=1,
                         a_max_xy=max(cfg.a_max_xy, float(xy_norm.max())),
                         a_max_z=max(cfg.a_max_z, float(abs_z.max())))
    # One step per physics substep preserves the command timing on the 60 Hz grid.
    sim = DodgeSim(1, replay_cfg, device="cpu")
    check_times = np.asarray(HORIZONS_S)
    elapsed = np.arange(math.ceil(check_times[-1] / sim.dt - 1e-9) + 1) * sim.dt
    obstacles = torch.zeros(1, 1, 8)  # One padding row, zero obstacles.
    windows, skipped = [], []
    previous = ""
    for index, phase in enumerate(phases):
        starts = ((phase.startswith("pulse") and phase != previous)
                  or (phase.startswith("post") and not previous.startswith(("pulse", "post"))))
        previous = phase
        if not starts:
            continue
        t0 = times[index]
        window = dict(phase=phase, sample=index, t0_s=float(t0), command_ned=samples[index, 1:4].tolist())
        if t0 + check_times[-1] > times[-1] + 1e-9:
            skipped.append(window | {"reason": "record ends before 2 s"})
            continue

        p0 = torch.tensor(measured[index, :3], dtype=torch.float32)[None]
        sim.reset(obstacles, p0, p0)
        warmup = min(round(WARMUP_S / sim.dt), int((t0 - times[0] + 1e-9) / sim.dt))
        pre_times = t0 + np.arange(-warmup, 0) * sim.dt
        pre_indices = np.searchsorted(times, pre_times + 1e-9, side="right") - 1
        for command in actions[pre_indices]:
            sim.step(command[None])
        # Keep actuator memory from the pre-roll and start the comparison at the measured pose and velocity.
        sim.p = p0
        sim.v = torch.tensor(measured[index, 3:], dtype=torch.float32)[None]
        history = [torch.cat((sim.p, sim.v), dim=1)[0].numpy()]
        indices = np.searchsorted(times, t0 + elapsed[:-1] + 1e-9, side="right") - 1
        for command in actions[indices]:
            sim.step(command[None])
            history.append(torch.cat((sim.p, sim.v), dim=1)[0].numpy())

        prediction = np.column_stack([np.interp(check_times, elapsed, axis) for axis in np.asarray(history).T])
        observation = np.column_stack([np.interp(t0 + check_times, times, axis) for axis in measured.T])
        windows.append(window | dict(
            over_action_limit_steps=int(over_limit[indices].sum()),
            position_enu_m=dict(sim=prediction[:, :3].tolist(), sitl=observation[:, :3].tolist()),
            velocity_enu_m_s=dict(sim=prediction[:, 3:].tolist(), sitl=observation[:, 3:].tolist()),
        ))

    if not windows:
        raise ValueError("No pulse/post window has 2 s of recorded commands and measurements")

    def rmse(field):
        errors = np.array([np.subtract(row[field]["sim"], row[field]["sitl"]) for row in windows])
        return np.sqrt(np.mean(np.sum(errors ** 2, axis=-1), axis=0)).tolist()

    pos_rmse = rmse("position_enu_m")
    return dict(schema="dd-replay-parity-v1", horizons_s=HORIZONS_S, sim_cfg=asdict(cfg),
                physics_dt_s=sim.dt, warmup_s=WARMUP_S, n_windows=len(windows), skipped=skipped,
                replay_action_limits=[replay_cfg.a_max_xy, replay_cfg.a_max_z],
                n_windows_over_action_limits=sum(row["over_action_limit_steps"] > 0 for row in windows),
                position_rmse_m=pos_rmse, velocity_rmse_m_s=rmse("velocity_enu_m_s"),
                position_rmse_2s_m=pos_rmse[-1], position_limit_2s_m=POSITION_LIMIT_M,
                passes_2s=pos_rmse[-1] <= POSITION_LIMIT_M, windows=windows)


def plot(result, path):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return False

    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    for ax, field, units in zip(figure.subplots(2, 1, sharex=True),
                                ("position_enu_m", "velocity_enu_m_s"), ("m", "m/s")):
        errors = [np.linalg.norm(np.subtract(row[field]["sim"], row[field]["sitl"]), axis=1)
                  for row in result["windows"]]
        for horizon, values in zip(result["horizons_s"], np.asarray(errors).T):
            ax.plot(np.arange(1, len(values) + 1), values, ".-", label=f"{horizon:g} s")
        ax.set_ylabel(f"{'Position' if units == 'm' else 'Velocity'} error ({units})")
        ax.legend()
        ax.grid(alpha=0.25)
    figure.axes[-1].set_xlabel("Pulse number (log order)")
    figure.suptitle(f"Calibration replay · 2 s position RMSE {result['position_rmse_2s_m']:.3f} m "
                    f"(limit {result['position_limit_2s_m']:.2f} m)")
    figure.savefig(path, dpi=150)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", type=Path, required=True, help="dd-calib-v1 JSON with sibling *_samples.npy and *_phases.json")
    parser.add_argument("--out", type=Path, required=True, help="output directory for parity.json and parity.png")
    args = parser.parse_args(argv)
    try:
        meta = json.loads(args.calib.read_text())
        if meta.get("schema") != "dd-calib-v1" or meta.get("mode") != "acceleration" or meta.get("error"):
            raise ValueError("Expected a completed dd-calib-v1 acceleration calibration")
        samples = np.load(args.calib.with_name(args.calib.stem + "_samples.npy"), allow_pickle=False)
        phases = json.loads(args.calib.with_name(args.calib.stem + "_phases.json").read_text())
        if not isinstance(phases, list) or meta.get("n_samples") != len(samples):
            raise ValueError("Calibration metadata must match the samples and phase list")
        result = replay(samples, phases)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))

    result.update(calib=str(args.calib), n_samples=len(samples), calibration_fit_ned=meta.get("fit_ned"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not plot(result, args.out / "parity.png"):
        print("Matplotlib is unavailable. Wrote parity.json only.")
    print(f"2 s position RMSE: {result['position_rmse_2s_m']:.4f} m "
          f"({'PASS' if result['passes_2s'] else 'FAIL'}, {result['n_windows']} windows)")


if __name__ == "__main__":
    main()
