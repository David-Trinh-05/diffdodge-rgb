"""HUD video renderer for real-camera RGB-only replay and offline GT comparison (R15 section 2.1, 2.5).

Two strictly separated entry points:
- `operating` (`render_operating_hud`): consumes ONLY `replay.jsonl`, `replay_summary.json`,
  and the RGB-only directory. Renders RGB + FOV outline, 12x16 policy depth grid (DA2 ft_v3b +
  q_sim), fixed-state command arrows (`hover` and `cruise`), latency/throughput/drop-rate bar,
  and SHA provenance.
- `offline-gt` (`render_offline_gt_hud`): offline replay comparison overlaying D435 ground-truth
  reference grid with an explicit banner stating D435 depth is never used by the policy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from scripts.real import geom
from scripts.real.replay_rgb import (
    assert_rgb_only_dir,
    is_operating_summary,
    resolve_within_rgb_root,
    sha256_file,
)


FRAME_W, FRAME_H = 1280, 720
BG_COLOR = (25, 20, 15)        # BGR dark slate
PANEL_COLOR = (41, 32, 24)
BORDER_COLOR = (66, 53, 42)
TEXT_COLOR = (243, 237, 230)
MUTED_COLOR = (165, 152, 139)
ACCENT_COLOR = (255, 194, 76)  # cyan-blue in BGR
OK_COLOR = (122, 209, 90)
WARN_COLOR = (77, 184, 255)    # amber in BGR
BAD_COLOR = (107, 107, 255)    # coral red in BGR


def depth_to_bgr(depth_m: float) -> tuple[int, int, int]:
    """Map depth in [0.3, 6.0] m to BGR (near = red, far = dark blue), matching dashboard.py."""
    t = max(0.0, min(1.0, (float(depth_m) - 0.3) / 5.7))
    r = int(round(255.0 * (1.0 - t)))
    g = int(round(max(0.0, 160.0 * (1.0 - abs(t - 0.35) * 2.2))))
    b = int(round(80.0 + 150.0 * t))
    return (b, g, r)


def _draw_panel(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, title: str) -> None:
    cv2.rectangle(canvas, (x0, y0), (x1, y1), PANEL_COLOR, thickness=-1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), BORDER_COLOR, thickness=1)
    cv2.putText(canvas, title, (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, MUTED_COLOR, 1, cv2.LINE_AA)


def _draw_grid_panel(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    grid_m: np.ndarray,
    mask: np.ndarray,
    uncovered_label: str = "20*",
) -> None:
    """Draw a 12x16 depth grid inside (x0, y0, x0+w, y0+h)."""
    rows, cols = geom.GRID
    cw = w / cols
    ch = h / rows
    for r in range(rows):
        for c in range(cols):
            rx0 = int(round(x0 + c * cw))
            ry0 = int(round(y0 + r * ch))
            rx1 = int(round(x0 + (c + 1) * cw)) - 1
            ry1 = int(round(y0 + (r + 1) * ch)) - 1
            d = float(grid_m[r, c])
            is_cov = bool(mask[r, c])
            if not is_cov or not math.isfinite(d):
                cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (55, 48, 44), thickness=-1)
                cv2.line(canvas, (rx0, ry0), (rx1, ry1), (82, 72, 66), 1)
                cv2.putText(canvas, uncovered_label, (rx0 + 2, ry1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.31, MUTED_COLOR, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), depth_to_bgr(d), thickness=-1)
                if d < 9.5:
                    cv2.putText(canvas, f"{d:.1f}", (rx0 + 3, ry1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_action_panel(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    name: str,
    state_desc: str,
    a_cmd: list[float],
    a_max_xy: float = 6.0,
    a_max_z: float = 3.0,
) -> None:
    """Draw fixed-state top-down (ax, ay) command arrow and vertical az bar."""
    _draw_panel(canvas, x0, y0, x0 + w, y0 + h, f"STATE: {name.upper()}")
    cv2.putText(canvas, state_desc, (x0 + 10, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_COLOR, 1, cv2.LINE_AA)

    ax, ay, az = float(a_cmd[0]), float(a_cmd[1]), float(a_cmd[2])
    # Top-down ENU compass: +x (forward) = up on screen, +y (left) = left on screen.
    cx, cy = x0 + 125, y0 + 138
    rad = 70
    cv2.circle(canvas, (cx, cy), rad, BORDER_COLOR, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx - rad, cy), (cx + rad, cy), BORDER_COLOR, 1)
    cv2.line(canvas, (cx, cy - rad), (cx, cy + rad), BORDER_COLOR, 1)
    cv2.putText(canvas, "+x fwd", (cx - 18, cy - rad - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "+y L", (cx - rad - 30, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "-y R", (cx + rad + 5, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED_COLOR, 1, cv2.LINE_AA)

    scale_xy = rad / max(a_max_xy, 1e-6)
    ex = int(round(cx - ay * scale_xy))
    ey = int(round(cy - ax * scale_xy))
    cv2.arrowedLine(canvas, (cx, cy), (ex, ey), ACCENT_COLOR, 3, cv2.LINE_AA, tipLength=0.22)
    cv2.circle(canvas, (cx, cy), 3, TEXT_COLOR, -1)

    # Vertical az bar
    bx0, by0, bw, bh = x0 + 275, y0 + 68, 28, 140
    by_mid = by0 + bh // 2
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), BORDER_COLOR, 1)
    cv2.line(canvas, (bx0 - 4, by_mid), (bx0 + bw + 4, by_mid), MUTED_COLOR, 1)
    bar_px = int(round((az / max(a_max_z, 1e-6)) * (bh // 2)))
    bar_col = OK_COLOR if az >= 0 else WARN_COLOR
    if bar_px >= 0:
        cv2.rectangle(canvas, (bx0 + 3, by_mid - bar_px), (bx0 + bw - 3, by_mid), bar_col, -1)
    else:
        cv2.rectangle(canvas, (bx0 + 3, by_mid), (bx0 + bw - 3, by_mid - bar_px), bar_col, -1)
    cv2.putText(canvas, "+z", (bx0 + 6, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "-z", (bx0 + 6, by0 + bh + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED_COLOR, 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"a_cmd = [{ax:+.2f}, {ay:+.2f}, {az:+.2f}] m/s^2",
        (x0 + 10, y0 + h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        ACCENT_COLOR,
        1,
        cv2.LINE_AA,
    )


def _draw_fov_box_on_rgb(rgb_bgr: np.ndarray, K: np.ndarray, raw_wh: tuple[int, int]) -> np.ndarray:
    """Annotate the RGB frame with the projected 90-deg sim camera FOV footprint (depends only on K)."""
    img = rgb_bgr.copy()
    h_disp, w_disp = img.shape[:2]
    w_raw, h_raw = raw_wh
    cov = geom.cell_coverage(K, raw_wh)
    cov_frac = float(cov.mean())
    sim_k = geom.sim_K()
    sx = K[0, 0] / sim_k[0, 0]
    sy = K[1, 1] / sim_k[1, 1]
    ox = K[0, 2] - sx * sim_k[0, 2]
    oy = K[1, 2] - sy * sim_k[1, 2]
    x0 = max(2, min(w_disp - 3, int(round((sx * (-0.5) + ox) * w_disp / max(1, w_raw)))))
    x1 = max(2, min(w_disp - 3, int(round((sx * (geom.SIM_W - 0.5) + ox) * w_disp / max(1, w_raw)))))
    y0 = max(2, min(h_disp - 3, int(round((sy * (-0.5) + oy) * h_disp / max(1, h_raw)))))
    y1 = max(2, min(h_disp - 3, int(round((sy * (geom.SIM_H - 0.5) + oy) * h_disp / max(1, h_raw)))))
    cv2.rectangle(img, (x0, y0), (x1, y1), OK_COLOR, 2)
    cv2.putText(
        img,
        f"Color FOV coverage on 90deg grid: {int(cov.sum())}/192 ({100.0 * cov_frac:.1f}%)",
        (8, h_disp - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        OK_COLOR,
        1,
        cv2.LINE_AA,
    )
    return img


def _verify_log_and_summary(
    replay_log: Path,
    summary_path: Path,
    require_operating: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bind `summary_path` to `replay_log` via SHA-256 and optionally enforce the locked operating config."""
    log_p = Path(replay_log)
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    expected_log_sha = summary.get("replay_log_sha256")
    actual_log_sha = sha256_file(log_p)
    if not expected_log_sha or actual_log_sha != expected_log_sha:
        raise ValueError(
            f"Summary replay_log_sha256 mismatch for {log_p}: expected {expected_log_sha!r}, got {actual_log_sha!r}"
        )
    if require_operating and not is_operating_summary(summary):
        raise ValueError(
            "Operating HUD requires locked v10 operating config "
            "(DA2 ft_v3b + v4c32_s0 policy + q_sim alpha=0.05; no raw/q_real/dummy weights)."
        )
    records = [json.loads(line) for line in log_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No replay records in {log_p}")
    return records, summary


def _load_verified_rgb(rgb_root: Path, rec: dict[str, Any]) -> np.ndarray:
    """Load RGB frame strictly inside `rgb_root` and verify its SHA-256 matches the replay log."""
    rel = Path(rec["rgb_relpath"])
    if rel.is_absolute():
        raise ValueError(f"Replay record rgb_relpath must be relative, got {rel}")
    rgb_path = resolve_within_rgb_root(rgb_root / rel, rgb_root)
    actual_sha = sha256_file(rgb_path)
    expected_sha = rec.get("rgb_sha256")
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(
            f"RGB frame SHA mismatch for {rec['rgb_relpath']}: expected {expected_sha!r}, got {actual_sha!r}"
        )
    with Image.open(rgb_path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def compose_operating_frame(
    rgb: np.ndarray,
    record: dict[str, Any],
    summary: dict[str, Any],
    operating: bool = True,
) -> np.ndarray:
    """Compose a single 1280x720 RGB-only HUD frame (BGR uint8)."""
    canvas = np.full((FRAME_H, FRAME_W, 3), BG_COLOR, dtype=np.uint8)

    # Top banner
    if operating:
        cv2.rectangle(canvas, (0, 0), (FRAME_W, 50), (36, 28, 22), thickness=-1)
        banner = "RGB-ONLY OPERATING CONFIG (DA2 ft_v3b + q_sim a=0.05)  |  STATIC POLICY READOUT - NOT FLIGHT"
        banner_col = TEXT_COLOR
    else:
        cv2.rectangle(canvas, (0, 0), (FRAME_W, 50), (30, 62, 95), thickness=-1)
        banner = "NON-OPERATING DIAGNOSTIC PREVIEW (UNVERIFIED / SYNTHETIC)  |  NOT OPERATING DEMO"
        banner_col = WARN_COLOR
    cv2.line(canvas, (0, 50), (FRAME_W, 50), BORDER_COLOR, 1)
    cv2.putText(canvas, banner, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.56, banner_col, 1, cv2.LINE_AA)
    idx_txt = f"frame {record['frame_idx']} | {record.get('layout_id') or '-'} / {record.get('pose_id') or '-'}"
    cv2.putText(canvas, idx_txt, (FRAME_W - 260, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ACCENT_COLOR, 1, cv2.LINE_AA)

    # Left: RGB input
    _draw_panel(canvas, 16, 62, 444, 412, "1. RGB INPUT (NO D435 DEPTH INPUT)")
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    rgb_resized = cv2.resize(rgb_bgr, (408, 306), interpolation=cv2.INTER_AREA)
    K = np.asarray(record["K"], dtype=np.float64).reshape(3, 3)
    rgb_annot = _draw_fov_box_on_rgb(rgb_resized, K, tuple(record["size"]))
    canvas[92:398, 26:434] = rgb_annot

    # Center: 12x16 policy grid
    _draw_panel(canvas, 456, 62, 884, 412, "2. POLICY 12x16 GRID (m) | 20* = OUTER FOV FILL")
    grid_m = np.asarray(record["grid_m"], dtype=np.float32)
    cov = np.asarray(record["coverage"], dtype=bool)
    _draw_grid_panel(canvas, 466, 92, 408, 306, grid_m, cov, uncovered_label="20*")

    # Right: Fixed-state policy arrows
    a_max = (summary.get("policy") or {}).get("a_max") or [6.0, 3.0]
    states = record["states"]
    _draw_action_panel(
        canvas,
        896,
        62,
        368,
        266,
        "hover",
        "v=(0.0,0,0) g=(1,0,0) d=1.0 z=1.5 a_prev=0",
        states["hover"]["a_cmd"],
        a_max_xy=float(a_max[0]),
        a_max_z=float(a_max[1]),
    )
    _draw_action_panel(
        canvas,
        896,
        340,
        368,
        266,
        "cruise",
        "v=(2.5,0,0) g=(1,0,0) d=1.0 z=1.5 a_prev=0",
        states["cruise"]["a_cmd"],
        a_max_xy=float(a_max[0]),
        a_max_z=float(a_max[1]),
    )

    # Lower-left/center: Legend & provenance
    _draw_panel(canvas, 16, 424, 884, 606, "PROVENANCE & DEPTH LEGEND (OPTIMISTIC 20.0 m OUTSIDE COLOR FOV)")
    # Colorbar
    bar_x0, bar_y0, bar_w, bar_h = 30, 458, 380, 18
    for px in range(bar_w):
        d_val = 0.3 + (px / max(1, bar_w - 1)) * 5.7
        cv2.line(canvas, (bar_x0 + px, bar_y0), (bar_x0 + px, bar_y0 + bar_h), depth_to_bgr(d_val), 1)
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), BORDER_COLOR, 1)
    cv2.putText(canvas, "0.3 m (near)", (bar_x0, bar_y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "3.0 m", (bar_x0 + bar_w // 2 - 18, bar_y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, "6.0+ m (far)", (bar_x0 + bar_w - 76, bar_y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_COLOR, 1, cv2.LINE_AA)

    da2_sha = ((summary.get("da2") or {}).get("da2_state_sha256") or "-")[:12]
    pol_sha = ((summary.get("policy") or {}).get("policy_state_sha256") or "-")[:12]
    q_sha = ((summary.get("conformal") or {}).get("q_sha256") or "none")[:12]
    rgb_sha = (record.get("rgb_sha256") or "-")[:12]
    prof = record.get("profile") or "-"
    crop = record.get("crop")
    lines = [
        f"DA2 state SHA: {da2_sha}   |   Policy state SHA: {pol_sha}   |   q SHA: {q_sha}",
        f"Frame RGB SHA: {rgb_sha}   |   Profile: {prof}   |   Crop: {crop}",
        "Note: Uncovered outer-FOV cells receive constant FAR_FILL_M = 20.0 m (optimistic free-space assumption).",
        "Note: Commands reflect static 17-d readout on RGB-only grid; no closed-loop flight is claimed.",
    ]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (30, 520 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, MUTED_COLOR if i >= 2 else TEXT_COLOR, 1, cv2.LINE_AA)

    # Bottom telemetry strip
    cv2.rectangle(canvas, (16, 618), (FRAME_W - 16, 704), PANEL_COLOR, -1)
    cv2.rectangle(canvas, (16, 618), (FRAME_W - 16, 704), BORDER_COLOR, 1)
    t_ms = (record.get("timing_ms") or {}).get("total_ms", 0.0)
    lat_s = summary.get("latency_ms") or {}
    p95 = lat_s.get("p95")
    hz = summary.get("throughput_hz", 0.0)
    drop_rate = summary.get("drop_rate", 0.0) * 100.0
    n_drop = summary.get("n_frames_dropped", 0)
    n_tot = summary.get("n_frames_total", 0)
    p95_txt = f"{p95:.1f} ms" if p95 is not None else "N/A"
    tele = (
        f"Frame latency (in->out): {t_ms:.1f} ms   |   p95: {p95_txt}   |   "
        f"Throughput: {hz:.2f} Hz   |   Drop rate: {drop_rate:.1f}% ({n_drop}/{n_tot})"
    )
    cv2.putText(canvas, tele, (30, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.54, OK_COLOR, 1, cv2.LINE_AA)
    return canvas


def _render_rgb_hud(
    replay_log: Path,
    summary_path: Path,
    rgb_dir: Path,
    out_mp4: Path,
    fps: float,
    require_operating: bool,
) -> dict[str, Any]:
    rgb_root = assert_rgb_only_dir(rgb_dir)
    records, summary = _verify_log_and_summary(replay_log, summary_path, require_operating=require_operating)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (FRAME_W, FRAME_H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_mp4}")
    try:
        for rec in records:
            rgb = _load_verified_rgb(rgb_root, rec)
            frame = compose_operating_frame(rgb, rec, summary, operating=require_operating)
            writer.write(frame)
    finally:
        writer.release()

    return {
        "mode": "operating_rgb_only" if require_operating else "diagnostic_rgb_only",
        "out_mp4": str(out_mp4.resolve()),
        "n_frames": len(records),
        "width": FRAME_W,
        "height": FRAME_H,
        "fps": float(fps),
    }


def render_operating_hud(
    replay_log: Path,
    summary_path: Path,
    rgb_dir: Path,
    out_mp4: Path,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Render operating RGB-only HUD video. Requires locked v10 operating SHAs; accepts NO D435 depth (R15 §2.5)."""
    return _render_rgb_hud(replay_log, summary_path, rgb_dir, out_mp4, fps=fps, require_operating=True)


def render_diagnostic_hud(
    replay_log: Path,
    summary_path: Path,
    rgb_dir: Path,
    out_mp4: Path,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Render transparently labeled non-operating/synthetic preview HUD (for tests/diagnostics only)."""
    return _render_rgb_hud(replay_log, summary_path, rgb_dir, out_mp4, fps=fps, require_operating=False)


def render_offline_gt_hud(
    replay_log: Path,
    summary_path: Path,
    rgb_dir: Path,
    depth_dir: Path,
    out_mp4: Path,
    fps: float = 10.0,
    depth_scale_m: float = 0.001,
    require_operating: bool = False,
) -> dict[str, Any]:
    """Render clearly-labeled offline GT comparison replay video (R15 section 2.5)."""
    rgb_root = assert_rgb_only_dir(rgb_dir)
    depth_root = Path(depth_dir).resolve(strict=True)
    records, summary = _verify_log_and_summary(replay_log, summary_path, require_operating=require_operating)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (FRAME_W, FRAME_H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_mp4}")

    use_mm_div = math.isclose(float(depth_scale_m), 0.001, rel_tol=0.0, abs_tol=1e-12)
    try:
        for rec in records:
            rgb = _load_verified_rgb(rgb_root, rec)
            canvas = compose_operating_frame(rgb, rec, summary, operating=is_operating_summary(summary))
            # Overwrite top banner with explicit offline GT comparison warning
            cv2.rectangle(canvas, (0, 0), (FRAME_W, 50), (20, 45, 130), thickness=-1)
            cv2.putText(
                canvas,
                "OFFLINE GT COMPARISON REPLAY  |  D435 DEPTH IS REFERENCE ONLY - NEVER POLICY INPUT",
                (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Locate matching Z16 depth file by mirrored relative path: frame_XXXX.png -> depth_XXXX.npy
            rel = Path(rec["rgb_relpath"])
            depth_name = rel.name.replace("frame_", "depth_").replace(".png", ".npy")
            depth_path = depth_root / rel.parent / depth_name
            if depth_path.is_file():
                z16 = np.load(depth_path, allow_pickle=False)
                # Divide integer mm by 1000.0 so exact 6000 mm stays 6.000 m in float32.
                d_m = (
                    z16.astype(np.float32) / 1000.0
                    if use_mm_div
                    else (z16.astype(np.float64) * float(depth_scale_m)).astype(np.float32)
                )
                K = np.asarray(rec["K"], dtype=np.float64).reshape(3, 3)
                z_sim, valid = geom.resample_to_sim(d_m, K, geom.d435_valid(d_m))
                gt_grid, gt_ok = geom.pool_grid(z_sim, valid, mode="min")
                cov = np.asarray(rec["coverage"], dtype=bool) & gt_ok
                # Draw GT grid in lower-center panel (456..884, 424..606)
                _draw_panel(canvas, 456, 424, 884, 606, "OFFLINE D435 GT REFERENCE 12x16 (min, [0.4, 6.0] m)")
                _draw_grid_panel(canvas, 466, 450, 408, 148, gt_grid, cov, uncovered_label="N/A")
            writer.write(canvas)
    finally:
        writer.release()

    return {
        "mode": "offline_gt_comparison",
        "out_mp4": str(out_mp4.resolve()),
        "n_frames": len(records),
        "width": FRAME_W,
        "height": FRAME_H,
        "fps": float(fps),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_op = sub.add_parser("operating", help="Render verified operating RGB-only HUD video (no depth input)")
    p_op.add_argument("--replay-log", type=Path, required=True)
    p_op.add_argument("--summary", type=Path, required=True)
    p_op.add_argument("--rgb-dir", type=Path, required=True)
    p_op.add_argument("--out", type=Path, required=True)
    p_op.add_argument("--fps", type=float, default=10.0)

    p_diag = sub.add_parser("diagnostic", help="Render non-operating diagnostic/preview RGB-only HUD video")
    p_diag.add_argument("--replay-log", type=Path, required=True)
    p_diag.add_argument("--summary", type=Path, required=True)
    p_diag.add_argument("--rgb-dir", type=Path, required=True)
    p_diag.add_argument("--out", type=Path, required=True)
    p_diag.add_argument("--fps", type=float, default=10.0)

    p_gt = sub.add_parser("offline-gt", help="Render clearly-labeled offline GT comparison video")
    p_gt.add_argument("--replay-log", type=Path, required=True)
    p_gt.add_argument("--summary", type=Path, required=True)
    p_gt.add_argument("--rgb-dir", type=Path, required=True)
    p_gt.add_argument("--depth-dir", type=Path, required=True)
    p_gt.add_argument("--out", type=Path, required=True)
    p_gt.add_argument("--fps", type=float, default=10.0)
    p_gt.add_argument("--depth-scale", type=float, default=0.001)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "operating":
        res = render_operating_hud(args.replay_log, args.summary, args.rgb_dir, args.out, fps=args.fps)
    elif args.cmd == "diagnostic":
        res = render_diagnostic_hud(args.replay_log, args.summary, args.rgb_dir, args.out, fps=args.fps)
    else:
        res = render_offline_gt_hud(
            args.replay_log,
            args.summary,
            args.rgb_dir,
            args.depth_dir,
            args.out,
            fps=args.fps,
            depth_scale_m=args.depth_scale,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
