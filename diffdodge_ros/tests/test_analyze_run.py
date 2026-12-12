import json

import pytest

from diffdodge_ros import analyze_run


@pytest.mark.parametrize(("wall", "verdict"), [(0.24, "stall"), (0.08, "clockjump")])
def test_analyze_timing_and_policy(tmp_path, capsys, wall, verdict):
    run = tmp_path / "run"
    run.mkdir()
    times = [0, 0.02, 0.04, 0.24, 0.26]
    trace = [dict(t_sim=t, t_now=t, wall=w, p_gt=[0, 0, 1+t], mode="policy", img_age=0.02, inf_age=age)
             for t, w, age in zip(times, [0, 0.02, 0.04, wall, wall + 0.02], [None, 0.01, 0.02, 0.23, 0.25])]
    state = [0] * 17
    records = []
    for t, action in ((0.01, [6, 0, -3]), (0.25, [4, 2, 1])):
        state[7] = 2 * (1+t) + 0.3
        records.append(dict(t=t, grid=[9.4, 3.0] + [-0.45] * 190, state=list(state), a_raw=action))
    for filename, rows in (("trace.jsonl", trace), ("policy_io.jsonl", records)):
        (run / filename).write_text("\n".join(map(json.dumps, rows)))
    (run / "node_summary.json").write_text(json.dumps(dict(end_reason="watchdog", ned_ref=[0, 0, -0.4])))
    ref = tmp_path / "sim.json"
    ref.write_text(json.dumps(dict(grid_frac_le031=0, abs_da=[2, 1, 0], az_sign_flips_per_s=1)))
    out = tmp_path / "out.json"
    analyze_run.main([str(run), "--json", str(out), "--sim-ref", str(ref)])
    row, = json.loads(out.read_text())
    assert verdict in capsys.readouterr().out
    assert row["timing"]["verdict"] == verdict
    gap, = row["timing"]["gaps"]
    assert gap["dt_wall"] == pytest.approx(wall - 0.04)
    assert gap["rtf"] == pytest.approx(0.2 / (wall - 0.04))
    assert row["timing"]["rtf_median"] == pytest.approx(1)
    assert row["policy"]["before_watchdog"]["inf_age"] == 0.25
    assert row["policy"]["hz"] == pytest.approx(1 / 0.24)
    assert row["altitude"]["slope"] == pytest.approx(2)
    assert row["altitude"]["offset_m"] == pytest.approx(0.3)
    assert row["altitude"]["residual_rmse_m"] == pytest.approx(0)
    assert row["altitude"]["ned_ref"] == [0, 0, -0.4]
    assert row["grid_frac_le031"] == 1 / 192
    assert row["grid_frac_lt1"] == 2 / 192
    assert row["grid_frac_sky"] == 190 / 192
    assert row["abs_a"] == [5, 1, 2]
    assert row["abs_da"] == [2, 2, 4]
    assert row["saturation_frac"] == 0.5
    assert row["sim_delta"]["abs_da"] == [0, 1, 4]
    assert row["sim_delta"]["az_sign_flips_per_s"] == pytest.approx(1 / 0.24 - 1)
    assert (run / "diag_grid.png").read_bytes().startswith(b"\x89PNG")


def test_missing_wall_does_not_assign_cause(tmp_path):
    (tmp_path / "trace.jsonl").write_text("\n".join(
        json.dumps(dict(t_sim=t, p_gt=[0, 0, 1])) for t in (0, 0.02, 0.2)))
    row = analyze_run.analyze_run(tmp_path)
    assert row["timing"]["gap_count"] == 1
    assert row["timing"]["verdict"] is None
    assert row["policy"]["hz"] is None
    assert row["grid_frac_le031"] is None
