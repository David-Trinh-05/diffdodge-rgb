from collections import Counter
import json

import pytest
import torch

from experiments.distill import valid_steps
from experiments.paired import DATA, label, read_rows, score
from experiments.replay_student import load_student
from experiments.stale_depth import DepthDelay


def test_paired_denominators_and_transitions():
    rows = read_rows(DATA / "flights.jsonl")
    s = score(rows)
    assert len(rows) == 373
    assert s["primary"]["n"] == 98 and s["common"]["n"] == 96
    assert s["first"]["n"] == 100
    assert (s["primary"]["b"], s["primary"]["c"]) == (23, 8)
    assert s["primary"]["p"] == pytest.approx(0.00533692)
    assert s["transitions"]["collision -> timeout"] == 14
    assert sum(s["transitions"].values()) == s["primary"]["n"]


def test_missing_or_duplicate_attempt_never_counts_as_failure():
    rows = read_rows(DATA / "flights.jsonl")
    for bad in (rows[:-1], rows[1:], rows+[rows[0]]):
        with pytest.raises(ValueError):
            score(bad)


def test_missing_ceiling_reading_is_not_a_success():
    for z in (None, 4.01):
        assert label(dict(outcome="success", max_z=z)) == "ceiling"
    assert label(dict(outcome="success", max_z=4.)) == "success"


def test_visits_end_at_each_world_terminal_action():
    mask = valid_steps(torch.tensor([1/15, 3/15]), 3, 15.)
    assert mask.tolist() == [[True, True], [False, True], [False, True]]


def test_delayed_camera_starts_with_first_observation():
    delay = DepthDelay(2)
    assert [delay(torch.tensor(i), None).item() for i in range(5)] == [0, 0, 0, 1, 2]
    with pytest.raises(ValueError):
        DepthDelay(-1)


def test_models_and_training_logs():
    report = json.loads((DATA / "distill.json").read_text())
    for item in report["runs"].values():
        assert len(item["outcomes"]) == len(report["worlds"]) == 100
        assert Counter(item["outcomes"]) == item["counts"]
    for mode in ("teacher_only", "aggregate"):
        model = load_student(DATA / (mode+".npz"), "cpu")
        assert sum(p.numel() for p in model.parameters()) == 65451
        y = model(torch.zeros(2, 1, 12, 16), torch.zeros(2, 17))
        assert y.shape == (2, 3) and torch.all(y.abs() <= model.scale)


def test_zero_lag_matches_each_stored_rollout():
    delays = json.loads((DATA / "stale.json").read_text())
    trained = json.loads((DATA / "distill.json").read_text())
    assert delays["worlds"] == trained["worlds"]
    for name, by_lag in delays["runs"].items():
        assert by_lag["0"]["outcomes"] == trained["runs"][name]["outcomes"]
        assert set(by_lag) == {"0", "1", "2", "3"}
        for run in by_lag.values():
            assert len(run["outcomes"]) == len(delays["worlds"])
            assert Counter(run["outcomes"]) == run["counts"]
