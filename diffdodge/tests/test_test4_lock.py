"""R15 §3 / docs/PROTOCOL_test4.md: the test4 lock refuses any batch that differs from it; the scorer follows
§2/§5/§6; resume never spends more than three attempts per test4 trial."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from diffdodge import lock_test4 as L
from diffdodge.worlds import SEEDS, generate

ROOT = Path(__file__).resolve().parents[2]
LABELS = ("rgb_clean", "rgb_gauss", "oracle")


def _scorer():
    spec = importlib.util.spec_from_file_location("analyze_test4", ROOT / "scripts/v7/analyze_test4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IDENTITY = {}   # label -> dict(manifest_sha, policy_sha, da2_sha), filled by the repo fixture


def _row(root, world, label, outcome="success", lat=20.0, z=2.0, attempt=0, **identity):
    run_id = f"{world}__{label}"
    (root / "results").mkdir(parents=True, exist_ok=True)
    run_dir = f"runs/{run_id}/attempt_{attempt}"
    (root / "results" / f"{run_id}.json").write_text(json.dumps(dict(
        split="test4", system=label, world_id=world, run_id=run_id, outcome=outcome, lat_p95=lat, run_dir=run_dir,
        **(IDENTITY.get(label, {}) | identity))))
    trace = root / run_dir / "trace.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(json.dumps({"mode": "acceleration", "p_gt": [0, 0, 9.0]}) + "\n"   # non-policy sample ignored
                     + json.dumps({"mode": "policy", "p_gt": [0, 0, z]}) + "\n")


def _main(root, special=None):
    """A complete first pass: every run clean and successful unless listed in special[(world, label)]."""
    special = special or {}
    for w in L.WORLD_IDS:
        for label in LABELS:
            _row(root, w, label, **special.get((w, label), {}))


@pytest.fixture
def repo(tmp_path):
    """A tiny repo tree with frozen protocol, scorer, code files, a policy, DA2 weights, a q table, a manifest."""
    root = tmp_path / "repo"
    for rel, text in ((L.PROTOCOL, "protocol"), (L.SCORER, "scorer"), (Path("diffdodge/a.py"), "x = 1"),
                      (Path("diffdodge_ros/scripts/sitl_up.sh"), "up"), (Path("scripts/real/geom.py"), "free")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "results").mkdir()
    pol = tmp_path / "v4c32_s0"
    pol.mkdir()
    (pol / "best.pt").write_bytes(b"policy")
    (pol / "policy.json").write_text(json.dumps(dict(sha256="abc", seed=0, a_max=[6.0, 3.0])))
    da2 = tmp_path / "ft_v3b.pt"
    da2.write_bytes(b"da2")
    q = tmp_path / "q.json"
    q.write_text(json.dumps({"bins": [0, 1, 99], "0.05": [1.5, 1.0], "0.02": [1.9, 1.1]}))
    manifest = tmp_path / "manifest.lock"
    manifest.write_text(json.dumps({w: "h" for w in L.WORLD_IDS}))
    L.freeze_protocol(root)
    (root / L.CODE_LIST).write_text(L.code_list_text(root))
    lock = L.build_lock(policy_dir=pol, da2=da2, margins=q, manifest=manifest, root=root, git="g")
    IDENTITY.clear()
    IDENTITY.update({arm["label"]: dict(manifest_sha=lock["test_manifest_sha"], policy_sha=arm["policy_state_sha"],
                                        da2_sha=arm["da2_sha"]) for arm in lock["arms"].values()})
    runs = tmp_path / "runs"
    good = dict(manifest_sha=L.sha(manifest), systems=list(LABELS), policies={s: pol for s in LABELS}, da2=da2,
                margins={"rgb_gauss": f"{q}:0.05"}, run=dict(L.RUN), out=runs / "main", root=root, env={})
    return dict(root=root, lock=lock, good=good, q=q, pol=pol, tmp=tmp_path, runs=runs)


def test_seed_range_is_fresh():
    used = [r for k, r in SEEDS.items() if k != "test4"] + [range(800000, 800580)]   # devB-H
    assert SEEDS["test4"] == range(900000, 900100)
    assert not any(set(SEEDS["test4"]) & set(r) for r in used)


def test_protocol_must_be_frozen_once(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / L.PROTOCOL).write_text("v1")
    with pytest.raises(ValueError, match="freeze"):
        L.check_protocol_frozen(tmp_path)
    L.freeze_protocol(tmp_path)
    L.check_protocol_frozen(tmp_path)
    with pytest.raises(ValueError, match="once"):
        L.freeze_protocol(tmp_path)
    (tmp_path / L.PROTOCOL).write_text("v2")
    with pytest.raises(ValueError, match="changed after the G1 freeze"):
        L.check_protocol_frozen(tmp_path)


def test_lock_accepts_the_protocol_batches(repo):
    L.verify_run(repo["lock"], **repo["good"])
    _main(repo["runs"] / "main", {("test4_0007", "rgb_gauss"): dict(lat=150.0),
                                  ("test4_0009", "oracle"): dict(lat=40.0)})
    pair = dict(repo["good"], systems=["rgb_gauss", "rgb_clean"], out=repo["runs"] / "rerun_rgb",
                only_worlds={"test4_0007"})
    L.verify_run(repo["lock"], **pair)
    oracle = dict(repo["good"], systems=["oracle"], margins={}, out=repo["runs"] / "rerun_oracle",
                  only_worlds={"test4_0009"})
    L.verify_run(repo["lock"], **oracle)


@pytest.mark.parametrize("change", [
    "q_values", "alpha", "margin_on_raw", "swap_labels", "policy", "policy_json", "da2", "extra_system", "t_max",
    "run_key_missing", "cbf", "dilate", "da2_arch", "manifest", "code", "new_code_file", "code_list_line",
    "protocol", "scorer", "arm_map", "dev_option", "rgb_alone", "main_with_only_worlds", "bad_out_name",
])
def test_lock_refuses(repo, change):
    lock, kw = json.loads(json.dumps(repo["lock"])), dict(repo["good"])
    q, root = repo["q"], repo["root"]
    if change == "q_values":
        q.write_text(json.dumps({"bins": [0, 1, 99], "0.05": [1.4, 1.0], "0.02": [1.9, 1.1]}))
    elif change == "alpha":
        kw["margins"] = {"rgb_gauss": f"{q}:0.02"}
    elif change == "margin_on_raw":
        kw["margins"] = {"rgb_gauss": f"{q}:0.05", "rgb_clean": f"{q}:0.05"}
    elif change == "swap_labels":
        kw["margins"] = {"rgb_clean": f"{q}:0.05"}
    elif change == "policy":
        other = repo["tmp"] / "other"
        other.mkdir()
        (other / "best.pt").write_bytes(b"other")
        (other / "policy.json").write_text("{}")
        kw["policies"] = dict(kw["policies"], rgb_gauss=other)
    elif change == "policy_json":   # same weights, edited metadata (node.py reads a_max / sim_cfg from it)
        (repo["pol"] / "policy.json").write_text(json.dumps(dict(sha256="abc", seed=0, a_max=[12.0, 6.0])))
    elif change == "da2":
        other = repo["tmp"] / "da2b.pt"
        other.write_bytes(b"different")
        kw["da2"] = other
    elif change == "extra_system":
        kw["systems"] = kw["systems"] + ["rgb_ppo"]
    elif change == "t_max":
        kw["run"] = dict(kw["run"], t_max=25.0)
    elif change == "run_key_missing":
        kw["run"] = {}
    elif change == "cbf":
        kw["env"] = {"DD_CBF": "r=0.6"}
    elif change == "dilate":
        kw["env"] = {"DD_DILATE_UP": "1"}
    elif change == "da2_arch":
        kw["env"] = {"DD_DA2_ARCH": "base"}
    elif change == "manifest":
        kw["manifest_sha"] = "0" * 64
    elif change == "code":
        (root / "diffdodge/a.py").write_text("x = 2")
    elif change == "new_code_file":
        (root / "diffdodge/b.py").write_text("y = 1")
    elif change == "code_list_line":
        lines = (root / L.CODE_LIST).read_text().splitlines(keepends=True)
        (root / L.CODE_LIST).write_text("".join(lines[1:]))
    elif change == "protocol":
        (root / L.PROTOCOL).write_text("edited")
    elif change == "scorer":
        (root / L.SCORER).write_text("edited")
    elif change == "arm_map":
        lock["arms"]["rgb_conf"]["margin"]["q"][0] = 1.1
    elif change == "dev_option":
        kw["extra"] = ["--depth-xform-for"]
    elif change == "rgb_alone":
        kw["systems"], kw["margins"] = ["rgb_clean"], {}
    elif change == "main_with_only_worlds":
        kw["only_worlds"] = {"test4_0000"}
    elif change == "bad_out_name":
        kw["out"] = repo["runs"] / "main2"
    with pytest.raises(ValueError, match="LOCK_test4 refused"):
        L.verify_run(lock, **kw)


@pytest.mark.parametrize("case", ["arbitrary_list", "main_incomplete", "no_rerun_needed", "wrong_arms",
                                  "foreign_manifest_row", "foreign_policy_row"])
def test_reruns_are_bound_to_the_first_pass(repo, case):
    main = repo["runs"] / "main"
    _main(main, {("test4_0007", "rgb_gauss"): dict(lat=150.0)})
    kw = dict(repo["good"], systems=["rgb_clean", "rgb_gauss"], out=repo["runs"] / "rerun_rgb",
              only_worlds={"test4_0007"})
    if case == "arbitrary_list":
        kw["only_worlds"] = {"test4_0001"}
    elif case == "main_incomplete":
        (main / "results" / "test4_0050__oracle.json").unlink()
    elif case == "no_rerun_needed":
        kw.update(systems=["oracle"], margins={}, out=repo["runs"] / "rerun_oracle")
    elif case == "wrong_arms":
        kw.update(systems=list(LABELS))
    elif case == "foreign_manifest_row":   # same file name and ID, but scored against another manifest
        _row(main, "test4_0003", "rgb_clean", outcome="collision", manifest_sha="f" * 64)
    elif case == "foreign_policy_row":
        _row(main, "test4_0004", "rgb_gauss", policy_sha="other")
    with pytest.raises(ValueError, match="LOCK_test4 refused"):
        L.verify_run(repo["lock"], **kw)


def test_scripts_real_is_not_frozen(repo):
    (repo["root"] / "scripts/real/geom.py").write_text("changed")
    (repo["root"] / "scripts/real/new.py").write_text("new")
    L.verify_run(repo["lock"], **repo["good"])


def test_eval_cli_refuses_unsealed_and_dev_flags(tmp_path):
    from diffdodge_ros import eval as ev
    with pytest.raises(SystemExit):
        ev.main(["--split", "test4", "--manifest", str(tmp_path / "m"), "--out", str(tmp_path / "o")])
    q = tmp_path / "q.json"
    q.write_text("{}")
    with pytest.raises(SystemExit):   # margins stay dev/train/test4 only
        ev.main(["--split", "test3", "--unseal-test", "--manifest", str(tmp_path / "m"), "--out",
                 str(tmp_path / "o"), "--depth-conformal-for", f"rgb_gauss={q}:0.05"])


def test_mcnemar_and_newcombe():
    s = _scorer()
    assert s.mcnemar_one_sided(0, 0) == 1.0
    assert s.mcnemar_one_sided(10, 2) == pytest.approx(79 / 4096)   # sum_{k>=10} C(12,k) / 2^12
    assert s.mcnemar_one_sided(2, 10) > 0.99
    # statsmodels.stats.proportion.confint_proportions_paired(..., method="newcombe") on (10, 5, 2, 20)
    d, lo, hi = s.newcombe_paired(10, 5, 2, 20)
    assert (lo, hi) == pytest.approx((-0.06439261, 0.22111602), abs=1e-7)
    d, lo, hi = s.newcombe_paired(50, 0, 0, 50)   # all pairs concordant: continuity-corrected phi < 1
    assert d == 0 and lo < 0 < hi


def test_scoring_rules(tmp_path):
    s = _scorer()
    main, re_rgb, re_or = tmp_path / "main", tmp_path / "rerun_rgb", tmp_path / "rerun_oracle"
    special = {
        ("test4_0000", "rgb_gauss"): dict(outcome="collision"),            # raw wins
        ("test4_0001", "rgb_gauss"): dict(lat=150.0),                      # overloaded -> pair rerun
        ("test4_0002", "rgb_clean"): dict(lat=150.0),                      # overloaded twice -> excluded
        ("test4_0003", "oracle"): dict(lat=50.0),                          # oracle rerun only
        ("test4_0004", "rgb_clean"): dict(z=5.0),                          # ceiling -> raw fails
        ("test4_0005", "rgb_clean"): dict(outcome="infra_error", lat=None),
        ("test4_0005", "rgb_gauss"): dict(lat=101.0),                      # infra wins over overload: no rerun
        ("test4_0006", "oracle"): dict(outcome="infra_error", lat=None),   # oracle only excluded
        ("test4_0008", "rgb_clean"): dict(z=5.0, attempt=0),
    }
    _main(main, special)
    # the scored attempt is run_dir (attempt_1, z = 2 m); a later stray attempt_2 trace with z = 5 m is ignored
    _row(main, "test4_0008", "rgb_clean", z=2.0, attempt=1)
    stray = main / "runs/test4_0008__rgb_clean/attempt_2/trace.jsonl"
    stray.parent.mkdir(parents=True)
    stray.write_text(json.dumps({"mode": "policy", "p_gt": [0, 0, 5.0]}) + "\n{broken")
    rgb, oracle = L.rerun_lists(L.load_rows(main))
    assert rgb == ["test4_0001", "test4_0002"] and oracle == ["test4_0003"]
    with pytest.raises(ValueError, match="rerun_rgb"):   # no official table while reruns are missing
        s.final_rows(main)
    _row(re_rgb, "test4_0001", "rgb_clean", outcome="collision")
    _row(re_rgb, "test4_0001", "rgb_gauss")
    _row(re_rgb, "test4_0002", "rgb_clean")
    _row(re_rgb, "test4_0002", "rgb_gauss", lat=120.0)
    _row(re_or, "test4_0003", "oracle", outcome="collision", lat=10.0)
    table, excluded, _ = s.final_rows(main, re_rgb, re_or)
    assert [w for w, _ in excluded["rgb"]] == ["test4_0002", "test4_0005"]
    assert [w for w, _ in excluded["oracle"]] == ["test4_0006"]
    assert table["test4_0001"] == dict(rgb_raw="collision", rgb_conf="success", oracle="success")
    assert table["test4_0004"]["rgb_raw"] == "ceiling"
    assert table["test4_0008"]["rgb_raw"] == "success"
    assert table["test4_0003"]["oracle"] == "collision"
    res = s.summarize(table)
    assert (res["n"], res["b"], res["c"]) == (98, 2, 1)   # conf wins 0001, 0004; raw wins 0000
    assert res["oracle"][:2] == (98, 99)
    text = s.markdown(res, s.first_pass(main, L.load_rows(main)), excluded)
    assert "98 cặp RGB" in text and "99 lượt oracle" in text and "ceiling 1" in text
    out = s.to_json(res, s.first_pass(main, L.load_rows(main)), excluded, table, rgb, oracle)
    json.dumps(out)   # serialisable
    assert out["schema"] == "dd-test4-result-v1"
    assert (out["n_pairs"], out["b"], out["c"], out["oracle_k"], out["oracle_n"]) == (98, 2, 1, 98, 99)
    assert out["rerun_rgb"] == ["test4_0001", "test4_0002"] and out["rerun_oracle"] == ["test4_0003"]
    assert out["excluded_rgb"] == ["test4_0002", "test4_0005"] and out["excluded_oracle"] == ["test4_0006"]
    assert out["labels"]["test4_0002"] == {"oracle": "success"} and len(out["labels"]) == 100
    assert out["first_pass"]["n"] == 99 and abs(out["p_one_sided"] - 0.5) < 1e-12   # P(X>=2 | n=3) = 4/8
    # Wilson uses the exact 95 % quantile, like Newcombe (R17 cross-check found z = 1.96 here)
    z = 1.959963984540054
    k, n = out["oracle_k"], out["oracle_n"]
    centre, half = (k + z * z / 2) / (n + z * z), z * (k * (n - k) / n + z * z / 4) ** 0.5 / (n + z * z)
    assert abs(out["wilson_oracle"][0] - (centre - half)) < 1e-12 and abs(out["wilson_oracle"][1] - (centre + half)) < 1e-12


def test_duplicate_or_foreign_rows_are_refused(tmp_path):
    _main(tmp_path / "main")
    extra = tmp_path / "main/results/dev_0001__oracle.json"
    extra.write_text(json.dumps(dict(split="dev", system="oracle", world_id="dev_0001")))
    with pytest.raises(ValueError, match="not a row"):
        L.load_rows(tmp_path / "main")


def _trial_env(tmp_path, split):
    from diffdodge_ros import eval as ev
    world = generate(200000, "dev", "normal", "medium")
    lock = ev._locked_systems(["rgb_clean"], {}, None, True)["rgb_clean"]
    args = SimpleNamespace(out=tmp_path, resume=True, dry_run=True, cmd_mode="acceleration", t_max=20.0, split=split)
    row = lock | dict(schema="dd-result-v1", git="g", run_id=f"{world['world_id']}__rgb_clean",
                      world_id=world["world_id"], world_seed=world["seed"], split=split, eval_seed=0, block=0,
                      block_order=0, manifest_sha="m", config_sha="c", cmd_mode="acceleration", dry_run=True)
    return ev, world, lock, args, row


def test_test4_attempt_budget_survives_restarts(tmp_path):
    ev, world, lock, args, row = _trial_env(tmp_path, "test4")
    run_root = tmp_path / "runs" / row["run_id"]
    for k in (0, 1):   # two attempts died without output (interrupted)
        (run_root / f"attempt_{k}").mkdir(parents=True)
    result = ev._trial(args, ROOT, None, world, lock, row, tmp_path / "r.json")
    assert result["infra_retries"] == 2 and result["outcome"] != "infra_error"
    (run_root / "attempt_2" / "node_summary.json").unlink()   # third attempt now unusable too
    result = ev._trial(args, ROOT, None, world, lock, row, tmp_path / "r.json")
    assert result["outcome"] == "infra_error" and not (run_root / "attempt_3").exists()
    (tmp_path / "r.json").write_text(json.dumps(result))
    again = ev._trial(args, ROOT, None, world, lock, row, tmp_path / "r.json")
    assert again == result and not (run_root / "attempt_3").exists()


def test_dev_resume_behaviour_unchanged(tmp_path):
    ev, world, lock, args, row = _trial_env(tmp_path, "dev")
    for k in (0, 1, 2):
        (tmp_path / "runs" / row["run_id"] / f"attempt_{k}").mkdir(parents=True)
    result = ev._trial(args, ROOT, None, world, lock, row, tmp_path / "r.json")
    assert result["infra_retries"] == 3



def test_scorer_checks_row_identity_and_infra_priority(repo):
    s = _scorer()
    runs, lock = repo["runs"], repo["lock"]
    _main(runs / "main", {("test4_0001", "rgb_gauss"): dict(lat=150.0)})
    _row(runs / "rerun_rgb", "test4_0001", "rgb_clean", outcome="infra_error", lat=None)
    _row(runs / "rerun_rgb", "test4_0001", "rgb_gauss", lat=101.0)
    table, excluded, _ = s.final_rows(runs / "main", runs / "rerun_rgb", None, lock)
    assert excluded["rgb"] == [("test4_0001", "infra_error trong cặp RGB (lượt chạy lại)")]
    _row(runs / "main", "test4_0002", "rgb_clean", manifest_sha="f" * 64)
    with pytest.raises(ValueError, match="differ from LOCK_test4"):
        s.final_rows(runs / "main", runs / "rerun_rgb", None, lock)
    _row(runs / "main", "test4_0002", "rgb_clean")
    _row(runs / "rerun_rgb", "test4_0001", "rgb_gauss", da2_sha="other", lat=20.0)
    with pytest.raises(ValueError, match="differ from LOCK_test4"):
        s.final_rows(runs / "main", runs / "rerun_rgb", None, lock)
