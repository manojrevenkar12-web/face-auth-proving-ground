import shutil

import pytest

from fap.lab import claims

from .conftest import ROOT


def test_check_reads_nested_metrics_and_booleans():
    res = {"pad": {"hybrid": {"apcer_print": 0.3}}, "releases": {"x": {"passes": False}}, "dedup": {"m": [{"a": 1}]}}
    out = claims.check(
        res,
        [
            {"id": "a", "metric": "pad.hybrid.apcer_print", "op": "<=", "value": 0.45},
            {"id": "b", "metric": "releases.x.passes", "op": "==", "value": 0},
            {"id": "c", "metric": "dedup.m.0.a", "op": ">=", "value": 1},
            {"id": "d", "metric": "nope.nope", "op": ">", "value": 0},
        ],
    )
    assert [c["held"] for c in out] == [True, True, True, False]


def test_heldout_refuses_a_second_run(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "heldout.lock").write_text("{}")
    with pytest.raises(claims.HeldoutLocked):
        claims.run_heldout(tmp_path)
