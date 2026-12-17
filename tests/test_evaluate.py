"""Known-answer checks for evaluate.py (educational study, not a lending system)."""
import numpy as np
import pytest

import evaluate as ev


@pytest.fixture(scope="module")
def df():
    return ev.load()


def test_schema_header_row_and_class_balance(df):
    assert df.shape == (30000, 25)
    assert df.columns[0] == "ID" and df.columns[-1] == ev.TARGET
    assert int(df[ev.TARGET].sum()) == 6636  # 22.12% default


def test_identifier_is_not_a_feature(df):
    assert "ID" not in ev.features(df)
    assert len(ev.features(df)) == 23
    assert not set(ev.DEMOGRAPHIC) & set(ev.features(df, drop_demographic=True))


def test_selection_is_a_pipeline_step_before_the_model(df):
    steps = [name for name, _ in ev.make_model(ev.features(df), select=True).steps]
    assert steps == ["prep", "select", "model"]


def test_base_rate_scores():
    y = np.array([0, 0, 0, 1])
    r = ev.score("base", y, np.full(4, 0.25))
    assert r["average_precision"] == pytest.approx(0.25)
    assert r["roc_auc"] == 0.5


def test_historical_selection_lists_replay(df):
    h = ev.historical_replay(df)
    assert h["forward_selection"][:4] == ["PAY_0", "BILL_AMT1", "PAY_2", "PAY_AMT1"]
    assert len(h["forward_selection"]) == 17
    assert h["backward_elimination_printed"] == [
        "SEX", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_5",
        "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT5"]
