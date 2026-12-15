import pandas as pd
import pytest

from iriscc import settings_base


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.setitem(settings_base.CONFIG, "_window_test", {"phase1_start_date": "20030101", "phase1_end_date": "20030131"})
    return "_window_test"


def test_full_window_without_dates(exp):
    dates = settings_base.get_phase1_dates(exp)
    assert dates[0] == pd.Timestamp("2003-01-01")
    assert len(dates) == 31


def test_chunk_is_a_subset_of_the_window(exp):
    dates = settings_base.get_phase1_dates(exp, "2003-01-10", "2003-01-12")
    assert list(dates) == list(pd.date_range("2003-01-10", "2003-01-12"))


def test_dates_outside_the_window_are_not_added(exp):
    dates = settings_base.get_phase1_dates(exp, "2002-12-25", "2003-02-10")
    assert len(dates) == 31


def test_only_start_or_only_end(exp):
    assert settings_base.get_phase1_dates(exp, start="20030130")[0] == pd.Timestamp("2003-01-30")
    assert settings_base.get_phase1_dates(exp, end="20030102")[-1] == pd.Timestamp("2003-01-02")
