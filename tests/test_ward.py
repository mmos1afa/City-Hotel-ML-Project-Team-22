"""Check all Ward forecast decisions and both CSV input formats."""

from dataclasses import replace

import pandas as pd
import pytest

from clustering.features import build_weeks, parse_week
from clustering.models.ward import predict_week, predict_week_csv
from clustering.preprocessing import GMM_DATA_PATH, pre_2017_weeks

APRIL = "2017-04-17,182,267,306,307"
MAY = "2017-05-08,192,288,333,362"


@pytest.fixture(scope="module")
def history():
    if not GMM_DATA_PATH.is_file():
        pytest.skip("The Ward replay tests need the cleaned City Hotel CSV.")
    weeks, _ = build_weeks(GMM_DATA_PATH)
    return pre_2017_weeks(weeks)


@pytest.mark.parametrize(("row", "target", "forecast", "estimate", "status"), [
    (APRIL, None, 420.5, 381, "Investigate the slowdown"),
    (APRIL, 400, 420.5, 381, "Investigate the slowdown"),
    (APRIL, 370, 420.5, 381, "Wait and monitor"),
    ("2017-04-17,182,267,306,329", 410, 420.5, 403, "Review the target gap"),
    ("2017-04-17,182,267,306,329", 403, 420.5, 403, "Wait and monitor"),
    (MAY, 400, 447.5, 436, "Wait and monitor"),
])
def test_ward_14_day_decisions(history, row, target, forecast, estimate, status):
    result = predict_week(parse_week(row), history, target=target, explain=False)
    assert result["forecast"] == forecast
    assert result["followup"]["estimate"] == estimate
    advice = result["followup"]["status"]
    assert advice.startswith(status)


def test_ward_30_day_ignores_later_input(history):
    week = parse_week(APRIL)
    early = predict_week(replace(week, active_14=None), history, target=400, explain=False)
    updated = predict_week(week, history, target=400, explain=False)
    assert early["followup"] is None
    assert early["forecast"] == updated["forecast"] == 420.5
    assert early["group"] == updated["group"]
    assert early["subgroup"] == updated["subgroup"]


def test_single_week_entry_requires_day_14():
    from main import run_project

    with pytest.raises(SystemExit, match="2"):
        run_project(["ward", "2017-04-17,182,267,306"])


def test_ward_quiet_group_uses_parent_and_forecast_stays_nonnegative(history):
    quiet = predict_week(parse_week("2017-07-17,33,57,60,46"), history, explain=False)
    assert quiet["group"] == 1
    assert quiet["subgroup"] is None
    assert quiet["followup"]["estimate"] == 39
    zero = predict_week(parse_week("2017-07-17,0,0,0,0"), history, explain=False)
    assert zero["forecast"] == zero["followup"]["estimate"] == 0


@pytest.mark.parametrize(("row", "message"), [
    ("2017-04-18,182,267,306", "Monday"),
    ("April 17,182,267,306", "YYYY-MM-DD"),
    ("2017-04-17,182,267", "three counts"),
    ("2017-04-17,182,267,-1", "nonnegative"),
    ("2017-04-17,182,267,306.5", "whole numbers"),
])
def test_bad_week_row_is_rejected(row, message):
    with pytest.raises(ValueError, match=message):
        parse_week(row)


def test_ward_requires_history_and_nonnegative_target(history):
    with pytest.raises(ValueError, match="at least 28"):
        predict_week(parse_week("2015-08-03,182,267,306"), history, explain=False)
    with pytest.raises(ValueError, match="target must be nonnegative"):
        predict_week(parse_week(APRIL), history, target=-1, explain=False)


def test_weekly_csv_allows_missing_14_day_count(history):
    april = vars(parse_week(APRIL))
    may = vars(replace(parse_week(MAY), active_14=None))
    results = predict_week_csv(pd.DataFrame([may, april]), target=400)
    assert results["week"].dt.strftime("%Y-%m-%d").tolist() == ["2017-04-17", "2017-05-08"]
    assert results["forecast_30"].tolist() == [420.5, 447.5]
    assert results["estimate_14"].iloc[0] == 381
    assert pd.isna(results["estimate_14"].iloc[1])
    assert results["tree_agrees"].tolist() == [True, True]


def test_reservation_csv_reconstructs_one_week(history):
    bookings = pd.read_csv(GMM_DATA_PATH)
    april = bookings.loc[
        bookings.ArrivalDateYear.eq(2017) & bookings.ArrivalDateMonth.eq("April")
        & bookings.ArrivalDateDayOfMonth.between(17, 23)
    ]
    results = predict_week_csv(april, target=400)
    assert len(results) == 1
    assert results.loc[0, ["active_90", "active_60", "active_30", "active_14"]].tolist() == [182, 267, 306, 307]
    assert results.loc[0, ["forecast_30", "estimate_14", "completed_in_csv"]].tolist() == [420.5, 381, 341]


@pytest.mark.parametrize(("rows", "message"), [
    ([{"week": "2017-04-17", "active_90": 182}], "Missing weekly CSV fields"),
    ([vars(parse_week(APRIL))] * 2, "one row per arrival Monday"),
    ([{"ArrivalDateYear": 2017}], "missing required columns"),
    ([vars(parse_week("2016-12-26,182,267,306"))], "no arrival weeks from 2017"),
])
def test_bad_week_csv_is_rejected(rows, message):
    with pytest.raises(ValueError, match=message):
        predict_week_csv(pd.DataFrame(rows))
