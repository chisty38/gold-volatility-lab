import pandas as pd
import pytest

from gold_volatility.uncertainty import build_intervals, residual_interval


def test_unfinished_outcomes_are_excluded():
    # At 00:30 the 00:00 hour has not finished, so its error is unknown.
    times = pd.to_datetime(
        ["2026-01-01 00:00Z", "2026-01-01 00:30Z", "2026-01-01 01:00Z"]
    )
    forecasts = pd.DataFrame(
        {"ridge_both": [0.002, 0.002, 0.002], "actual": [0.003, 0.009, 0.004]},
        index=times,
    )

    result = build_intervals(forecasts, min_history=1)

    assert result["calibration_count"].tolist() == [0, 0, 1]
    assert pd.isna(result["lower"].iloc[1])
    assert result["upper"].iloc[2] == pytest.approx(0.003)


def test_future_outcomes_cannot_change_earlier_intervals():
    times = pd.date_range("2026-01-01", periods=8, freq="h", tz="UTC")
    original = pd.DataFrame(
        {"ridge_both": [0.002] * 8, "actual": [0.003] * 8}, index=times
    )
    changed = original.copy()
    cutoff = times[4]
    # Outcomes from the cutoff onward are not yet known at the cutoff.
    changed.loc[cutoff:, "actual"] = 0.5

    columns = ["lower", "upper", "calibration_count"]
    before = build_intervals(original, min_history=2)
    after = build_intervals(changed, min_history=2)

    pd.testing.assert_frame_equal(
        before.loc[:cutoff, columns], after.loc[:cutoff, columns]
    )
    assert not before.loc[times[-1], columns].equals(after.loc[times[-1], columns])


def test_known_interval():
    lower, upper = residual_interval(
        prediction=0.0025,
        past_errors=[0.0001, 0.0002, 0.0003, 0.0004, 0.0008],
        coverage=0.90,
        min_history=5,
    )

    assert lower == pytest.approx(0.0017)
    assert upper == pytest.approx(0.0033)


def test_lower_bound_cannot_be_negative():
    lower, upper = residual_interval(prediction=0.0001, past_errors=[0.0008] * 30)

    assert lower == 0.0
    assert upper == pytest.approx(0.0009)


def test_insufficient_history_is_rejected():
    with pytest.raises(ValueError, match="Not enough"):
        residual_interval(0.0025, [0.0001] * 5)


@pytest.mark.parametrize(
    "errors", [[-0.001] * 30, [float("nan")] * 30, [float("inf")] * 30]
)
def test_invalid_errors_are_rejected(errors):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        residual_interval(0.0025, errors)


@pytest.mark.parametrize("prediction", [-0.001, float("nan")])
def test_invalid_prediction_is_rejected(prediction):
    with pytest.raises(ValueError, match="prediction"):
        residual_interval(prediction, [0.0001] * 30)


def test_errors_must_be_one_dimensional():
    with pytest.raises(ValueError, match="one-dimensional"):
        residual_interval(0.0025, [[0.0001]] * 30)


@pytest.mark.parametrize("coverage", [0, 1, -0.1, 1.1])
def test_invalid_coverage_is_rejected(coverage):
    with pytest.raises(ValueError, match="coverage"):
        residual_interval(0.0025, [0.0001] * 30, coverage=coverage)


@pytest.mark.parametrize("min_history", [0, True, 2.5])
def test_invalid_min_history_is_rejected(min_history):
    with pytest.raises(ValueError, match="min_history"):
        residual_interval(0.0025, [0.0001] * 30, min_history=min_history)


def frame(**changes):
    times = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    data = pd.DataFrame({"ridge_both": [0.002] * 3, "actual": [0.003] * 3}, index=times)
    for name, value in changes.items():
        data = value(data) if callable(value) else data.assign(**{name: value})
    return data


@pytest.mark.parametrize(
    ("forecasts", "message"),
    [
        (frame().drop(columns="actual"), "Required columns"),
        (frame().tz_localize(None), "timezone-aware"),
        (frame().iloc[::-1], "sorted and unique"),
        (frame(actual=[0.003, -1.0, 0.003]), "finite and nonnegative"),
    ],
)
def test_invalid_forecasts_are_rejected(forecasts, message):
    with pytest.raises(ValueError, match=message):
        build_intervals(forecasts, min_history=1)
