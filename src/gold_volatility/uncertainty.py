"""Prediction intervals from the forecast's own past errors.

Each interval is the forecast plus or minus a quantile of earlier absolute
errors. An error only counts once its hour has finished, so an interval
issued at t never depends on outcomes after t. This uses empirical residual
prediction on an expanding calibration window; with time-series data the
coverage it targets is an estimate, not a guarantee.
"""

import numpy as np
import pandas as pd

HORIZON = pd.Timedelta(hours=1)


def check_settings(coverage: float, min_history: int) -> None:
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    if isinstance(min_history, bool) or not isinstance(min_history, int):
        raise ValueError("min_history must be a positive integer")
    if min_history < 1:
        raise ValueError("min_history must be a positive integer")


def residual_interval(
    prediction: float,
    past_errors: list[float],
    *,
    coverage: float = 0.90,
    min_history: int = 30,
) -> tuple[float, float]:
    """Volatility bounds around `prediction`, floored at zero.

    Values are fractions: 0.0025 means 0.25%. `past_errors` are absolute
    errors whose outcomes were known when the prediction was made.
    """
    check_settings(coverage, min_history)
    if not np.isfinite(prediction) or prediction < 0:
        raise ValueError("prediction must be finite and nonnegative")

    errors = np.asarray(past_errors, dtype=float)
    if errors.ndim != 1:
        raise ValueError("past_errors must be one-dimensional")
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("past_errors must be finite and nonnegative")
    if len(errors) < min_history:
        raise ValueError("Not enough past errors for calibration")

    # "higher" picks an observed error, never one interpolated below it.
    margin = float(np.quantile(errors, coverage, method="higher"))
    return max(0.0, prediction - margin), prediction + margin


def build_intervals(
    forecasts: pd.DataFrame,
    *,
    prediction_column: str = "ridge_both",
    coverage: float = 0.90,
    min_history: int = 30,
) -> pd.DataFrame:
    """Replay hourly intervals using only outcomes already observed.

    Rows without enough finished errors before them get no interval.
    """
    check_settings(coverage, min_history)
    required = [prediction_column, "actual"]
    if not set(required).issubset(forecasts.columns):
        raise ValueError(f"Required columns: {required}")

    index = forecasts.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Expected a timezone-aware DatetimeIndex")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Timestamps must be sorted and unique")

    values = forecasts[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Predictions and actuals must be finite and nonnegative")

    output = forecasts[required].rename(columns={prediction_column: "prediction"})
    errors = (output["prediction"] - output["actual"]).abs().to_numpy()
    known_at = index + HORIZON

    lower, upper, counts = [], [], []
    for forecast_time, prediction in zip(index, output["prediction"], strict=True):
        past = errors[known_at <= forecast_time]
        counts.append(len(past))
        if len(past) < min_history:
            lower.append(np.nan)
            upper.append(np.nan)
            continue
        low, high = residual_interval(
            prediction, past, coverage=coverage, min_history=min_history
        )
        lower.append(low)
        upper.append(high)

    output["lower"] = lower
    output["upper"] = upper
    output["calibration_count"] = counts
    return output
