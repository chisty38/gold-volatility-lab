"""Ablation: how much does each clue contribute to the forecast?

Three Ridge models see different inputs: only the same clock hour in past
sessions, only the last few hours, or both. Each is tuned with the same
targets and alphas, using the same leak-free walk-forward folds as the
main evaluation, so the only difference between them is the information
they are given.
"""

from pathlib import Path

import pandas as pd

from .data import DEFAULT_CACHE, EXCHANGE_TZ, hourly_examples, load_cache
from .evaluation import (
    CONFIG,
    DEFAULT_REPORTS,
    candidates_for,
    choose_candidate,
    compare,
    fit,
    label,
    predict,
    walk_forward_folds,
)

# The plain same-hour average is the bar to beat: it needs no training.
REFERENCE = "same_hour_5d"
BASELINES = {"previous_hour": "vol_now", REFERENCE: "seasonal_5d"}


def ablation_forecasts(examples: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample forecasts from each ablation group and both baselines."""
    groups = list(CONFIG["ablation_groups"])
    parts = []

    for session, history, test in walk_forward_folds(examples):
        part = pd.DataFrame({"actual": test["actual"]})
        for name, column in BASELINES.items():
            part[name] = test[column]

        for group in groups:
            chosen = choose_candidate(history, candidates_for([group]))
            part[group] = predict(chosen, fit(chosen, history), test)
            part[f"{group}_settings"] = label(chosen)

        part["session"] = session
        parts.append(part)

    if not parts:
        raise ValueError(
            f"Need more than {CONFIG['min_train_sessions']} sessions of data."
        )
    return pd.concat(parts)


def by_clock_hour(predictions: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """MAE in percentage points for each New York hour being forecast."""
    errors = predictions[methods].sub(predictions["actual"], axis=0).abs() * 100
    hour = predictions.index.tz_convert(EXCHANGE_TZ).hour.rename("hour_ny")

    table = errors.groupby(hour).mean()
    table.insert(0, "forecasts", errors.groupby(hour).size())
    # Negative: using both clues beat the plain same-hour average.
    table[f"ridge_both_vs_{REFERENCE}_pp"] = table["ridge_both"] - table[REFERENCE]
    return table


def run(cache: Path = DEFAULT_CACHE, reports: Path = DEFAULT_REPORTS) -> pd.DataFrame:
    """Run the ablation and write its reports to `reports`/ablation."""
    output = reports / "ablation"
    output.mkdir(parents=True, exist_ok=True)

    predictions = ablation_forecasts(hourly_examples(load_cache(cache)))
    methods = [*BASELINES, *CONFIG["ablation_groups"]]
    summary, folds = compare(predictions, methods, REFERENCE)
    hourly = by_clock_hour(predictions, methods)

    print(
        f"Ablation over {predictions['session'].nunique()} sessions, "
        f"{len(predictions)} out-of-sample forecasts."
    )
    print("\nPER SESSION, MAE in percentage points:")
    print(folds.round(4).to_string())
    print("\nBY NEW YORK HOUR, MAE in percentage points:")
    print(hourly.round(4).to_string())
    print("\nOUT OF SAMPLE, all sessions pooled:")
    print(summary.round(4).to_string())
    print(
        f"\nvs_{REFERENCE}_pp: mean change in absolute error against the plain "
        "same-hour average (negative is better), with a 95% block-bootstrap "
        "interval. sessions_won: sessions where the method beat it."
    )

    predictions.to_csv(output / "predictions.csv")
    folds.to_csv(output / "sessions.csv")
    hourly.to_csv(output / "hourly.csv")
    summary.to_csv(output / "metrics.csv")
    print(f"\nReports written to {output}/")
    return summary


if __name__ == "__main__":
    run()
