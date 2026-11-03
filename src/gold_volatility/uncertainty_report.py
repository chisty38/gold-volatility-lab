"""Score 90% prediction intervals on the saved ablation forecasts.

An interval is only useful if its coverage holds where it matters, so
coverage is reported pooled, per session and per New York hour. Every
method is scored on the same timestamps: those where all of them have
finished their calibration warm-up.
"""

import json
from pathlib import Path

import pandas as pd

from .data import EXCHANGE_TZ
from .evaluation import DEFAULT_REPORTS
from .uncertainty import build_intervals

METHODS = ["same_hour_5d", "ridge_both"]
COVERAGE = 0.90
MIN_HISTORY = 30


def load_forecasts(path: Path) -> pd.DataFrame:
    forecasts = pd.read_csv(path)
    forecasts["time"] = pd.to_datetime(forecasts["time"], utc=True)
    return forecasts.set_index("time").sort_index()


def scored_intervals(
    forecasts: pd.DataFrame,
    methods: list[str] = METHODS,
    coverage: float = COVERAGE,
    min_history: int = MIN_HISTORY,
) -> dict[str, pd.DataFrame]:
    """Intervals per method on common timestamps, with hit and width."""
    intervals = {
        m: build_intervals(
            forecasts,
            prediction_column=m,
            coverage=coverage,
            min_history=min_history,
        )
        for m in methods
    }
    eligible = pd.concat(
        [i[["lower", "upper"]].notna().all(axis=1) for i in intervals.values()],
        axis=1,
    ).all(axis=1)
    if not eligible.any():
        raise ValueError("No intervals yet: more past forecasts are needed.")

    scored = {}
    for m, frame in intervals.items():
        frame = frame.loc[eligible].copy()
        frame["session"] = forecasts.loc[eligible, "session"]
        frame["covered"] = frame["actual"].between(frame["lower"], frame["upper"])
        frame["width_pp"] = (frame["upper"] - frame["lower"]) * 100
        scored[m] = frame
    return scored


def coverage_table(scored: dict[str, pd.DataFrame], by=None) -> pd.DataFrame:
    """Forecasts, hits, coverage % and mean width, optionally grouped."""
    tables = []
    for m, frame in scored.items():
        keys = by(frame) if by else pd.Series("all", index=frame.index, name="group")
        table = frame.groupby(keys).agg(
            forecasts=("covered", "size"),
            covered=("covered", "sum"),
            coverage_pct=("covered", "mean"),
            mean_width_pp=("width_pp", "mean"),
        )
        table["coverage_pct"] *= 100
        table.insert(0, "method", m)
        tables.append(table)
    return pd.concat(tables).reset_index()


def ny_hour(frame: pd.DataFrame) -> pd.Index:
    return frame.index.tz_convert(EXCHANGE_TZ).hour.rename("hour_ny")


def run(reports: Path = DEFAULT_REPORTS) -> pd.DataFrame:
    """Score intervals for the ablation forecasts in `reports`/ablation."""
    source = reports / "ablation" / "predictions.csv"
    output = reports / "uncertainty"
    output.mkdir(parents=True, exist_ok=True)

    forecasts = load_forecasts(source)
    scored = scored_intervals(forecasts)
    summary = coverage_table(scored).drop(columns="group")
    sessions = coverage_table(scored, by=lambda f: f["session"])
    hourly = coverage_table(scored, by=ny_hour)

    evaluated = len(next(iter(scored.values())))
    print(
        f"{COVERAGE:.0%} intervals on {evaluated} forecasts "
        f"({len(forecasts) - evaluated} used only as calibration warm-up)."
    )
    print("\nBY NEW YORK HOUR:")
    print(hourly.round(3).to_string(index=False))
    print("\nPOOLED:")
    print(summary.round(4).to_string(index=False))
    print(
        "\nCoverage near the target pooled but far from it in some hours "
        "means the width should depend on the time of day."
    )

    for m, frame in scored.items():
        frame.to_csv(output / f"{m}_intervals.csv")
    summary.to_csv(output / "metrics.csv", index=False)
    sessions.to_csv(output / "session_metrics.csv", index=False)
    hourly.to_csv(output / "hourly.csv", index=False)
    settings = {
        "source": source.as_posix(),
        "methods": METHODS,
        "target_coverage": COVERAGE,
        "minimum_past_errors": MIN_HISTORY,
        "calibration": "expanding window of absolute errors, outcome known",
        "outcome_known_at": "forecast time plus one hour",
        "evaluation": "historical replay, not live-issued intervals",
    }
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nReports written to {output}/")
    return summary


if __name__ == "__main__":
    run()
