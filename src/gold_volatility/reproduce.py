"""Deterministic offline smoke experiment. Never evidence of live market accuracy."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .live_data import FEATURES, HOUR, live_examples, strict_hours


def synthetic_market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clearly fictional, stable fixture with gaps between daily sessions."""
    origin = pd.Timestamp("2030-01-01", tz="UTC")
    schedule = pd.DataFrame(
        [
            {
                "session": str((origin + pd.Timedelta(days=d)).date()),
                "open": origin + pd.Timedelta(days=d),
                "close": origin + pd.Timedelta(days=d, hours=20),
                "contract_id": "SYNTHETIC-A",
            }
            for d in range(40)
        ]
    )
    index = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(s.open, s.close, freq="min", inclusive="left").to_numpy()
                for s in schedule.itertuples()
            ]
        )
    )
    # No random state or external data dependency.
    i = np.arange(len(index), dtype=float)
    returns = (0.0001 + index.hour.to_numpy() * 0.000005) * np.sin(i * 1.71)
    bars = pd.DataFrame({"close": 2000 * np.exp(np.cumsum(returns))}, index=index)
    bars.index.name = "time"
    return bars, schedule


def run(output: Path) -> dict:
    bars, schedule = synthetic_market()
    audit = strict_hours(bars, schedule, schedule["close"].max())
    examples = live_examples(audit).dropna(subset=[*FEATURES, "actual"])
    cut = schedule.iloc[25]["open"]
    train = examples.loc[examples.index + HOUR <= cut]
    test = examples.loc[examples.index >= cut]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[FEATURES], train["actual"])
    prediction = np.maximum(model.predict(test[FEATURES]), 0)
    result = {
        "kind": "synthetic_offline_reproduction_not_live",
        "training_rows": len(train),
        "forecasts": len(test),
        "ridge_mae_pp": float(np.mean(np.abs(prediction - test["actual"])) * 100),
        "seasonal_mae_pp": float(
            np.mean(np.abs(test["seasonal_5d"] - test["actual"])) * 100
        ),
        "excluded_hours": int(audit["reason"].ne("ok").sum()),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "synthetic_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output / "environment.json").write_text(
        json.dumps({"python": platform.python_version()}, indent=2)
    )
    return result
