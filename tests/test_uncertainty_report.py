import json

import numpy as np
import pandas as pd
import pytest

from gold_volatility import prospective_report
from gold_volatility.cli import main
from gold_volatility.data import EXCHANGE_TZ
from gold_volatility.evaluation import trading_session
from gold_volatility.uncertainty_report import (
    METHODS,
    coverage_table,
    ny_hour,
    scored_intervals,
)


def saved_predictions(start="2026-10-20 00:00", hours=120):
    """A predictions.csv-shaped frame, like `gold-vol ablation` writes."""
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(1)
    actual = rng.uniform(0.001, 0.003, hours)
    data = pd.DataFrame({"actual": actual}, index=index)
    for m in METHODS:
        data[m] = actual * rng.uniform(0.7, 1.3, hours)
    data["session"] = trading_session(index).astype(str)
    return data


@pytest.fixture
def reports(tmp_path):
    (tmp_path / "ablation").mkdir()
    saved_predictions().to_csv(tmp_path / "ablation" / "predictions.csv")
    return tmp_path


def test_methods_are_scored_on_the_same_timestamps():
    scored = scored_intervals(saved_predictions(), min_history=10)

    first, second = (scored[m] for m in METHODS)
    pd.testing.assert_index_equal(first.index, second.index)
    assert first[["lower", "upper"]].notna().all().all()


def test_coverage_and_width_are_counted_correctly():
    scored = scored_intervals(saved_predictions(), min_history=10)
    frame = scored["ridge_both"]

    hits = (
        (frame["actual"] >= frame["lower"]) & (frame["actual"] <= frame["upper"])
    ).sum()
    pooled = coverage_table(scored).set_index("method")
    assert pooled.loc["ridge_both", "covered"] == hits
    assert pooled.loc["ridge_both", "coverage_pct"] == pytest.approx(
        100 * hits / len(frame)
    )

    hourly = coverage_table(scored, by=ny_hour)
    assert hourly.groupby("method")["forecasts"].sum().eq(len(frame)).all()
    assert hourly["hour_ny"].isin(range(24)).all()


def test_too_little_history_is_an_error():
    with pytest.raises(ValueError, match="No intervals yet"):
        scored_intervals(saved_predictions(hours=20), min_history=30)


def test_intervals_command_writes_every_report(capsys, reports):
    main(["intervals", "--reports", str(reports)])

    written = {p.name for p in (reports / "uncertainty").iterdir()}
    assert written == {
        "hourly.csv",
        "metrics.csv",
        "session_metrics.csv",
        "settings.json",
        *(f"{m}_intervals.csv" for m in METHODS),
    }
    settings = json.loads((reports / "uncertainty" / "settings.json").read_text())
    assert settings["target_coverage"] == 0.9
    assert "BY NEW YORK HOUR" in capsys.readouterr().out


def test_holdout_skips_frozen_and_unfinished_sessions():
    predictions = saved_predictions().reset_index()
    # Sessions 2026-10-20 to 2026-10-25; the 24th closes at 17:00 New York.
    now = pd.Timestamp("2026-10-24 16:59", tz=EXCHANGE_TZ)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prospective_report, "CUTOFF", pd.Timestamp("2026-10-21").date())
        new = prospective_report.completed_new_sessions(predictions, now)

    assert sorted(new["session"].unique()) == ["2026-10-22", "2026-10-23"]


def test_holdout_stops_at_the_checkpoint(monkeypatch):
    monkeypatch.setattr(prospective_report, "CUTOFF", pd.Timestamp("2026-10-19").date())
    monkeypatch.setattr(prospective_report, "CHECKPOINT", 2)
    now = pd.Timestamp("2026-12-01", tz=EXCHANGE_TZ)

    new = prospective_report.completed_new_sessions(saved_predictions(), now)

    assert sorted(new["session"].unique()) == ["2026-10-20", "2026-10-21"]


def test_holdout_command_reports_new_sessions(monkeypatch, capsys, reports):
    monkeypatch.setattr(prospective_report, "CUTOFF", pd.Timestamp("2026-10-21").date())
    now = pd.Timestamp("2026-12-01", tz=EXCHANGE_TZ)

    summary = prospective_report.run(reports, now=now)

    assert list(summary.index) == METHODS
    assert (reports / "ablation" / "new_session_errors.csv").exists()
    assert "Checkpoint not reached" in capsys.readouterr().out


def test_holdout_with_no_new_sessions(monkeypatch, capsys, reports):
    monkeypatch.setattr(prospective_report, "CUTOFF", pd.Timestamp("2026-12-31").date())

    main(["holdout", "--reports", str(reports)])

    assert "No completed sessions" in capsys.readouterr().out
