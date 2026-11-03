import copy

import pandas as pd
import pytest

from gold_volatility.ablation import (
    BASELINES,
    REFERENCE,
    ablation_forecasts,
    by_clock_hour,
)
from gold_volatility.cli import main
from gold_volatility.evaluation import CANDIDATES, CONFIG, trading_session

GROUPS = list(CONFIG["ablation_groups"])


@pytest.fixture(scope="module")
def forecasts(long_examples):
    return ablation_forecasts(long_examples)


def test_each_group_is_tuned_only_on_its_own_inputs(forecasts):
    for group in GROUPS:
        settings = forecasts[f"{group}_settings"]
        assert settings.str.startswith(f"ridge[{group},").all()


def test_ablation_leaves_the_main_search_unchanged(long_examples):
    config, candidates = copy.deepcopy(CONFIG), copy.deepcopy(CANDIDATES)

    ablation_forecasts(long_examples)

    assert config == CONFIG
    assert candidates == CANDIDATES


def test_ablation_ignores_later_sessions(long_examples, forecasts):
    cutoff = sorted(forecasts["session"].unique())[2]
    earlier = long_examples[trading_session(long_examples.index) <= cutoff]

    truncated = ablation_forecasts(earlier)

    pd.testing.assert_frame_equal(forecasts[forecasts["session"] <= cutoff], truncated)


def test_too_little_history_is_an_error(long_examples):
    first = sorted(trading_session(long_examples.index).unique())[0]

    with pytest.raises(ValueError, match="sessions of data"):
        ablation_forecasts(long_examples[trading_session(long_examples.index) == first])


def test_hourly_table_covers_every_forecast(forecasts):
    methods = [*BASELINES, *GROUPS]

    table = by_clock_hour(forecasts, methods)

    assert table["forecasts"].sum() == len(forecasts)
    assert table.index.isin(range(24)).all()
    assert (table[methods] >= 0).all().all()
    difference = table["ridge_both"] - table[REFERENCE]
    pd.testing.assert_series_equal(
        table[f"ridge_both_vs_{REFERENCE}_pp"], difference, check_names=False
    )


def test_ablation_command_writes_every_report(capsys, tmp_path, long_bars):
    cache = tmp_path / "cache.csv"
    long_bars.to_csv(cache)
    reports = tmp_path / "reports"

    main(["--cache", str(cache), "ablation", "--reports", str(reports)])

    written = {p.name for p in (reports / "ablation").iterdir()}
    assert written == {"hourly.csv", "metrics.csv", "predictions.csv", "sessions.csv"}
    metrics = pd.read_csv(reports / "ablation" / "metrics.csv", index_col="method")
    assert list(metrics.index) == [*BASELINES, *GROUPS]
    assert metrics.loc[REFERENCE, f"vs_{REFERENCE}_pp"] == 0
    assert "BY NEW YORK HOUR" in capsys.readouterr().out
