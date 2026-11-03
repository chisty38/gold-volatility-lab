"""Invariant tests for strict data, append-only records and delayed outcomes."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from gold_volatility import ledger, live
from gold_volatility.live_data import (
    HOUR,
    contract_bars,
    live_examples,
    load_schedule,
    strict_hours,
)
from gold_volatility.reproduce import run, synthetic_market


@pytest.fixture(scope="module")
def market():
    return synthetic_market()


@pytest.fixture
def setup_live(tmp_path, market):
    bars, schedule = market
    cache = tmp_path / "bars.csv"
    bars.to_csv(cache)
    manifest = tmp_path / "sessions.csv"
    schedule.to_csv(manifest, index=False)
    protocol = tmp_path / "protocol.json"
    db = tmp_path / "ledger.sqlite"
    now = schedule.iloc[16]["close"] + HOUR
    live.freeze(
        manifest,
        protocol,
        db,
        calendar_source="synthetic",
        contract_source="synthetic",
        instrument="SYNTHETIC",
        clock=lambda: now,
    )
    target = schedule.iloc[17]["open"] + 10 * HOUR
    issued_at = target - pd.Timedelta(minutes=45)
    return cache, protocol, db, target, issued_at


def test_strict_minutes_and_contract_reset(market):
    bars, schedule = market
    audit = strict_hours(bars, schedule, schedule.iloc[1]["close"])
    assert (audit["reason"] == "session_open_or_roll_boundary").sum() == 2
    bad = bars.drop(bars.index[75])
    changed = strict_hours(bad, schedule, schedule.iloc[1]["close"])
    assert changed.iloc[1]["reason"] == "missing_minutes"
    schedule = schedule.copy()
    schedule.loc[1:, "contract_id"] = "SYNTHETIC-B"
    reset = strict_hours(bars, schedule, schedule.iloc[1]["close"])
    examples = live_examples(reset)
    assert (
        examples.loc[schedule.iloc[1]["open"], "vol_now"]
        != examples.loc[schedule.iloc[1]["open"], "vol_now"]
    )


def test_contract_bars_take_each_session_from_its_contract(market):
    bars, schedule = market
    schedule = schedule.iloc[:2].copy()
    schedule.loc[1, "contract_id"] = "SYNTHETIC-B"
    doubled = bars.assign(close=bars["close"] * 2)
    result = contract_bars(schedule, {"SYNTHETIC-A": bars, "SYNTHETIC-B": doubled})
    first, second = schedule.iloc[0], schedule.iloc[1]
    assert result.loc[first.open, "close"] == bars.loc[first.open, "close"]
    assert result.loc[second.open, "close"] == doubled.loc[second.open, "close"]
    assert result.loc[second.open, "contract_id"] == "SYNTHETIC-B"
    assert result.index.max() < second.close
    with pytest.raises(ValueError, match="No bars for contract SYNTHETIC-B"):
        contract_bars(schedule, {"SYNTHETIC-A": bars})


def test_fetched_contract_bars_feed_issue(setup_live, market, tmp_path):
    bars, _ = market
    _, protocol, db, _, now = setup_live
    calls = []

    def fetcher(path, symbol):
        calls.append((path.name, symbol))
        return bars, None

    output = tmp_path / "live" / "bars.csv"
    summary = live.fetch_contracts(protocol, tmp_path, output, fetcher=fetcher)
    assert calls == [("synthetic-a_1m.csv", "SYNTHETIC-A.CMX")]
    assert summary["contracts"] == {"SYNTHETIC-A": len(bars)}
    forecast = live.issue(output, protocol, db, clock=lambda: now)
    assert forecast["contract_id"] == "SYNTHETIC-A"


def test_future_prices_cannot_change_features(market):
    bars, schedule = market
    cutoff = schedule.iloc[15]["open"] + 10 * HOUR
    audit = strict_hours(bars, schedule, schedule.iloc[18]["close"])
    before = live_examples(audit)
    changed = audit.copy()
    changed.loc[changed.index >= cutoff, "volatility"] = 42
    after = live_examples(changed)
    pd.testing.assert_frame_equal(
        before.loc[:cutoff, ["vol_now", "vol_lag_1h", "vol_lag_2h", "seasonal_5d"]],
        after.loc[:cutoff, ["vol_now", "vol_lag_1h", "vol_lag_2h", "seasonal_5d"]],
    )


def test_issue_retry_delayed_scoring_and_revision(setup_live):
    cache, protocol, db, target, now = setup_live
    forecast = live.issue(cache, protocol, db, clock=lambda: now)
    assert pd.Timestamp(forecast["issued_at"]) < target
    assert live.replay(protocol, db, forecast["id"])["verified"]
    assert forecast["intervals"]["ridge_both"]["bounds"] is None
    assert live.issue(cache, protocol, db, clock=lambda: now) == forecast
    assert live.resolve(cache, protocol, db, clock=lambda: target)["pending"] == 1
    assert (
        live.resolve(
            cache, protocol, db, clock=lambda: target + HOUR + pd.Timedelta(minutes=16)
        )["scored"]
        == 1
    )
    original = ledger.records(db, "outcomes")
    bars = pd.read_csv(cache, index_col="time", parse_dates=True)
    bars.loc[bars.index >= target, "close"] *= 2
    bars.to_csv(cache)
    live.resolve(cache, protocol, db, clock=lambda: target + 2 * HOUR)
    assert ledger.records(db, "outcomes") == original
    with (
        ledger.connect(db) as connection,
        pytest.raises(sqlite3.IntegrityError, match="append-only"),
    ):
        connection.execute("DELETE FROM forecasts")
    result = live.report(
        protocol, db, db.parent / "report", clock=lambda: target + 12 * HOUR
    )
    assert result["issued_completed_sessions"] == 1
    assert result["not_issued"] == 19
    assert result["metrics"][0]["forecasts"] == 1


def test_missing_target_is_excluded_after_grace(setup_live):
    cache, protocol, db, target, now = setup_live
    live.issue(cache, protocol, db, clock=lambda: now)
    bars = pd.read_csv(cache, index_col="time", parse_dates=True)
    bars = bars.drop(target + pd.Timedelta(minutes=15))
    bars.to_csv(cache)
    assert (
        live.resolve(
            cache, protocol, db, clock=lambda: target + HOUR + pd.Timedelta(minutes=3)
        )["pending"]
        == 1
    )
    assert (
        live.resolve(
            cache, protocol, db, clock=lambda: target + HOUR + pd.Timedelta(minutes=31)
        )["excluded"]
        == 1
    )
    assert ledger.records(db, "outcomes")[0]["reason"] == "missing_minutes"


def test_late_finish_and_changed_protocol_are_rejected(setup_live):
    cache, protocol, db, target, now = setup_live
    times = iter([now, target, target])
    with pytest.raises(ValueError, match="too late"):
        live.issue(cache, protocol, db, clock=lambda: next(times))
    assert not ledger.records(db, "forecasts")
    import json

    payload = json.loads(protocol.read_text())
    payload["code_sha256"] = "changed"
    protocol.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Code changed"):
        live.issue(cache, protocol, db, clock=lambda: now)


def test_manifest_validation(tmp_path, market):
    _, schedule = market
    path = tmp_path / "manifest.csv"
    schedule.iloc[:2].to_csv(path, index=False)
    assert len(load_schedule(path)) == 2
    bad = schedule.iloc[:2].copy()
    bad.loc[1, "open"] = bad.iloc[0]["open"]
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="overlap"):
        load_schedule(path)
    bad = schedule.iloc[:2].copy()
    bad.loc[0, "contract_id"] = np.nan
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="complete"):
        load_schedule(path)


def test_synthetic_reproduction_is_deterministic(tmp_path):
    assert run(tmp_path / "one") == run(tmp_path / "two")


def test_ledger_rejects_backdating_and_early_outcome(tmp_path):
    db = tmp_path / "records.sqlite"
    protocol = {"test": True}
    payload = {
        "protocol_id": ledger.digest(protocol),
        "issued_at": "2030-01-01T01:00:00+00:00",
        "target_start": "2030-01-01T02:00:00+00:00",
        "target_end": "2030-01-01T03:00:00+00:00",
        "latest_input_end": "2030-01-01T01:00:00+00:00",
    }
    with pytest.raises(ValueError, match="Protocol mismatch"):
        ledger.append_forecast(db, protocol, {**payload, "protocol_id": "bad"})
    with pytest.raises(ValueError, match="before"):
        ledger.append_forecast(
            db, protocol, {**payload, "issued_at": payload["target_start"]}
        )
    with pytest.raises(ValueError, match="not available"):
        ledger.append_forecast(
            db, protocol, {**payload, "latest_input_end": payload["target_start"]}
        )
    saved = ledger.append_forecast(db, protocol, payload)
    with pytest.raises(ValueError, match="unfinished"):
        ledger.append_outcome(db, saved, {"evaluated_at": payload["issued_at"]})
    with pytest.raises(ValueError, match="Unknown"):
        ledger.records(db, "arbitrary")


def test_calibration_uses_resolved_records_only(setup_live):
    import json

    cache, protocol_path, db, target, now = setup_live
    protocol = json.loads(protocol_path.read_text())
    pid = ledger.digest(protocol)
    for i in range(31):
        start = target - (i + 2) * HOUR
        saved = ledger.append_forecast(
            db,
            protocol,
            {
                "protocol_id": pid,
                "issued_at": (start - HOUR).isoformat(),
                "latest_input_end": (start - HOUR).isoformat(),
                "target_start": start.isoformat(),
                "target_end": (start + HOUR).isoformat(),
                "predictions": {"ridge_both": 0.001, "same_hour_5d": 0.001},
            },
        )
        evaluated = now + HOUR if i == 30 else now - pd.Timedelta(minutes=1)
        ledger.append_outcome(
            db,
            saved,
            {
                "evaluated_at": evaluated.isoformat(),
                "actual": 0.002 if i < 30 else 99.0,
                "status": "scored",
            },
        )
    forecast = live.issue(cache, protocol_path, db, clock=lambda: now)
    assert forecast["intervals"]["ridge_both"]["calibration_count"] == 30
    bounds = forecast["intervals"]["ridge_both"]["bounds"]
    assert bounds is not None
    assert bounds[1] < 0.01


def test_live_cli_dispatch_and_failures(monkeypatch, tmp_path):
    from gold_volatility import cli

    monkeypatch.setattr(live, "freeze", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(live, "fetch_contracts", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(live, "issue", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(live, "resolve", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(live, "replay", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(live, "report", lambda *a, **k: {"fake": True})
    cli.main(
        [
            "live-init",
            "--sessions",
            "example",
            "--instrument",
            "synthetic",
            "--calendar-source",
            "synthetic",
            "--contract-source",
            "synthetic",
        ]
    )
    for name in ["live-fetch", "live-issue", "live-resolve", "live-report"]:
        cli.main([name])
    cli.main(["live-replay", "--forecast-id", "example"])

    def fail(*args, **kwargs):
        raise ValueError("Expected failure")

    monkeypatch.setattr(live, "issue", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(["live-issue", "--ledger", str(tmp_path / "fail.sqlite")])
    assert exc.value.code == 2
    assert (
        ledger.records(tmp_path / "fail.sqlite", "events")[0]["error"]
        == "Expected failure"
    )


def test_repeated_dst_hour_respects_feature_availability():
    index = pd.DatetimeIndex(
        [
            *pd.date_range("2026-10-26 05:00", periods=7, freq="D", tz="UTC"),
            pd.Timestamp("2026-11-01 06:00", tz="UTC"),
        ]
    )
    hours = pd.DataFrame(
        {
            "volatility": [1, 2, 3, 4, 5, 6, 999, 8],
            "session": "test",
            "contract_id": "synthetic",
            "segment": 0,
        },
        index=index,
    )
    result = live_examples(hours)
    # The first 01:00 hour's 999 outcome is still unavailable at the cutoff
    # for the repeated 01:00 hour; use the last five earlier days instead.
    assert result.iloc[-1]["seasonal_5d"] == 4.0
