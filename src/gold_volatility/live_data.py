"""Strict, explicit data policy for the separate live-v1 experiment.

The supplied session manifest is an attestation of exchange hours and the
actual contract represented by the bars. No price-jump roll inference.
"""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["seasonal_5d", "vol_now", "vol_lag_1h", "vol_lag_2h"]
MINUTE = pd.Timedelta(minutes=1)
HOUR = pd.Timedelta(hours=1)


def utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("An explicit timezone is required")
    return stamp.tz_convert("UTC")


def load_schedule(path: Path) -> pd.DataFrame:
    schedule = pd.read_csv(path, dtype={"session": str, "contract_id": str})
    required = ["session", "open", "close", "contract_id"]
    if not set(required) <= set(schedule):
        raise ValueError(f"Session CSV requires {required}")
    if schedule.empty or schedule[required].isna().any().any():
        raise ValueError("Session manifest must be nonempty and complete")
    for column in ["open", "close"]:
        schedule[column] = schedule[column].map(utc)
    if schedule["session"].duplicated().any():
        raise ValueError("Session labels must be unique")
    if schedule["contract_id"].str.strip().eq("").any():
        raise ValueError("Actual contract identifiers are required")
    schedule = schedule.sort_values("open").reset_index(drop=True)
    for row in schedule.itertuples():
        pd.Timestamp(row.session)  # Validate the session date.
        if row.open >= row.close:
            raise ValueError("Session open must precede close")
        if row.open != row.open.floor("h") or row.close != row.close.floor("h"):
            raise ValueError("live-v1 supports whole-hour session boundaries only")
    if (
        schedule["open"].iloc[1:].to_numpy() < schedule["close"].iloc[:-1].to_numpy()
    ).any():
        raise ValueError("Sessions may not overlap")
    return schedule


def contract_bars(
    schedule: pd.DataFrame, caches: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Each session's bars, taken from the contract the manifest names for it.

    Sessions never overlap, so no minute can come from two contracts. The
    `contract_id` column lets `strict_hours` check every minute it uses.
    """
    parts = []
    for session in schedule.itertuples():
        if session.contract_id not in caches:
            raise ValueError(f"No bars for contract {session.contract_id}")
        bars = caches[session.contract_id]
        part = bars.loc[
            (bars.index >= session.open) & (bars.index < session.close), ["close"]
        ].copy()
        part["contract_id"] = session.contract_id
        parts.append(part)
    result = pd.concat(parts).sort_index()
    result.index.name = "time"
    return result


def strict_hours(
    bars: pd.DataFrame, schedule: pd.DataFrame, available_at: pd.Timestamp
) -> pd.DataFrame:
    """Audit all elapsed scheduled hours; accept exactly 60 one-minute returns.

    Source timestamps denote minute starts. The price at the minute immediately
    preceding an hour is needed for its first close-to-close return. Thus the
    first hour after a break/roll is deliberately excluded. Missing hours break
    recent-lag chains rather than being silently compressed into trading time.
    """
    available_at = utc(available_at)
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("Bars require timezone-aware timestamps")
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Bar timestamps must be sorted and unique")
    if not set(["close"]) <= set(bars):
        raise ValueError("Bars require close prices")
    if (bars.index != bars.index.floor("min")).any():
        raise ValueError("Bars must be minute-aligned")
    rows = []
    previous_contract = None
    segment = -1
    for session in schedule.itertuples():
        if session.contract_id != previous_contract:
            segment += 1
        previous_contract = session.contract_id
        for start in pd.date_range(
            session.open, session.close, freq="h", inclusive="left"
        ):
            end = start + HOUR
            if end > available_at:
                continue
            # 61 closes -> exactly 60 returns; no bridging missing bars.
            expected = pd.date_range(start - MINUTE, end - MINUTE, freq="min")
            prices = bars["close"].reindex(expected)
            reason = "ok"
            if start == session.open:
                reason = "session_open_or_roll_boundary"
            elif prices.isna().any():
                reason = "missing_minutes"
            elif not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
                reason = "invalid_prices"
            elif "contract_id" in bars:
                contracts = bars["contract_id"].reindex(expected)
                if not contracts.eq(session.contract_id).all():
                    reason = "contract_mismatch_or_roll"
            volatility = np.nan
            if reason == "ok":
                returns = np.diff(np.log(prices.to_numpy()))
                volatility = float(np.std(returns, ddof=0) * np.sqrt(60))
            rows.append(
                {
                    "time": start,
                    "end": end,
                    "session": session.session,
                    "contract_id": session.contract_id,
                    "segment": segment,
                    "volatility": volatility,
                    "reason": reason,
                }
            )
    columns = [
        "time",
        "end",
        "session",
        "contract_id",
        "segment",
        "volatility",
        "reason",
    ]
    return pd.DataFrame(rows, columns=columns).set_index("time")


def live_examples(hours: pd.DataFrame) -> pd.DataFrame:
    """Features for a target hour, available at least one hour before it starts.

    This lead time allows a real job to ingest delayed bars and fit before the
    target starts. It deliberately differs from the legacy boundary-time replay.
    All recent and seasonal features reset across actual contract transitions.
    """
    result = pd.DataFrame(index=hours.index)
    result["actual"] = hours["volatility"]
    result["session"] = hours["session"]
    result["contract_id"] = hours["contract_id"]
    for segment in hours["segment"].unique():
        part = hours.loc[hours["segment"] == segment]
        vol = part["volatility"]
        for name, lag in [("vol_now", 2), ("vol_lag_1h", 3), ("vol_lag_2h", 4)]:
            # Target at t uses hourly volatility starting t-2, ending t-1.
            values = vol.reindex(part.index - lag * HOUR).to_numpy()
            result.loc[part.index, name] = values
        local_hour = part.index.tz_convert("America/New_York").hour
        # A repeated local hour at the autumn DST transition can occur only
        # one UTC hour earlier. Its outcome is not known at the feature cutoff.
        for clock_hour in np.unique(local_hour):
            group = vol.loc[local_hour == clock_hour]
            past_mean = group.rolling(5, min_periods=5).mean()
            values = past_mean.reindex(group.index - 2 * HOUR, method="ffill")
            result.loc[group.index, "seasonal_5d"] = values.to_numpy()
    return result
