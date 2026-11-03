"""Holdout: score sessions that arrived after the method was frozen.

The ablation was designed and written up on sessions through CUTOFF.
Every later session is new evidence that could not have influenced any
choice. The checkpoint is fixed in advance: the first CHECKPOINT
completed sessions after the cutoff, scored with the same procedure.
"""

from datetime import date, datetime, time
from pathlib import Path

import pandas as pd

from .data import EXCHANGE_TZ
from .evaluation import DEFAULT_REPORTS

CUTOFF = date(2026, 10, 23)
CHECKPOINT = 20
METHODS = ["same_hour_5d", "ridge_both"]
# Regular close; holiday schedules would need an exchange calendar.
SESSION_CLOSE = time(17)


def completed_new_sessions(
    predictions: pd.DataFrame, now: pd.Timestamp
) -> pd.DataFrame:
    """Forecasts from finished sessions after CUTOFF, up to CHECKPOINT."""
    days = pd.to_datetime(predictions["session"]).dt.date
    closes = days.map(
        lambda d: pd.Timestamp(datetime.combine(d, SESSION_CLOSE), tz=EXCHANGE_TZ)
    )
    new = predictions.loc[(days > CUTOFF) & (closes <= now)]
    chosen = sorted(new["session"].unique())[:CHECKPOINT]
    return new.loc[new["session"].isin(chosen)]


def run(
    reports: Path = DEFAULT_REPORTS, now: pd.Timestamp | None = None
) -> pd.DataFrame | None:
    """Score the holdout sessions in `reports`/ablation."""
    folder = reports / "ablation"
    now = now if now is not None else pd.Timestamp.now(tz=EXCHANGE_TZ)
    new = completed_new_sessions(pd.read_csv(folder / "predictions.csv"), now)
    if new.empty:
        print(f"No completed sessions after {CUTOFF} yet.")
        return None

    errors = new[METHODS].sub(new["actual"], axis=0).abs() * 100
    per_session = errors.groupby(new["session"]).mean()
    summary = pd.DataFrame(
        {"mae_pp": errors.mean(), "worst_pp": errors.max()}
    ).rename_axis("method")
    wins = int((per_session["ridge_both"] < per_session["same_hour_5d"]).sum())
    sessions = len(per_session)

    print(
        f"Holdout after {CUTOFF}: {sessions}/{CHECKPOINT} sessions, "
        f"{len(new)} forecasts."
    )
    print("\nMAE in percentage points:")
    print(summary.round(4).to_string())
    print(f"\nridge_both beat same_hour_5d in {wins}/{sessions} sessions.")
    if sessions < CHECKPOINT:
        print("Checkpoint not reached; keep the procedure unchanged.")

    summary.to_csv(folder / "new_session_metrics.csv")
    per_session.to_csv(folder / "new_session_errors.csv")
    return summary


if __name__ == "__main__":
    run()
