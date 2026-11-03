"""Live-v1 issuance, delayed scoring and a predefined evaluation ledger.

CLI timestamps come from the local UTC clock, never a user-supplied backdate.
Tests inject a clock into service functions; simulated runs are not live proof.
"""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ledger
from .data import load_cache, update_cache
from .live_data import (
    FEATURES,
    HOUR,
    contract_bars,
    live_examples,
    load_schedule,
    strict_hours,
    utc,
)
from .uncertainty import residual_interval


def code_fingerprint() -> str:
    """Include all package Python sources, in stable relative-name order."""
    root = Path(__file__).parent
    blob = b"".join(
        p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n")
        for p in sorted(root.glob("*.py"))
    )
    return hashlib.sha256(blob).hexdigest()


def freeze(
    schedule_path: Path,
    protocol_path: Path,
    db: Path,
    *,
    calendar_source: str,
    contract_source: str,
    instrument: str,
    clock=None,
) -> dict:
    """Freeze a future-start protocol with externally verified metadata."""
    now = utc((clock or (lambda: pd.Timestamp.now(tz="UTC")))())
    schedule = load_schedule(schedule_path)
    future = schedule.loc[schedule["open"] > now]
    if len(future) < 20:
        raise ValueError("Manifest requires at least 20 future sessions")
    if (
        not calendar_source.strip()
        or not contract_source.strip()
        or not instrument.strip()
    ):
        raise ValueError(
            "Instrument and calendar/contract metadata provenance required"
        )
    if protocol_path.exists():
        raise ValueError("Protocol already exists; use it without overwriting")
    serial = schedule.copy()
    for col in ["open", "close"]:
        serial[col] = serial[col].map(lambda x: x.isoformat())
    protocol = {
        "schema": "live-v1",
        "created_at": now.isoformat(),
        "instrument": instrument,
        "calendar_source": calendar_source,
        "contract_source": contract_source,
        "sessions": serial.to_dict(orient="records"),
        "evaluation_sessions": future["session"].iloc[:20].tolist(),
        "features": FEATURES,
        "alpha": 1.0,
        "target_transform": "original",
        "min_training_examples": 120,
        "min_calibration": 30,
        "coverage": 0.9,
        # Yahoo serves COMEX minute bars about 10 minutes late; allow 15.
        "data_delay_seconds": 900,
        "outcome_grace_minutes": 30,
        "missing_policy": "exact_60_returns; no_fill; exclude_open; break_lags",
        "roll_policy": "manifest_contract_segments; reset_features; exclude_boundary",
        "lead_policy": "target_t_uses_completed_hour_ending_t_minus_1h",
        "checkpoint": 20,
        "primary": "paired_MAE_ridge_vs_same_hour",
        "secondary": [
            "worst_error",
            "interval_coverage",
            "interval_width",
            "availability",
        ],
        "code_sha256": code_fingerprint(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    ledger.register(db, protocol)
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    with protocol_path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(protocol, indent=2))
    return protocol


def read_protocol(path: Path, *, verify_code: bool = True) -> tuple[dict, pd.DataFrame]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "live-v1":
        raise ValueError("Unsupported protocol")
    if verify_code and protocol["code_sha256"] != code_fingerprint():
        raise ValueError("Code changed since freeze; use frozen code or a new protocol")
    current = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    if verify_code and protocol["versions"] != current:
        raise ValueError("Runtime changed since freeze; restore the frozen environment")
    schedule = pd.DataFrame(protocol["sessions"])
    for col in ["open", "close"]:
        schedule[col] = schedule[col].map(utc)
    return protocol, schedule


def fetch_contracts(
    protocol_path: Path, data_dir: Path, output: Path, *, fetcher=update_cache
) -> dict:
    """Download every manifest contract, then rebuild the per-session bar file.

    Contract `GCZ26` is downloaded as Yahoo symbol `GCZ26.CMX`, so the bars
    come from the named contract itself rather than a continuous series.
    """
    _, schedule = read_protocol(protocol_path)
    caches = {
        contract: fetcher(data_dir / f"{contract.lower()}_1m.csv", f"{contract}.CMX")[0]
        for contract in sorted(schedule["contract_id"].unique())
    }
    bars = contract_bars(schedule, caches)
    output.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(output)
    return {
        "bars": len(bars),
        "latest": bars.index[-1].isoformat() if len(bars) else None,
        "contracts": {contract: len(b) for contract, b in caches.items()},
    }


def issue(cache: Path, protocol_path: Path, db: Path, *, clock=None) -> dict:
    """Issue before the next full hour, rejecting stale or invalid history."""
    clock = clock or (lambda: pd.Timestamp.now(tz="UTC"))
    started = utc(clock())
    protocol, schedule = read_protocol(protocol_path)
    pid = ledger.digest(protocol)
    target = started.floor("h") + HOUR
    session = schedule.loc[
        (schedule["open"] <= target) & (schedule["close"] >= target + HOUR)
    ]
    if (
        len(session) != 1
        or session.iloc[0]["session"] not in protocol["evaluation_sessions"]
    ):
        raise ValueError("Next target is not an eligible evaluation hour")
    # Return existing record on retry instead of producing a revised forecast.
    existing = [
        f
        for f in ledger.records(db, "forecasts")
        if f["protocol_id"] == pid and f["target_start"] == target.isoformat()
    ]
    if existing:
        return existing[0]
    delay = pd.Timedelta(seconds=protocol["data_delay_seconds"])
    if started < target - HOUR + delay:
        raise ValueError("Wait for the configured data availability delay")
    bars = load_cache(cache)
    # Ignore forming/future bars; make provenance a hash of the usable snapshot.
    usable = bars.loc[bars.index + pd.Timedelta(minutes=1) <= started - delay].copy()
    audit = strict_hours(usable, schedule, started - delay)
    if audit.empty:
        raise ValueError("No usable historical hours")
    contract = session.iloc[0]["contract_id"]
    if contract != audit.iloc[-1]["contract_id"]:
        raise ValueError("Roll boundary: rebuild same-contract history before issuing")
    latest_required = target - 2 * HOUR
    if (
        latest_required not in audit.index
        or audit.loc[latest_required, "reason"] != "ok"
    ):
        raise ValueError("Latest required input hour is missing, incomplete or invalid")
    # Add a feature-only row. It has no target outcome and cannot enter training.
    pending = pd.DataFrame(
        [
            {
                "end": target + HOUR,
                "session": session.iloc[0]["session"],
                "contract_id": contract,
                "segment": audit.iloc[-1]["segment"],
                "volatility": np.nan,
                "reason": "pending",
            }
        ],
        index=pd.DatetimeIndex([target], name="time"),
    )
    examples = live_examples(pd.concat([audit, pending]))
    row = examples.loc[[target]]
    if row[FEATURES].isna().any().any():
        raise ValueError("Not enough valid recent/same-contract seasonal history")
    train = examples.loc[
        (examples.index + HOUR <= started - delay)
        & examples["contract_id"].eq(contract)
    ].dropna(subset=[*FEATURES, "actual"])
    if len(train) < protocol["min_training_examples"]:
        raise ValueError("Not enough eligible training examples")
    model = make_pipeline(StandardScaler(), Ridge(alpha=protocol["alpha"]))
    model.fit(train[FEATURES], train["actual"])
    ridge = float(max(0.0, model.predict(row[FEATURES])[0]))
    predictions = {
        "ridge_both": ridge,
        "same_hour_5d": float(row["seasonal_5d"].iloc[0]),
    }
    finished = utc(clock())
    if finished >= target:
        raise ValueError("Training finished too late; no forecast was saved")
    # Calibrate from this protocol's genuinely recorded and resolved forecasts only.
    outcomes = {
        o["forecast_id"]: o
        for o in ledger.records(db, "outcomes")
        if o["status"] == "scored" and utc(o["evaluated_at"]) <= finished
    }
    past = [
        f
        for f in ledger.records(db, "forecasts")
        if f["protocol_id"] == pid and f["id"] in outcomes
    ]
    intervals = {}
    for name, prediction in predictions.items():
        errors = [
            abs(f["predictions"][name] - outcomes[f["id"]]["actual"]) for f in past
        ]
        bounds = None
        if len(errors) >= protocol["min_calibration"]:
            bounds = list(
                residual_interval(
                    prediction,
                    errors,
                    coverage=protocol["coverage"],
                    min_history=protocol["min_calibration"],
                )
            )
        intervals[name] = {"bounds": bounds, "calibration_count": len(errors)}
    snapshot = usable.to_csv().encode()
    snapshot_hash = hashlib.sha256(snapshot).hexdigest()
    snapshot_dir = db.parent / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{snapshot_hash}.csv"
    if not snapshot_path.exists():
        with snapshot_path.open("xb") as handle:
            handle.write(snapshot)
    elif hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != snapshot_hash:
        raise ValueError("Stored snapshot failed integrity verification")
    finished = utc(clock())
    if finished >= target:
        raise ValueError("Issuance finished too late; no forecast was saved")
    return ledger.append_forecast(
        db,
        protocol,
        {
            "protocol_id": pid,
            "issued_at": finished.isoformat(),
            "target_start": target.isoformat(),
            "target_end": (target + HOUR).isoformat(),
            "session": session.iloc[0]["session"],
            "contract_id": contract,
            "latest_input_end": (latest_required + HOUR).isoformat(),
            "snapshot_sha256": snapshot_hash,
            "snapshot_available_at": (started - delay).isoformat(),
            "training_rows": len(train),
            "training_last_target_end": (train.index.max() + HOUR).isoformat(),
            "features": {k: float(row[k].iloc[0]) for k in FEATURES},
            "predictions": predictions,
            "intervals": intervals,
            "model_sha256": ledger.digest(
                {
                    "coef": model[-1].coef_.tolist(),
                    "intercept": float(model[-1].intercept_),
                    "scale": model[0].scale_.tolist(),
                    "mean": model[0].mean_.tolist(),
                }
            ),
        },
    )


def resolve(cache: Path, protocol_path: Path, db: Path, *, clock=None) -> dict:
    """Attach first-observed outcomes; late provider revisions never rewrite them."""
    now = utc((clock or (lambda: pd.Timestamp.now(tz="UTC")))())
    protocol, schedule = read_protocol(protocol_path)
    pid = ledger.digest(protocol)
    delay = pd.Timedelta(seconds=protocol["data_delay_seconds"])
    bars = load_cache(cache)
    audit = strict_hours(
        bars.loc[bars.index + pd.Timedelta(minutes=1) <= now - delay],
        schedule,
        now - delay,
    )
    resolved = {o["forecast_id"] for o in ledger.records(db, "outcomes")}
    counts = {"scored": 0, "excluded": 0, "pending": 0}
    for forecast in ledger.records(db, "forecasts"):
        if forecast["protocol_id"] != pid or forecast["id"] in resolved:
            continue
        end = utc(forecast["target_end"])
        if now < end + delay:
            counts["pending"] += 1
            continue
        t = utc(forecast["target_start"])
        reason = (
            "missing_target_hour" if t not in audit.index else audit.loc[t, "reason"]
        )
        if reason != "ok" and now < end + pd.Timedelta(
            minutes=protocol["outcome_grace_minutes"]
        ):
            counts["pending"] += 1
            continue
        outcome = {
            "evaluated_at": now.isoformat(),
            "status": "excluded",
            "reason": reason,
            "actual": None,
        }
        if reason == "ok":
            outcome.update(status="scored", actual=float(audit.loc[t, "volatility"]))
        else:
            outcome["reason"] = str(reason)
        ledger.append_outcome(db, forecast, outcome)
        counts[outcome["status"]] += 1
    return counts


def report(protocol_path: Path, db: Path, output: Path, *, clock=None) -> dict:
    """Fixed-denominator checkpoint: missed issuance and excluded data stay visible."""
    now = utc((clock or (lambda: pd.Timestamp.now(tz="UTC")))())
    protocol, schedule = read_protocol(protocol_path, verify_code=False)
    pid = ledger.digest(protocol)
    selected = schedule.loc[schedule["session"].isin(protocol["evaluation_sessions"])]
    forecasts = [f for f in ledger.records(db, "forecasts") if f["protocol_id"] == pid]
    outcomes = {o["forecast_id"]: o for o in ledger.records(db, "outcomes")}
    elapsed = selected.loc[selected["close"] + pd.Timedelta(minutes=30) <= now]
    expected = sum(int((s.close - s.open) / HOUR) for s in elapsed.itertuples())
    settled_forecasts = [
        f for f in forecasts if f["session"] in elapsed["session"].tolist()
    ]
    scored = [
        f
        for f in settled_forecasts
        if outcomes.get(f["id"], {}).get("status") == "scored"
    ]
    metrics = []
    for method in ["same_hour_5d", "ridge_both"]:
        errors = [
            abs(f["predictions"][method] - outcomes[f["id"]]["actual"]) for f in scored
        ]
        eligible = [f for f in scored if f["intervals"][method]["bounds"] is not None]
        hits = [
            f["intervals"][method]["bounds"][0]
            <= outcomes[f["id"]]["actual"]
            <= f["intervals"][method]["bounds"][1]
            for f in eligible
        ]
        widths = [np.diff(f["intervals"][method]["bounds"])[0] for f in eligible]
        metrics.append(
            {
                "method": method,
                "forecasts": len(scored),
                "mae_pp": float(np.mean(errors) * 100) if errors else None,
                "worst_pp": float(max(errors) * 100) if errors else None,
                "interval_forecasts": len(hits),
                "coverage_pct": float(np.mean(hits) * 100) if hits else None,
                "mean_width_pp": float(np.mean(widths) * 100) if widths else None,
            }
        )
    result = {
        "protocol_id": pid,
        "as_of": now.isoformat(),
        "completed_sessions": len(elapsed),
        "checkpoint": 20,
        "expected_hours_completed_sessions": expected,
        "issued_completed_sessions": len(settled_forecasts),
        "not_issued": expected - len(settled_forecasts),
        "pending": sum(f["id"] not in outcomes for f in settled_forecasts),
        "excluded": sum(
            outcomes.get(f["id"], {}).get("status") == "excluded"
            for f in settled_forecasts
        ),
        "status": "checkpoint_reached" if len(elapsed) == 20 else "collecting",
        "metrics": metrics,
    }
    session_rows = []
    for session in elapsed["session"]:
        paired = [f for f in scored if f["session"] == session]
        row = {"session": session, "paired_forecasts": len(paired)}
        for method in ["same_hour_5d", "ridge_both"]:
            errors = [
                abs(f["predictions"][method] - outcomes[f["id"]]["actual"])
                for f in paired
            ]
            row[method + "_mae_pp"] = float(np.mean(errors) * 100) if errors else None
        session_rows.append(row)
    result["sessions_with_scores"] = sum(
        r["paired_forecasts"] > 0 for r in session_rows
    )
    result["ridge_session_wins"] = sum(
        r["paired_forecasts"] > 0 and r["ridge_both_mae_pp"] < r["same_hour_5d_mae_pp"]
        for r in session_rows
    )
    result["ridge_minus_baseline_mae_pp"] = (
        metrics[1]["mae_pp"] - metrics[0]["mae_pp"] if scored else None
    )
    result["scored_fraction_of_scheduled_hours"] = (
        len(scored) / expected if expected else None
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "live_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    pd.DataFrame(metrics).to_csv(output / "live_metrics.csv", index=False)
    pd.DataFrame(session_rows).to_csv(output / "live_sessions.csv", index=False)
    return result


def replay(protocol_path: Path, db: Path, forecast_id: str) -> dict:
    """Recompute a recorded forecast from its exact private input snapshot."""
    protocol, schedule = read_protocol(protocol_path)
    forecasts = [
        f
        for f in ledger.records(db, "forecasts")
        if f["id"] == forecast_id and f["protocol_id"] == ledger.digest(protocol)
    ]
    if len(forecasts) != 1:
        raise ValueError("Forecast not found in this protocol")
    recorded = forecasts[0]
    snapshot = db.parent / "snapshots" / f"{recorded['snapshot_sha256']}.csv"
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != recorded["snapshot_sha256"]:
        raise ValueError("Snapshot hash mismatch")
    bars = load_cache(snapshot)
    available = utc(recorded["snapshot_available_at"])
    hours = strict_hours(bars, schedule, available)
    target = utc(recorded["target_start"])
    pending = pd.DataFrame(
        [
            {
                "end": target + HOUR,
                "session": recorded["session"],
                "contract_id": recorded["contract_id"],
                "segment": hours.iloc[-1]["segment"],
                "volatility": np.nan,
                "reason": "pending",
            }
        ],
        index=pd.DatetimeIndex([target], name="time"),
    )
    examples = live_examples(pd.concat([hours, pending]))
    train = examples.loc[
        (examples.index + HOUR <= available)
        & examples["contract_id"].eq(recorded["contract_id"])
    ].dropna(subset=[*FEATURES, "actual"])
    model = make_pipeline(StandardScaler(), Ridge(alpha=protocol["alpha"]))
    model.fit(train[FEATURES], train["actual"])
    ridge = max(0.0, float(model.predict(examples.loc[[target], FEATURES])[0]))
    values = {
        "ridge_both": ridge,
        "same_hour_5d": float(examples.loc[target, "seasonal_5d"]),
    }
    if not all(
        np.isclose(values[k], recorded["predictions"][k], rtol=1e-12, atol=1e-14)
        for k in values
    ):
        raise ValueError("Forecast reproduction mismatch")
    return {
        "forecast_id": forecast_id,
        "verified": True,
        "predictions": values,
        "tolerance": {"rtol": 1e-12, "atol": 1e-14},
    }
