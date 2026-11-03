# Live-v1: forecasts recorded before outcomes exist

The historical study in the README replays past data. `live-v1` is a separate
study that records each forecast before its target hour starts and scores it
afterwards. Like the rest of the project, it predicts **how much gold moves**,
not its next price or direction.

This guide covers three parts: recording forecasts, fixing the evaluation in
advance, and letting another installation check the work.

## 1. Record the answer before opening the answer book

Think of writing a weather guess in a notebook before tomorrow arrives.
`live-issue` writes the guess; `live-resolve` later writes what happened.
SQLite rejects UPDATE and DELETE, and retries return the original record.
Inputs are saved under their SHA-256 filenames for replay. Keep these private.

This is application-level append-only storage, not external notarization.
The machine owner can change the database, source or clock. For a public timing
claim, publish signed forecast hashes to an independently timestamped service
before targets start. That external evidence is not configured here. Never call
a replay or a test-clock simulation a live-issued result.

## 2. Agree on the exam before taking it

Freeze 20 future sessions. Do not change code, libraries, features, alpha, missing
rules or the endpoint during collection. Runtime and source checks reject drift.
The primary comparison is paired MAE: Ridge minus same-hour baseline; negative
means Ridge won. Report session wins, worst error, interval coverage and widths,
plus how many scheduled hours were missed, pending or excluded. No accuracy or
statistical significance is promised, and 20 sessions is an initial checkpoint.
Do not stop early because a chart looks good or extend only because it looks bad.
A protocol change requires a separate new study and must retain the old ledger.

Live-v1 deliberately uses the hour ending one hour before the target starts.
For a 14:00–15:00 target, its most recent input hour is 12:00–13:00.
Issue between 13:15 and 14:00: Yahoo serves COMEX minute bars about 10 minutes
late, so the protocol allows a 15-minute data delay plus time to fit.
The original replay assumed boundary-time availability; numbers are not comparable.

### Metadata comes first

Provide a CSV covering historical training sessions and at least 20 future
sessions. Columns:

```csv
session,open,close,contract_id
2030-01-02,2030-01-01T23:00:00Z,2030-01-02T22:00:00Z,EXAMPLE_ONLY
```

This single row is a format illustration, **not a verified trading calendar or
contract**. Use actual exchange holiday/early-close hours, timezone-aware UTC
instants and the actual underlying contract represented by each session's bars.
Record calendar and contract source URLs/version dates. Whole-hour boundaries
only are supported; otherwise fail rather than silently round an early close.
DST is represented by explicit UTC times, not guessed from a fixed offset.

The Yahoo `GC=F` cache does not identify the underlying contract. A price jump
cannot reliably identify a roll. Obtain verifiable contract mapping from the data
provider or use identifiable individual-contract data with documented provenance.
Do not invent identifiers to bypass this requirement. Metadata is an operator
attestation; the software checks consistency but cannot verify the provider's truth.
If bars carry a `contract_id` column, each required minute is checked against it.

`gold-vol live-fetch` handles this for Yahoo: each contract ID in the manifest
(for example `GCZ26`) is downloaded as its own Yahoo symbol (`GCZ26.CMX`) into
`data/<contract>_1m.csv`. It then writes `live/bars.csv`, taking each session's
bars from that session's contract and adding a `contract_id` column. Plain
`gold-vol fetch` still downloads the continuous `GC=F` feed, which names no
contract.

At every contract transition, seasonal and recent features reset. A new contract
needs sufficient same-contract history, so forecasts may stop during warm-up.
Each valid hour needs 61 consecutive positive finite closes for exactly 60 returns.
No filling or gap bridging. The first hour after every session break is excluded.
Missing hours break lag chains; they are not squeezed out of time.

### Commands

Run from the project root with the virtual environment active (PowerShell shown;
the commands are the same in other shells). Replace the example metadata
arguments with real, verified information.

```powershell
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps .
python -m pytest
ruff check .
gold-vol live-init --sessions sessions.csv --instrument "VERIFIED INSTRUMENT" --calendar-source "VERIFIED CALENDAR URL AND DATE" --contract-source "VERIFIED CONTRACT MAPPING URL AND DATE"
```

Commit the source and review protocol.json before collecting. Back up the local
ledger and private snapshots separately. Do not commit provider data to GitHub.
Never modify protocol.json after registration. Its hash identifies the study.

During an eligible session, after the configured 15-minute data delay and before
the next hour begins:

```powershell
gold-vol live-fetch
gold-vol --cache live\bars.csv live-issue
gold-vol --cache live\bars.csv live-resolve
```

[`scripts/live_hourly.ps1`](../scripts/live_hourly.ps1) runs these three steps
and logs to `live\hourly.log`. Schedule it at 16 minutes past every hour. The
script is outside the package, so it is not part of the code fingerprint.

At any time, for the fixed-denominator checkpoint report:

```powershell
gold-vol live-report
```

Missing outcomes wait until 30 minutes after target end, then are permanently
excluded on the next resolve run. Run resolve regularly: late resolution records
what the cache contains at that later time, not a fictional earlier observation.
Revisions never replace an already stored outcome. Missed forecasts cannot be
backfilled. Run issue each eligible hour; no scheduler is silently installed.
All scheduled hours form the availability denominator, including known opening
hour exclusions. Read the counts alongside MAE; selective availability matters.

Intervals stay empty until 30 earlier live forecasts have resolved. They use only
those observed errors. A 90% target is an aim, not a future coverage guarantee.

## 3. Let another installation check the work

`gold-vol reproduce` runs a deterministic fictional-data experiment offline.
Compare its `synthetic_result.json` with `reports/reproduction/reference.json`.
For an automated build/install/comparison, run:

```powershell
python scripts/verify_clean_install.py
```

This creates a temporary environment and installs `requirements-reproduction.txt`,
which pins transitive runtime dependencies as well as direct dependencies.
This checks packaging and computation, not real-market predictive skill.

For an actual saved forecast, obtain its ID from issuance output, then run:

```powershell
gold-vol live-replay --forecast-id REPLACE_WITH_ID
```

Replay verifies the private snapshot hash and recomputes both point predictions
with the frozen source and runtime (relative tolerance 1e-12, absolute 1e-14).
It does not certify original wall-clock issuance or validate exchange metadata.
An independent reviewer needs the exact released wheel/source, pinned environment,
protocol, ledger and lawfully shared private snapshots. They should install into
a new virtual environment, run outside the source folder, and record results.
The clean-install check confirms the installed package does not depend on the
source folder; it is not an independent human replication of a market result.

## Status

The workflow is implemented and tested on simulated data. No live-v1 forecasts
have been issued yet, so there is no live result to report.
