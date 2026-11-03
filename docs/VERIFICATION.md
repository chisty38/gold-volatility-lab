# Verification record

What has been checked, how to repeat it, and what it does not prove.

## Checks run

| Date | Platform | Tests | Line coverage | Lint/format | Clean-wheel reproduction |
| --- | --- | --- | --- | --- | --- |
| 2026-10-28 | Linux x86-64, CPython 3.14.8 | 88 passed | 96.19% | Ruff 0.17.2 clean | Passed |
| 2026-11-03 | Windows 11, CPython 3.14.3 | 88 passed | 96.19% | Ruff 0.17.2 clean | Passed |

The clean-wheel reproduction builds a wheel, installs it with the pinned runtime
dependencies in [`requirements-reproduction.txt`](../requirements-reproduction.txt)
into a new virtual environment, runs `python -I -m gold_volatility reproduce`
outside the source tree, and compares the result with
[`reports/reproduction/reference.json`](../reports/reproduction/reference.json).

## Repeating the checks

```bash
python -m pytest --cov --cov-fail-under=90
ruff check . && ruff format --check .
python scripts/verify_clean_install.py
```

CI runs all three on every push and pull request.

## What the tests exercise

Beyond the walk-forward and leakage tests for the historical study, the live-v1
tests cover: exactly 60 consecutive one-minute returns per hour; missing target
outcomes; feature causality; repeated local hours at the autumn DST change;
separate feature histories per contract; issuing before the target starts;
rejecting a forecast that finishes training too late; idempotent retries and
SQL-level rejection of UPDATE and DELETE; delayed resolution; keeping the first
observed outcome when the provider later revises prices; replay from the saved
input snapshot; interval calibration from resolved records only; a fixed
availability denominator; protocol and manifest validation; and CLI dispatch
with failure logging.

## What this does not prove

- **Not forecasting skill.** `reproduce` uses a fictional, deliberately
  predictable price series. Its accuracy says nothing about gold.
- **Not an independent replication.** The clean install is a separate
  environment on the same machine, not a second person or organisation.
- **Not tamper-proof timing.** The live ledger rejects edits at the application
  level, but whoever controls the machine controls the database, code and
  clock. A public timing claim would need forecast hashes published to an
  independent timestamping service before each target starts; that is not set up.
- **No live result yet.** No live-v1 forecasts have been issued. A 20-session
  study can only be collected going forward.
- **Coverage is not correctness.** Line coverage shows which code ran, not that
  the method is scientifically valid.
