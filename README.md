# Gold Volatility Lab

[![CI](https://github.com/chisty38/gold-volatility-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/chisty38/gold-volatility-lab/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Forecasts how much gold futures will move in the next hour, using 1-minute
COMEX prices. Every forecast comes from a model trained only on earlier
trading sessions. The project's question: **how much accuracy do you get
from very cheap models?**

**Result (8 sessions, 173 forecasts): most of the accuracy comes from
knowing the time of day.** A plain average of the same clock hour over the
last 5 sessions cuts error by 21% against the "next hour looks like the last
hour" baseline, with no training at all. A two-input Ridge regression adds a
further **7%** over that average, but its 95% interval only just excludes
zero and it wins 6 of 8 sessions. A holdout of 20 later sessions will
decide whether that edge is real; 6 are done so far.

> **Two studies.** Everything below replays historical data. A separate
> study, *live-v1*, records each forecast before its hour starts. Its
> [protocol](docs/live-v1/protocol.json) was frozen on 3 November, and it is
> collecting 20 sessions from 4 November to 3 December; there are no results
> yet. See [docs/LIVE_GUIDE.md](docs/LIVE_GUIDE.md).

![Gold volatility by time of day, and walk-forward forecasts](reports/evaluate_through_oct23/chart.png)

## Results

COMEX gold futures (GC=F) at about $4,000/oz. There are 173 next-hour
forecasts over 8 trading sessions (14–23 October 2026). Before each session,
the model is retuned and refit using only earlier sessions. This is the run
the write-up was based on, kept in
[`reports/evaluate_through_oct23/`](reports/evaluate_through_oct23/);
`gold-vol evaluate` writes the latest run, on all data so far, to
`reports/real_*`.

| Method | Error (pp) | Error ($/oz) | vs. previous hour | 95% CI (pp) | Sessions won |
| --- | --- | --- | --- | --- | --- |
| Previous hour (persistence) | 0.0712 | $2.85 | — | — | — |
| Average of last 3 hours | 0.0798 | $3.20 | +12% | −0.002 to +0.017 | 1 / 8 |
| Same clock hour, last 5 sessions | 0.0561 | $2.25 | −21% | −0.020 to −0.004 | 7 / 8 |
| **Walk-forward Ridge** | **0.0520** | **$2.09** | **−27%** | **−0.023 to −0.013** | **8 / 8** |

*How to read this:* a typical hour moves gold by about 0.21% (about $8/oz).
Errors are the mean absolute difference between forecast and actual hourly
volatility. Dollar values use the latest price. The "vs. previous hour",
confidence-interval and "Sessions won" columns all compare against the
previous-hour forecast; intervals come from a block bootstrap of the change
in error. Ridge against the same-hour average is covered under Findings.

### Findings

- **Time of day dominates.** Gold is about 2.5× more volatile around the US
  open (08:00–11:00 New York) and the Asian open (20:00–22:00) than in the
  late afternoon. The previous-hour forecast always reacts one hour late to
  these regular spikes. In every session, the walk-forward search chose a
  feature set that includes the same clock hour in recent sessions.
- **Most of the gain needs no training.** A plain average of the same clock
  hour gets 21% of the 27%. Ridge adds a further 7%, which is only just
  positive in this exploratory sample (95% CI −0.009 to −0.0002 pp; wins 6 of 8 sessions).
- **Smoothing hurts.** Averaging the last 3 hours is worse than using only
  the last hour, because it blurs the intraday pattern.
- **It is cheap.** Each chosen model has 2–3 inputs. A full walk-forward run
  fits about 400 models and takes a few seconds on a laptop.

### Ablation: which clue does the work?

`gold-vol ablation` trains three Ridge models on the same folds, each with
the same tuning budget, but with different inputs. All are compared with
the plain same-hour average, which needs no training. The table is the
8-session run this write-up was based on, kept in
[`reports/ablation_through_oct23/`](reports/ablation_through_oct23/).

| Model sees | Error (pp) | vs. same-hour average | 95% CI (pp) | Sessions won |
| --- | --- | --- | --- | --- |
| Same clock hour only | 0.0592 | +6% | −0.003 to +0.008 | 3 / 8 |
| Last 3 hours only | 0.0582 | +4% | −0.007 to +0.007 | 2 / 8 |
| **Both** | **0.0525** | **−6%** | **−0.009 to +0.001** | **6 / 8** |

- **Neither clue is enough alone.** Each single-clue model is worse than
  the untrained average. Only by combining them does Ridge pull ahead.
- **The gain is at the US open.** By New York hour
  ([`hourly.csv`](reports/ablation_through_oct23/hourly.csv)), the combined model gains
  most at 09:00–11:00, when news moves gold away from its usual pattern
  and recent hours catch it. Through the Asian evening the plain average
  is as good or better.
- **Not yet significant.** The interval just includes zero. With 7–8
  forecasts per clock hour, the hourly results are a lead to follow up,
  not a conclusion.

### Holdout: sessions after the write-up

The method was fixed on 23 October. There is no independent timestamp proving
that, so treat this as a date-cutoff holdout, not a pre-registered one.
`gold-vol holdout` scores only sessions that closed after that date, with
no change to features, tuning or code. The checkpoint was fixed in
advance: the first 20 such sessions.

| Method | Error (pp) | Worst hour (pp) | Sessions won |
| --- | --- | --- | --- |
| Same clock hour, last 5 sessions | 0.0671 | 0.737 | — |
| **Ridge, both clues** | **0.0610** | **0.762** | **3 / 6** |

Six of 20 sessions so far (130 forecasts, 26 October – 2 November). Ridge's
error is 9% lower overall, but it wins only half the sessions, and most of
the gap comes from one volatile session (28 October). Without it, Ridge is
2% ahead. This is a progress report; the comparison is decided at the
checkpoint, whichever way it goes.

### Prediction intervals: how far off can the forecast be?

`gold-vol intervals` puts a 90% range around each forecast: the forecast
plus or minus the 90th percentile of its own earlier absolute errors.
Only errors whose hour has already finished are used, so a range issued
at 10:00 never depends on the 10:00–11:00 outcome. The first 30 forecasts
are used only to calibrate. Figures are for all forecasts through
3 November.

| Forecast | Ranges | Caught | Coverage | Mean width (pp) |
| --- | --- | --- | --- | --- |
| Same clock hour, last 5 sessions | 293 | 261 | 89.1% | 0.236 |
| Ridge, both clues | 293 | 264 | 90.1% | 0.230 |

- **Pooled coverage hits the target.** Both methods land within about
  1 point of 90%. Ridge's ranges are 2.5% narrower, which is too small a
  gap to call with 293 ranges.
- **The average hides the time of day.** By New York hour
  ([`hourly.csv`](reports/uncertainty/hourly.csv)), the ranges catch only
  71–78% of outcomes at the US open (08:00–11:00) but 92% in all other
  hours. A
  single width for every hour is too narrow when gold is busiest and too
  wide when it is calm. This is the same pattern that drives the point
  forecast, and the next step is to scale the width by clock hour.

## Quick start

Requires Python 3.14.

```bash
git clone https://github.com/chisty38/gold-volatility-lab.git
cd gold-volatility-lab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

gold-vol fetch       # download 1-minute GC=F bars into data/ (extends the cache)
gold-vol evaluate    # walk-forward evaluation; writes reports/
gold-vol ablation    # which inputs matter, by session and clock hour
gold-vol intervals   # 90% ranges from past errors; coverage by hour
gold-vol holdout     # score sessions after the 23 October cutoff
gold-vol reproduce   # offline check on synthetic data (no download)
pytest --cov         # 88 offline tests
```

`gold-vol fetch` prints what changed, for example `+30 new bars, 0 revised`.
Yahoo keeps only about 30 days of minute data, so fetching every week or two
builds a longer history over time.

## How it works

```mermaid
flowchart LR
    A[Yahoo Finance<br/>1-minute GC=F bars] -->|gold-vol fetch| B[(data/ cache<br/>merged, deduplicated)]
    B --> C[Minute log returns<br/>pauses discarded]
    C --> D[Hourly volatility<br/>complete hours only]
    D --> E[Features<br/>lags, averages, same clock hour]
    E --> F[Walk-forward loop<br/>tune, refit, forecast each session]
    F --> G[reports/<br/>metrics, CIs, chart, run record]
```

| Module | Responsibility |
| --- | --- |
| [`data.py`](src/gold_volatility/data.py) | Download, cache merge, trading-time hourly examples, time-of-day features |
| [`features.py`](src/gold_volatility/features.py) | Past-only lag and rolling-average features, with input validation |
| [`evaluation.py`](src/gold_volatility/evaluation.py) | Walk-forward loop, Ridge search, baselines, bootstrap CIs, reports |
| [`ablation.py`](src/gold_volatility/ablation.py) | Same folds and tuning, different inputs; results by session and New York hour |
| [`uncertainty.py`](src/gold_volatility/uncertainty.py) | Prediction intervals from past absolute errors, using only finished hours |
| [`uncertainty_report.py`](src/gold_volatility/uncertainty_report.py) | Interval coverage and width, pooled, by session and by New York hour |
| [`prospective_report.py`](src/gold_volatility/prospective_report.py) | Holdout scoring of sessions after the 23 October cutoff |
| [`live_data.py`](src/gold_volatility/live_data.py) | Live-v1 data rules: session manifest, exactly 60 returns per hour, per-contract features |
| [`live.py`](src/gold_volatility/live.py) | Live-v1 protocol freeze, per-contract data fetch, forecast issue, delayed scoring, replay and report |
| [`ledger.py`](src/gold_volatility/ledger.py) | Append-only SQLite record of protocols, forecasts and outcomes |
| [`reproduce.py`](src/gold_volatility/reproduce.py) | Deterministic synthetic experiment for clean-install checks |
| [`cli.py`](src/gold_volatility/cli.py) | `gold-vol fetch`, `evaluate`, `ablation`, `intervals`, `holdout`, `reproduce` and `live-*` |

**Forecast target.** At time *t*, forecast the volatility of the clock hour
starting at *t*. Volatility is the standard deviation of that hour's
one-minute log returns, scaled by √60.

**Candidates.** Ridge regression on standardized inputs. It searches 5
feature sets × raw or log target × 5 penalty strengths = 50 settings per
session:

| Feature set | Inputs |
| --- | --- |
| `lags` | last hour, 1 hour ago, 2 hours ago |
| `har_avg` | last hour, mean of last 6 hourly values, mean of last 24 |
| `har_direct` | last hour, realized vol over 6 h and over 24 h of returns |
| `seasonal` | last hour, same clock hour averaged over 5 sessions |
| `har_seasonal` | last hour, 24-hour mean, same clock hour over 5 sessions |

## Keeping the evaluation honest

- **No look-ahead.** Every feature at *t* uses only prices up to *t*. Tests
  change all prices after a cutoff and check that no earlier feature
  changes.
- **Walk-forward, one session at a time.** Each session is forecast by a
  model trained only on earlier sessions. A test deletes later sessions and
  checks that every earlier forecast stays the same.
- **Tuning never sees the test session.** Settings are chosen on the 3 most
  recent past sessions, then refit on all past sessions.
- **Intervals use only finished outcomes.** A test changes every outcome
  after a cutoff and checks that no earlier interval changes.
- **A date-cutoff holdout.** Sessions after 23 October are scored with no
  change to features, tuning or code, and the stopping point (20 sessions)
  was chosen in advance.
- **Market hours are respected.** Returns that span the daily 17:00–18:00
  New York break or a weekend are discarded. An hour needs at least 50
  one-minute returns, and gaps of up to 10 minutes can enter a return.
  (Live-v1 is stricter: exactly 60 consecutive returns.)
- **The tests were tested.** Leaks were planted on purpose: future data in
  the time-of-day feature, and training on the test session. Both made the
  tests fail as intended.
- **Every run is traceable.** `reports/real_run.json` records the SHA-256 of
  the data file, the data window, the settings chosen in each session, and
  library versions.

## Design decisions

| Decision | Why |
| --- | --- |
| Forecast volatility, not price | The direction of the next move is close to unpredictable; its size is not. Volatility forecasts drive stop-losses, position sizing and option pricing. |
| Walk-forward instead of one train/test split | It matches live use and turns one small test set into one test per session. |
| Ridge, not a neural network | The question is accuracy per unit of compute, and with a few hundred hourly examples a linear model is the honest choice. Simple baselines are scored alongside it. |
| MAE with block-bootstrap CIs | Errors within a session are correlated, so resampling whole blocks gives realistic intervals. |
| Standard library HTTP for downloads | No extra dependency for a single JSON endpoint; the download is isolated so tests run offline. |
| Raw data not committed | Yahoo's terms do not allow redistribution. Derived reports are committed so results are visible without running anything. |

## Development

```bash
pre-commit install        # optional: lint and format on every commit
ruff check . && ruff format --check .
pytest --cov              # 96% line coverage; CI fails below 90%
python scripts/verify_clean_install.py   # build, install in a fresh venv, reproduce
```

CI runs linting, the test suite and the clean-install check on every push and
pull request. See [docs/VERIFICATION.md](docs/VERIFICATION.md) for what has been
verified and what that does not prove.
Dependabot keeps dependencies and GitHub Actions up to date.

## Limitations

- **Little data so far:** about 4 weeks of minute bars and 8 forecast
  sessions from one month. The gain is consistent across those sessions,
  but that is not enough to show it holds in different market conditions.
- **Data source:** Yahoo Finance is unofficial and free. GC=F is the
  front-month contract, and contract rolls are not adjusted. The first hour
  of each session is not forecast.
- **Compute is not measured yet:** the project asks about accuracy per unit
  of compute, but training and inference costs are not recorded yet.
- **Intervals are historical replays:** they were computed after the fact
  from saved forecasts, not issued live. Their width does not yet depend
  on the time of day, so coverage is uneven across hours.
- **MAE only:** QLIKE, the standard loss for volatility forecasts, is not
  reported yet.
- **Confidence intervals are exploratory.** The bootstrap resamples blocks of
  23 hourly observations, not whole sessions, and does not account for the
  choices made while developing the method on this same data.
- **Interval coverage is not guaranteed.** With financial time series, past
  coverage of about 90% does not promise 90% in the future.

## Roadmap

1. Scheduled data collection (GitHub Actions) so the history grows daily.
2. Publish the next hour's forecast after each update.
3. GARCH(1,1) and full HAR-RV benchmarks with a time-of-day adjustment.
4. Training and inference cost per model, to report accuracy against compute.
5. QLIKE loss and a Diebold–Mariano test next to MAE.
6. Interval widths scaled by clock hour, judged on coverage in each hour.

## License

[MIT](LICENSE). Market data © its providers; it is not included in this
repository.
