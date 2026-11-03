"""Command line: `gold-vol fetch`, `evaluate`, `ablation`, `intervals`, `holdout`,
`reproduce` and the separate `live-*` experiment commands."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .data import DEFAULT_CACHE, EXCHANGE_TZ, SYMBOL, update_cache


def fetch(cache: Path, symbol: str = SYMBOL) -> None:
    bars, stats = update_cache(cache, symbol)
    days = bars.index.tz_convert(EXCHANGE_TZ).normalize().nunique()
    print(
        f"{symbol}: +{stats.added:,} new bars, {stats.revised:,} revised. "
        f"Cache now holds {stats.total:,} one-minute bars, "
        f"{bars.index[0]:%Y-%m-%d %H:%M} to {bars.index[-1]:%Y-%m-%d %H:%M} UTC "
        f"({days} trading days). Latest close: ${bars['close'].iloc[-1]:,.2f}."
    )
    print(f"Saved to {cache}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gold-vol",
        description="Forecast next-hour volatility of COMEX gold futures.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"minute-bar cache (default: {DEFAULT_CACHE})",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "fetch", help="download new bars and extend the cache"
    )
    command.add_argument(
        "--symbol",
        default=SYMBOL,
        help=f"Yahoo symbol, e.g. GCZ26.CMX for one contract (default: {SYMBOL})",
    )
    for name, text in [
        ("evaluate", "run the walk-forward evaluation and write reports"),
        ("ablation", "compare same-hour and recent-hour inputs, hour by hour"),
        ("intervals", "score 90%% prediction intervals on the ablation forecasts"),
        ("holdout", "score sessions after the 23 October cutoff"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument(
            "--reports",
            type=Path,
            default=Path("reports"),
            help="output folder (default: reports)",
        )

    for name in [
        "live-init",
        "live-fetch",
        "live-issue",
        "live-resolve",
        "live-report",
        "live-replay",
    ]:
        command = commands.add_parser(name, help="separate strict live-v1 experiment")
        command.add_argument(
            "--protocol", type=Path, default=Path("live/protocol.json")
        )
        command.add_argument("--ledger", type=Path, default=Path("live/ledger.sqlite"))
        if name == "live-replay":
            command.add_argument("--forecast-id", required=True)
        if name == "live-init":
            command.add_argument("--sessions", type=Path, required=True)
            command.add_argument("--calendar-source", required=True)
            command.add_argument("--contract-source", required=True)
            command.add_argument("--instrument", required=True)
        if name == "live-fetch":
            command.add_argument("--data", type=Path, default=Path("data"))
            command.add_argument("--output", type=Path, default=Path("live/bars.csv"))
        if name == "live-report":
            command.add_argument("--reports", type=Path, default=Path("reports/live"))
    command = commands.add_parser("reproduce", help="offline synthetic verification")
    command.add_argument("--reports", type=Path, default=Path("reports/reproduction"))
    args = parser.parse_args(argv)
    if args.command == "reproduce":
        from .reproduce import run

        print(run(args.reports))
        return
    if args.command.startswith("live-"):
        from . import ledger, live

        try:
            if args.command == "live-init":
                result = live.freeze(
                    args.sessions,
                    args.protocol,
                    args.ledger,
                    calendar_source=args.calendar_source,
                    contract_source=args.contract_source,
                    instrument=args.instrument,
                )
                print("Protocol frozen:", ledger.digest(result))
            elif args.command == "live-fetch":
                print(live.fetch_contracts(args.protocol, args.data, args.output))
            elif args.command == "live-issue":
                print(live.issue(args.cache, args.protocol, args.ledger))
            elif args.command == "live-replay":
                print(live.replay(args.protocol, args.ledger, args.forecast_id))
            elif args.command == "live-resolve":
                print(live.resolve(args.cache, args.protocol, args.ledger))
            else:
                print(live.report(args.protocol, args.ledger, args.reports))
        except (ValueError, FileNotFoundError) as exc:
            import pandas as pd

            ledger.event(
                args.ledger,
                {
                    "time": pd.Timestamp.now(tz="UTC").isoformat(),
                    "command": args.command,
                    "error": str(exc),
                },
            )
            parser.exit(2, f"{exc}\n")
        return

    # Imported lazily so `fetch` doesn't load scikit-learn and matplotlib.
    if args.command == "fetch":
        fetch(args.cache, args.symbol)
    elif args.command == "evaluate":
        from .evaluation import run

        run(args.cache, args.reports)
    elif args.command == "ablation":
        from .ablation import run

        run(args.cache, args.reports)
    elif args.command == "intervals":
        from .uncertainty_report import run

        run(args.reports)
    else:
        from .prospective_report import run

        run(args.reports)
