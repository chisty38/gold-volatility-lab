"""Command line: `gold-vol fetch`, `evaluate`, `ablation`, `intervals`, `holdout`."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .data import DEFAULT_CACHE, EXCHANGE_TZ, SYMBOL, update_cache


def fetch(cache: Path) -> None:
    bars, stats = update_cache(cache)
    days = bars.index.tz_convert(EXCHANGE_TZ).normalize().nunique()
    print(
        f"{SYMBOL}: +{stats.added:,} new bars, {stats.revised:,} revised. "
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
    commands.add_parser("fetch", help="download new bars and extend the cache")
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

    args = parser.parse_args(argv)

    # Imported lazily so `fetch` doesn't load scikit-learn and matplotlib.
    if args.command == "fetch":
        fetch(args.cache)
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
