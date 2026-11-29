"""Populate committed offline sample_data/ (~2 years of 1h OHLCV + 8h funding for BTCUSDT & ETHUSDT)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.data.binance_client import (
    fetch_binance_vision_monthly,
    fetch_funding_rates,
    fetch_klines,
    generate_synthetic_perps_dataset,
)
from app.data.cache import LocalDataCache, compute_dataset_hash
from app.data.validator import validate_candles


def populate_sample(
    symbols: list[str],
    timeframe: str = "1h",
    start_str: str = "2024-11-01",
    end_str: str = "2026-11-01",
    source: str = "auto",
) -> list[dict]:
    start_dt = datetime.fromisoformat(start_str).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(end_str).replace(tzinfo=timezone.utc)
    sample_cache = LocalDataCache(REPO_ROOT / "sample_data")

    summaries: list[dict] = []
    for sym in symbols:
        candles = None
        funding = None
        used_source = source

        if source in {"auto", "binance"}:
            try:
                s_ms = int(start_dt.timestamp() * 1000)
                e_ms = int(end_dt.timestamp() * 1000)
                candles = fetch_klines(sym, timeframe, s_ms, e_ms, futures=True)
                funding = fetch_funding_rates(sym, s_ms, e_ms)
                used_source = "binance_api"
            except Exception as exc:
                if source == "binance":
                    raise
                print(f"[sample_data] Binance REST unavailable for {sym} ({exc}); trying fallback...")

        if (candles is None or candles.empty) and source in {"auto", "vision"}:
            try:
                candles = fetch_binance_vision_monthly(sym, timeframe, start_dt, end_dt, futures=True)
                used_source = "binance_vision"
            except Exception as exc:
                if source == "vision":
                    raise
                print(f"[sample_data] Binance Vision unavailable for {sym} ({exc}); generating deterministic sample...")

        if candles is None or candles.empty or source == "synthetic":
            candles, funding = generate_synthetic_perps_dataset(sym, timeframe, start_dt, end_dt)
            used_source = "synthetic_deterministic"

        if funding is None:
            _, funding = generate_synthetic_perps_dataset(sym, timeframe, start_dt, end_dt)

        sample_cache.save_candles(candles, sym, timeframe, write_csv=True)
        sample_cache.save_funding(funding, sym, write_csv=True)
        quality = validate_candles(candles, timeframe, funding_df=funding)
        summaries.append(
            {
                "symbol": sym,
                "timeframe": timeframe,
                "source": used_source,
                "rows": quality.rows,
                "funding_points": quality.funding_points,
                "dataset_hash": compute_dataset_hash(candles, funding),
                "ok": quality.ok,
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Create committed ~2-year sample datasets.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--start", default="2024-11-01")
    parser.add_argument("--end", default="2026-11-01")
    parser.add_argument("--source", choices=["auto", "binance", "vision", "synthetic"], default="auto")
    args = parser.parse_args()
    out = populate_sample(args.symbols, args.timeframe, args.start, args.end, source=args.source)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
