"""Unified MarketDataLoader combining local cache, offline sample_data, Binance download, and 8h funding alignment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import get_settings
from app.core.logging import get_logger
from app.data.binance_client import (
    CANONICAL_FUNDING_COLS,
    TF_SECONDS,
    fetch_binance_vision_monthly,
    fetch_funding_rates,
    fetch_klines,
    generate_synthetic_perps_dataset,
)
from app.data.cache import LocalDataCache, compute_dataset_hash
from app.data.validator import DataQualityReport, validate_candles

logger = get_logger(__name__)


@dataclass
class LoadedDataset:
    """Validated OHLCV + merged 8h funding dataset ready for the event-driven engine."""

    symbol: str
    timeframe: str
    candles: pd.DataFrame
    funding: pd.DataFrame
    merged: pd.DataFrame
    quality: DataQualityReport
    dataset_hash: str
    source_tier: str
    funding_source: str


def _epoch_seconds(ts_series: pd.Series) -> pd.Series:
    """Convert UTC datetime Series to Unix epoch seconds regardless of Pandas unit (s/ms/us/ns)."""
    utc = pd.to_datetime(ts_series, utc=True)
    return ((utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def merge_funding_onto_candles(
    candles_df: pd.DataFrame,
    funding_df: pd.DataFrame | None,
    default_funding_rate: float = 0.0001,
) -> pd.DataFrame:
    """Align 8h perpetual funding events (00:00, 08:00, 16:00 UTC) onto OHLCV bars.

    Design choice: Funding settles strictly on 8-hour UTC boundaries. We map each 8h
    boundary onto the first candle whose open timestamp is >= that boundary within the
    same 8h window, marking `is_funding_bar=True` once per settlement so shorter timeframes
    (5m, 15m, 1h, 4h) never double-charge funding. For 1d bars, all 3 daily 8h rates sum
    into that day's settlement bar if historical funding is present, or 3x default_rate.
    """
    out = candles_df.copy()
    if out.empty:
        out["is_funding_bar"] = pd.Series(dtype=bool)
        out["funding_rate"] = pd.Series(dtype=float)
        return out

    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out = out.sort_values("ts").reset_index(drop=True)

    # Identify which candles cross an 8-hour boundary relative to the prior bar (or align exactly to 8h).
    ts_s = _epoch_seconds(out["ts"])
    epoch_8h = ts_s // (8 * 3600)
    is_boundary_exact = (ts_s % (8 * 3600)) == 0
    crossed_boundary = epoch_8h != epoch_8h.shift(1, fill_value=epoch_8h.iloc[0])
    is_funding_bar = (is_boundary_exact | crossed_boundary).to_numpy()

    funding_lookup: dict[int, float] = {}
    if funding_df is not None and not funding_df.empty:
        f_work = funding_df[CANONICAL_FUNDING_COLS].copy()
        f_work["ts"] = pd.to_datetime(f_work["ts"], utc=True)
        f_epoch_8h = _epoch_seconds(f_work["ts"]) // (8 * 3600)
        for grp_epoch, rate in zip(f_epoch_8h, f_work["funding_rate"].astype(float)):
            funding_lookup[int(grp_epoch)] = float(rate)

    # Accumulate any skipped 8h epochs on multi-hour timeframes (e.g., 1d bars span 3 settlements).
    assigned_rates = [0.0] * len(out)
    prev_epoch = int(epoch_8h.iloc[0]) - (1 if is_boundary_exact.iloc[0] else 0)
    for idx in range(len(out)):
        cur_epoch = int(epoch_8h.iloc[idx])
        if is_funding_bar[idx]:
            start_ep = max(prev_epoch + 1, cur_epoch) if is_boundary_exact.iloc[idx] and idx == 0 else prev_epoch + 1
            if start_ep > cur_epoch:
                start_ep = cur_epoch
            total_rate = 0.0
            for ep in range(start_ep, cur_epoch + 1):
                total_rate += funding_lookup.get(ep, float(default_funding_rate))
            assigned_rates[idx] = total_rate
        prev_epoch = cur_epoch

    out["is_funding_bar"] = is_funding_bar
    out["funding_rate"] = assigned_rates
    return out


class MarketDataLoader:
    """High-level data loader managing cache, committed sample_data, and Binance downloads."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        sample_dir: str | Path | None = None,
    ) -> None:
        settings = get_settings()
        self.cache = LocalDataCache(cache_dir or settings.data_cache_dir)
        self.sample = LocalDataCache(sample_dir or settings.sample_data_dir)

    def _resolve_store(self, symbol: str, timeframe: str) -> tuple[LocalDataCache, str]:
        if self.cache.load_candles(symbol, timeframe) is not None:
            return self.cache, "data_cache"
        if self.sample.load_candles(symbol, timeframe) is not None:
            return self.sample, "sample_data"
        raise FileNotFoundError(
            f"No cached or sample dataset found for {symbol.upper()} {timeframe}"
        )

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all available OHLCV datasets across data_cache and sample_data."""
        results: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for tier, store in (("data_cache", self.cache), ("sample_data", self.sample)):
            for pq in sorted(store.root.glob("*.parquet")):
                stem = pq.stem
                if stem.endswith("_funding_8h") or "_" not in stem:
                    continue
                symbol, timeframe = stem.rsplit("_", 1)
                if timeframe not in TF_SECONDS or (tier, symbol, timeframe) in seen:
                    continue
                seen.add((tier, symbol, timeframe))
                candles = store.load_candles(symbol, timeframe)
                funding = store.load_funding(symbol)
                assert candles is not None
                quality = validate_candles(candles, timeframe, funding_df=funding)
                results.append(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "source_tier": tier,
                        "path": str(pq),
                        "has_funding": funding is not None and not funding.empty,
                        "dataset_hash": compute_dataset_hash(candles, funding),
                        "quality": quality.model_dump(),
                    }
                )
        return results

    def load_dataset(
        self,
        symbol: str,
        timeframe: str = "1h",
        start: datetime | pd.Timestamp | str | None = None,
        end: datetime | pd.Timestamp | str | None = None,
        default_funding_rate: float = 0.0001,
    ) -> LoadedDataset:
        """Load, validate, slice, and align OHLCV + 8h funding data."""
        sym = symbol.upper()
        store, tier = self._resolve_store(sym, timeframe)
        candles = store.load_candles(sym, timeframe)
        assert candles is not None

        funding = store.load_funding(sym)
        if funding is None:
            # Check alternate tier for funding before falling back to constant rate.
            alt = self.sample if tier == "data_cache" else self.cache
            funding = alt.load_funding(sym)

        funding_source = "historical_8h" if funding is not None and not funding.empty else "constant_fallback"
        if funding is None:
            funding = pd.DataFrame(columns=CANONICAL_FUNDING_COLS)

        if start is not None:
            s_ts = pd.Timestamp(start)
            s_ts = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
            candles = candles[candles["ts"] >= s_ts]
            if not funding.empty:
                funding = funding[funding["ts"] >= s_ts]
        if end is not None:
            e_ts = pd.Timestamp(end)
            e_ts = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
            candles = candles[candles["ts"] <= e_ts]
            if not funding.empty:
                funding = funding[funding["ts"] <= e_ts]

        candles = candles.reset_index(drop=True)
        funding = funding.reset_index(drop=True)
        quality = validate_candles(candles, timeframe, funding_df=funding)
        d_hash = compute_dataset_hash(candles, funding)
        merged = merge_funding_onto_candles(
            candles, funding, default_funding_rate=default_funding_rate
        )

        logger.info(
            "Loaded market dataset",
            extra={
                "extra_fields": {
                    "symbol": sym,
                    "timeframe": timeframe,
                    "rows": len(candles),
                    "source_tier": tier,
                    "funding_source": funding_source,
                    "dataset_hash": d_hash[:12],
                }
            },
        )
        return LoadedDataset(
            symbol=sym,
            timeframe=timeframe,
            candles=candles,
            funding=funding,
            merged=merged,
            quality=quality,
            dataset_hash=d_hash,
            source_tier=tier,
            funding_source=funding_source,
        )

    def download_and_cache(
        self,
        symbol: str,
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
        include_funding: bool = True,
        force_refresh: bool = False,
        allow_synthetic_fallback: bool = False,
    ) -> LoadedDataset:
        """Fetch Binance public klines + 8h funding rates and persist to data_cache (Parquet + CSV)."""
        sym = symbol.upper()
        s_utc = start_dt.replace(tzinfo=timezone.utc) if start_dt.tzinfo is None else start_dt.astimezone(timezone.utc)
        e_utc = end_dt.replace(tzinfo=timezone.utc) if end_dt.tzinfo is None else end_dt.astimezone(timezone.utc)

        if not force_refresh and self.cache.load_candles(sym, timeframe) is not None:
            return self.load_dataset(sym, timeframe, start=s_utc, end=e_utc)

        start_ms = int(s_utc.timestamp() * 1000)
        end_ms = int(e_utc.timestamp() * 1000)

        candles: pd.DataFrame | None = None
        funding: pd.DataFrame | None = None

        try:
            candles = fetch_klines(sym, timeframe, start_ms, end_ms, futures=True)
        except Exception as exc:
            logger.warning("Binance REST klines fetch failed; trying Binance Vision", extra={"extra_fields": {"error": str(exc)}})

        if candles is None or candles.empty:
            try:
                candles = fetch_binance_vision_monthly(sym, timeframe, s_utc, e_utc, futures=True)
            except Exception as exc:
                logger.warning("Binance Vision fetch failed", extra={"extra_fields": {"error": str(exc)}})

        if include_funding:
            try:
                funding = fetch_funding_rates(sym, start_ms, end_ms)
            except Exception as exc:
                logger.warning("Binance funding fetch failed", extra={"extra_fields": {"error": str(exc)}})

        if (candles is None or candles.empty) and allow_synthetic_fallback:
            candles, syn_funding = generate_synthetic_perps_dataset(sym, timeframe, s_utc, e_utc)
            if funding is None or funding.empty:
                funding = syn_funding

        if candles is None or candles.empty:
            raise RuntimeError(f"Failed to download OHLCV candles for {sym} {timeframe}")

        self.cache.save_candles(candles, sym, timeframe, write_csv=True)
        if funding is not None and not funding.empty:
            self.cache.save_funding(funding, sym, write_csv=True)

        return self.load_dataset(sym, timeframe, start=s_utc, end=e_utc)
