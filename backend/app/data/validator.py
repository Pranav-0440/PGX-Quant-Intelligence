"""OHLCV and funding rate integrity validator."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field

from app.data.binance_client import TF_SECONDS


class DataQualityReport(BaseModel):
    """Structured data quality diagnostic returned alongside loaded datasets."""

    rows: int
    duplicates: int
    missing: int
    missing_timestamps: list[str] = Field(default_factory=list)
    invalid_ohlc: int
    outliers: int
    funding_points: int = 0
    start_ts: str | None = None
    end_ts: str | None = None
    ok: bool
    warnings: list[str] = Field(default_factory=list)


def validate_candles(
    df: pd.DataFrame,
    timeframe: str,
    funding_df: pd.DataFrame | None = None,
) -> DataQualityReport:
    """Validate candle timestamps, OHLCV invariants, and outlier spikes."""
    if timeframe not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    funding_count = int(len(funding_df)) if funding_df is not None else 0

    if df.empty:
        return DataQualityReport(
            rows=0,
            duplicates=0,
            missing=0,
            invalid_ohlc=0,
            outliers=0,
            funding_points=funding_count,
            ok=False,
            warnings=["Dataset is empty"],
        )

    work = df.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)

    step = pd.Timedelta(TF_SECONDS[timeframe], "s")
    dup = int(work["ts"].duplicated().sum())

    ts_min = work["ts"].min()
    ts_max = work["ts"].max()
    full_range = pd.date_range(ts_min, ts_max, freq=step, tz="UTC")
    missing_idx = full_range.difference(pd.DatetimeIndex(work["ts"].unique()))

    bad_ohlc = work[
        (work["high"] < work[["open", "close"]].max(axis=1))
        | (work["low"] > work[["open", "close"]].min(axis=1))
        | (work["high"] < work["low"])
        | (work["volume"] < 0)
        | (work[["open", "high", "low", "close"]].isna().any(axis=1))
    ]

    # Causal 10x ATR spike detector (lags ATR by 1 bar so spike itself doesn't inflate threshold).
    ordered = work.sort_values("ts")
    prev_close = ordered["close"].shift(1)
    tr = pd.concat(
        [
            ordered["high"] - ordered["low"],
            (ordered["high"] - prev_close).abs(),
            (ordered["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().shift(1)
    outliers = int(((atr14 > 0) & ((ordered["high"] - ordered["low"]) > 10.0 * atr14)).sum())

    warnings: list[str] = []
    if len(missing_idx) > 0:
        warnings.append(f"{len(missing_idx)} missing candle timestamps detected")
    if outliers > 0:
        warnings.append(f"{outliers} candles have range > 10x trailing ATR")
    if funding_count == 0:
        warnings.append("No historical funding series found; constant fallback rate will be used")

    return DataQualityReport(
        rows=int(len(work)),
        duplicates=dup,
        missing=int(len(missing_idx)),
        missing_timestamps=[ts.isoformat() for ts in missing_idx[:20]],
        invalid_ohlc=int(len(bad_ohlc)),
        outliers=outliers,
        funding_points=funding_count,
        start_ts=ts_min.isoformat(),
        end_ts=ts_max.isoformat(),
        ok=(dup == 0 and len(bad_ohlc) == 0),
        warnings=warnings,
    )
