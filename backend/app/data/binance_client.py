"""Binance public market data client (klines + 8h funding rates) and deterministic offline generator."""

from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

SPOT_KLINES_URL = "https://api.binance.com/api/v3/klines"
FUTURES_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
FUNDING_RATE_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
VISION_SPOT_BASE = "https://data.binance.vision/data/spot/monthly/klines"
VISION_FUTURES_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"

KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "tb_base",
    "tb_quote",
    "ignore",
]

CANONICAL_KLINE_COLS = [
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
]

CANONICAL_FUNDING_COLS = ["ts", "funding_rate"]

TF_SECONDS: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def _normalize_epoch_ms(series: pd.Series) -> pd.Series:
    """Convert both millisecond (~1e12) and microsecond (~1e15) Binance timestamps to ms."""
    vals = pd.to_numeric(series, errors="coerce")
    return np.where(vals > 1e14, vals // 1000, vals)


def _clean_klines(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=CANONICAL_KLINE_COLS)
    out = df.copy()
    open_ms = _normalize_epoch_ms(out["open_time"])
    close_ms = _normalize_epoch_ms(out["close_time"])
    out["ts"] = pd.to_datetime(open_ms, unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        out[col] = out[col].astype(float)

    # Drop the currently forming (unfinished) candle to prevent intra-bar look-ahead.
    now_utc = pd.Timestamp.now(tz="UTC")
    out = out[pd.to_datetime(close_ms, unit="ms", utc=True) < now_utc]
    return (
        out[CANONICAL_KLINE_COLS]
        .drop_duplicates(subset=["ts"])
        .sort_values("ts")
        .reset_index(drop=True)
    )


def fetch_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    futures: bool = True,
    sleep_s: float = 0.2,
    timeout_s: int = 30,
) -> pd.DataFrame:
    """Fetch historical klines from Binance public REST API without credentials."""
    if interval not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {interval}")

    url = FUTURES_KLINES_URL if futures else SPOT_KLINES_URL
    rows: list[list] = []
    cur = int(start_ms)
    while cur < end_ms:
        resp = requests.get(
            url,
            params={
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cur,
                "endTime": int(end_ms),
                "limit": 1000,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        next_cur = int(batch[-1][0]) + 1
        if next_cur <= cur:
            break
        cur = next_cur
        if sleep_s > 0:
            time.sleep(sleep_s)

    if not rows:
        return pd.DataFrame(columns=CANONICAL_KLINE_COLS)
    return _clean_klines(pd.DataFrame(rows, columns=KLINE_COLS))


def fetch_funding_rates(
    symbol: str,
    start_ms: int,
    end_ms: int,
    sleep_s: float = 0.2,
    timeout_s: int = 30,
) -> pd.DataFrame:
    """Fetch Binance USD-M Futures 8h historical funding rates (no API key required)."""
    rows: list[dict] = []
    cur = int(start_ms)
    while cur < end_ms:
        resp = requests.get(
            FUNDING_RATE_URL,
            params={
                "symbol": symbol.upper(),
                "startTime": cur,
                "endTime": int(end_ms),
                "limit": 1000,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        next_cur = int(batch[-1]["fundingTime"]) + 1
        if next_cur <= cur:
            break
        cur = next_cur
        if sleep_s > 0:
            time.sleep(sleep_s)

    if not rows:
        return pd.DataFrame(columns=CANONICAL_FUNDING_COLS)

    df = pd.DataFrame(rows)
    # Snap Binance fundingTime (sometimes a few ms after the hour) cleanly to exact 8h UTC grid.
    raw_ts = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True)
    df["ts"] = raw_ts.dt.round("1h")
    df["funding_rate"] = df["fundingRate"].astype(float)
    return (
        df[CANONICAL_FUNDING_COLS]
        .drop_duplicates(subset=["ts"])
        .sort_values("ts")
        .reset_index(drop=True)
    )


def fetch_binance_vision_monthly(
    symbol: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    futures: bool = True,
    timeout_s: int = 30,
) -> pd.DataFrame:
    """Download monthly public kline ZIP archives from data.binance.vision."""
    if interval not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {interval}")

    start_utc = start_dt.astimezone(timezone.utc)
    end_utc = end_dt.astimezone(timezone.utc)
    base_url = VISION_FUTURES_BASE if futures else VISION_SPOT_BASE
    sym = symbol.upper()

    months: list[tuple[int, int]] = []
    y, m = start_utc.year, start_utc.month
    while (y, m) <= (end_utc.year, end_utc.month):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1

    frames: list[pd.DataFrame] = []
    for year, month in months:
        url = f"{base_url}/{sym}/{interval}/{sym}-{interval}-{year:04d}-{month:02d}.zip"
        resp = requests.get(url, timeout=timeout_s)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as fp:
                raw_df = pd.read_csv(fp, header=None)
                # Binance futures CSVs occasionally include a header row ("open_time", ...).
                if str(raw_df.iloc[0, 0]).strip() == "open_time":
                    raw_df = raw_df.iloc[1:].reset_index(drop=True)
                raw_df.columns = KLINE_COLS
                frames.append(raw_df)

    if not frames:
        return pd.DataFrame(columns=CANONICAL_KLINE_COLS)

    cleaned = _clean_klines(pd.concat(frames, ignore_index=True))
    return cleaned[
        (cleaned["ts"] >= pd.Timestamp(start_utc))
        & (cleaned["ts"] <= pd.Timestamp(end_utc))
    ].reset_index(drop=True)


def generate_synthetic_perps_dataset(
    symbol: str,
    interval: str,
    start_dt: datetime,
    end_dt: datetime,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic regime-switching OHLCV + 8h funding rate series for offline use.

    Returns (candles_df, funding_df). Useful both for offline CI/testing and for
    generating the committed ~2-year sample_data files when network access is disabled.
    """
    if interval not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {interval}")

    step_s = TF_SECONDS[interval]
    start_ts = pd.Timestamp(start_dt)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = pd.Timestamp(end_dt)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")

    now_utc = pd.Timestamp.now(tz="UTC")
    effective_end = min(end_ts, now_utc - pd.Timedelta(seconds=step_s))
    if effective_end <= start_ts:
        return pd.DataFrame(columns=CANONICAL_KLINE_COLS), pd.DataFrame(columns=CANONICAL_FUNDING_COLS)

    timestamps = pd.date_range(start_ts, effective_end, freq=f"{step_s}s", tz="UTC")
    n = len(timestamps)
    if seed is None:
        seed = 42 if symbol.upper().startswith("BTC") else 1337
    rng = np.random.default_rng(seed)

    sym = symbol.upper()
    base_price = 42_000.0 if sym.startswith("BTC") else (2_400.0 if sym.startswith("ETH") else 100.0)
    scale = step_s / 3600.0

    # Alternating trending and ranging regimes with distinct volatility clusters.
    regime_cycle = [
        (0.00022, 0.0052),   # bull trend
        (0.00000, 0.0034),   # low-vol range
        (-0.00024, 0.0074),  # high-vol bear selloff
        (0.00028, 0.0066),   # strong trend breakout
        (-0.00003, 0.0042),  # consolidation chop
        (0.00010, 0.0090),   # high-vol whipsaw
    ]
    block_len = max(24, min(420, n // 14 or 24))
    log_rets = np.empty(n, dtype=float)
    pos = 0
    r_idx = 0
    while pos < n:
        span = min(int(rng.integers(max(12, block_len // 2), block_len + 1)), n - pos)
        mu, sigma = regime_cycle[r_idx % len(regime_cycle)]
        mu_s = mu * scale
        sig_s = sigma * np.sqrt(scale)
        noise = rng.standard_t(df=6, size=span) * (sig_s / np.sqrt(6.0 / 4.0))
        phi = 0.14 if abs(mu) > 0 else -0.06
        prev = 0.0
        for k in range(span):
            val = mu_s + phi * prev + noise[k]
            log_rets[pos + k] = val
            prev = val - mu_s
        pos += span
        r_idx += 1

    closes = base_price * np.exp(np.cumsum(log_rets))
    opens = np.empty(n, dtype=float)
    opens[0] = base_price
    opens[1:] = closes[:-1] * np.exp(rng.normal(0.0, 0.0005, size=n - 1))

    body_hi = np.maximum(opens, closes)
    body_lo = np.minimum(opens, closes)
    wick_scale = np.abs(log_rets) + 0.0020 * np.sqrt(scale)
    highs = body_hi + rng.exponential(scale=wick_scale) * body_hi
    lows = np.maximum(body_lo - rng.exponential(scale=wick_scale) * body_lo, 1e-6)

    base_vol = 2_800.0 if sym.startswith("BTC") else 24_000.0
    vol_mult = np.exp(np.clip(np.abs(log_rets) * 75.0, 0.0, 2.5))
    volumes = base_vol * scale * vol_mult * rng.lognormal(0.0, 0.35, size=n)
    quote_volumes = volumes * ((opens + closes) / 2.0)

    candles = pd.DataFrame(
        {
            "ts": timestamps,
            "open": np.round(opens, 4),
            "high": np.round(highs, 4),
            "low": np.round(lows, 4),
            "close": np.round(closes, 4),
            "volume": np.round(volumes, 4),
            "quote_volume": np.round(quote_volumes, 4),
        }
    )

    # Generate 8-hourly perpetual funding rates (00:00, 08:00, 16:00 UTC) correlated with trailing momentum.
    f_start = start_ts.ceil("8h")
    f_end = effective_end.floor("8h")
    funding_ts = pd.date_range(f_start, f_end, freq="8h", tz="UTC")
    if len(funding_ts) == 0:
        funding_df = pd.DataFrame(columns=CANONICAL_FUNDING_COLS)
    else:
        close_indexed = pd.Series(closes, index=timestamps)
        mom_24h = close_indexed.pct_change(max(1, int(round(24 * 3600 / step_s)))).fillna(0.0)
        sampled_mom = mom_24h.reindex(funding_ts, method="ffill").fillna(0.0).to_numpy()
        # Baseline 1 bp (0.0001) + basis response to 24h return + noise, bounded in [-0.003, +0.003]
        rates = 0.0001 + 0.012 * sampled_mom + rng.normal(0.0, 0.00018, size=len(funding_ts))
        rates = np.clip(rates, -0.003, 0.003)
        funding_df = pd.DataFrame(
            {
                "ts": funding_ts,
                "funding_rate": np.round(rates, 8),
            }
        )

    return candles, funding_df
