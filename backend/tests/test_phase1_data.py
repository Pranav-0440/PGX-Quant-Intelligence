"""Phase 1 tests: config, structured logging, data validation, cache, funding alignment, and sample_data."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.core.config import get_settings
from app.core.logging import StructuredFormatter
from app.data.binance_client import (
    fetch_funding_rates,
    fetch_klines,
    generate_synthetic_perps_dataset,
)
from app.data.cache import LocalDataCache, compute_dataset_hash
from app.data.loader import MarketDataLoader, merge_funding_onto_candles
from app.data.validator import validate_candles


def test_settings_and_structured_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_MAKER_FEE_BPS", "4.0")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.default_maker_fee_bps == 4.0
    assert settings.default_taker_fee_bps == 5.0

    fmt = StructuredFormatter()
    rec = logging.LogRecord(
        name="pgx.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="phase1_check",
        args=(),
        exc_info=None,
    )
    rec.extra_fields = {"symbol": "BTCUSDT"}
    parsed = json.loads(fmt.format(rec))
    assert parsed["msg"] == "phase1_check"
    assert parsed["symbol"] == "BTCUSDT"
    get_settings.cache_clear()


def test_validator_catches_duplicates_gaps_bad_ohlc_and_outliers() -> None:
    candles, funding = generate_synthetic_perps_dataset(
        "BTCUSDT",
        "1h",
        datetime(2025, 1, 1, tzinfo=timezone.utc),
        datetime(2025, 1, 15, tzinfo=timezone.utc),
        seed=7,
    )
    clean_report = validate_candles(candles, "1h", funding_df=funding)
    assert clean_report.ok is True
    assert clean_report.duplicates == 0
    assert clean_report.missing == 0
    assert clean_report.invalid_ohlc == 0
    assert clean_report.funding_points == len(funding)

    dirty = pd.concat([candles, candles.iloc[[5]]], ignore_index=True)
    dirty = dirty.drop(index=20).reset_index(drop=True)
    dirty.loc[10, "high"] = dirty.loc[10, "low"] - 5.0
    dirty.loc[80, "high"] = dirty.loc[80, "close"] * 3.0

    dirty_report = validate_candles(dirty, "1h", funding_df=funding)
    assert dirty_report.ok is False
    assert dirty_report.duplicates == 1
    assert dirty_report.missing == 1
    assert dirty_report.invalid_ohlc >= 1
    assert dirty_report.outliers >= 1


def test_cache_parquet_csv_and_hash_determinism(tmp_path: Path) -> None:
    candles, funding = generate_synthetic_perps_dataset(
        "ETHUSDT",
        "1h",
        datetime(2025, 1, 1, tzinfo=timezone.utc),
        datetime(2025, 1, 10, tzinfo=timezone.utc),
        seed=11,
    )
    cache = LocalDataCache(tmp_path)
    pq_path = cache.save_candles(candles, "ETHUSDT", "1h", write_csv=True)
    f_pq_path = cache.save_funding(funding, "ETHUSDT", write_csv=True)
    assert pq_path.exists()
    assert cache.candles_csv_path("ETHUSDT", "1h").exists()
    assert f_pq_path.exists()
    assert cache.funding_csv_path("ETHUSDT").exists()

    loaded_c = cache.load_candles("ETHUSDT", "1h")
    loaded_f = cache.load_funding("ETHUSDT")
    assert loaded_c is not None and loaded_f is not None
    assert len(loaded_c) == len(candles)
    assert len(loaded_f) == len(funding)

    h1 = compute_dataset_hash(candles, funding)
    h2 = compute_dataset_hash(candles.sample(frac=1.0, random_state=3), funding)
    assert h1 == h2
    assert len(h1) == 64


def test_funding_merge_historical_and_constant_fallback() -> None:
    candles, funding = generate_synthetic_perps_dataset(
        "BTCUSDT",
        "1h",
        datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 1, 3, 0, 0, tzinfo=timezone.utc),
        seed=19,
    )
    merged_hist = merge_funding_onto_candles(candles, funding, default_funding_rate=0.0001)
    # 48h window -> exact 8h settlement bars at hours 0, 8, 16, ...
    funding_bars = merged_hist[merged_hist["is_funding_bar"]]
    assert len(funding_bars) == len(funding)
    assert all(ts.hour in {0, 8, 16} for ts in funding_bars["ts"])

    # Fallback constant funding when historical series is absent
    merged_const = merge_funding_onto_candles(candles, None, default_funding_rate=0.00025)
    fb = merged_const[merged_const["is_funding_bar"]]
    assert fb["funding_rate"].tolist() == pytest.approx([0.00025] * len(fb))
    assert (merged_const.loc[~merged_const["is_funding_bar"], "funding_rate"] == 0.0).all()

    # Regression for Pandas 3.0 microsecond (us) datetime resolution vs Pandas 2.x (ns)
    candles_us = candles.copy()
    funding_us = funding.copy()
    candles_us["ts"] = candles_us["ts"].dt.as_unit("us")
    funding_us["ts"] = funding_us["ts"].dt.as_unit("us")
    merged_us = merge_funding_onto_candles(candles_us, funding_us, default_funding_rate=0.0001)
    assert int(merged_us["is_funding_bar"].sum()) == len(funding)
    assert compute_dataset_hash(candles_us, funding_us) == compute_dataset_hash(candles, funding)


def test_sample_data_committed_two_years_offline() -> None:
    loader = MarketDataLoader()
    datasets = loader.list_datasets()
    sample_symbols = {(d["symbol"], d["timeframe"]) for d in datasets if d["source_tier"] == "sample_data"}
    assert ("BTCUSDT", "1h") in sample_symbols
    assert ("ETHUSDT", "1h") in sample_symbols

    for sym in ("BTCUSDT", "ETHUSDT"):
        loaded = loader.load_dataset(sym, "1h")
        assert loaded.quality.ok is True
        assert loaded.quality.rows >= 17_000  # ~2 years of 1h candles
        assert loaded.quality.funding_points >= 2_100
        assert loaded.funding_source == "historical_8h"
        assert loaded.merged["is_funding_bar"].sum() >= 2_100


def test_binance_rest_clients_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Return one finished candle and one unfinished future candle
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    past_open = now_ms - 7_200_000
    past_close = past_open + 3_599_999
    future_open = now_ms - 600_000
    future_close = now_ms + 3_000_000

    kline_payload = [
        [past_open, "50000", "50500", "49900", "50200", "120", past_close, "6000000", 100, "60", "3000000", "0"],
        [future_open, "50200", "50300", "50100", "50250", "10", future_close, "500000", 10, "5", "250000", "0"],
    ]
    funding_payload = [
        {"symbol": "BTCUSDT", "fundingTime": past_open - (past_open % 28_800_000), "fundingRate": "0.00015"}
    ]

    responses = iter([kline_payload, [], funding_payload, []])

    def fake_get(_url, **_kwargs):
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = next(responses)
        return mock_resp

    monkeypatch.setattr("app.data.binance_client.requests.get", fake_get)

    df_k = fetch_klines("BTCUSDT", "1h", past_open, now_ms + 1_000, sleep_s=0.0)
    assert len(df_k) == 1  # unfinished future candle dropped
    assert float(df_k.iloc[0]["close"]) == 50200.0

    df_f = fetch_funding_rates("BTCUSDT", past_open - 30_000_000, now_ms, sleep_s=0.0)
    assert len(df_f) == 1
    assert float(df_f.iloc[0]["funding_rate"]) == pytest.approx(0.00015)
