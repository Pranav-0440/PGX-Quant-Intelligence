"""Local Parquet and CSV cache management plus deterministic SHA-256 dataset hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from app.data.binance_client import CANONICAL_FUNDING_COLS, CANONICAL_KLINE_COLS


def compute_dataset_hash(
    candles_df: pd.DataFrame,
    funding_df: pd.DataFrame | None = None,
) -> str:
    """Compute reproducible SHA-256 over canonical OHLCV and optional funding DataFrames."""
    h = hashlib.sha256()
    if candles_df.empty:
        h.update(b"EMPTY_CANDLES")
    else:
        norm = candles_df[CANONICAL_KLINE_COLS].copy()
        norm["ts"] = pd.to_datetime(norm["ts"], utc=True).dt.as_unit("ns")
        norm = norm.sort_values("ts").reset_index(drop=True)
        for col in CANONICAL_KLINE_COLS[1:]:
            norm[col] = norm[col].astype("float64")
        h.update(pd.util.hash_pandas_object(norm, index=True).values.tobytes())

    if funding_df is not None and not funding_df.empty:
        fnorm = funding_df[CANONICAL_FUNDING_COLS].copy()
        fnorm["ts"] = pd.to_datetime(fnorm["ts"], utc=True).dt.as_unit("ns")
        fnorm = fnorm.sort_values("ts").reset_index(drop=True)
        fnorm["funding_rate"] = fnorm["funding_rate"].astype("float64")
        h.update(pd.util.hash_pandas_object(fnorm, index=True).values.tobytes())
    return h.hexdigest()


class LocalDataCache:
    """Read/write OHLCV and funding series as Parquet and CSV under a root directory."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def candles_parquet_path(self, symbol: str, timeframe: str) -> Path:
        return self.root / f"{symbol.upper()}_{timeframe}.parquet"

    def candles_csv_path(self, symbol: str, timeframe: str) -> Path:
        return self.root / f"{symbol.upper()}_{timeframe}.csv"

    def funding_parquet_path(self, symbol: str) -> Path:
        return self.root / f"{symbol.upper()}_funding_8h.parquet"

    def funding_csv_path(self, symbol: str) -> Path:
        return self.root / f"{symbol.upper()}_funding_8h.csv"

    def save_candles(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        write_csv: bool = True,
    ) -> Path:
        norm = df[CANONICAL_KLINE_COLS].copy()
        norm["ts"] = pd.to_datetime(norm["ts"], utc=True)
        norm = norm.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)

        pq_path = self.candles_parquet_path(symbol, timeframe)
        norm.to_parquet(pq_path, index=False)
        if write_csv:
            norm.to_csv(self.candles_csv_path(symbol, timeframe), index=False)
        return pq_path

    def save_funding(
        self,
        df: pd.DataFrame,
        symbol: str,
        write_csv: bool = True,
    ) -> Path:
        norm = df[CANONICAL_FUNDING_COLS].copy()
        norm["ts"] = pd.to_datetime(norm["ts"], utc=True)
        norm = norm.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)

        pq_path = self.funding_parquet_path(symbol)
        norm.to_parquet(pq_path, index=False)
        if write_csv:
            norm.to_csv(self.funding_csv_path(symbol), index=False)
        return pq_path

    def load_candles(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        pq = self.candles_parquet_path(symbol, timeframe)
        if pq.exists():
            df = pd.read_parquet(pq)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df[CANONICAL_KLINE_COLS].sort_values("ts").reset_index(drop=True)
        csv = self.candles_csv_path(symbol, timeframe)
        if csv.exists():
            df = pd.read_csv(csv)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df[CANONICAL_KLINE_COLS].sort_values("ts").reset_index(drop=True)
        return None

    def load_funding(self, symbol: str) -> pd.DataFrame | None:
        pq = self.funding_parquet_path(symbol)
        if pq.exists():
            df = pd.read_parquet(pq)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df[CANONICAL_FUNDING_COLS].sort_values("ts").reset_index(drop=True)
        csv = self.funding_csv_path(symbol)
        if csv.exists():
            df = pd.read_csv(csv)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df[CANONICAL_FUNDING_COLS].sort_values("ts").reset_index(drop=True)
        return None
