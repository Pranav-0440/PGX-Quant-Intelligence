"""Causal DataFeed enforcing zero look-ahead bias (exposes strictly bars <= t)."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from app.engine.events import CandleBar, MarketEvent


class LookAheadViolationError(RuntimeError):
    """Raised when a strategy attempts to read candle data beyond current bar t."""


class CausalHistoryView:
    """Read-only market window restricting strategy visibility strictly to indices [0..t].

    Non-obvious design choice: Pre-slicing full DataFrames per bar costs O(N^2) work.
    Instead, CausalHistoryView holds references to immutable numpy arrays and checks
    index bounds at read time, giving O(1) tail slicing while strictly raising
    LookAheadViolationError on any request with index > t.
    """

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        timestamps: np.ndarray,
        py_timestamps: list,
        t: int,
    ) -> None:
        self._arrays = arrays
        self._ts = timestamps
        self._py_ts = py_timestamps
        self._t = int(t)

    @property
    def bar_idx(self) -> int:
        return self._t

    @property
    def current(self) -> CandleBar:
        t = self._t
        return CandleBar(
            bar_idx=t,
            ts=self._py_ts[t],
            open=float(self._arrays["open"][t]),
            high=float(self._arrays["high"][t]),
            low=float(self._arrays["low"][t]),
            close=float(self._arrays["close"][t]),
            volume=float(self._arrays["volume"][t]),
            quote_volume=float(self._arrays["quote_volume"][t]),
            is_funding_bar=bool(self._arrays["is_funding_bar"][t]),
            funding_rate=float(self._arrays["funding_rate"][t]),
        )

    def tail(self, column: str, n: int | None = None) -> np.ndarray:
        """Return read-only numpy view of column up to bar t (optionally last n bars)."""
        arr = self._arrays[column]
        end = self._t + 1
        start = 0 if n is None else max(0, end - int(n))
        return arr[start:end]

    def bar_at(self, idx: int) -> CandleBar:
        """Fetch bar at explicit index idx; raises LookAheadViolationError if idx > t."""
        if idx > self._t:
            raise LookAheadViolationError(
                f"Look-ahead blocked: attempted access to bar {idx} while current bar is {self._t}"
            )
        if idx < 0:
            raise IndexError(f"Negative bar index {idx} not permitted")
        return CandleBar(
            bar_idx=idx,
            ts=self._py_ts[idx],
            open=float(self._arrays["open"][idx]),
            high=float(self._arrays["high"][idx]),
            low=float(self._arrays["low"][idx]),
            close=float(self._arrays["close"][idx]),
            volume=float(self._arrays["volume"][idx]),
            quote_volume=float(self._arrays["quote_volume"][idx]),
            is_funding_bar=bool(self._arrays["is_funding_bar"][idx]),
            funding_rate=float(self._arrays["funding_rate"][idx]),
        )

    def peek(self, offset: int) -> CandleBar:
        """Relative bar lookup; offset > 0 is future data and raises LookAheadViolationError."""
        if offset > 0:
            raise LookAheadViolationError(
                f"Look-ahead blocked: peek(+{offset}) requested at bar {self._t}"
            )
        return self.bar_at(self._t + offset)

    @property
    def df(self) -> pd.DataFrame:
        """Materialize a Pandas DataFrame slice strictly up to bar t (inclusive)."""
        end = self._t + 1
        data: dict[str, Any] = {"ts": pd.DatetimeIndex(self._ts[:end])}
        for k, v in self._arrays.items():
            data[k] = v[:end].copy()
        return pd.DataFrame(data)


class CausalDataFeed:
    """Streams bars sequentially into an event queue and exposes strictly causal views."""

    def __init__(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise ValueError("Cannot initialize CausalDataFeed with empty DataFrame")

        work = df.copy()
        work["ts"] = pd.to_datetime(work["ts"], utc=True)
        work = work.sort_values("ts").reset_index(drop=True)

        self._n = len(work)
        self._ts = work["ts"].to_numpy()
        self._py_ts = [ts.to_pydatetime() for ts in pd.DatetimeIndex(work["ts"])]
        self._arrays: dict[str, np.ndarray] = {
            "open": work["open"].to_numpy(dtype=float),
            "high": work["high"].to_numpy(dtype=float),
            "low": work["low"].to_numpy(dtype=float),
            "close": work["close"].to_numpy(dtype=float),
            "volume": work["volume"].to_numpy(dtype=float),
            "quote_volume": work["quote_volume"].to_numpy(dtype=float),
            "is_funding_bar": (
                work["is_funding_bar"].to_numpy(dtype=bool)
                if "is_funding_bar" in work.columns
                else np.zeros(self._n, dtype=bool)
            ),
            "funding_rate": (
                work["funding_rate"].to_numpy(dtype=float)
                if "funding_rate" in work.columns
                else np.zeros(self._n, dtype=float)
            ),
        }
        for arr in self._arrays.values():
            arr.setflags(write=False)

    def __len__(self) -> int:
        return self._n

    def enqueue_bar(self, idx: int, queue: deque[Any]) -> MarketEvent:
        """Push MarketEvent for bar idx onto the event queue."""
        bar = self.bar(idx)
        ev = MarketEvent(bar=bar)
        queue.append(ev)
        return ev

    def bar(self, idx: int) -> CandleBar:
        """Internal engine access to bar idx (never exposed directly to strategies for > t)."""
        return CandleBar(
            bar_idx=idx,
            ts=self._py_ts[idx],
            open=float(self._arrays["open"][idx]),
            high=float(self._arrays["high"][idx]),
            low=float(self._arrays["low"][idx]),
            close=float(self._arrays["close"][idx]),
            volume=float(self._arrays["volume"][idx]),
            quote_volume=float(self._arrays["quote_volume"][idx]),
            is_funding_bar=bool(self._arrays["is_funding_bar"][idx]),
            funding_rate=float(self._arrays["funding_rate"][idx]),
        )

    def history_view(self, t: int) -> CausalHistoryView:
        """Return causal view capped strictly at bar t."""
        return CausalHistoryView(self._arrays, self._ts, self._py_ts, t)
