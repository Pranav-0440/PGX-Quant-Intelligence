"""Pydantic models for Failure Gallery curated empirical strategy cases."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

GalleryVerdict = Literal["robust", "fragile", "likely_overfit", "regime_dependent"]


class GalleryCase(BaseModel):
    """Curated, reproducible strategy backtest configuration with empirical ground truth."""

    case_id: str
    title: str
    archetype: str
    ground_truth_verdict: GalleryVerdict
    headline: bool = False
    symbol: str
    timeframe: str = "1h"
    start_date: str
    end_date: str
    strategy_name: str
    params: dict[str, Any]
    filters: dict[str, Any] = Field(default_factory=dict)
    engine_config: dict[str, Any] = Field(default_factory=dict)
    combos_tried: int = Field(default=1, ge=1)
    justification: str
    key_takeaway: str
