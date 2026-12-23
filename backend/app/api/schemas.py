"""Pydantic v2 request and response schemas for the PGX Quant Intelligence FastAPI API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field

from app.engine.portfolio import EngineConfig
from app.strategies.base import StrategyFilters


class EngineConfigPayload(BaseModel):
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    leverage: float = Field(default=1.0, ge=1.0, le=10.0)
    maker_fee_bps: float = Field(default=4.0, ge=0.0, le=100.0)
    taker_fee_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    base_slippage_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    vol_slippage_mult: float = Field(default=0.05, ge=0.0, le=5.0)
    stop_loss_pct: float | None = Field(default=None, gt=0.0, lt=1.0)
    take_profit_pct: float | None = Field(default=None, gt=0.0, lt=5.0)
    stop_loss_atr_mult: float | None = Field(default=None, gt=0.0, le=10.0)
    position_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    fixed_notional_usd: float | None = Field(default=None, gt=0.0)
    sizing_mode: Literal["fixed_fractional", "fixed_notional", "volatility_targeted"] = "fixed_notional"
    risk_per_trade: float = Field(default=0.01, gt=0.0, le=0.25)
    target_vol_pct: float = Field(default=0.02, gt=0.0, le=0.25)
    maintenance_margin_rate: float = Field(default=0.005, ge=0.0, lt=0.25)
    max_drawdown_kill_switch: float | None = Field(default=None, gt=0.0, lt=1.0)
    default_funding_rate: float = Field(default=0.0001, ge=-0.05, le=0.05)
    use_maker_for_signal_orders: bool = False

    def to_engine_config(self) -> EngineConfig:
        return EngineConfig(**self.model_dump())


class BacktestCreateRequest(BaseModel):
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    start_date: str | None = Field(
        default=None, validation_alias=AliasChoices("start_date", "start")
    )
    end_date: str | None = Field(
        default=None, validation_alias=AliasChoices("end_date", "end")
    )
    strategy_name: str = Field(
        default="donchian_breakout",
        validation_alias=AliasChoices("strategy_name", "strategy"),
    )
    params: dict[str, Any] = Field(default_factory=dict)
    filters: StrategyFilters = Field(default_factory=StrategyFilters)
    engine_config: EngineConfigPayload = Field(default_factory=EngineConfigPayload)
    combos_tried: int = Field(default=1, ge=1)
    include_robustness: bool = True
    include_heatmap: bool = False
    n_mc_sims: int = Field(default=1000, ge=1000, le=5000)


class RobustnessRunRequest(BaseModel):
    combos_tried: int | None = Field(default=None, ge=1)
    n_mc_sims: int = Field(default=1000, ge=1000, le=5000)
    train_ratio: float = Field(default=0.70, ge=0.5, le=0.85)
    purge_bars: int = Field(default=24, ge=0, le=240)
    include_heatmap: bool = True


class CriticAnalyzeRequest(BaseModel):
    run_id: int
    mode: Literal["single", "debate"] = "single"
    include_closed_loop: bool = False
    n_mc_sims: int = Field(default=1000, ge=1000, le=5000)


class GalleryRunRequest(BaseModel):
    mode: Literal["single", "debate"] = "single"
    include_closed_loop: bool = False
    include_heatmap: bool = False
    n_mc_sims: int = Field(default=1000, ge=1000, le=5000)


class MarketDataLoadRequest(BaseModel):
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    start: str | None = None
    end: str | None = None
    force_refresh: bool = False


class RobustnessOut(BaseModel):
    id: int
    run_id: int
    trust_score: float
    combos_tried: int
    n_mc_sims: int
    components: dict[str, Any]
    walk_forward: dict[str, Any]
    parameter_stability: dict[str, Any]
    heatmap: dict[str, Any] | None = None
    monte_carlo: dict[str, Any]
    deflated_sharpe: dict[str, Any]
    cross_consistency: dict[str, Any]
    regime_analysis: dict[str, Any]
    evidence_pack: dict[str, Any]
    created_at: datetime


class CriticReportOut(BaseModel):
    id: int
    run_id: int
    robustness_report_id: int | None = None
    mode: str
    verdict: str
    confidence: str
    provider: str
    model: str
    is_mock: bool
    total_claims: int
    verified_claims: int
    verification_rate: float
    report: dict[str, Any]
    verification: dict[str, Any]
    debate: list[dict[str, Any]]
    stats: list[dict[str, Any]]
    closed_loop: list[dict[str, Any]]
    created_at: datetime


class BacktestSummaryOut(BaseModel):
    id: int
    gallery_case_id: str | None = None
    status: str
    error_message: str | None = None
    symbol: str
    timeframe: str
    start_ts: str
    end_ts: str
    strategy_name: str
    params: dict[str, Any]
    filters: dict[str, Any]
    engine_config: dict[str, Any]
    dataset_hash: str | None = None
    combos_tried: int
    halted_by_kill_switch: bool
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    win_rate: float
    profit_factor: float | None = None
    trade_count: int
    liquidation_count: int
    total_fees: float
    total_funding_paid: float
    final_equity: float
    benchmark_return: float
    latest_trust_score: float | None = None
    latest_verdict: str | None = None
    latest_verified_claims: int | None = None
    latest_total_claims: int | None = None
    created_at: datetime


class BacktestDetailOut(BacktestSummaryOut):
    metrics: dict[str, Any]
    trades: list[dict[str, Any]]
    equity_curve: list[dict[str, Any]]
    robustness: RobustnessOut | None = None
    critic_report: CriticReportOut | None = None


class GalleryCaseOut(BaseModel):
    case_id: str
    title: str
    archetype: str
    ground_truth_verdict: str
    headline: bool
    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    strategy_name: str
    params: dict[str, Any]
    filters: dict[str, Any]
    engine_config: dict[str, Any]
    combos_tried: int
    justification: str
    key_takeaway: str
    latest_run_id: int | None = None
    latest_trust_score: float | None = None
    latest_verdict: str | None = None
    latest_verified_claims: int | None = None
    latest_total_claims: int | None = None


class GalleryRunOut(BaseModel):
    case: dict[str, Any]
    run_id: int
    report_id: int
    robustness_report_id: int
    trust_score: float
    robustness: RobustnessOut
    critic: CriticReportOut
