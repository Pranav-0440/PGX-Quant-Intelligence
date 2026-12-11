"""SQLAlchemy 2 ORM models for backtests, trades, equity curves, robustness reports, and AI critic reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class BacktestRun(Base):
    """Persisted backtest configuration and aggregate execution performance."""

    __tablename__ = "backtest_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    gallery_case_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(24), default="completed", index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    symbol: Mapped[str] = mapped_column(String(32), index=True)
    timeframe: Mapped[str] = mapped_column(String(16), default="1h")
    start_ts: Mapped[str] = mapped_column(String(64))
    end_ts: Mapped[str] = mapped_column(String(64))
    strategy_name: Mapped[str] = mapped_column(String(64), index=True)

    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    filters_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    engine_config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    dataset_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    combos_tried: Mapped[int] = mapped_column(Integer, default=1)
    halted_by_kill_switch: Mapped[bool] = mapped_column(Boolean, default=False)

    total_return: Mapped[float] = mapped_column(Float, default=0.0)
    cagr: Mapped[float] = mapped_column(Float, default=0.0)
    sharpe: Mapped[float] = mapped_column(Float, default=0.0)
    sortino: Mapped[float] = mapped_column(Float, default=0.0)
    calmar: Mapped[float] = mapped_column(Float, default=0.0)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0)
    profit_factor: Mapped[float | None] = mapped_column(Float, nullable=True)
    trade_count: Mapped[int] = mapped_column(Integer, default=0)
    liquidation_count: Mapped[int] = mapped_column(Integer, default=0)
    total_fees: Mapped[float] = mapped_column(Float, default=0.0)
    total_funding_paid: Mapped[float] = mapped_column(Float, default=0.0)
    final_equity: Mapped[float] = mapped_column(Float, default=10_000.0)
    benchmark_return: Mapped[float] = mapped_column(Float, default=0.0)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)

    trades: Mapped[list["TradeRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="TradeRecord.id",
    )
    equity_points: Mapped[list["EquityPointRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="EquityPointRecord.bar_index",
    )
    robustness_reports: Mapped[list["RobustnessReport"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="RobustnessReport.id.desc()",
    )
    critic_reports: Mapped[list["CriticReportRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="CriticReportRecord.id.desc()",
    )


class TradeRecord(Base):
    """Individual executed round-trip perpetual futures trade."""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), index=True)

    side: Mapped[str] = mapped_column(String(16))
    entry_ts: Mapped[str] = mapped_column(String(64))
    exit_ts: Mapped[str] = mapped_column(String(64))
    entry_price: Mapped[float] = mapped_column(Float)
    exit_price: Mapped[float] = mapped_column(Float)
    qty: Mapped[float] = mapped_column(Float)
    leverage: Mapped[float] = mapped_column(Float, default=1.0)
    fees: Mapped[float] = mapped_column(Float, default=0.0)
    slippage_cost: Mapped[float] = mapped_column(Float, default=0.0)
    funding_paid: Mapped[float] = mapped_column(Float, default=0.0)
    gross_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    pnl: Mapped[float] = mapped_column(Float, default=0.0)
    return_on_margin: Mapped[float] = mapped_column(Float, default=0.0)
    mae: Mapped[float] = mapped_column(Float, default=0.0)
    mfe: Mapped[float] = mapped_column(Float, default=0.0)
    holding_hours: Mapped[float] = mapped_column(Float, default=0.0)
    holding_bars: Mapped[int] = mapped_column(Integer, default=0)
    regime_at_entry: Mapped[str] = mapped_column(String(64), default="unknown")
    reason: Mapped[str] = mapped_column(String(64), default="signal")
    liquidated: Mapped[bool] = mapped_column(Boolean, default=False)

    run: Mapped[BacktestRun] = relationship(back_populates="trades")


class EquityPointRecord(Base):
    """Bar-by-bar equity curve and drawdown snapshot for a BacktestRun."""

    __tablename__ = "equity_points"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), index=True)

    bar_index: Mapped[int] = mapped_column(Integer)
    ts: Mapped[str] = mapped_column(String(64))
    equity: Mapped[float] = mapped_column(Float)
    wallet_balance: Mapped[float] = mapped_column(Float)
    free_cash: Mapped[float] = mapped_column(Float)
    position_value: Mapped[float] = mapped_column(Float)
    drawdown: Mapped[float] = mapped_column(Float)

    run: Mapped[BacktestRun] = relationship(back_populates="equity_points")


class RobustnessReport(Base):
    """Persisted quantitative Trust Score (0-100) breakdown and evidence pack."""

    __tablename__ = "robustness_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), index=True)

    trust_score: Mapped[float] = mapped_column(Float, index=True)
    combos_tried: Mapped[int] = mapped_column(Integer, default=1)
    n_mc_sims: Mapped[int] = mapped_column(Integer, default=1000)

    components_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    walk_forward_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    parameter_stability_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    heatmap_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    monte_carlo_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    deflated_sharpe_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    cross_consistency_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    regime_analysis_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    evidence_pack_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)

    run: Mapped[BacktestRun] = relationship(back_populates="robustness_reports")


class CriticReportRecord(Base):
    """Persisted AI Critic report, verification badge metrics, debate transcript, and closed loop iterations."""

    __tablename__ = "critic_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_runs.id", ondelete="CASCADE"), index=True)
    robustness_report_id: Mapped[int | None] = mapped_column(
        ForeignKey("robustness_reports.id", ondelete="SET NULL"),
        nullable=True,
    )

    mode: Mapped[str] = mapped_column(String(24), default="single")
    verdict: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[str] = mapped_column(String(16))
    provider: Mapped[str] = mapped_column(String(32), default="mock")
    model: Mapped[str] = mapped_column(String(64), default="mock")
    is_mock: Mapped[bool] = mapped_column(Boolean, default=True)

    total_claims: Mapped[int] = mapped_column(Integer, default=0)
    verified_claims: Mapped[int] = mapped_column(Integer, default=0)
    verification_rate: Mapped[float] = mapped_column(Float, default=0.0)

    report_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    verification_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    debate_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    stats_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    closed_loop_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)

    run: Mapped[BacktestRun] = relationship(back_populates="critic_reports")
