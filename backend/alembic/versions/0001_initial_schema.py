"""Initial schema for PGX Quant Intelligence backtests, trades, robustness, and critic reports.

Revision ID: 0001_initial_schema
Revises: 
Create Date: 2026-12-11
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "backtest_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("gallery_case_id", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("timeframe", sa.String(length=16), nullable=False),
        sa.Column("start_ts", sa.String(length=64), nullable=False),
        sa.Column("end_ts", sa.String(length=64), nullable=False),
        sa.Column("strategy_name", sa.String(length=64), nullable=False),
        sa.Column("params_json", sa.JSON(), nullable=False),
        sa.Column("filters_json", sa.JSON(), nullable=False),
        sa.Column("engine_config_json", sa.JSON(), nullable=False),
        sa.Column("dataset_hash", sa.String(length=128), nullable=True),
        sa.Column("combos_tried", sa.Integer(), nullable=False),
        sa.Column("halted_by_kill_switch", sa.Boolean(), nullable=False),
        sa.Column("total_return", sa.Float(), nullable=False),
        sa.Column("cagr", sa.Float(), nullable=False),
        sa.Column("sharpe", sa.Float(), nullable=False),
        sa.Column("sortino", sa.Float(), nullable=False),
        sa.Column("calmar", sa.Float(), nullable=False),
        sa.Column("max_drawdown", sa.Float(), nullable=False),
        sa.Column("win_rate", sa.Float(), nullable=False),
        sa.Column("profit_factor", sa.Float(), nullable=True),
        sa.Column("trade_count", sa.Integer(), nullable=False),
        sa.Column("liquidation_count", sa.Integer(), nullable=False),
        sa.Column("total_fees", sa.Float(), nullable=False),
        sa.Column("total_funding_paid", sa.Float(), nullable=False),
        sa.Column("final_equity", sa.Float(), nullable=False),
        sa.Column("benchmark_return", sa.Float(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_backtest_runs_gallery_case_id", "backtest_runs", ["gallery_case_id"])
    op.create_index("ix_backtest_runs_status", "backtest_runs", ["status"])
    op.create_index("ix_backtest_runs_symbol", "backtest_runs", ["symbol"])
    op.create_index("ix_backtest_runs_strategy_name", "backtest_runs", ["strategy_name"])
    op.create_index("ix_backtest_runs_created_at", "backtest_runs", ["created_at"])

    op.create_table(
        "trades",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("side", sa.String(length=16), nullable=False),
        sa.Column("entry_ts", sa.String(length=64), nullable=False),
        sa.Column("exit_ts", sa.String(length=64), nullable=False),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("exit_price", sa.Float(), nullable=False),
        sa.Column("qty", sa.Float(), nullable=False),
        sa.Column("leverage", sa.Float(), nullable=False),
        sa.Column("fees", sa.Float(), nullable=False),
        sa.Column("slippage_cost", sa.Float(), nullable=False),
        sa.Column("funding_paid", sa.Float(), nullable=False),
        sa.Column("gross_pnl", sa.Float(), nullable=False),
        sa.Column("pnl", sa.Float(), nullable=False),
        sa.Column("return_on_margin", sa.Float(), nullable=False),
        sa.Column("mae", sa.Float(), nullable=False),
        sa.Column("mfe", sa.Float(), nullable=False),
        sa.Column("holding_hours", sa.Float(), nullable=False),
        sa.Column("holding_bars", sa.Integer(), nullable=False),
        sa.Column("regime_at_entry", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.String(length=64), nullable=False),
        sa.Column("liquidated", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["backtest_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_trades_run_id", "trades", ["run_id"])

    op.create_table(
        "equity_points",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("bar_index", sa.Integer(), nullable=False),
        sa.Column("ts", sa.String(length=64), nullable=False),
        sa.Column("equity", sa.Float(), nullable=False),
        sa.Column("wallet_balance", sa.Float(), nullable=False),
        sa.Column("free_cash", sa.Float(), nullable=False),
        sa.Column("position_value", sa.Float(), nullable=False),
        sa.Column("drawdown", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["backtest_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_equity_points_run_id", "equity_points", ["run_id"])

    op.create_table(
        "robustness_reports",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("trust_score", sa.Float(), nullable=False),
        sa.Column("combos_tried", sa.Integer(), nullable=False),
        sa.Column("n_mc_sims", sa.Integer(), nullable=False),
        sa.Column("components_json", sa.JSON(), nullable=False),
        sa.Column("walk_forward_json", sa.JSON(), nullable=False),
        sa.Column("parameter_stability_json", sa.JSON(), nullable=False),
        sa.Column("heatmap_json", sa.JSON(), nullable=True),
        sa.Column("monte_carlo_json", sa.JSON(), nullable=False),
        sa.Column("deflated_sharpe_json", sa.JSON(), nullable=False),
        sa.Column("cross_consistency_json", sa.JSON(), nullable=False),
        sa.Column("regime_analysis_json", sa.JSON(), nullable=False),
        sa.Column("evidence_pack_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["backtest_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_robustness_reports_run_id", "robustness_reports", ["run_id"])
    op.create_index("ix_robustness_reports_trust_score", "robustness_reports", ["trust_score"])
    op.create_index("ix_robustness_reports_created_at", "robustness_reports", ["created_at"])

    op.create_table(
        "critic_reports",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("robustness_report_id", sa.Integer(), nullable=True),
        sa.Column("mode", sa.String(length=24), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.String(length=16), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=False),
        sa.Column("is_mock", sa.Boolean(), nullable=False),
        sa.Column("total_claims", sa.Integer(), nullable=False),
        sa.Column("verified_claims", sa.Integer(), nullable=False),
        sa.Column("verification_rate", sa.Float(), nullable=False),
        sa.Column("report_json", sa.JSON(), nullable=False),
        sa.Column("verification_json", sa.JSON(), nullable=False),
        sa.Column("debate_json", sa.JSON(), nullable=False),
        sa.Column("stats_json", sa.JSON(), nullable=False),
        sa.Column("closed_loop_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["robustness_report_id"], ["robustness_reports.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["backtest_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_critic_reports_run_id", "critic_reports", ["run_id"])
    op.create_index("ix_critic_reports_verdict", "critic_reports", ["verdict"])
    op.create_index("ix_critic_reports_created_at", "critic_reports", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_critic_reports_created_at", table_name="critic_reports")
    op.drop_index("ix_critic_reports_verdict", table_name="critic_reports")
    op.drop_index("ix_critic_reports_run_id", table_name="critic_reports")
    op.drop_table("critic_reports")

    op.drop_index("ix_robustness_reports_created_at", table_name="robustness_reports")
    op.drop_index("ix_robustness_reports_trust_score", table_name="robustness_reports")
    op.drop_index("ix_robustness_reports_run_id", table_name="robustness_reports")
    op.drop_table("robustness_reports")

    op.drop_index("ix_equity_points_run_id", table_name="equity_points")
    op.drop_table("equity_points")

    op.drop_index("ix_trades_run_id", table_name="trades")
    op.drop_table("trades")

    op.drop_index("ix_backtest_runs_created_at", table_name="backtest_runs")
    op.drop_index("ix_backtest_runs_strategy_name", table_name="backtest_runs")
    op.drop_index("ix_backtest_runs_symbol", table_name="backtest_runs")
    op.drop_index("ix_backtest_runs_status", table_name="backtest_runs")
    op.drop_index("ix_backtest_runs_gallery_case_id", table_name="backtest_runs")
    op.drop_table("backtest_runs")
