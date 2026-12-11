"""Execution helpers for running Failure Gallery cases through Robustness + Critic."""

from __future__ import annotations

from typing import Any, Literal

from app.analysis.trust_score import run_robustness_analysis
from app.critic.closed_loop import run_closed_loop, run_critic_pass
from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.gallery.registry import get_gallery_case
from app.gallery.schemas import GalleryCase
from app.strategies.base import StrategyFilters


def build_engine_config(case: GalleryCase) -> EngineConfig:
    """Construct validated EngineConfig from a GalleryCase override dict."""
    return EngineConfig(**case.engine_config)


def run_gallery_case(
    case_id: str,
    mode: Literal["single", "debate"] = "single",
    include_closed_loop: bool = False,
    n_mc_sims: int = 1000,
    include_heatmap: bool = False,
    loader: MarketDataLoader | None = None,
    client=None,
) -> dict[str, Any]:
    """Run deterministic backtest + robustness + Critic evaluation for a Failure Gallery case."""
    case = get_gallery_case(case_id)
    ds_loader = loader or MarketDataLoader()
    loaded = ds_loader.load_dataset(
        symbol=case.symbol,
        timeframe=case.timeframe,
        start=f"{case.start_date}T00:00:00Z",
        end=f"{case.end_date}T23:59:59Z",
    )
    cfg = build_engine_config(case)
    filters = StrategyFilters(**case.filters)

    if include_closed_loop:
        closed = run_closed_loop(
            df=loaded.merged,
            symbol=case.symbol,
            timeframe=case.timeframe,
            strategy_name=case.strategy_name,
            params=case.params,
            cfg=cfg,
            combos_tried=case.combos_tried,
            mode=mode,
            filters=filters,
            n_mc_sims=n_mc_sims,
            loader=ds_loader,
            client=client,
        )
        return {
            "case": case.model_dump(),
            "trust_score": closed["baseline_trust_score"],
            "robustness": closed["baseline_robustness"],
            "evidence_pack": closed["baseline_evidence_pack"],
            "critic": {
                "report": closed["critic_report"],
                "verification": closed["critic_verification"],
                "debate": closed["debate"],
                "stats": closed["stats"],
            },
            "closed_loop": closed["iterations"],
        }

    robustness = run_robustness_analysis(
        df=loaded.merged,
        symbol=case.symbol,
        timeframe=case.timeframe,
        strategy_name=case.strategy_name,
        params=case.params,
        cfg=cfg,
        combos_tried=case.combos_tried,
        n_mc_sims=n_mc_sims,
        loader=ds_loader,
        filters=filters,
        include_heatmap=include_heatmap,
    )
    critic = run_critic_pass(robustness["evidence_pack"], mode=mode, client=client)
    return {
        "case": case.model_dump(),
        "trust_score": robustness["trust_score"],
        "robustness": robustness,
        "evidence_pack": robustness["evidence_pack"],
        "critic": critic,
        "closed_loop": [],
    }
