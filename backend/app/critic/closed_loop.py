"""Critic runner (single & prosecutor/defender/judge debate) and closed-loop OOS re-test pipeline."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import pandas as pd

from app.analysis.trust_score import run_robustness_analysis
from app.critic.prompts import (
    CRITIC_SYSTEM_PROMPT,
    DEFENDER_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    PROSECUTOR_SYSTEM_PROMPT,
)
from app.critic.schemas import (
    ClaimVerificationResult,
    ClosedLoopIteration,
    CriticReport,
    DebateArgument,
    Evidence,
    JudgeReport,
    LLMCallStats,
    Modification,
)
from app.critic.verifier import (
    validate_modification_whitelist,
    verify_critic_report_claims,
    verify_judge_report_claims,
)
from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.strategies.base import StrategyFilters


def apply_modification(
    mod: Modification,
    strategy_name: str,
    params: dict[str, Any],
    filters: StrategyFilters,
    cfg: EngineConfig,
) -> tuple[dict[str, Any], StrategyFilters, EngineConfig]:
    """Safely apply a validated whitelisted modification without modifying original inputs."""
    validate_modification_whitelist(mod, strategy_name, params)
    new_params = dict(params)
    new_filters = filters.model_copy(deep=True)
    new_cfg = replace(cfg)

    if mod.type == "param_change":
        new_params.update(mod.params)
    elif mod.type in {"volatility_filter", "trend_filter"}:
        upd = new_filters.model_dump()
        upd.update(mod.params)
        new_filters = StrategyFilters(**upd)
    elif mod.type == "stop_loss_multiplier":
        if "stop_loss_pct" in mod.params:
            new_cfg = replace(new_cfg, stop_loss_pct=float(mod.params["stop_loss_pct"]))
        if "stop_loss_atr_mult" in mod.params:
            new_cfg = replace(new_cfg, stop_loss_atr_mult=float(mod.params["stop_loss_atr_mult"]))
    elif mod.type == "position_size_cap":
        if "position_fraction" in mod.params:
            new_cfg = replace(new_cfg, position_fraction=float(mod.params["position_fraction"]))
        if "risk_per_trade" in mod.params:
            new_cfg = replace(new_cfg, risk_per_trade=float(mod.params["risk_per_trade"]))
    elif mod.type == "max_leverage_cap":
        if "leverage" in mod.params:
            new_cfg = replace(new_cfg, leverage=float(mod.params["leverage"]))

    return new_params, new_filters, new_cfg


def run_critic_pass(
    evidence_pack: dict[str, Any],
    mode: Literal["single", "debate"] = "single",
    client=None,
) -> dict[str, Any]:
    """Run single-pass Critic or 3-pass Prosecutor/Defender/Judge-Critic debate on evidence_pack."""
    from app.critic.llm_client import get_llm_client

    llm = client or get_llm_client()
    debate_args: list[DebateArgument] = []
    all_stats: list[LLMCallStats] = []

    if mode == "debate":
        pros, s1 = llm.generate_structured(
            PROSECUTOR_SYSTEM_PROMPT, evidence_pack, DebateArgument, role_hint="prosecutor"
        )
        defn, s2 = llm.generate_structured(
            DEFENDER_SYSTEM_PROMPT, evidence_pack, DebateArgument, role_hint="defender"
        )
        debate_args.extend([pros, defn])
        all_stats.extend([s1, s2])
        synth_payload = {
            **evidence_pack,
            "debate": {
                "prosecutor": pros.model_dump(),
                "defender": defn.model_dump(),
            },
        }
        report, s3 = llm.generate_structured(
            CRITIC_SYSTEM_PROMPT, synth_payload, CriticReport, role_hint="critic"
        )
        all_stats.append(s3)
    else:
        report, s1 = llm.generate_structured(
            CRITIC_SYSTEM_PROMPT, evidence_pack, CriticReport, role_hint="critic"
        )
        all_stats.append(s1)

    verification = verify_critic_report_claims(report, evidence_pack)
    return {
        "report": report,
        "verification": verification,
        "debate": debate_args,
        "stats": all_stats,
    }


def _pack_judge_summary(analysis_out: dict[str, Any]) -> dict[str, Any]:
    ev = analysis_out["evidence_pack"]
    return {
        "is_sharpe": float(ev["metrics"]["is"]["sharpe"]),
        "oos_sharpe": float(ev["metrics"]["oos"]["sharpe"]),
        "oos_max_dd": float(ev["metrics"]["oos"]["max_dd"]),
        "oos_trades": int(ev["metrics"]["oos"]["trades"]),
        "trust_score": float(analysis_out["trust_score"]),
        "neighbor_pct": float(ev["robustness"]["param_neighbors_profitable_pct"]),
        "prob_ruin": float(ev["robustness"]["monte_carlo"]["prob_ruin"]),
        "cost_2x_sharpe": float(ev["robustness"]["cost_stress_2x"]["sharpe"]),
    }


def run_closed_loop(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    combos_tried: int = 1,
    mode: Literal["single", "debate"] = "single",
    filters: StrategyFilters | None = None,
    n_mc_sims: int = 1000,
    loader: MarketDataLoader | None = None,
    client=None,
) -> dict[str, Any]:
    """Run baseline robustness -> Critic -> re-test each proposal OOS -> Judge verification."""
    from app.critic.llm_client import get_llm_client

    llm = client or get_llm_client()
    base_filters = filters or StrategyFilters()

    base_analysis = run_robustness_analysis(
        df=df,
        symbol=symbol,
        timeframe=timeframe,
        strategy_name=strategy_name,
        params=params,
        cfg=cfg,
        combos_tried=combos_tried,
        n_mc_sims=n_mc_sims,
        loader=loader,
        filters=base_filters,
        include_heatmap=False,
    )
    critic_out = run_critic_pass(base_analysis["evidence_pack"], mode=mode, client=llm)
    critic_report: CriticReport = critic_out["report"]

    before_sum = _pack_judge_summary(base_analysis)
    iterations: list[ClosedLoopIteration] = []

    for mod in critic_report.modifications:
        try:
            cand_params, cand_filters, cand_cfg = apply_modification(
                mod, strategy_name, params, base_filters, cfg
            )
        except ValueError as exc:
            # Record rejected invalid modification cleanly without halting loop
            judge_err = JudgeReport(
                modification_ref=f"{mod.type}:{mod.params}",
                decision="inconclusive",
                reasoning=f"Modification rejected by whitelist guard: {exc}",
                evidence=[Evidence(field="before.oos_sharpe", value=f"{before_sum['oos_sharpe']:.4f}")],
                before_after={"oos_sharpe": {"before": before_sum["oos_sharpe"], "after": before_sum["oos_sharpe"]}},
            )
            iterations.append(
                ClosedLoopIteration(
                    modification=mod,
                    applied_config={"rejected": str(exc)},
                    before_after=judge_err.before_after,
                    after_trust_score=base_analysis["trust_score"],
                    after_evidence_pack=base_analysis["evidence_pack"],
                    judge_report=judge_err,
                    judge_verification=verify_judge_report_claims(judge_err, {"before": before_sum}),
                )
            )
            continue

        after_analysis = run_robustness_analysis(
            df=df,
            symbol=symbol,
            timeframe=timeframe,
            strategy_name=strategy_name,
            params=cand_params,
            cfg=cand_cfg,
            combos_tried=combos_tried + 1,
            n_mc_sims=n_mc_sims,
            loader=loader,
            filters=cand_filters,
            include_heatmap=False,
        )
        after_sum = _pack_judge_summary(after_analysis)
        judge_pack = {
            "modification_ref": f"{mod.type}:{mod.params}",
            "before": before_sum,
            "after": after_sum,
        }
        judge_rep, _j_stats = llm.generate_structured(
            JUDGE_SYSTEM_PROMPT, judge_pack, JudgeReport, role_hint="judge"
        )
        j_ver: ClaimVerificationResult = verify_judge_report_claims(judge_rep, judge_pack)

        iterations.append(
            ClosedLoopIteration(
                modification=mod,
                applied_config={
                    "params": cand_params,
                    "filters": cand_filters.model_dump(),
                    "leverage": cand_cfg.leverage,
                    "position_fraction": cand_cfg.position_fraction,
                    "stop_loss_pct": cand_cfg.stop_loss_pct,
                },
                before_after=judge_rep.before_after,
                after_trust_score=after_analysis["trust_score"],
                after_evidence_pack=after_analysis["evidence_pack"],
                judge_report=judge_rep,
                judge_verification=j_ver,
            )
        )

    return {
        "baseline_trust_score": base_analysis["trust_score"],
        "baseline_robustness": base_analysis,
        "baseline_evidence_pack": base_analysis["evidence_pack"],
        "critic_report": critic_report,
        "critic_verification": critic_out["verification"],
        "debate": critic_out["debate"],
        "stats": critic_out["stats"],
        "iterations": iterations,
    }
