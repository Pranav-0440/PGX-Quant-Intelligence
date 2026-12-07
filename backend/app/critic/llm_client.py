"""LLMClient abstraction with Anthropic API support, strict Pydantic retry loop, and deterministic Mock mode."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.critic.schemas import (
    CriticReport,
    DebateArgument,
    Evidence,
    JudgeReport,
    LLMCallStats,
    Modification,
    RegimeDiagnosis,
    Weakness,
)

TModel = TypeVar("TModel", bound=BaseModel)


def _extract_json(raw: str) -> str:
    txt = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.DOTALL)
    if m:
        return m.group(1)
    s = txt.find("{")
    e = txt.rfind("}")
    if s != -1 and e != -1 and e > s:
        return txt[s : e + 1]
    return txt


class LLMClient(ABC):
    """Abstract client yielding schema-validated JSON responses and telemetry."""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        payload: dict[str, Any],
        schema_cls: type[TModel],
        role_hint: str = "critic",
        max_retries: int = 2,
    ) -> tuple[TModel, LLMCallStats]:
        """Generate and validate a Pydantic model instance."""


class AnthropicLLMClient(LLMClient):
    """Live Anthropic Messages API client with schema validation retries."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514") -> None:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicLLMClient")
        self.api_key = api_key
        self.model = model

    def generate_structured(
        self,
        system_prompt: str,
        payload: dict[str, Any],
        schema_cls: type[TModel],
        role_hint: str = "critic",
        max_retries: int = 2,
    ) -> tuple[TModel, LLMCallStats]:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("anthropic package is not installed") from exc

        client = anthropic.Anthropic(api_key=self.api_key)
        base_user = json.dumps(
            {"evidence_pack": payload, "target_schema": schema_cls.model_json_schema()},
            indent=2,
            default=str,
        )
        prompt = base_user
        total_in = 0
        total_out = 0
        schema_failures = 0
        t0 = time.perf_counter()

        last_err = ""
        for attempt in range(1, max_retries + 2):
            resp = client.messages.create(
                model=self.model,
                max_tokens=1800,
                temperature=0,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )
            usage = getattr(resp, "usage", None)
            if usage is not None:
                total_in += int(getattr(usage, "input_tokens", 0))
                total_out += int(getattr(usage, "output_tokens", 0))

            raw_text = "\n".join(getattr(b, "text", "") for b in resp.content)
            try:
                parsed = schema_cls.model_validate_json(_extract_json(raw_text))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return parsed, LLMCallStats(
                    provider="anthropic",
                    model=self.model,
                    latency_ms=elapsed_ms,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    attempts=attempt,
                    schema_failures=schema_failures,
                    retries=attempt - 1,
                    is_mock=False,
                )
            except (ValidationError, ValueError) as exc:
                schema_failures += 1
                last_err = str(exc)
                prompt = (
                    f"{base_user}\n\n"
                    f"Previous output failed Pydantic schema validation:\n{last_err}\n"
                    "Return ONLY valid JSON conforming strictly to target_schema."
                )

        raise ValueError(f"LLM failed schema validation after {max_retries + 1} attempts: {last_err}")


def _ev(field: str, val: Any) -> Evidence:
    if isinstance(val, float):
        return Evidence(field=field, value=f"{val:.4f}")
    return Evidence(field=field, value=str(val))


class MockLLMClient(LLMClient):
    """Deterministic evidence-grounded Mock Critic/Prosecutor/Defender/Judge for offline runs."""

    def __init__(self, model: str = "mock-deterministic-critic-v2") -> None:
        self.model = model

    def _build_critic(self, pack: dict[str, Any]) -> CriticReport:
        cfg = pack["config"]
        is_m = pack["metrics"]["is"]
        oos_m = pack["metrics"]["oos"]
        full_m = pack["metrics"]["full"]
        rob = pack["robustness"]
        mc = rob["monte_carlo"]
        cost_2x = rob["cost_stress_2x"]
        regimes = pack.get("regimes", {})
        tsum = pack.get("trade_summary", {})

        is_sh = float(is_m["sharpe"])
        oos_sh = float(oos_m["sharpe"])
        eff = float(rob["oos"]["efficiency_ratio"])
        neigh_pct = float(rob["param_neighbors_profitable_pct"])
        dsr = float(rob["deflated_sharpe"])
        combos = int(rob["combos_tried"])
        prob_ruin = float(mc["prob_ruin"])
        dd_p95 = float(mc["dd_p95"])
        trust = float(rob["trust_score"])
        full_trades = int(full_m["trades"])
        oos_trades = int(oos_m["trades"])
        leverage = float(cfg.get("leverage", 1.0))
        liqs = int(tsum.get("liquidation_count", 0))
        survives_2x = bool(cost_2x.get("survives_2x", False))
        sh_2x = float(cost_2x.get("sharpe", 0.0))

        # 1. Weaknesses grounded strictly in quantitative evidence fields
        weaknesses: list[Weakness] = []

        if full_trades < 30 or oos_trades < 15:
            weaknesses.append(
                Weakness(
                    title="Thin statistical trade sample",
                    severity="high",
                    explanation=(
                        f"Only {full_trades} full trades ({oos_trades} OOS trades) observed, "
                        "which is too thin to distinguish real alpha from variance."
                    ),
                    evidence=[
                        _ev("metrics.full.trades", full_trades),
                        _ev("metrics.oos.trades", oos_trades),
                    ],
                )
            )

        if is_sh > 0.4 and (oos_sh <= 0.1 or eff < 0.5):
            weaknesses.append(
                Weakness(
                    title="Severe out-of-sample performance decay",
                    severity="high",
                    explanation=(
                        f"In-sample Sharpe={is_sh:.4f} decayed to OOS Sharpe={oos_sh:.4f} "
                        f"(efficiency_ratio={eff:.4f}), indicating parameters overfit past noise."
                    ),
                    evidence=[
                        _ev("metrics.is.sharpe", is_sh),
                        _ev("metrics.oos.sharpe", oos_sh),
                        _ev("robustness.oos.efficiency_ratio", eff),
                    ],
                )
            )
        elif oos_sh <= 0.0:
            weaknesses.append(
                Weakness(
                    title="Negative out-of-sample risk-adjusted return",
                    severity="high",
                    explanation=(
                        f"Out-of-sample Sharpe={oos_sh:.4f} with OOS max_dd={oos_m['max_dd']:.4f} "
                        "shows no forward profitability on unseen data."
                    ),
                    evidence=[
                        _ev("metrics.oos.sharpe", oos_sh),
                        _ev("metrics.oos.max_dd", oos_m["max_dd"]),
                    ],
                )
            )

        if neigh_pct < 0.50:
            weaknesses.append(
                Weakness(
                    title="Fragile parameter neighborhood plateau",
                    severity="high" if neigh_pct < 0.35 else "medium",
                    explanation=(
                        f"Only {neigh_pct:.4f} of ±10-20% parameter neighbors remained profitable "
                        f"(DSR={dsr:.4f} across combos_tried={combos})."
                    ),
                    evidence=[
                        _ev("robustness.param_neighbors_profitable_pct", neigh_pct),
                        _ev("robustness.deflated_sharpe", dsr),
                        _ev("robustness.combos_tried", combos),
                    ],
                )
            )

        if not survives_2x:
            weaknesses.append(
                Weakness(
                    title="Transaction cost fragility under 2x friction",
                    severity="high" if float(full_m["sharpe"]) > 0.0 else "medium",
                    explanation=(
                        f"Under 2x fees and slippage, Sharpe drops to {sh_2x:.4f} "
                        f"(baseline Sharpe={full_m['sharpe']:.4f}), showing cost sensitivity."
                    ),
                    evidence=[
                        _ev("robustness.cost_stress_2x.sharpe", sh_2x),
                        _ev("metrics.full.sharpe", full_m["sharpe"]),
                    ],
                )
            )

        if liqs > 0 or (leverage > 2.0 and (prob_ruin > 0.15 or dd_p95 < -0.35)):
            weaknesses.append(
                Weakness(
                    title="Severe leverage and tail drawdown risk",
                    severity="high",
                    explanation=(
                        f"At leverage={leverage:.1f}x, liquidations={liqs}, "
                        f"Monte Carlo prob_ruin={prob_ruin:.4f}, and 95th-pct DD={dd_p95:.4f}."
                    ),
                    evidence=[
                        _ev("config.leverage", leverage),
                        _ev("trade_summary.liquidation_count", liqs),
                        _ev("robustness.monte_carlo.prob_ruin", prob_ruin),
                        _ev("robustness.monte_carlo.dd_p95", dd_p95),
                    ],
                )
            )
        elif prob_ruin > 0.15 or dd_p95 < -0.45:
            weaknesses.append(
                Weakness(
                    title="Elevated tail drawdown risk",
                    severity="medium",
                    explanation=(
                        f"Monte Carlo 95th-pct drawdown is {dd_p95:.4f} with "
                        f"prob_ruin={prob_ruin:.4f} at leverage={leverage:.1f}x."
                    ),
                    evidence=[
                        _ev("robustness.monte_carlo.dd_p95", dd_p95),
                        _ev("robustness.monte_carlo.prob_ruin", prob_ruin),
                        _ev("config.leverage", leverage),
                    ],
                )
            )

        # Regime diagnosis
        if regimes:
            sorted_regs = sorted(regimes.items(), key=lambda kv: float(kv[1]["pnl_share"]))
            worst_reg, worst_stats = sorted_regs[0]
            best_reg, best_stats = sorted_regs[-1]
            best_share = float(best_stats["pnl_share"])
            worst_share = float(worst_stats["pnl_share"])

            if best_share > 0.70 and len(regimes) >= 2 and worst_share < -0.10:
                weaknesses.append(
                    Weakness(
                        title="High single-regime PnL concentration",
                        severity="medium",
                        explanation=(
                            f"Best regime '{best_reg}' contributes pnl_share={best_share:.4f} while "
                            f"'{worst_reg}' loses pnl_share={worst_share:.4f}."
                        ),
                        evidence=[
                            _ev(f"regimes.{best_reg}.pnl_share", best_share),
                            _ev(f"regimes.{worst_reg}.pnl_share", worst_share),
                        ],
                    )
                )

            regime_diag = RegimeDiagnosis(
                best_regime=best_reg,
                worst_regime=worst_reg,
                summary=(
                    f"Best regime {best_reg} (pnl_share={best_share:.4f}) vs "
                    f"worst regime {worst_reg} (pnl_share={worst_share:.4f})."
                ),
                evidence=[
                    _ev(f"regimes.{best_reg}.pnl_share", best_share),
                    _ev(f"regimes.{worst_reg}.pnl_share", worst_share),
                ],
            )
        else:
            regime_diag = RegimeDiagnosis(
                best_regime="none",
                worst_regime="none",
                summary=f"No regime trade breakdown available (trades={full_trades}).",
                evidence=[_ev("metrics.full.trades", full_trades)],
            )

        if not weaknesses:
            weaknesses.append(
                Weakness(
                    title="Residual drawdown and return uncertainty",
                    severity="low",
                    explanation=(
                        f"Monte Carlo 5th-percentile return is {mc['return_p5']:.4f} with "
                        f"95th-percentile drawdown {dd_p95:.4f}."
                    ),
                    evidence=[
                        _ev("robustness.monte_carlo.return_p5", mc["return_p5"]),
                        _ev("robustness.monte_carlo.dd_p95", dd_p95),
                    ],
                )
            )

        weaknesses = weaknesses[:6]

        # 2. Verdict logic strictly aligned to quantitative robustness signals
        if full_trades < 30 or oos_trades < 10:
            verdict = "insufficient_evidence"
            confidence = "low"
            conf_reason = f"Low trade count (full={full_trades}, oos={oos_trades}) limits statistical power."
        elif (
            (combos >= 50 and dsr < 0.35 and (is_sh - oos_sh > 0.35 or eff < 0.45))
            or (is_sh > 0.6 and eff < 0.35 and neigh_pct < 0.45)
        ):
            verdict = "likely_overfit"
            confidence = "high" if oos_trades >= 25 else "medium"
            conf_reason = (
                f"Large IS->OOS decay (is={is_sh:.2f} -> oos={oos_sh:.2f}) with "
                f"neighbor_pct={neigh_pct:.2f} and DSR={dsr:.2f} across combos={combos}."
            )
        elif (
            trust >= 55.0
            and oos_sh > 0.25
            and eff >= 0.45
            and neigh_pct >= 0.50
            and prob_ruin <= 0.10
            and liqs == 0
            and survives_2x
        ):
            verdict = "robust"
            confidence = "high" if oos_trades >= 40 else "medium"
            conf_reason = (
                f"Positive OOS Sharpe={oos_sh:.2f}, neighbor stability={neigh_pct:.2f}, "
                f"2x cost survival, and Trust Score={trust:.1f}."
            )
        else:
            verdict = "fragile"
            confidence = "medium" if oos_trades >= 20 else "low"
            conf_reason = (
                f"Trust Score={trust:.1f} reflects vulnerability to costs, leverage, "
                "regime dependency, or OOS decay."
            )

        # 3. Propose up to 3 machine-applicable modifications targeting weaknesses
        mods: list[Modification] = []
        strat_name = str(cfg["strategy"])
        cur_params = cfg["params"]
        cur_filters = cfg.get("filters", {})

        for w in weaknesses:
            if len(mods) >= 3:
                break
            if w.title == "Severe leverage and tail drawdown risk" and leverage > 2.0:
                mods.append(
                    Modification(
                        type="max_leverage_cap",
                        params={"leverage": 2.0},
                        rationale=f"Cap leverage from {leverage:.1f}x down to 2.0x to curb liquidation and ruin risk.",
                        targets_weakness=w.title,
                        expected_effect="Eliminate liquidations and lower Monte Carlo prob_ruin.",
                    )
                )
            elif w.title == "High single-regime PnL concentration" and int(cur_filters.get("trend_filter_ema", 0)) == 0:
                mods.append(
                    Modification(
                        type="trend_filter",
                        params={"trend_filter_ema": 200, "adx_min": 25.0},
                        rationale="Gate entries with EMA(200) and ADX >= 25 to avoid choppy low-edge range trades.",
                        targets_weakness=w.title,
                        expected_effect="Improve worst-regime PnL share and OOS Sharpe.",
                    )
                )
            elif w.title in {"Transaction cost fragility under 2x friction", "Severe out-of-sample performance decay", "Fragile parameter neighborhood plateau"}:
                if strat_name == "ma_crossover" and int(cur_params.get("slow", 48)) < 60:
                    mods.append(
                        Modification(
                            type="param_change",
                            params={"fast": 16, "slow": 64},
                            rationale="Shift to smoother MA(16, 64) windows to lower turnover and suppress overfit noise.",
                            targets_weakness=w.title,
                            expected_effect="Reduce fee drag and improve OOS/IS retention.",
                        )
                    )
                elif int(cur_filters.get("adx_min", 0)) == 0:
                    mods.append(
                        Modification(
                            type="trend_filter",
                            params={"trend_filter_ema": 100, "adx_min": 20.0},
                            rationale="Add causal EMA(100) + ADX(20) filter to suppress whipsaw entries.",
                            targets_weakness=w.title,
                            expected_effect="Raise OOS Sharpe and stabilize neighbor plateau.",
                        )
                    )

        if not mods and float(cur_filters.get("max_atr_pct", 0.0)) == 0.0:
            mods.append(
                Modification(
                    type="volatility_filter",
                    params={"max_atr_pct": 0.03},
                    rationale="Block entries during extreme volatility spikes (>3% hourly ATR) to reduce adverse slippage.",
                    targets_weakness=weaknesses[0].title,
                    expected_effect="Lower worst drawdown and improve 2x cost survival.",
                )
            )

        risk_concerns = [
            f"2x transaction cost stress yields Sharpe={sh_2x:.2f} (survives_2x={survives_2x}).",
            f"Monte Carlo 95th-pct drawdown reaches {dd_p95 * 100:.1f}% with prob_ruin={prob_ruin * 100:.1f}%.",
            f"Largest winning trade accounts for {float(tsum.get('largest_win_pct_of_total_profit', 0.0)) * 100:.1f}% of gross profit.",
        ]

        return CriticReport(
            verdict=verdict,  # type: ignore[arg-type]
            confidence=confidence,  # type: ignore[arg-type]
            confidence_reason=conf_reason,
            trust_score_commentary=(
                f"Composite Trust Score is {trust:.2f}/100 (OOS Sharpe={oos_sh:.2f}, "
                f"neighbor stability={neigh_pct:.2f}, DSR={dsr:.2f})."
            ),
            weaknesses=weaknesses,
            regime_diagnosis=regime_diag,
            risk_concerns=risk_concerns,
            hypotheses=[
                "Hypothesis: Filtering low-ADX chop or high turnover may lift net OOS expectancy only if the underlying trend signal persists."
            ],
            modifications=mods[:3],
        )

    def _build_debate(self, role: str, pack: dict[str, Any]) -> DebateArgument:
        is_m = pack["metrics"]["is"]
        oos_m = pack["metrics"]["oos"]
        rob = pack["robustness"]
        mc = rob["monte_carlo"]
        if role == "prosecutor":
            return DebateArgument(
                role="prosecutor",
                thesis=(
                    f"Strategy shows trust_score={rob['trust_score']:.2f} with "
                    f"OOS Sharpe={oos_m['sharpe']:.4f} vs IS Sharpe={is_m['sharpe']:.4f}."
                ),
                points=[
                    f"Parameter neighbors profitable={rob['param_neighbors_profitable_pct']:.4f} across combos_tried={rob['combos_tried']}.",
                    f"Monte Carlo dd_p95={mc['dd_p95']:.4f} and prob_ruin={mc['prob_ruin']:.4f}.",
                    f"2x cost stress Sharpe={rob['cost_stress_2x']['sharpe']:.4f}.",
                ],
                evidence=[
                    _ev("robustness.trust_score", rob["trust_score"]),
                    _ev("metrics.is.sharpe", is_m["sharpe"]),
                    _ev("metrics.oos.sharpe", oos_m["sharpe"]),
                    _ev("robustness.param_neighbors_profitable_pct", rob["param_neighbors_profitable_pct"]),
                    _ev("robustness.monte_carlo.prob_ruin", mc["prob_ruin"]),
                    _ev("robustness.cost_stress_2x.sharpe", rob["cost_stress_2x"]["sharpe"]),
                ],
            )
        return DebateArgument(
            role="defender",
            thesis=(
                f"Strategy holds full Sharpe={pack['metrics']['full']['sharpe']:.4f} across "
                f"{pack['metrics']['full']['trades']} trades with OOS trades={oos_m['trades']}."
            ),
            points=[
                f"Deflated Sharpe={rob['deflated_sharpe']:.4f} and Monte Carlo return_p50={mc['return_p50']:.4f}.",
                f"Cross-period profitability={rob['cross_period_profitable_pct']:.4f}.",
            ],
            evidence=[
                _ev("metrics.full.sharpe", pack["metrics"]["full"]["sharpe"]),
                _ev("metrics.full.trades", pack["metrics"]["full"]["trades"]),
                _ev("metrics.oos.trades", oos_m["trades"]),
                _ev("robustness.deflated_sharpe", rob["deflated_sharpe"]),
                _ev("robustness.monte_carlo.return_p50", mc["return_p50"]),
                _ev("robustness.cross_period_profitable_pct", rob["cross_period_profitable_pct"]),
            ],
        )

    def _build_judge(self, pack: dict[str, Any]) -> JudgeReport:
        mod_ref = str(pack.get("modification_ref", "modification"))
        b = pack["before"]
        a = pack["after"]

        b_is, a_is = float(b["is_sharpe"]), float(a["is_sharpe"])
        b_oos, a_oos = float(b["oos_sharpe"]), float(a["oos_sharpe"])
        b_tr, a_tr = float(b["trust_score"]), float(a["trust_score"])
        b_nb, a_nb = float(b["neighbor_pct"]), float(a["neighbor_pct"])
        a_trades = int(a["oos_trades"])

        if a_oos > b_oos + 0.05 and a_tr >= b_tr and a_trades >= 10:
            decision = "improved"
            reason = (
                f"OOS Sharpe improved from {b_oos:.4f} to {a_oos:.4f} and Trust Score rose "
                f"from {b_tr:.2f} to {a_tr:.2f} with neighbor stability {a_nb:.4f}."
            )
        elif a_is > b_is + 0.05 and (a_oos <= b_oos or a_nb < b_nb - 0.05):
            decision = "overfit_improvement"
            reason = (
                f"In-sample Sharpe rose ({b_is:.4f} -> {a_is:.4f}), but OOS Sharpe failed to improve "
                f"({b_oos:.4f} -> {a_oos:.4f}) or neighbor stability fell ({b_nb:.4f} -> {a_nb:.4f})."
            )
        else:
            decision = "inconclusive"
            reason = (
                f"Modification did not materially improve OOS Sharpe ({b_oos:.4f} -> {a_oos:.4f}) "
                f"or Trust Score ({b_tr:.2f} -> {a_tr:.2f}); change does not provide validated alpha."
            )

        return JudgeReport(
            modification_ref=mod_ref,
            decision=decision,  # type: ignore[arg-type]
            reasoning=reason,
            evidence=[
                _ev("before.oos_sharpe", b_oos),
                _ev("after.oos_sharpe", a_oos),
                _ev("before.is_sharpe", b_is),
                _ev("after.is_sharpe", a_is),
                _ev("before.trust_score", b_tr),
                _ev("after.trust_score", a_tr),
            ],
            before_after={
                "is_sharpe": {"before": b_is, "after": a_is},
                "oos_sharpe": {"before": b_oos, "after": a_oos},
                "trust_score": {"before": b_tr, "after": a_tr},
                "neighbor_pct": {"before": b_nb, "after": a_nb},
            },
        )

    def generate_structured(
        self,
        system_prompt: str,
        payload: dict[str, Any],
        schema_cls: type[TModel],
        role_hint: str = "critic",
        max_retries: int = 2,
    ) -> tuple[TModel, LLMCallStats]:
        t0 = time.perf_counter()
        if schema_cls is CriticReport:
            obj: BaseModel = self._build_critic(payload)
        elif schema_cls is JudgeReport:
            obj = self._build_judge(payload)
        elif schema_cls is DebateArgument:
            obj = self._build_debate(role_hint, payload)
        else:
            raise ValueError(f"Unsupported mock schema: {schema_cls}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return obj, LLMCallStats(  # type: ignore[return-value]
            provider="mock",
            model=self.model,
            latency_ms=elapsed_ms,
            input_tokens=0,
            output_tokens=0,
            attempts=1,
            schema_failures=0,
            retries=0,
            is_mock=True,
        )


def get_llm_client(force_mock: bool | None = None) -> LLMClient:
    """Factory returning MockLLMClient when MOCK_LLM=1 or API key is empty, else AnthropicLLMClient."""
    settings = get_settings()
    use_mock = settings.mock_llm if force_mock is None else force_mock
    if use_mock or not settings.anthropic_api_key:
        return MockLLMClient()
    return AnthropicLLMClient(api_key=settings.anthropic_api_key, model=settings.llm_model)
