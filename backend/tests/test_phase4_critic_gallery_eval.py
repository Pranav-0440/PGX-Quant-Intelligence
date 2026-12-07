"""Phase 4 tests: Critic schemas & retries, Claim Verifier, Modification Whitelist, Closed Loop, Gallery & Evaluation Harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.critic.closed_loop import apply_modification, run_closed_loop, run_critic_pass
from app.critic.llm_client import AnthropicLLMClient, MockLLMClient
from app.critic.schemas import (
    CriticReport,
    Evidence,
    Modification,
    RegimeDiagnosis,
    Weakness,
)
from app.critic.verifier import (
    validate_modification_whitelist,
    verify_critic_report_claims,
    verify_evidence_claims,
)
from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.evaluation.run import main as eval_cli_main
from app.evaluation.runner import (
    render_evaluation_markdown,
    run_critic_evaluation,
)
from app.gallery import (
    GALLERY_CASES,
    get_gallery_case,
    get_gallery_cases,
    run_gallery_case,
)
from app.strategies.base import StrategyFilters


def _sample_evidence_pack() -> dict:
    return {
        "config": {
            "symbol": "BTCUSDT",
            "timeframe": "1h",
            "strategy": "donchian_breakout",
            "params": {"entry_window": 72, "exit_window": 36, "allow_short": False},
            "filters": {"trend_filter_ema": 0, "adx_min": 0.0, "max_atr_pct": 0.0, "min_atr_pct": 0.0},
            "fees_bps": {"maker": 2.0, "taker": 5.0},
            "slippage_bps": {"base": 3.0, "vol_mult": 0.1},
            "leverage": 1.0,
        },
        "metrics": {
            "full": {"sharpe": 0.44, "total_return": 0.15, "max_dd": 0.25, "trades": 45},
            "is": {"sharpe": 0.91, "total_return": 0.22, "max_dd": 0.14, "trades": 31},
            "oos": {"sharpe": -0.63, "total_return": -0.07, "max_dd": 0.22, "trades": 14},
        },
        "robustness": {
            "trust_score": 38.4,
            "oos": {"sharpe": -0.63, "efficiency_ratio": -0.69, "trades": 14},
            "param_neighbors_profitable_pct": 0.875,
            "neighbor_sharpe_median": 0.25,
            "monte_carlo": {
                "return_p5": -0.30,
                "return_p50": 0.10,
                "return_p95": 0.48,
                "dd_p95": -0.32,
                "prob_ruin": 0.02,
            },
            "combos_tried": 240,
            "deflated_sharpe": 0.01,
            "cost_stress_2x": {"sharpe": 0.16, "total_return": 0.04, "max_drawdown": 0.28, "survives_2x": True},
            "cross_period_profitable_pct": 0.67,
            "cross_asset_profitable_pct": 0.50,
        },
        "regimes": {
            "trend_mid_vol": {"trade_count": 15, "win_rate": 0.53, "net_pnl": 1800.0, "pnl_share": 1.2, "expectancy": 120.0},
            "range_low_vol": {"trade_count": 12, "win_rate": 0.33, "net_pnl": -300.0, "pnl_share": -0.2, "expectancy": -25.0},
        },
        "worst_drawdowns": [],
        "trade_summary": {
            "trade_count": 45,
            "largest_win_pct_of_total_profit": 0.28,
            "avg_hold_hours": 54.0,
            "liquidation_count": 0,
            "fee_drag_pct": 0.06,
            "funding_drag_pct": 0.01,
        },
    }


def _valid_critic_json() -> str:
    rep = CriticReport(
        verdict="likely_overfit",
        confidence="high",
        confidence_reason="IS Sharpe 0.91 decayed to OOS -0.63 across 240 grid combos.",
        trust_score_commentary="Trust score 38.4 reflects OOS decay and DSR penalty.",
        weaknesses=[
            Weakness(
                title="Severe out-of-sample performance decay",
                severity="high",
                explanation="IS Sharpe 0.91 dropped to -0.63 OOS.",
                evidence=[
                    Evidence(field="metrics.is.sharpe", value="0.91"),
                    Evidence(field="metrics.oos.sharpe", value="-0.63"),
                ],
            )
        ],
        regime_diagnosis=RegimeDiagnosis(
            best_regime="trend_mid_vol",
            worst_regime="range_low_vol",
            summary="Trend mid vol carries profits while range low vol leaks capital.",
            evidence=[Evidence(field="regimes.trend_mid_vol.pnl_share", value="1.2")],
        ),
        risk_concerns=["OOS decay"],
        hypotheses=["Filter choppy entries."],
        modifications=[
            Modification(
                type="trend_filter",
                params={"trend_filter_ema": 200, "adx_min": 25.0},
                rationale="Block entries in low-ADX chop.",
                targets_weakness="Severe out-of-sample performance decay",
                expected_effect="Improve OOS Sharpe.",
            )
        ],
    )
    return rep.model_dump_json()


def test_anthropic_client_retries_on_schema_validation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    responses = [
        # Attempt 1: malformed / schema-invalid verdict
        '{"verdict": "not_a_valid_literal", "confidence": "high"}',
        # Attempt 2: wrapped in markdown fence and valid
        f"```json\n{_valid_critic_json()}\n```",
    ]

    class _FakeMessages:
        def create(self, **kwargs):
            idx = calls["n"]
            calls["n"] += 1
            return SimpleNamespace(
                content=[SimpleNamespace(text=responses[idx])],
                usage=SimpleNamespace(input_tokens=120, output_tokens=80),
            )

    class _FakeAnthropic:
        def __init__(self, api_key: str) -> None:
            self.messages = _FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_FakeAnthropic))

    client = AnthropicLLMClient(api_key="test-key", model="claude-test")
    parsed, stats = client.generate_structured("sys", _sample_evidence_pack(), CriticReport, max_retries=2)

    assert parsed.verdict == "likely_overfit"
    assert stats.attempts == 2
    assert stats.schema_failures == 1
    assert stats.retries == 1
    assert stats.input_tokens == 240
    assert stats.output_tokens == 160
    assert stats.is_mock is False


def test_anthropic_client_raises_after_exhausting_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    class _AlwaysBadMessages:
        def create(self, **kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(text="not json at all")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

    class _FakeAnthropic:
        def __init__(self, api_key: str) -> None:
            self.messages = _AlwaysBadMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_FakeAnthropic))
    client = AnthropicLLMClient(api_key="test-key")
    with pytest.raises(ValueError, match="failed schema validation"):
        client.generate_structured("sys", _sample_evidence_pack(), CriticReport, max_retries=1)


def test_claim_verifier_accepts_grounded_and_catches_hallucinations() -> None:
    pack = _sample_evidence_pack()
    mock = MockLLMClient()

    # Deterministic mock Critic & Debate must cite 100% verifiable evidence
    debate_out = run_critic_pass(pack, mode="debate", client=mock)
    assert debate_out["verification"].verification_rate == 1.0
    assert debate_out["verification"].unverifiable_claims == []
    assert len(debate_out["debate"]) == 2
    for arg in debate_out["debate"]:
        arg_ver = verify_evidence_claims(arg.evidence, pack)
        assert arg_ver.verification_rate == 1.0

    # Inject hallucinated claims (wrong numeric metric + invented dotted path)
    hallucinated = CriticReport(
        verdict="fragile",
        confidence="medium",
        confidence_reason="Synthetic check",
        trust_score_commentary="Synthetic commentary",
        weaknesses=[
            Weakness(
                title="Hallucinated weakness",
                severity="high",
                explanation="Fake numbers injected.",
                evidence=[
                    Evidence(field="metrics.oos.sharpe", value="4.25"),
                    Evidence(field="robustness.nonexistent_metric", value="99.0"),
                    Evidence(field="robustness.trust_score", value="38.4"),
                ],
            )
        ],
        regime_diagnosis=RegimeDiagnosis(
            best_regime="trend_mid_vol",
            worst_regime="range_low_vol",
            summary="Grounded regime claim",
            evidence=[Evidence(field="regimes.trend_mid_vol.pnl_share", value="1.2")],
        ),
        risk_concerns=[],
        hypotheses=[],
        modifications=[],
    )
    bad_ver = verify_critic_report_claims(hallucinated, pack)
    assert bad_ver.total_claims == 4
    assert bad_ver.verified_claims == 2
    assert bad_ver.verification_rate == pytest.approx(0.5)
    assert len(bad_ver.unverifiable_claims) == 2
    fields = {u.field for u in bad_ver.unverifiable_claims}
    assert fields == {"metrics.oos.sharpe", "robustness.nonexistent_metric"}


def test_modification_whitelist_and_non_mutating_application() -> None:
    base_params = {"entry_window": 72, "exit_window": 36, "allow_short": False}
    base_filters = StrategyFilters()
    base_cfg = EngineConfig(leverage=2.0)

    good = Modification(
        type="trend_filter",
        params={"trend_filter_ema": 200, "adx_min": 25.0},
        rationale="Gate low-ADX chop.",
        targets_weakness="Regime weakness",
        expected_effect="Higher OOS Sharpe.",
    )
    validate_modification_whitelist(good, "donchian_breakout", base_params)
    new_p, new_f, new_c = apply_modification(good, "donchian_breakout", base_params, base_filters, base_cfg)
    assert new_f.trend_filter_ema == 200
    assert base_filters.trend_filter_ema == 0  # original untouched

    # Out-of-bounds leverage cap (> 10.0)
    bad_lev = Modification(
        type="max_leverage_cap",
        params={"leverage": 25.0},
        rationale="Unsafe leverage",
        targets_weakness="Return",
        expected_effect="Higher risk",
    )
    with pytest.raises(ValueError, match="out of whitelisted bounds"):
        validate_modification_whitelist(bad_lev, "donchian_breakout", base_params)

    # Disallowed parameter injection inside trend_filter
    bad_key = Modification(
        type="trend_filter",
        params={"arbitrary_eval": 1},
        rationale="Inject key",
        targets_weakness="X",
        expected_effect="Y",
    )
    with pytest.raises(ValueError, match="not whitelisted"):
        validate_modification_whitelist(bad_key, "donchian_breakout", base_params)

    # Unsupported modification type bypassing Pydantic literal check via model_construct
    bad_type = Modification.model_construct(
        type="code_override",
        params={"foo": 1},
        rationale="Inject",
        targets_weakness="X",
        expected_effect="Y",
    )
    with pytest.raises(ValueError, match="Unsupported modification type"):
        validate_modification_whitelist(bad_type, "donchian_breakout", base_params)


def test_gallery_registry_covers_all_verdict_categories() -> None:
    cases = get_gallery_cases()
    assert 6 <= len(cases) <= 8
    assert len(cases) == len(GALLERY_CASES)
    verdicts = {c.ground_truth_verdict for c in cases}
    assert verdicts == {"robust", "fragile", "likely_overfit", "regime_dependent"}
    assert any(c.headline for c in cases)

    headline = get_gallery_case("overfit_btc_don_headline")
    assert headline.ground_truth_verdict == "likely_overfit"
    with pytest.raises(KeyError, match="Unknown gallery case"):
        get_gallery_case("does_not_exist")


def test_closed_loop_headline_overfit_and_debate_mode() -> None:
    # Run full headline case + closed-loop Judge OOS re-test
    out = run_gallery_case(
        "overfit_btc_don_headline",
        mode="debate",
        include_closed_loop=True,
        n_mc_sims=1000,
    )
    assert out["critic"]["report"].verdict == "likely_overfit"
    assert out["critic"]["verification"].verification_rate == 1.0
    assert len(out["critic"]["debate"]) == 2
    assert out["evidence_pack"]["metrics"]["is"]["sharpe"] > 0.5
    assert out["evidence_pack"]["metrics"]["oos"]["sharpe"] < 0.0

    iterations = out["closed_loop"]
    assert len(iterations) >= 1
    for it in iterations:
        assert it.judge_report.decision in {"improved", "inconclusive", "overfit_improvement"}
        assert it.judge_verification.verification_rate == 1.0
        assert "oos_sharpe" in it.before_after


def test_closed_loop_handles_invalid_modification_safely() -> None:
    # Fast synthetic slice verifying closed_loop cleanly flags rejected modifications without crashing
    ds = MarketDataLoader().load_dataset("ETHUSDT", "1h", start="2025-03-06T00:00:00Z", end="2025-07-01T23:59:59Z")

    class _UnsafeModClient(MockLLMClient):
        def generate_structured(self, system_prompt, payload, schema_cls, role_hint="critic", max_retries=2):
            obj, stats = super().generate_structured(system_prompt, payload, schema_cls, role_hint, max_retries)
            if schema_cls is CriticReport:
                bad_mod = Modification(
                    type="max_leverage_cap",
                    params={"leverage": 50.0},
                    rationale="Out of bounds leverage test.",
                    targets_weakness=obj.weaknesses[0].title,
                    expected_effect="Should be rejected by guard.",
                )
                obj.modifications = [bad_mod]
            return obj, stats

    cl = run_closed_loop(
        df=ds.merged,
        symbol="ETHUSDT",
        timeframe="1h",
        strategy_name="donchian_breakout",
        params={"entry_window": 36, "exit_window": 18, "allow_short": False},
        cfg=EngineConfig(leverage=1.0, stop_loss_pct=None, take_profit_pct=None),
        combos_tried=4,
        mode="single",
        n_mc_sims=1000,
        client=_UnsafeModClient(),
    )
    assert len(cl["iterations"]) == 1
    it = cl["iterations"][0]
    assert it.judge_report.decision == "inconclusive"
    assert "rejected by whitelist guard" in it.judge_report.reasoning.lower()


def test_evaluation_harness_and_cli_report_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_res = run_critic_evaluation(modes=("single", "debate"), n_mc_sims=1000)
    assert eval_res["case_count"] == len(GALLERY_CASES)
    for m_name in ("single", "debate"):
        m = eval_res["modes"][m_name]
        assert m["total_cases"] == len(GALLERY_CASES)
        assert m["aligned_accuracy"] >= 0.75
        assert m["claim_verification_rate"] == 1.0
        assert m["unverifiable_claims"] == []
        # Verify liquidation, cost-sensitive, regime-dependent, overfit, and robust cases are represented accurately
        by_id = {r["case_id"]: r for r in m["records"]}
        assert by_id["overfit_btc_don_headline"]["predicted_verdict"] == "likely_overfit"
        assert by_id["overfit_eth_ema"]["predicted_verdict"] == "likely_overfit"
        assert by_id["fragile_cost_btc_don"]["predicted_verdict"] == "fragile"
        assert by_id["fragile_cost_btc_funding"]["predicted_verdict"] == "fragile"
        assert by_id["fragile_leverage_btc_10x"]["predicted_verdict"] == "fragile"
        assert by_id["fragile_leverage_btc_10x"]["liquidations"] >= 1
        assert by_id["regime_eth_don_highvol"]["predicted_verdict"] == "fragile"
        assert by_id["regime_eth_don_highvol"]["regime_flagged"] is True
        assert by_id["robust_eth_don_36_18"]["predicted_verdict"] == "robust"

    assert eval_res["modes"]["debate"]["llm_calls"] == 3 * len(GALLERY_CASES)
    assert eval_res["modes"]["single"]["llm_calls"] == len(GALLERY_CASES)
    assert eval_res["modes"]["debate"]["debate_claim_verification_rate"] == 1.0

    md_text = render_evaluation_markdown(eval_res)
    assert "Confusion Matrix" in md_text
    assert "Mock Mode Notice" in md_text
    assert "overfit_btc_don_headline" in md_text

    # Smoke-test CLI argument handling on a 2-case subset written to tmp_path
    out_file = tmp_path / "cli_eval.md"
    import app.evaluation.runner as eval_runner

    monkeypatch.setattr(
        eval_runner,
        "get_gallery_cases",
        lambda: [get_gallery_case("robust_eth_don_36_18"), get_gallery_case("overfit_btc_don_headline")],
    )
    rc = eval_cli_main(["--mode", "single", "--out", str(out_file)])

    assert rc == 0
    assert out_file.exists()
    cli_text = out_file.read_text(encoding="utf-8")
    assert "PGX Quant Intelligence" in cli_text
    assert "robust_eth_don_36_18" in cli_text
