"""Critic Evaluation Harness measuring verdict accuracy, claim verification, schema retries, and mode comparison."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field

from app.analysis.trust_score import run_robustness_analysis
from app.critic.closed_loop import run_critic_pass
from app.critic.schemas import CriticReport
from app.critic.verifier import verify_evidence_claims
from app.data.loader import MarketDataLoader
from app.gallery.registry import get_gallery_case, get_gallery_cases
from app.gallery.runner import build_engine_config
from app.strategies.base import StrategyFilters

GROUND_TRUTH_LABELS = ("robust", "fragile", "likely_overfit", "regime_dependent")
PREDICTED_LABELS = ("robust", "fragile", "likely_overfit", "insufficient_evidence")


class CaseEvalRecord(BaseModel):
    case_id: str
    title: str
    archetype: str
    symbol: str
    strategy_name: str
    ground_truth: str
    predicted_verdict: str
    aligned_match: bool
    raw_match: bool
    regime_flagged: bool
    miss_reason: str | None = None
    trust_score: float
    full_sharpe: float
    is_sharpe: float
    oos_sharpe: float
    oos_trades: int
    cost_2x_sharpe: float
    liquidations: int
    total_claims: int
    verified_claims: int
    claim_verification_rate: float
    debate_claims_total: int = 0
    debate_claims_verified: int = 0
    unverifiable_claims: list[dict[str, Any]] = Field(default_factory=list)
    llm_calls: int
    attempts: int
    schema_failures: int
    retries: int
    llm_latency_ms: float
    analysis_latency_ms: float
    input_tokens: int
    output_tokens: int
    est_prompt_tokens: int


class ModeEvaluationSummary(BaseModel):
    mode: Literal["single", "debate"]
    provider: str
    model: str
    is_mock: bool
    total_cases: int
    aligned_correct: int
    aligned_accuracy: float
    raw_correct: int
    raw_accuracy: float
    confusion_matrix: dict[str, dict[str, int]]
    total_claims: int
    verified_claims: int
    claim_verification_rate: float
    debate_claims_total: int
    debate_claims_verified: int
    debate_claim_verification_rate: float
    unverifiable_claims: list[dict[str, Any]]
    llm_calls: int
    attempts: int
    schema_failures: int
    retries: int
    schema_failure_rate: float
    retry_rate: float
    total_llm_latency_ms: float
    avg_llm_latency_ms: float
    total_analysis_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    est_total_prompt_tokens: int
    records: list[CaseEvalRecord]


def _check_verdict_alignment(
    ground_truth: str,
    report: CriticReport,
) -> tuple[bool, bool, bool, str | None]:
    """Check both strict raw verdict equality and schema-aligned taxonomy accuracy.

    Note: `CriticReport.verdict` permits {"robust", "fragile", "likely_overfit",
    "insufficient_evidence"}, whereas the Failure Gallery includes `"regime_dependent"`.
    In aligned evaluation, `regime_dependent` aligns with `verdict == "fragile"` when
    the Critic explicitly cites regime concentration in `weaknesses`.
    """
    pred = report.verdict
    raw_match = pred == ground_truth
    regime_flagged = any("regime" in w.title.lower() or "regime" in w.explanation.lower() for w in report.weaknesses)

    if ground_truth == "regime_dependent":
        aligned = (pred == "fragile") and regime_flagged
        if aligned:
            return True, raw_match, regime_flagged, None
        reason = f"Expected fragile + regime-concentration weakness, got verdict='{pred}' (regime_flagged={regime_flagged})."
        return False, raw_match, regime_flagged, reason

    aligned = pred == ground_truth
    if aligned:
        return True, raw_match, regime_flagged, None
    return (
        False,
        raw_match,
        regime_flagged,
        f"Expected verdict='{ground_truth}', got '{pred}' ({report.confidence_reason}).",
    )


def evaluate_mode(
    mode: Literal["single", "debate"],
    prepared_cases: list[dict[str, Any]],
    client=None,
) -> ModeEvaluationSummary:
    """Evaluate a Critic mode ('single' or 'debate') across prepared Failure Gallery cases."""
    records: list[CaseEvalRecord] = []
    cm: dict[str, dict[str, int]] = {
        gt: {pred: 0 for pred in PREDICTED_LABELS} for gt in GROUND_TRUTH_LABELS
    }
    all_unverifiable: list[dict[str, Any]] = []

    provider = "mock"
    model = "unknown"
    is_mock = True

    for item in prepared_cases:
        case = item["case"]
        rob = item["robustness"]
        ev_pack = rob["evidence_pack"]
        analysis_ms = float(item["analysis_latency_ms"])

        t0 = time.perf_counter()
        crit = run_critic_pass(ev_pack, mode=mode, client=client)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        report: CriticReport = crit["report"]
        ver = crit["verification"]
        stats_list = crit["stats"]
        debate_args = crit["debate"]

        if stats_list:
            provider = stats_list[-1].provider
            model = stats_list[-1].model
            is_mock = bool(all(s.is_mock for s in stats_list))

        aligned, raw_match, regime_flagged, miss_reason = _check_verdict_alignment(
            case.ground_truth_verdict, report
        )
        if case.ground_truth_verdict in cm and report.verdict in cm[case.ground_truth_verdict]:
            cm[case.ground_truth_verdict][report.verdict] += 1

        debate_ev_items = []
        for arg in debate_args:
            debate_ev_items.extend(arg.evidence)
        debate_ver = verify_evidence_claims(debate_ev_items, ev_pack) if debate_ev_items else None

        case_misses = [
            {"case_id": case.case_id, **u.model_dump()} for u in ver.unverifiable_claims
        ]
        if debate_ver is not None:
            case_misses.extend(
                {"case_id": f"{case.case_id}[debate]", **u.model_dump()}
                for u in debate_ver.unverifiable_claims
            )
        all_unverifiable.extend(case_misses)

        ev_chars = len(json.dumps(ev_pack, default=str))
        # Single mode sends 1 Critic prompt; Debate sends Prosecutor + Defender + Synthesis Critic (~3.2x chars)
        est_tokens = int((ev_chars / 4.0) * (3.2 if mode == "debate" else 1.0))

        llm_calls = len(stats_list)
        attempts = sum(s.attempts for s in stats_list)
        schema_failures = sum(s.schema_failures for s in stats_list)
        retries = sum(s.retries for s in stats_list)
        llm_latency = sum(s.latency_ms for s in stats_list) or wall_ms
        in_tok = sum(s.input_tokens for s in stats_list)
        out_tok = sum(s.output_tokens for s in stats_list)

        records.append(
            CaseEvalRecord(
                case_id=case.case_id,
                title=case.title,
                archetype=case.archetype,
                symbol=case.symbol,
                strategy_name=case.strategy_name,
                ground_truth=case.ground_truth_verdict,
                predicted_verdict=report.verdict,
                aligned_match=aligned,
                raw_match=raw_match,
                regime_flagged=regime_flagged,
                miss_reason=miss_reason,
                trust_score=float(rob["trust_score"]),
                full_sharpe=float(ev_pack["metrics"]["full"]["sharpe"]),
                is_sharpe=float(ev_pack["metrics"]["is"]["sharpe"]),
                oos_sharpe=float(ev_pack["metrics"]["oos"]["sharpe"]),
                oos_trades=int(ev_pack["metrics"]["oos"]["trades"]),
                cost_2x_sharpe=float(ev_pack["robustness"]["cost_stress_2x"]["sharpe"]),
                liquidations=int(ev_pack["trade_summary"]["liquidation_count"]),
                total_claims=ver.total_claims,
                verified_claims=ver.verified_claims,
                claim_verification_rate=ver.verification_rate,
                debate_claims_total=debate_ver.total_claims if debate_ver else 0,
                debate_claims_verified=debate_ver.verified_claims if debate_ver else 0,
                unverifiable_claims=case_misses,
                llm_calls=llm_calls,
                attempts=attempts,
                schema_failures=schema_failures,
                retries=retries,
                llm_latency_ms=llm_latency,
                analysis_latency_ms=analysis_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                est_prompt_tokens=est_tokens,
            )
        )

    n = len(records)
    aligned_correct = sum(1 for r in records if r.aligned_match)
    raw_correct = sum(1 for r in records if r.raw_match)
    tot_claims = sum(r.total_claims for r in records)
    ver_claims = sum(r.verified_claims for r in records)
    deb_tot = sum(r.debate_claims_total for r in records)
    deb_ver = sum(r.debate_claims_verified for r in records)
    tot_calls = sum(r.llm_calls for r in records)
    tot_attempts = sum(r.attempts for r in records)
    tot_sf = sum(r.schema_failures for r in records)
    tot_retries = sum(r.retries for r in records)
    tot_llm_ms = sum(r.llm_latency_ms for r in records)
    tot_ana_ms = sum(r.analysis_latency_ms for r in records)

    return ModeEvaluationSummary(
        mode=mode,
        provider=provider,
        model=model,
        is_mock=is_mock,
        total_cases=n,
        aligned_correct=aligned_correct,
        aligned_accuracy=(aligned_correct / n) if n else 0.0,
        raw_correct=raw_correct,
        raw_accuracy=(raw_correct / n) if n else 0.0,
        confusion_matrix=cm,
        total_claims=tot_claims,
        verified_claims=ver_claims,
        claim_verification_rate=(ver_claims / tot_claims) if tot_claims else 0.0,
        debate_claims_total=deb_tot,
        debate_claims_verified=deb_ver,
        debate_claim_verification_rate=(deb_ver / deb_tot) if deb_tot else 0.0,
        unverifiable_claims=all_unverifiable,
        llm_calls=tot_calls,
        attempts=tot_attempts,
        schema_failures=tot_sf,
        retries=tot_retries,
        schema_failure_rate=(tot_sf / tot_attempts) if tot_attempts else 0.0,
        retry_rate=(tot_retries / tot_calls) if tot_calls else 0.0,
        total_llm_latency_ms=tot_llm_ms,
        avg_llm_latency_ms=(tot_llm_ms / n) if n else 0.0,
        total_analysis_latency_ms=tot_ana_ms,
        total_input_tokens=sum(r.input_tokens for r in records),
        total_output_tokens=sum(r.output_tokens for r in records),
        est_total_prompt_tokens=sum(r.est_prompt_tokens for r in records),
        records=records,
    )


def run_critic_evaluation(
    modes: Iterable[Literal["single", "debate"]] = ("single", "debate"),
    case_ids: list[str] | None = None,
    n_mc_sims: int = 1000,
    loader: MarketDataLoader | None = None,
    client=None,
) -> dict[str, Any]:
    """Run quantitative robustness once per gallery case, then benchmark all requested Critic modes."""
    ds_loader = loader or MarketDataLoader()
    cases = [get_gallery_case(cid) for cid in case_ids] if case_ids else get_gallery_cases()

    prepared: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        loaded = ds_loader.load_dataset(
            symbol=case.symbol,
            timeframe=case.timeframe,
            start=f"{case.start_date}T00:00:00Z",
            end=f"{case.end_date}T23:59:59Z",
        )
        rob = run_robustness_analysis(
            df=loaded.merged,
            symbol=case.symbol,
            timeframe=case.timeframe,
            strategy_name=case.strategy_name,
            params=case.params,
            cfg=build_engine_config(case),
            combos_tried=case.combos_tried,
            n_mc_sims=n_mc_sims,
            loader=ds_loader,
            filters=StrategyFilters(**case.filters),
            include_heatmap=False,
        )
        ana_ms = (time.perf_counter() - t0) * 1000.0
        prepared.append({"case": case, "robustness": rob, "analysis_latency_ms": ana_ms})

    summaries: dict[str, ModeEvaluationSummary] = {}
    for m in modes:
        summaries[m] = evaluate_mode(m, prepared, client=client)

    disagreements: list[dict[str, Any]] = []
    if "single" in summaries and "debate" in summaries:
        s_map = {r.case_id: r for r in summaries["single"].records}
        d_map = {r.case_id: r for r in summaries["debate"].records}
        for cid, sr in s_map.items():
            dr = d_map[cid]
            if sr.predicted_verdict != dr.predicted_verdict:
                disagreements.append(
                    {
                        "case_id": cid,
                        "ground_truth": sr.ground_truth,
                        "single_verdict": sr.predicted_verdict,
                        "debate_verdict": dr.predicted_verdict,
                    }
                )

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "case_count": len(cases),
        "n_mc_sims": n_mc_sims,
        "modes": {k: v.model_dump() for k, v in summaries.items()},
        "disagreements": disagreements,
    }


def _format_confusion_matrix(cm: dict[str, dict[str, int]]) -> list[str]:
    lines = [
        "| Ground Truth \\ Predicted | `robust` | `fragile` | `likely_overfit` | `insufficient_evidence` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for gt in GROUND_TRUTH_LABELS:
        row = cm.get(gt, {})
        lines.append(
            f"| `{gt}` | {row.get('robust', 0)} | {row.get('fragile', 0)} "
            f"| {row.get('likely_overfit', 0)} | {row.get('insufficient_evidence', 0)} |"
        )
    return lines


def render_evaluation_markdown(eval_result: dict[str, Any]) -> str:
    """Render reproducible Markdown report from Critic Evaluation Harness results."""
    modes_dict: dict[str, Any] = eval_result["modes"]
    any_mock = any(m["is_mock"] for m in modes_dict.values())
    mock_banner = (
        "> **Offline Mock Mode Notice (`MOCK_LLM=1`)**: Evaluated using `MockLLMClient` "
        "(`mock-deterministic-critic-v2`), which derives all verdicts, weaknesses, and citations "
        "deterministically from quantitative evidence packs without billing live LLM tokens. "
        "Billed API tokens report `0`; estimated prompt context budgets are reported separately for "
        "1x (`single`) vs ~3.2x (`debate`) comparison. Swap `ANTHROPIC_API_KEY` + `MOCK_LLM=0` to benchmark live Claude runs."
        if any_mock
        else "> **Live LLM Evaluation**: Executed against configured live LLM provider."
    )

    lines: list[str] = [
        "# PGX Quant Intelligence — Critic Evaluation Report",
        "",
        f"Generated: `{eval_result['generated_at_utc']}` | Failure Gallery Cases: `{eval_result['case_count']}` | Monte Carlo Sims/Case: `{eval_result['n_mc_sims']}`",
        "",
        mock_banner,
        "",
        "## 1. Mode Comparison Summary (`single` vs. `debate`)",
        "",
        "| Mode | Provider / Model | Aligned Verdict Accuracy | Raw Verdict Match | Critic Claims Verified | Debate Claims Verified | Schema Failures / Retries | LLM Calls | Avg LLM Latency (ms) | Billed Tokens (In/Out) | Est. Prompt Context Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]

    for m_name, m in modes_dict.items():
        deb_str = (
            f"{m['debate_claims_verified']}/{m['debate_claims_total']} ({m['debate_claim_verification_rate']*100:.1f}%)"
            if m["debate_claims_total"] > 0
            else "n/a"
        )
        tok_str = (
            f"0 / 0 (`mock`)"
            if m["is_mock"]
            else f"{m['total_input_tokens']} / {m['total_output_tokens']}"
        )
        lines.append(
            f"| `{m_name}` | `{m['provider']}` / `{m['model']}` "
            f"| {m['aligned_correct']}/{m['total_cases']} ({m['aligned_accuracy']*100:.1f}%) "
            f"| {m['raw_correct']}/{m['total_cases']} ({m['raw_accuracy']*100:.1f}%) "
            f"| {m['verified_claims']}/{m['total_claims']} ({m['claim_verification_rate']*100:.1f}%) "
            f"| {deb_str} "
            f"| {m['schema_failures']} / {m['retries']} ({m['retry_rate']*100:.1f}%) "
            f"| {m['llm_calls']} "
            f"| {m['avg_llm_latency_ms']:.2f} "
            f"| {tok_str} "
            f"| ~{m['est_total_prompt_tokens']} |"
        )

    lines.extend(
        [
            "",
            "*Taxonomy alignment note*: `CriticReport.verdict` restricts predictions to "
            "`{robust, fragile, likely_overfit, insufficient_evidence}`. In aligned evaluation, the Failure Gallery "
            "`regime_dependent` class is counted correct only when `verdict == \"fragile\"` **and** at least one cited "
            "weakness explicitly identifies regime PnL concentration. Strict unmapped matches are shown in **Raw Verdict Match** and the confusion matrices below.",
            "",
        ]
    )

    for m_name, m in modes_dict.items():
        lines.extend(
            [
                f"## 2. Detailed Results — `{m_name}` Mode",
                "",
                "### Confusion Matrix",
                "",
                *_format_confusion_matrix(m["confusion_matrix"]),
                "",
                "### Per-Case Quantitative & Critic Breakdown",
                "",
                "| Case ID | Asset | Strategy | Trust Score | Full / IS / OOS Sharpe | OOS Trades | 2x Cost Sharpe | Liqs | Ground Truth | Predicted | Aligned Match | Claims Verified |",
                "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | :---: | ---: |",
            ]
        )

        for r in m["records"]:
            badge = "PASS" if r["aligned_match"] else "MISS"
            lines.append(
                f"| `{r['case_id']}` | {r['symbol']} | `{r['strategy_name']}` "
                f"| {r['trust_score']:.1f} "
                f"| {r['full_sharpe']:.2f} / {r['is_sharpe']:.2f} / {r['oos_sharpe']:.2f} "
                f"| {r['oos_trades']} | {r['cost_2x_sharpe']:.2f} | {r['liquidations']} "
                f"| `{r['ground_truth']}` | `{r['predicted_verdict']}` | {badge} "
                f"| {r['verified_claims']}/{r['total_claims']} |"
            )

        misses = [r for r in m["records"] if not r["aligned_match"]]
        lines.extend(["", "### Misses & Unverifiable Claims", ""])
        if misses:
            for r in misses:
                lines.append(
                    f"- **`{r['case_id']}`** (ground truth `{r['ground_truth']}`, predicted `{r['predicted_verdict']}`, "
                    f"Trust Score `{r['trust_score']:.1f}`, OOS trades `{r['oos_trades']}`): {r['miss_reason']}"
                )
        else:
            lines.append("- None (0 aligned verdict misses).")

        if m["unverifiable_claims"]:
            lines.append("- Unverifiable claims detected:")
            for u in m["unverifiable_claims"]:
                lines.append(
                    f"  - `{u['case_id']}` field `{u['field']}` cited `{u['cited_value']}` "
                    f"(actual `{u['actual_value']}`): {u['reason']}"
                )
        else:
            lines.append("- Unverifiable / hallucinated evidence claims: **0**.")
        lines.append("")

    lines.extend(["## 3. Single vs. Debate Disagreements", ""])
    disagreements = eval_result.get("disagreements", [])
    if disagreements:
        for d in disagreements:
            lines.append(
                f"- `{d['case_id']}` (ground truth `{d['ground_truth']}`): "
                f"`single={d['single_verdict']}` vs `debate={d['debate_verdict']}`."
            )
    else:
        lines.append("- No verdict disagreements between `single` and `debate` modes on the current Failure Gallery set.")

    lines.extend(
        [
            "",
            "## 4. Reproducibility",
            "",
            "```bash",
            "cd backend",
            "MOCK_LLM=1 python -m app.evaluation.run --mode both --out docs/critic_evaluation.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def resolve_output_path(out: str | Path) -> Path:
    """Resolve CLI output path, anchoring bare `docs/...` calls from `backend/` at repo root."""
    p = Path(out)
    if p.is_absolute():
        return p
    cwd = Path.cwd()
    norm = str(out).replace("\\", "/")
    if cwd.name == "backend" and norm.startswith("docs/") and (cwd.parent / "docs").is_dir():
        return (cwd.parent / p).resolve()
    return (cwd / p).resolve()


def write_evaluation_report(
    out_path: str | Path = "docs/critic_evaluation.md",
    modes: Iterable[Literal["single", "debate"]] = ("single", "debate"),
    case_ids: list[str] | None = None,
    n_mc_sims: int = 1000,
    loader: MarketDataLoader | None = None,
    client=None,
) -> tuple[dict[str, Any], Path]:
    """Run Critic evaluation and write Markdown output file to disk."""
    result = run_critic_evaluation(
        modes=modes,
        case_ids=case_ids,
        n_mc_sims=n_mc_sims,
        loader=loader,
        client=client,
    )
    resolved = resolve_output_path(out_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(render_evaluation_markdown(result), encoding="utf-8")
    return result, resolved
