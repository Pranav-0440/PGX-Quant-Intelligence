"""Strict Pydantic v2 schemas for CriticReport, JudgeReport, Debate, and Claim Verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    field: str  # dotted path in the evidence pack, e.g. "robustness.oos.sharpe"
    value: str  # cited value as string


class Weakness(BaseModel):
    title: str
    severity: Literal["low", "medium", "high"]
    explanation: str = Field(max_length=600)
    evidence: list[Evidence] = Field(min_length=1)


class RegimeDiagnosis(BaseModel):
    best_regime: str
    worst_regime: str
    summary: str
    evidence: list[Evidence] = Field(min_length=1)


class Modification(BaseModel):
    type: Literal[
        "param_change",
        "volatility_filter",
        "trend_filter",
        "stop_loss_multiplier",
        "position_size_cap",
        "max_leverage_cap",
    ]
    params: dict[str, float | int | str]
    rationale: str = Field(max_length=500)
    targets_weakness: str
    expected_effect: str


class CriticReport(BaseModel):
    verdict: Literal["robust", "fragile", "likely_overfit", "insufficient_evidence"]
    confidence: Literal["low", "medium", "high"]
    confidence_reason: str
    trust_score_commentary: str
    weaknesses: list[Weakness] = Field(min_length=1, max_length=6)
    regime_diagnosis: RegimeDiagnosis
    risk_concerns: list[str] = Field(max_length=5)
    hypotheses: list[str] = Field(default_factory=list, max_length=3)
    modifications: list[Modification] = Field(max_length=3)


class JudgeReport(BaseModel):
    modification_ref: str
    decision: Literal["improved", "inconclusive", "overfit_improvement"]
    reasoning: str = Field(max_length=700)
    evidence: list[Evidence] = Field(min_length=1)
    before_after: dict[str, dict[str, float]]


class DebateArgument(BaseModel):
    """Structured brief emitted by Prosecutor or Defender in 3-pass debate mode."""

    role: Literal["prosecutor", "defender"]
    thesis: str = Field(max_length=600)
    points: list[str] = Field(min_length=1, max_length=5)
    evidence: list[Evidence] = Field(min_length=1)


class UnverifiableClaim(BaseModel):
    field: str
    cited_value: str
    actual_value: str | None = None
    reason: str


class ClaimVerificationResult(BaseModel):
    total_claims: int
    verified_claims: int
    verification_rate: float
    unverifiable_claims: list[UnverifiableClaim] = Field(default_factory=list)


class LLMCallStats(BaseModel):
    provider: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    schema_failures: int = 0
    retries: int = 0
    is_mock: bool = True


class ClosedLoopIteration(BaseModel):
    modification: Modification
    applied_config: dict[str, Any]
    before_after: dict[str, dict[str, float]]
    after_trust_score: float
    after_evidence_pack: dict[str, Any]
    judge_report: JudgeReport
    judge_verification: ClaimVerificationResult
