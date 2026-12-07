"""Programmatic claim verification and modification whitelist enforcement."""

from __future__ import annotations

import re
from typing import Any

from app.critic.schemas import (
    ClaimVerificationResult,
    CriticReport,
    Evidence,
    JudgeReport,
    Modification,
    UnverifiableClaim,
)
from app.strategies.builtins import STRATEGY_REGISTRY, create_strategy

WHITELISTED_MOD_PARAMS: dict[str, dict[str, tuple[float, float, type]]] = {
    "volatility_filter": {
        "max_atr_pct": (0.002, 0.50, float),
        "min_atr_pct": (0.0, 0.20, float),
        "adx_min": (0.0, 60.0, float),
    },
    "trend_filter": {
        "trend_filter_ema": (0, 400, int),
        "adx_min": (0.0, 60.0, float),
    },
    "stop_loss_multiplier": {
        "stop_loss_pct": (0.005, 0.25, float),
        "stop_loss_atr_mult": (0.5, 6.0, float),
    },
    "position_size_cap": {
        "position_fraction": (0.1, 1.0, float),
        "risk_per_trade": (0.002, 0.05, float),
    },
    "max_leverage_cap": {
        "leverage": (1.0, 10.0, float),
    },
}


def resolve_evidence_path(evidence_pack: dict[str, Any], field_path: str) -> tuple[bool, Any]:
    """Traverse a dotted path (supporting dicts and numeric list indices) inside evidence_pack."""
    cur: Any = evidence_pack
    parts = [p for p in field_path.strip().split(".") if p]
    if not parts:
        return False, None

    for part in parts:
        if isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
            else:
                return False, None
        elif isinstance(cur, list):
            try:
                idx = int(part)
                cur = cur[idx]
            except (ValueError, IndexError):
                return False, None
        else:
            return False, None
    return True, cur


def _parse_numeric(raw: str) -> tuple[bool, float]:
    """Parse numeric strings such as '0.31', '-41.0%', or '240'."""
    s = str(raw).strip()
    is_pct = s.endswith("%")
    cleaned = re.sub(r"[%$,\s]", "", s)
    try:
        val = float(cleaned)
        if is_pct:
            return True, val / 100.0
        return True, val
    except ValueError:
        return False, 0.0


def verify_evidence_claims(
    evidence_items: list[Evidence],
    evidence_pack: dict[str, Any],
    rel_tol: float = 0.02,
) -> ClaimVerificationResult:
    """Programmatically check that every cited Evidence item exists and matches the evidence pack."""
    total = len(evidence_items)
    if total == 0:
        return ClaimVerificationResult(
            total_claims=0,
            verified_claims=0,
            verification_rate=0.0,
            unverifiable_claims=[],
        )

    verified = 0
    misses: list[UnverifiableClaim] = []

    for item in evidence_items:
        found, actual = resolve_evidence_path(evidence_pack, item.field)
        if not found:
            misses.append(
                UnverifiableClaim(
                    field=item.field,
                    cited_value=item.value,
                    actual_value=None,
                    reason="Field path missing from evidence pack",
                )
            )
            continue

        if isinstance(actual, bool):
            ok = item.value.strip().lower() in {str(actual).lower(), "1" if actual else "0"}
            if ok:
                verified += 1
            else:
                misses.append(
                    UnverifiableClaim(
                        field=item.field,
                        cited_value=item.value,
                        actual_value=str(actual),
                        reason="Boolean mismatch",
                    )
                )
        elif isinstance(actual, (int, float)):
            ok_num, cited_f = _parse_numeric(item.value)
            if not ok_num:
                misses.append(
                    UnverifiableClaim(
                        field=item.field,
                        cited_value=item.value,
                        actual_value=str(actual),
                        reason="Non-numeric citation for numeric evidence field",
                    )
                )
                continue
            actual_f = float(actual)
            # Check raw numeric match OR percent-scaled match if cited without %
            tol = max(1e-4, rel_tol * max(1.0, abs(actual_f)))
            if abs(cited_f - actual_f) <= tol:
                verified += 1
            else:
                misses.append(
                    UnverifiableClaim(
                        field=item.field,
                        cited_value=item.value,
                        actual_value=f"{actual_f:.6g}",
                        reason=f"Numeric mismatch: cited {cited_f}, actual {actual_f}",
                    )
                )
        else:
            if str(actual).strip().lower() == item.value.strip().lower():
                verified += 1
            else:
                misses.append(
                    UnverifiableClaim(
                        field=item.field,
                        cited_value=item.value,
                        actual_value=str(actual),
                        reason="String mismatch",
                    )
                )

    return ClaimVerificationResult(
        total_claims=total,
        verified_claims=verified,
        verification_rate=float(verified / total),
        unverifiable_claims=misses,
    )


def verify_critic_report_claims(
    report: CriticReport,
    evidence_pack: dict[str, Any],
) -> ClaimVerificationResult:
    """Collect and verify all Evidence citations across weaknesses and regime_diagnosis."""
    items: list[Evidence] = []
    for w in report.weaknesses:
        items.extend(w.evidence)
    items.extend(report.regime_diagnosis.evidence)
    return verify_evidence_claims(items, evidence_pack)


def verify_judge_report_claims(
    report: JudgeReport,
    combined_before_after_pack: dict[str, Any],
) -> ClaimVerificationResult:
    """Verify all Evidence citations inside a JudgeReport."""
    return verify_evidence_claims(report.evidence, combined_before_after_pack)


def validate_modification_whitelist(
    mod: Modification,
    strategy_name: str,
    current_params: dict[str, Any],
) -> None:
    """Reject any modification attempting disallowed parameters or unsafe bounds."""
    if not mod.params:
        raise ValueError(f"Modification '{mod.type}' has empty params")

    if mod.type == "param_change":
        schema = STRATEGY_REGISTRY[strategy_name].param_schema()
        for k in mod.params:
            if k not in schema:
                raise ValueError(
                    f"Disallowed param_change key '{k}' for strategy '{strategy_name}'"
                )
        merged = {**current_params, **mod.params}
        create_strategy(strategy_name, params=merged)
        return

    allowed = WHITELISTED_MOD_PARAMS.get(mod.type)
    if allowed is None:
        raise ValueError(f"Unsupported modification type '{mod.type}'")

    for k, raw_val in mod.params.items():
        if k not in allowed:
            raise ValueError(f"Parameter '{k}' is not whitelisted for '{mod.type}'")
        lo, hi, typ = allowed[k]
        cast_v = typ(raw_val)
        if not (lo <= cast_v <= hi):
            raise ValueError(
                f"Parameter '{k}={cast_v}' out of whitelisted bounds [{lo}, {hi}]"
            )
