"""Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio with skew/kurtosis & trial-count adjustment."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from app.data.binance_client import TF_SECONDS

EULER_MASCHERONI = 0.5772156649015329


def compute_deflated_sharpe(
    equity_curve: list[dict[str, Any]],
    timeframe: str = "1h",
    combos_tried: int = 1,
    trade_count: int = 0,
) -> dict[str, Any]:
    """Compute Deflated Sharpe Ratio (DSR) correcting for multiple testing and fat tails.

    Crypto returns exhibit negative skew and high kurtosis, inflating normal-assumption
    Sharpe confidence. DSR evaluates the probability that the true Sharpe exceeds the
    expected maximum random Sharpe across `combos_tried` trials.
    """
    if timeframe not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    ppy = 8760.0 / (TF_SECONDS[timeframe] / 3600.0)
    trials = max(1, int(combos_tried))

    if len(equity_curve) < 10:
        return {
            "score": 0.0,
            "deflated_sharpe": 0.0,
            "annualized_sharpe": 0.0,
            "expected_max_sharpe_ann": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_observations": len(equity_curve),
            "combos_tried": trials,
            "explanation": "Insufficient bar observations to compute Deflated Sharpe Ratio.",
        }

    eq = np.array([float(pt["equity"]) for pt in equity_curve], dtype=float)
    rets = pd.Series(eq).pct_change().replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    t_len = len(rets)
    std_r = float(np.std(rets, ddof=1)) if t_len > 1 else 0.0
    if t_len < 5 or std_r <= 1e-12:
        return {
            "score": 0.0,
            "deflated_sharpe": 0.0,
            "annualized_sharpe": 0.0,
            "expected_max_sharpe_ann": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_observations": t_len,
            "combos_tried": trials,
            "explanation": "Zero return variance; Deflated Sharpe Ratio is 0.",
        }

    sr_bar = float(np.mean(rets)) / std_r
    sr_ann = sr_bar * math.sqrt(ppy)

    z = (rets - np.mean(rets)) / std_r
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))  # total kurtosis (3.0 under Gaussian)

    # Variance of the non-annualized Sharpe estimator under non-Gaussian returns
    var_denom = max(1, t_len - 1)
    sr_var_term = max(1e-10, (1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar**2)) / var_denom)
    sr_std_err = math.sqrt(sr_var_term)

    if trials > 1:
        # False-discovery threshold SR_0 under multiple testing
        p1 = 1.0 - 1.0 / float(trials)
        p2 = 1.0 - 1.0 / (float(trials) * math.e)
        # Bailey & Lopez de Prado threshold using cross-trial std sqrt(1/(T-1)) scaled by bar Sharpe variance
        trial_scale = math.sqrt(1.0 / var_denom)
        sr0_bar = trial_scale * (
            (1.0 - EULER_MASCHERONI) * float(norm.ppf(p1))
            + EULER_MASCHERONI * float(norm.ppf(p2))
        )
    else:
        sr0_bar = 0.0

    z_stat = (sr_bar - sr0_bar) / sr_std_err
    dsr = float(norm.cdf(z_stat))
    sr0_ann = sr0_bar * math.sqrt(ppy)

    # Score (0-100): DSR probability discounted if sample trade count < 30
    sample_mult = min(1.0, trade_count / 30.0) if trade_count > 0 else 0.0
    score = float(np.clip(dsr * 100.0 * sample_mult, 0.0, 100.0))

    explanation = (
        f"Deflated Sharpe probability is {dsr:.2f} (annualized Sharpe {sr_ann:.2f} vs "
        f"multiple-testing hurdle {sr0_ann:.2f} across {trials} trials; skew {skew:.2f}, kurtosis {kurt:.2f})."
    )
    return {
        "score": score,
        "deflated_sharpe": dsr,
        "annualized_sharpe": float(sr_ann),
        "expected_max_sharpe_ann": float(sr0_ann),
        "skewness": skew,
        "kurtosis": kurt,
        "n_observations": int(t_len),
        "combos_tried": trials,
        "explanation": explanation,
    }
