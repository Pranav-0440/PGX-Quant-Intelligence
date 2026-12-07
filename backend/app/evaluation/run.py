"""CLI entrypoint for Critic Evaluation Harness: python -m app.evaluation.run."""

from __future__ import annotations

import argparse
from typing import Literal

from app.evaluation.runner import write_evaluation_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate AI Critic verdict accuracy, claim verification, and single vs debate modes."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "debate", "both"),
        default="both",
        help="Evaluation mode to run (default: both).",
    )
    parser.add_argument(
        "--out",
        default="docs/critic_evaluation.md",
        help="Markdown report output path (default: docs/critic_evaluation.md).",
    )
    parser.add_argument(
        "--mc-sims",
        type=int,
        default=1000,
        help="Monte Carlo bootstrap simulations per gallery case (must be >= 1000).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    modes: tuple[Literal["single", "debate"], ...]
    if args.mode == "both":
        modes = ("single", "debate")
    elif args.mode == "single":
        modes = ("single",)
    else:
        modes = ("debate",)

    result, written_path = write_evaluation_report(
        out_path=args.out,
        modes=modes,
        n_mc_sims=args.mc_sims,
    )
    for m_name, m in result["modes"].items():
        print(
            f"[{m_name}] aligned_acc={m['aligned_correct']}/{m['total_cases']} ({m['aligned_accuracy']*100:.1f}%), "
            f"claims_verified={m['verified_claims']}/{m['total_claims']} ({m['claim_verification_rate']*100:.1f}%), "
            f"schema_retries={m['retries']}"
        )
    print(f"Wrote Critic Evaluation Report -> {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
