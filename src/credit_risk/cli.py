"""Command-line verification utilities for shipped artefacts and dashboard data."""

from __future__ import annotations

import argparse
from pathlib import Path

from credit_risk.audit import audit_dashboard_contracts
from credit_risk.blend import EXPECTED_SUBMISSION_ROWS, load_weights, validate_submission


def verify_repo(repo_root: Path) -> None:
    """Run all offline integrity checks against shipped repository artefacts."""
    weights = load_weights(repo_root / "v13_weights.json")
    active = {k: v for k, v in weights.items() if v > 0.0}
    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"v13_weights.json sums to {weight_sum:.6f}, expected 1.0.")

    locked = validate_submission(
        repo_root / "ship" / "p27_tri30refit3.csv",
        expected_rows=EXPECTED_SUBMISSION_ROWS,
    )
    baseline = validate_submission(
        repo_root / "baseline" / "submission_v13.csv",
        expected_rows=EXPECTED_SUBMISSION_ROWS,
    )
    audit_dashboard_contracts(
        repo_root / "data.json",
        repo_root / "assets" / "stats.json",
    )

    print(f"Weights verified ({len(weights)} members, {len(active)} active, sum={weight_sum:.6f})")
    print(
        f"Locked submission verified ({locked.path.name}, {locked.row_count} rows, "
        f"range [{locked.min_score:.6f}, {locked.max_score:.6f}])"
    )
    print(f"Baseline replica verified ({baseline.path.name}, {baseline.row_count} rows)")
    print("Dashboard JSON contracts verified (data.json and assets/stats.json)")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="credit-risk",
        description="Verification tools for the Home Credit default risk repository.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_repo = sub.add_parser("verify-repo", help="Verify weights, submissions and dashboard JSON.")
    p_repo.add_argument("--root", type=Path, default=Path("."), help="Repository root directory.")

    p_sub = sub.add_parser("verify-submission", help="Validate a competition submission CSV.")
    p_sub.add_argument("path", type=Path, help="Path to the submission CSV.")
    p_sub.add_argument(
        "--expected-rows",
        type=int,
        default=EXPECTED_SUBMISSION_ROWS,
        help="Expected number of prediction rows.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.command == "verify-repo":
        verify_repo(args.root.resolve())
        return 0
    if args.command == "verify-submission":
        summary = validate_submission(args.path, expected_rows=args.expected_rows)
        print(
            f"Submission OK ({summary.path.name}, {summary.row_count} rows, "
            f"mean={summary.mean_score:.6f})"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
