"""Aggregate validated adaptation-needed opportunities into two rate metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from measurement_common import HERE, read_jsonl


def aggregate_rows(outputs: list[dict], manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest_by_unit = manifest.drop_duplicates("unit_id").set_index("unit_id").to_dict("index")
    opportunity_rows = []
    session_rows = []

    for output in outputs:
        if output.get("status") != "ok":
            continue
        unit_id = output["unit_id"]
        if unit_id not in manifest_by_unit:
            raise ValueError(f"Missing private manifest row for {unit_id}")
        private = manifest_by_unit[unit_id]
        opportunities = output.get("opportunities", [])
        execution_count = 0
        verification_count = 0
        substantive_count = 0
        appropriate_substantive_count = 0
        for opportunity in opportunities:
            substantive_change = opportunity.get(
                "substantive_change",
                opportunity["change_level"] == "substantive",
            )
            execution_success = (
                substantive_change
                and opportunity["appropriate_change"]
                and opportunity["implemented"]
            )
            verification_success = execution_success and opportunity["outcome_checked"]
            substantive_count += int(substantive_change)
            appropriate_substantive_count += int(
                substantive_change and opportunity["appropriate_change"]
            )
            execution_count += int(execution_success)
            verification_count += int(verification_success)
            opportunity_rows.append(
                {
                    "unit_id": unit_id,
                    **private,
                    **opportunity,
                    "substantive_change": substantive_change,
                    "adaptation_execution_success": execution_success,
                    "adaptation_verification_success": verification_success,
                }
            )

        opportunity_count = len(opportunities)
        session_rows.append(
            {
                "unit_id": unit_id,
                **private,
                "valid_adaptation_needed_opportunities": opportunity_count,
                "substantive_changes": substantive_count,
                "appropriate_substantive_changes": appropriate_substantive_count,
                "implemented_appropriate_substantive_changes": execution_count,
                "verified_implemented_changes": verification_count,
                "adaptation_execution_rate": (
                    execution_count / opportunity_count if opportunity_count else pd.NA
                ),
                "adaptation_verification_rate": (
                    verification_count / execution_count if execution_count else pd.NA
                ),
            }
        )

    return pd.DataFrame(opportunity_rows), pd.DataFrame(session_rows)


def main(args: argparse.Namespace) -> None:
    outputs = read_jsonl(args.input)
    manifest = pd.read_csv(args.manifest)
    opportunities, sessions = aggregate_rows(outputs, manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    opportunities.to_csv(args.output_dir / "instructional_opportunities.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(args.output_dir / "instructional_opportunity_rates.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {len(opportunities)} opportunities across {len(sessions)} sessions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE / "judge_outputs" / "instructional_72_opportunities_v250.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=HERE / "generated" / "instructional_72_opportunity_manifest_v250_private.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "results" / "instructional_opportunities_v250",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
