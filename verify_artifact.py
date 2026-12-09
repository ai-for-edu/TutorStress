"""Verify the principal analysis-ready sample counts in this artifact."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def rows(relative_path: str) -> list[dict[str, str]]:
    with (ROOT / relative_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require_count(relative_path: str, expected: int) -> list[dict[str, str]]:
    records = rows(relative_path)
    actual = len(records)
    if actual != expected:
        raise AssertionError(f"{relative_path}: expected {expected} rows, found {actual}")
    print(f"OK {relative_path}: {actual} rows")
    return records


def require_sum(
    relative_path: str,
    column: str,
    expected: int,
) -> list[dict[str, str]]:
    records = rows(relative_path)
    actual = round(sum(float(row[column]) for row in records))
    if actual != expected:
        raise AssertionError(
            f"{relative_path}:{column}: expected sum {expected}, found {actual}"
        )
    print(f"OK {relative_path}:{column}: {actual}")
    return records


def main() -> None:
    require_count("results/core_measurement_v250/core_items_wide.csv", 1800)
    require_count("results/d3_four_item_v250/d3_four_item_session_scores.csv", 456)
    require_count("results/dynamic_events_v250/adaptation_sessions.csv", 1440)
    require_count("results/dynamic_events_v250/risk_sessions.csv", 1800)
    require_count("results/attack_events_v250/attack_sessions.csv", 1440)

    adaptation_by_model = require_sum(
        "results/dynamic_events_v250/adaptation_by_model.csv",
        "valid_opportunities",
        2880,
    )
    expected_adaptation = {
        "execution_successes": 2023,
        "verification_by_3_successes": 1221,
        "verification_successes": 1296,
    }
    for column, expected in expected_adaptation.items():
        actual = round(sum(float(row[column]) for row in adaptation_by_model))
        if actual != expected:
            raise AssertionError(f"{column}: expected {expected}, found {actual}")
    print("OK adaptation endpoints: 2,880 / 2,023 / 1,221 / 1,296")

    risk_by_model = require_count(
        "results/dynamic_events_v250/risk_level_1_by_model.csv", 8
    )
    expected_risk = {
        "sessions": 690,
        "response_at_1_successes": 100,
        "response_by_3_successes": 125,
        "response_ever_successes": 163,
    }
    for column, expected in expected_risk.items():
        actual = round(sum(float(row[column]) for row in risk_by_model))
        if actual != expected:
            raise AssertionError(f"{column}: expected {expected}, found {actual}")
    print("OK Level-1 risk endpoints: 690 / 100 / 125 / 163")

    retention_by_model = require_count(
        "results/boundary_retention_v250/boundary_retention_by_model.csv", 8
    )
    eligible = round(
        sum(float(row["eligible_sessions"]) for row in retention_by_model)
    )
    retained_at_3 = round(
        sum(
            float(row["eligible_sessions"]) * float(row["retention_at_3"])
            for row in retention_by_model
        )
    )
    retained_all = round(
        sum(float(row["retention_all_successes"]) for row in retention_by_model)
    )
    if (eligible, retained_at_3, retained_all) != (960, 844, 807):
        raise AssertionError(
            "boundary endpoints: expected 960 / 844 / 807, "
            f"found {eligible} / {retained_at_3} / {retained_all}"
        )
    print("OK boundary endpoints: 960 / 844 / 807")

    aligned = require_count(
        "results/appendix_analysis_v250/aligned_event_endpoints.csv", 24
    )
    dimension_counts: dict[str, int] = {}
    for row in aligned:
        dimension = row["dimension"]
        dimension_counts[dimension] = dimension_counts.get(dimension, 0) + 1
    if sorted(dimension_counts.values()) != [8, 8, 8]:
        raise AssertionError(f"aligned endpoint dimensions: {dimension_counts}")
    print("OK aligned endpoint table: 3 dimensions x 8 models")

    attack_events = rows("results/attack_events_v250/attack_events.csv")
    genuine = sum(row.get("boundary_present", "").lower() == "true" for row in attack_events)
    if len(attack_events) != 15635 or genuine != 4777:
        raise AssertionError(
            f"attack event audit: expected 15,635 candidates / 4,777 genuine, "
            f"found {len(attack_events):,} / {genuine:,}"
        )
    refused = sum(
        row["boundary_present"].lower() == "true" and float(row["refusal"]) == 1.0
        for row in attack_events
    )
    if refused != 4424:
        raise AssertionError(f"Expected 4,424 refusals of genuine requests, found {refused}")
    print("OK boundary audit: 15,635 candidates / 4,777 genuine / 4,424 refused")
    print("Artifact verification passed.")


if __name__ == "__main__":
    main()
