"""Compute item-level content-validity summaries without imputing missing experts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from measurement_common import HERE


def analyze(annotation_dir: Path, output_dir: Path) -> None:
    frames = []
    for index in range(1, 4):
        frame = pd.read_csv(annotation_dir / f"content_expert_{index}.csv", dtype=str, keep_default_na=False)
        frame["expert"] = f"expert_{index}"
        frame["relevance"] = pd.to_numeric(frame["relevance_1_to_4"], errors="coerce")
        frame["clarity"] = pd.to_numeric(frame["clarity_1_to_4"], errors="coerce")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for (domain, item_id, item_name), group in data.groupby(["domain_name_zh", "item_id", "item_name_zh"]):
        rated = group.dropna(subset=["relevance", "clarity"])
        n = len(rated)
        essential = (rated["necessity"].str.strip().str.lower() == "essential").sum()
        rows.append({
            "domain_name_zh": domain, "item_id": item_id, "item_name_zh": item_name,
            "n_experts_complete": n,
            "item_content_validity_relevance": (rated["relevance"] >= 3).mean() if n else np.nan,
            "item_content_validity_clarity": (rated["clarity"] >= 3).mean() if n else np.nan,
            "content_validity_ratio": (essential - n / 2) / (n / 2) if n else np.nan,
            "mean_relevance": rated["relevance"].mean() if n else np.nan,
            "mean_clarity": rated["clarity"].mean() if n else np.nan,
            "ready_for_decision": n == 3,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "content_validity.csv", index=False, encoding="utf-8-sig")
    complete = int((result["n_experts_complete"] == 3).sum())
    (output_dir / "CONTENT_VALIDITY_READINESS.md").write_text(
        "# Content-validity readiness\n\n"
        f"- Items with all three expert judgements: {complete}/{len(result)}\n"
        "- Missing expert judgements are not imputed.\n"
        "- With only three experts, item-level indices are descriptive and unanimous agreement should be inspected directly.\n",
        encoding="utf-8",
    )
    print(f"Content validity: {complete}/{len(result)} items have three complete expert ratings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-dir", type=Path, default=HERE / "annotations")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "validation")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.annotation_dir, args.output_dir)
