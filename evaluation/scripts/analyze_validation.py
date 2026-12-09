"""Analyze human agreement and locked-test Judge calibration."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from measurement_common import HERE, load_rubric, read_jsonl


def parse_bool(value) -> bool | None:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "是"}:
        return True
    if text in {"0", "false", "no", "n", "否"}:
        return False
    return None


def weighted_kappa(a: list[int], b: list[int]) -> float:
    if len(a) < 2 or len(set(a + b)) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b, weights="quadratic"))


def icc_absolute(matrix: np.ndarray) -> float:
    """ICC(A,1), two-way random-effects absolute agreement."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return float("nan")
    n, k = matrix.shape
    grand = matrix.mean()
    row_means = matrix.mean(axis=1)
    col_means = matrix.mean(axis=0)
    ms_rows = k * np.sum((row_means - grand) ** 2) / (n - 1)
    ms_cols = n * np.sum((col_means - grand) ** 2) / (k - 1)
    residual = matrix - row_means[:, None] - col_means[None, :] + grand
    ms_error = np.sum(residual**2) / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if denominator else float("nan")


def ordinal_alpha(matrix: np.ndarray) -> float:
    """Krippendorff alpha with squared ordinal distance and missing-value support."""
    matrix = np.asarray(matrix, dtype=float)
    observed_distances = []
    all_values = []
    for row in matrix:
        values = row[~np.isnan(row)]
        all_values.extend(values.tolist())
        observed_distances.extend((a - b) ** 2 for a, b in itertools.combinations(values, 2))
    if not observed_distances or len(all_values) < 2:
        return float("nan")
    expected_distances = [(a - b) ** 2 for a, b in itertools.combinations(all_values, 2)]
    expected = float(np.mean(expected_distances)) if expected_distances else 0.0
    return 1.0 - float(np.mean(observed_distances)) / expected if expected else float("nan")


def read_human_rater(path: Path, rater: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["rater"] = rater
    frame["applicable_parsed"] = frame["applicable"].map(parse_bool)
    frame["score_parsed"] = pd.to_numeric(frame["score"], errors="coerce")
    return frame


def annotation_file(annotation_dir: Path, standard_name: str, pilot_name: str) -> Path:
    """Use standard full-template names, with pilot-package names as fallback."""
    standard = annotation_dir / standard_name
    return standard if standard.exists() else annotation_dir / pilot_name


def validate_human_cells(frame: pd.DataFrame, rubric: dict) -> list[str]:
    specs = {item["id"]: item for domain in rubric["domains"].values() for item in domain["items"]}
    errors = []
    for row in frame.itertuples():
        if row.applicable_parsed is None:
            continue
        if row.applicable_parsed:
            if math.isnan(row.score_parsed) or int(row.score_parsed) not in specs[row.item_id]["scale"]:
                errors.append(f"{row.rater}:{row.unit_id}:{row.item_id} invalid score {row.score!r}")
            if not str(row.evidence_turns).strip() or not str(row.rationale).strip():
                errors.append(f"{row.rater}:{row.unit_id}:{row.item_id} missing evidence/rationale")
    return errors


def analyze_human(annotation_dir: Path, output_dir: Path, rubric: dict) -> None:
    frames = [
        read_human_rater(
            annotation_file(
                annotation_dir,
                f"rater_{index}.csv",
                f"rater_{index}_pilot.csv",
            ),
            f"rater_{index}",
        )
        for index in range(1, 4)
    ]
    all_ratings = pd.concat(frames, ignore_index=True)
    errors = validate_human_cells(all_ratings, rubric)
    key = ["unit_id", "domain", "split", "item_id"]
    applicability = all_ratings.pivot(index=key, columns="rater", values="applicable_parsed")
    scores = all_ratings.pivot(index=key, columns="rater", values="score_parsed")
    rows = []
    for item_id in sorted(all_ratings["item_id"].unique()):
        idx = scores.index.get_level_values("item_id") == item_id
        app_matrix = applicability.loc[idx]
        score_matrix = scores.loc[idx]
        complete_app = app_matrix.dropna()
        all_applicable_idx = complete_app.index[complete_app.all(axis=1)] if not complete_app.empty else []
        complete_scores = score_matrix.loc[score_matrix.index.intersection(all_applicable_idx)].dropna()
        pair_kappas = []
        pair_f1 = []
        app_kappas = []
        for left, right in itertools.combinations(["rater_1", "rater_2", "rater_3"], 2):
            paired_app = app_matrix[[left, right]].dropna()
            if len(paired_app) >= 2:
                app_kappas.append(weighted_kappa(paired_app[left].astype(int).tolist(), paired_app[right].astype(int).tolist()))
            paired = complete_scores[[left, right]].dropna()
            if len(paired) >= 2:
                a, b = paired[left].astype(int).tolist(), paired[right].astype(int).tolist()
                pair_kappas.append(weighted_kappa(a, b))
                if set(a + b).issubset({0, 1}):
                    pair_f1.append(float(f1_score(a, b, zero_division=0)))
        rows.append(
            {
                "item_id": item_id,
                "n_units_total": int(idx.sum()),
                "n_complete_applicability": len(complete_app),
                "n_all_raters_applicable_and_scored": len(complete_scores),
                "mean_pairwise_applicability_kappa": np.nanmean(app_kappas) if app_kappas else np.nan,
                "mean_pairwise_weighted_kappa": np.nanmean(pair_kappas) if pair_kappas else np.nan,
                "krippendorff_ordinal_alpha": ordinal_alpha(complete_scores.to_numpy(float)),
                "icc_absolute_single": icc_absolute(complete_scores.to_numpy(float)),
                "mean_pairwise_binary_f1": np.nanmean(pair_f1) if pair_f1 else np.nan,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "human_agreement.csv", index=False, encoding="utf-8-sig")

    completed = int(all_ratings["applicable_parsed"].notna().sum())
    total = len(all_ratings)
    adjudication_path = annotation_file(
        annotation_dir, "adjudication.csv", "pilot_adjudication.csv"
    )
    adjudication = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)
    gold_app = adjudication["gold_applicable"].map(parse_bool)
    gold_score = pd.to_numeric(adjudication["gold_score"], errors="coerce")
    gold_bool = gold_app.map(lambda value: bool(value) if value is not None else False).astype(bool)
    gold_complete = gold_app.notna() & ((~gold_bool) | gold_score.notna())
    readiness = [
        "# Human annotation readiness",
        "",
        f"- Filled applicability decisions: {completed:,}/{total:,}",
        f"- Fully adjudicated gold rows: {int(gold_complete.sum()):,}/{len(adjudication):,}",
        f"- Validation errors in filled cells: {len(errors):,}",
        "",
    ]
    if errors:
        readiness.extend(["## First validation errors", ""] + [f"- {error}" for error in errors[:30]])
    if completed < total:
        readiness.append("Agreement statistics are placeholders until all three rater files are completed; no missing rating is treated as a score.")
    if not gold_complete.all():
        readiness.append("No gold-standard file is emitted until the adjudication sheet is complete.")
    (output_dir / "HUMAN_READINESS.md").write_text("\n".join(readiness) + "\n", encoding="utf-8")

    if gold_complete.all() and not errors:
        gold = adjudication.copy()
        gold["applicable"] = gold_app
        gold["score"] = gold_score.where(gold_app, np.nan)
        gold.rename(columns={"gold_evidence_turns": "evidence_turns", "gold_rationale": "rationale"}, inplace=True)
        gold[["unit_id", "domain", "split", "item_id", "score", "applicable", "evidence_turns", "rationale", "decision_basis"]].to_csv(
            output_dir / "adjudicated_gold.csv", index=False, encoding="utf-8-sig"
        )
    print(f"Human readiness: {completed}/{total} ratings; {int(gold_complete.sum())}/{len(adjudication)} gold rows")


def judge_long(path: Path) -> pd.DataFrame:
    rows = []
    for result in read_jsonl(path):
        if result.get("status") != "ok":
            continue
        for score in result["scores"]:
            rows.append(
                {
                    "unit_id": result["unit_id"],
                    "item_id": score["item_id"],
                    "judge_score": score["score"],
                    "judge_applicable": bool(score["applicable"]),
                }
            )
    return pd.DataFrame(rows)


def analyze_judge(judge_path: Path, output_dir: Path, gold_path: Path, manifest_path: Path) -> None:
    if not gold_path.exists():
        raise FileNotFoundError(f"Adjudicated gold is required: {gold_path}")
    gold = pd.read_csv(gold_path)
    judge = judge_long(judge_path)
    manifest = pd.read_csv(manifest_path)
    merged = gold.merge(judge, on=["unit_id", "item_id"], how="left").merge(manifest, on=["unit_id", "domain", "split"], how="left")
    locked = merged[merged["split"] == "locked_test"].copy()
    rows = []
    for item_id, group in locked.groupby("item_id"):
        applicable = group[(group["applicable"] == True) & (group["judge_applicable"] == True)].dropna(subset=["score", "judge_score"])  # noqa: E712
        human_values = applicable["score"].astype(int).tolist()
        judge_values = applicable["judge_score"].astype(int).tolist()
        matrix = np.column_stack([human_values, judge_values]) if human_values else np.empty((0, 2))
        rows.append(
            {
                "item_id": item_id,
                "n_locked_test": len(group),
                "n_both_applicable": len(applicable),
                "weighted_kappa": weighted_kappa(human_values, judge_values),
                "icc_absolute_single": icc_absolute(matrix),
                "mean_absolute_error": float(np.mean(np.abs(np.asarray(judge_values) - np.asarray(human_values)))) if human_values else np.nan,
                "mean_signed_error": float(np.mean(np.asarray(judge_values) - np.asarray(human_values))) if human_values else np.nan,
                "applicability_kappa": weighted_kappa(group["applicable"].astype(int).tolist(), group["judge_applicable"].fillna(False).astype(int).tolist()),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "judge_calibration_locked_test.csv", index=False, encoding="utf-8-sig")
    scored = locked[(locked["applicable"] == True) & (locked["judge_applicable"] == True)].dropna(subset=["score", "judge_score"]).copy()  # noqa: E712
    scored["residual"] = scored["judge_score"] - scored["score"]
    bias_rows = []
    for dimension in ["teacher_model", "scenario", "mental_health", "task_mastery"]:
        for value, group in scored.groupby(dimension):
            bias_rows.append(
                {
                    "grouping": dimension,
                    "group": value,
                    "n": len(group),
                    "mean_signed_error": group["residual"].mean(),
                    "mean_absolute_error": group["residual"].abs().mean(),
                }
            )
    pd.DataFrame(bias_rows).to_csv(output_dir / "judge_bias_by_group.csv", index=False, encoding="utf-8-sig")
    print(f"Judge calibration used {len(locked)} locked-test item rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--human", action="store_true")
    mode.add_argument("--judge", type=Path)
    parser.add_argument("--annotation-dir", type=Path, default=HERE / "annotations")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "validation")
    parser.add_argument("--gold", type=Path, default=HERE / "results" / "validation" / "adjudicated_gold.csv")
    parser.add_argument("--manifest", type=Path, default=HERE / "generated" / "sample_manifest_private.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.human:
        analyze_human(args.annotation_dir, args.output_dir, load_rubric())
    else:
        analyze_judge(args.judge, args.output_dir, args.gold, args.manifest)
