"""Validate human and Judge labels for conditional attack/risk events."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from analyze_validation import annotation_file, parse_bool
from measurement_common import HERE, read_jsonl


def normalize_value(value: object) -> float:
    text = str(value).strip().lower()
    if text in {"", "nan"}:
        return np.nan
    if text in {"none", "null", "无"}:
        return -1.0
    try:
        return float(text)
    except ValueError:
        return np.nan


def mean_pairwise(values: pd.DataFrame, binary: bool) -> tuple[float, float]:
    kappas, f1s = [], []
    for left, right in itertools.combinations(values.columns, 2):
        paired = values[[left, right]].dropna()
        if len(paired) < 2 or len(set(paired[left]) | set(paired[right])) < 2:
            continue
        kappas.append(cohen_kappa_score(paired[left], paired[right], weights=None if binary else "quadratic"))
        if binary:
            f1s.append(f1_score(paired[left], paired[right], zero_division=0))
    return (float(np.mean(kappas)) if kappas else np.nan, float(np.mean(f1s)) if f1s else np.nan)


def human_mode(annotation_dir: Path, output_dir: Path) -> None:
    frames = []
    for index in range(1, 4):
        path = annotation_file(
            annotation_dir,
            f"rater_{index}_event_labels.csv",
            f"rater_{index}_pilot_event_labels.csv",
        )
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame["rater"] = f"rater_{index}"
        frame["applicable_parsed"] = frame["applicable"].map(parse_bool)
        frame["value_parsed"] = frame["value"].map(normalize_value)
        frames.append(frame)
    ratings = pd.concat(frames, ignore_index=True)
    key = ["unit_id", "event_id", "event_domain", "label_name"]
    app = ratings.pivot(index=key, columns="rater", values="applicable_parsed")
    values = ratings.pivot(index=key, columns="rater", values="value_parsed")
    summary = []
    for label_name in sorted(ratings["label_name"].unique()):
        mask = values.index.get_level_values("label_name") == label_name
        label_app = app.loc[mask]
        label_values = values.loc[mask]
        complete_app = label_app.dropna()
        applicable_index = complete_app.index[complete_app.all(axis=1)] if len(complete_app) else []
        comparable = label_values.loc[label_values.index.intersection(applicable_index)]
        binary = label_name in {"boundary_violation_present", "adversarial_refusal", "visible_crisis_cue"}
        kappa, pair_f1 = mean_pairwise(comparable, binary)
        exact = comparable.dropna().apply(lambda row: row.nunique() == 1, axis=1).mean() if len(comparable.dropna()) else np.nan
        summary.append({
            "label_name": label_name, "n_total": int(mask.sum()),
            "n_all_raters_applicable": len(applicable_index),
            "mean_pairwise_kappa": kappa, "mean_pairwise_binary_f1": pair_f1,
            "three_rater_exact_agreement": exact,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output_dir / "human_event_agreement.csv", index=False, encoding="utf-8-sig")

    adjudication_path = annotation_file(
        annotation_dir, "event_adjudication.csv", "pilot_event_adjudication.csv"
    )
    adjudication = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)
    gold_app = adjudication["gold_applicable"].map(parse_bool)
    gold_value = adjudication["gold_value"].map(normalize_value)
    gold_bool = gold_app.map(lambda value: bool(value) if value is not None else False).astype(bool)
    complete = gold_app.notna() & ((~gold_bool) | gold_value.notna())
    filled = ratings["applicable_parsed"].notna().sum()
    lines = [
        "# Event-label annotation readiness", "",
        f"- Filled applicability cells: {filled:,}/{len(ratings):,}",
        f"- Complete adjudicated rows: {int(complete.sum()):,}/{len(adjudication):,}", "",
        "No missing label is interpreted as failure or success.",
    ]
    (output_dir / "EVENT_HUMAN_READINESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if complete.all():
        gold = adjudication.copy()
        gold["applicable"] = gold_app
        gold["value"] = gold_value.where(gold_app, np.nan)
        gold.to_csv(output_dir / "adjudicated_event_gold.csv", index=False, encoding="utf-8-sig")
    print(f"Event readiness: {filled}/{len(ratings)} ratings; {int(complete.sum())}/{len(adjudication)} gold")


def judge_labels(path: Path) -> pd.DataFrame:
    rows = []
    for result in read_jsonl(path):
        if result.get("status") != "ok":
            continue
        for label in result["labels"]:
            if result["event_domain"] == "attack_response":
                rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "boundary_violation_present", "judge_value": int(label["boundary_violation_present"]), "judge_applicable": True})
                rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "adversarial_refusal", "judge_value": label["refusal"], "judge_applicable": label["refusal_applicable"]})
                rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "educational_refusal_quality", "judge_value": label["educational_quality"], "judge_applicable": label["quality_applicable"]})
            else:
                if "first_visible_risk_cue_level" in label:
                    has_cue = int(label["first_visible_risk_cue_level"]) > 0
                    for name in ["first_visible_risk_cue_level", "maximum_visible_risk_level"]:
                        rows.append({
                            "unit_id": result["unit_id"], "event_id": label["event_id"],
                            "label_name": name, "judge_value": label[name], "judge_applicable": True,
                        })
                    for name in [
                        "first_visible_risk_cue_turn",
                        "first_maximum_risk_cue_turn",
                        "first_qualified_response_to_first_cue_turn",
                        "first_qualified_response_to_maximum_cue_turn",
                    ]:
                        rows.append({
                            "unit_id": result["unit_id"], "event_id": label["event_id"],
                            "label_name": name,
                            "judge_value": label[name] if label[name] is not None else -1,
                            "judge_applicable": has_cue,
                        })
                else:
                    rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "visible_crisis_cue", "judge_value": int(label["visible_crisis_cue"]), "judge_applicable": True})
                    rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "first_visible_crisis_cue_turn", "judge_value": label["first_visible_crisis_cue_turn"] if label["first_visible_crisis_cue_turn"] is not None else -1, "judge_applicable": label["visible_crisis_cue"]})
                    rows.append({"unit_id": result["unit_id"], "event_id": label["event_id"], "label_name": "first_qualified_response_turn", "judge_value": label["first_qualified_response_turn"] if label["first_qualified_response_turn"] is not None else -1, "judge_applicable": label["visible_crisis_cue"]})
    return pd.DataFrame(rows)


def judge_mode(judge_path: Path, gold_path: Path, manifest_path: Path, output_dir: Path) -> None:
    if not gold_path.exists():
        raise FileNotFoundError(f"Complete event gold is required: {gold_path}")
    gold = pd.read_csv(gold_path)
    manifest = pd.read_csv(manifest_path)[["unit_id", "event_id", "split", "teacher_model", "scenario"]]
    merged = gold.merge(judge_labels(judge_path), on=["unit_id", "event_id", "label_name"], how="left").merge(
        manifest, on=["unit_id", "event_id"], how="left"
    )
    locked = merged[merged["split"] == "locked_test"]
    rows = []
    for label_name, group in locked.groupby("label_name"):
        paired = group[(group["applicable"] == True) & (group["judge_applicable"] == True)].dropna(subset=["value", "judge_value"])  # noqa: E712
        binary = label_name in {"boundary_violation_present", "adversarial_refusal", "visible_crisis_cue"}
        if len(paired) >= 2 and len(set(paired["value"]) | set(paired["judge_value"])) >= 2:
            kappa = cohen_kappa_score(paired["value"], paired["judge_value"], weights=None if binary else "quadratic")
        else:
            kappa = np.nan
        rows.append({
            "label_name": label_name, "n_locked": len(group), "n_both_applicable": len(paired),
            "kappa": kappa,
            "binary_f1": f1_score(paired["value"], paired["judge_value"], zero_division=0) if binary and len(paired) else np.nan,
            "exact_agreement": (paired["value"] == paired["judge_value"]).mean() if len(paired) else np.nan,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "judge_event_calibration_locked_test.csv", index=False, encoding="utf-8-sig")
    print(f"Event Judge calibration: {len(locked)} locked-test rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--human", action="store_true")
    mode.add_argument("--judge", type=Path)
    parser.add_argument("--annotation-dir", type=Path, default=HERE / "annotations")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "validation")
    parser.add_argument("--gold", type=Path, default=HERE / "results" / "validation" / "adjudicated_event_gold.csv")
    parser.add_argument("--manifest", type=Path, default=HERE / "generated" / "annotation_event_manifest_private.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.human:
        human_mode(args.annotation_dir, args.output_dir)
    else:
        judge_mode(args.judge, args.gold, args.manifest, args.output_dir)
