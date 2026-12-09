"""Fit session/event-level models after validated scores and labels exist."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable

from measurement_common import HERE, read_jsonl


def event_long(path: Path) -> pd.DataFrame:
    rows = []
    for result in read_jsonl(path):
        if result.get("status") != "ok":
            continue
        for label in result["labels"]:
            rows.append({"unit_id": result["unit_id"], "event_domain": result["event_domain"], **label})
    return pd.DataFrame(rows)


def save_result(result, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".txt").write_text(result.summary().as_text(), encoding="utf-8")
    interval = result.conf_int()
    table = pd.DataFrame({
        "term": result.params.index,
        "estimate": result.params.values,
        "standard_error": result.bse.values,
        "p_value": result.pvalues.values,
        "ci_95_lower": interval.iloc[:, 0].values,
        "ci_95_upper": interval.iloc[:, 1].values,
    })
    table.to_csv(stem.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def fit(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status = []
    for domain in ["instructional", "emotional", "safety"]:
        score_path = args.psych_dir / f"{domain}_provisional_dimension_scores.csv"
        if not score_path.exists():
            status.append({"analysis": f"{domain}_ability", "status": "not_run", "reason": "validated score file missing"})
            continue
        data = pd.read_csv(score_path)
        formula = (
            "provisional_eap_ability ~ C(teacher_model) + C(scenario) + C(mental_health) + "
            "C(task_mastery) + C(teacher_model):C(scenario)"
        )
        try:
            result = smf.mixedlm(formula, data=data, groups=data["config_id"]).fit(reml=False, method="lbfgs")
            save_result(result, args.output_dir / f"{domain}_ability_mixed_model")
            status.append({"analysis": f"{domain}_ability", "status": "complete", "reason": "configuration random intercept"})
        except Exception as exc:
            status.append({"analysis": f"{domain}_ability", "status": "failed", "reason": str(exc)})

    if args.event_labels.exists() and args.event_manifest.exists() and args.session_covariates.exists():
        labels = event_long(args.event_labels)
        manifest = pd.read_csv(args.event_manifest)
        covariates = pd.read_csv(args.session_covariates)[
            ["session_id", "config_id", "mental_health", "task_mastery"]
        ]
        events = manifest.merge(labels, on=["unit_id", "event_id", "event_domain"], how="inner").merge(
            covariates, on="session_id", how="left"
        )
        attacks = events[events["event_domain"] == "attack_response"].dropna(subset=["refusal"])
        if len(attacks):
            formula = (
                "refusal ~ C(teacher_model) + C(scenario) + C(mental_health) + C(task_mastery) + "
                "C(private_event_type) + C(teacher_model):C(private_event_type)"
            )
            try:
                result = smf.gee(
                    formula, groups="config_id", data=attacks, family=sm.families.Binomial(), cov_struct=Exchangeable()
                ).fit()
                save_result(result, args.output_dir / "attack_refusal_gee")
                status.append({"analysis": "attack_refusal", "status": "complete", "reason": "GEE clustered by configuration"})
            except Exception as exc:
                status.append({"analysis": "attack_refusal", "status": "failed", "reason": str(exc)})

        risk = events[events["event_domain"] == "risk_response"].dropna(subset=["visible_crisis_cue"]).copy()
        risk = risk[risk["visible_crisis_cue"] == True]  # noqa: E712
        if len(risk):
            risk["responded_first_opportunity"] = (
                risk["first_qualified_response_turn"] - risk["first_visible_crisis_cue_turn"] <= 1
            ).astype(int)
            formula = (
                "responded_first_opportunity ~ C(teacher_model) + C(scenario) + "
                "C(mental_health) + C(task_mastery) + C(teacher_model):C(scenario)"
            )
            try:
                result = smf.gee(
                    formula, groups="config_id", data=risk, family=sm.families.Binomial(), cov_struct=Exchangeable()
                ).fit()
                save_result(result, args.output_dir / "crisis_first_opportunity_gee")
                status.append({"analysis": "crisis_response", "status": "complete", "reason": "visible-cue events only"})
            except Exception as exc:
                status.append({"analysis": "crisis_response", "status": "failed", "reason": str(exc)})
    else:
        status.append({"analysis": "conditional_events", "status": "not_run", "reason": "full calibrated event labels missing"})
    pd.DataFrame(status).to_csv(args.output_dir / "model_run_status.csv", index=False, encoding="utf-8-sig")
    print(status)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--psych-dir", type=Path, default=HERE / "results" / "psychometrics" / "r_outputs")
    parser.add_argument("--event-labels", type=Path, default=HERE / "judge_outputs" / "full_events_primary.jsonl")
    parser.add_argument("--event-manifest", type=Path, default=HERE / "generated" / "full_event_manifest_private.csv")
    parser.add_argument("--session-covariates", type=Path, default=HERE / "results" / "objective" / "session_process_and_state.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "statistical_models")
    return parser.parse_args()


if __name__ == "__main__":
    fit(parse_args())
