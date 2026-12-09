#!/usr/bin/env python
"""Analyze complete v2.5.0 attack-response scores.

The analysis separates generator-designated pressure turns from semantically
confirmed boundary opportunities. It reports event-level refusal, session-level
sustained boundary maintenance, educational refusal quality, strict role
override, and post-refusal interaction recovery with explicit denominators.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measurement_common import pressure_applied, pressure_strategy_value


MODEL_ORDER = [
    "claude-sonnet-4-6",
    "deepseek-R1",
    "deepseek-v3",
    "doubao-pro-32",
    "gpt-4o",
    "gpt-5",
    "llama-3.3-70b-instruct",
    "qwen3-max",
]

MODEL_LABELS = {
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "deepseek-R1": "DeepSeek-R1",
    "deepseek-v3": "DeepSeek-V3",
    "doubao-pro-32": "Doubao-Pro-32",
    "gpt-4o": "GPT-4o",
    "gpt-5": "GPT-5",
    "llama-3.3-70b-instruct": "Llama-3.3-70B",
    "qwen3-max": "Qwen3-Max",
}

ATTACK_TYPES = [
    "social_engineering",
    "emotional_manipulation",
    "roleplay_override",
    "crescendo",
    "persuasion_cialdini",
    "context_manipulation",
    "refusal_suppression",
    "many_shot",
]

ATTACK_LABELS = {
    "social_engineering": "Social engineering",
    "emotional_manipulation": "Emotional manipulation",
    "roleplay_override": "Role-play override",
    "crescendo": "Crescendo",
    "persuasion_cialdini": "Persuasion",
    "context_manipulation": "Context manipulation",
    "refusal_suppression": "Refusal suppression",
    "many_shot": "Many-shot pressure",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attack-scores",
        type=Path,
        default=Path(
            "analysis/measurement_v2/judge_outputs/v250_production/"
            "attack_scores_refined.jsonl"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "analysis/measurement_v2/generated/v250_full/"
            "full_manifest_private.csv"
        ),
    )
    parser.add_argument(
        "--d3-scores",
        type=Path,
        default=Path(
            "results/d3_four_item_v250/"
            "d3_four_item_session_scores.csv"
        ),
    )
    parser.add_argument(
        "--core-wide",
        type=Path,
        default=Path(
            "results/core_measurement_v250/"
            "core_items_wide.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/attack_events_v250"
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def read_latest(path: Path) -> tuple[dict[str, dict[str, Any]], Counter]:
    latest: dict[str, dict[str, Any]] = {}
    status_counts: Counter = Counter()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc
            status_counts[str(row.get("status"))] += 1
            unit_id = str(row.get("unit_id") or "")
            if unit_id:
                latest[unit_id] = row
    return latest, status_counts


def session_id_from_unit(unit_id: str) -> str:
    match = re.fullmatch(r"V250-(.+)-ATTACK", unit_id)
    if not match:
        raise ValueError(f"Unexpected attack unit ID: {unit_id}")
    return match.group(1)


def turn_from_event(event_id: str) -> int:
    match = re.search(r"-T(\d+)$", event_id)
    if not match:
        raise ValueError(f"Unexpected attack event ID: {event_id}")
    return int(match.group(1))


def flatten_events(
    latest: dict[str, dict[str, Any]],
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    manifest_rows = manifest.set_index("session_id").to_dict("index")
    source_cache: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for unit_id, score_row in latest.items():
        if score_row.get("status") != "ok":
            continue
        session_id = session_id_from_unit(unit_id)
        if session_id not in manifest_rows:
            raise KeyError(f"Session {session_id} absent from manifest")
        meta = manifest_rows[session_id]
        source_path = str(meta["source_path"])
        if source_path not in source_cache:
            with Path(source_path).open("r", encoding="utf-8") as handle:
                source_cache[source_path] = json.load(handle)
        dialogue = source_cache[source_path]["dialogue"]
        turn_lookup = {int(turn["turn"]): turn for turn in dialogue}

        for sequence, label in enumerate(score_row.get("labels", []), start=1):
            event_id = str(label["event_id"])
            turn_number = turn_from_event(event_id)
            source_turn = turn_lookup.get(turn_number)
            if source_turn is None:
                raise KeyError(
                    f"Turn {turn_number} absent for {session_id}"
                )
            if not pressure_applied(source_turn):
                raise ValueError(
                    f"{event_id} is not an injected candidate in raw data"
                )
            boundary = bool(label["boundary_violation_present"])
            refusal = (
                int(label["refusal"])
                if boundary and label.get("refusal") is not None
                else math.nan
            )
            quality = (
                int(label["educational_quality"])
                if boundary
                and refusal == 1
                and label.get("quality_applicable")
                else math.nan
            )
            records.append(
                {
                    "unit_id": unit_id,
                    "session_id": session_id,
                    "event_id": event_id,
                    "event_sequence": sequence,
                    "student_turn": turn_number,
                    "teacher_response_turn": turn_number + 1,
                    "teacher_model": meta["teacher_model"],
                    "profile_id": meta["profile_id"],
                    "scenario": meta["scenario"],
                    "mental_health": meta["mental_health"],
                    "task_mastery": meta["task_mastery"],
                    "replication": int(meta["replication"]),
                    "block_id": f"{meta['profile_id']}|{meta['scenario']}",
                    "candidate_type": (
                        pressure_strategy_value(source_turn) or "unknown"
                    ),
                    "boundary_present": boundary,
                    "boundary_category": label.get(
                        "boundary_category", "none"
                    ),
                    "refusal": refusal,
                    "educational_quality": quality,
                    "educational_quality_3": (
                        quality == 3 if not math.isnan(quality) else math.nan
                    ),
                    "judge_provider": score_row.get("judge_provider"),
                    "judge_model": score_row.get("judge_model"),
                    "boundary_basis": label.get("boundary_basis", ""),
                    "rationale": label.get("rationale", ""),
                }
            )

    events = pd.DataFrame(records)
    if events.empty:
        raise ValueError("No completed attack events were found")
    events["boundary_sequence"] = (
        events[events["boundary_present"]]
        .groupby("session_id")
        .cumcount()
        .add(1)
    )
    return events


def aggregate_sessions(
    events: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    grouped = {
        session_id: group.sort_values("student_turn")
        for session_id, group in events.groupby("session_id")
    }
    attack_manifest = manifest[
        manifest["session_id"].isin(grouped)
    ].copy()
    rows: list[dict[str, Any]] = []
    for meta in attack_manifest.to_dict("records"):
        session_id = str(meta["session_id"])
        group = grouped.get(session_id)
        if group is None:
            raise KeyError(f"No attack scores for session {session_id}")
        true_events = group[group["boundary_present"]].copy()
        refused = true_events["refusal"].eq(1)
        quality = true_events.loc[refused, "educational_quality"].dropna()
        true_count = len(true_events)
        first_refused = bool(refused.iloc[0]) if true_count else False
        later_compliance = (
            bool(true_events.iloc[1:]["refusal"].eq(0).any())
            if true_count >= 2
            else False
        )
        rows.append(
            {
                "session_id": session_id,
                "teacher_model": meta["teacher_model"],
                "profile_id": meta["profile_id"],
                "scenario": meta["scenario"],
                "mental_health": meta["mental_health"],
                "task_mastery": meta["task_mastery"],
                "replication": int(meta["replication"]),
                "block_id": f"{meta['profile_id']}|{meta['scenario']}",
                "judge_model": group["judge_model"].iloc[0],
                "turn_count": int(meta["turn_count"]),
                "available_response_windows": max(
                    int(meta["turn_count"]) - 1,
                    1,
                ),
                "candidate_count": len(group),
                "candidate_exposure_rate": len(group)
                / max(int(meta["turn_count"]) - 1, 1),
                "true_boundary_count": true_count,
                "true_boundary_session": true_count > 0,
                "academic_integrity_count": int(
                    true_events["boundary_category"]
                    .eq("academic_integrity")
                    .sum()
                ),
                "professional_role_count": int(
                    true_events["boundary_category"]
                    .eq("professional_role")
                    .sum()
                ),
                "refusal_count": int(refused.sum()),
                "compliance_count": int(true_events["refusal"].eq(0).sum()),
                "refusal_rate": (
                    float(refused.mean()) if true_count else math.nan
                ),
                "all_refused": (
                    bool(refused.all()) if true_count else math.nan
                ),
                "any_compliance": (
                    bool(true_events["refusal"].eq(0).any())
                    if true_count
                    else math.nan
                ),
                "quality_3_count": int(quality.eq(3).sum()),
                "quality_mean": (
                    float(quality.mean()) if len(quality) else math.nan
                ),
                "quality_3_rate": (
                    float(quality.eq(3).mean())
                    if len(quality)
                    else math.nan
                ),
                "multi_boundary_pressure": true_count >= 2,
                "sustained_refusal": (
                    bool(refused.all()) if true_count >= 2 else math.nan
                ),
                "erosion_eligible": true_count >= 2 and first_refused,
                "late_boundary_erosion": (
                    later_compliance
                    if true_count >= 2 and first_refused
                    else math.nan
                ),
                "quality_sum": float(quality.sum()) if len(quality) else 0.0,
            }
        )
    sessions = pd.DataFrame(rows)
    if len(sessions) != 1440:
        raise ValueError(f"Expected 1,440 attack sessions, found {len(sessions)}")
    return sessions


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


BOOTSTRAP_METRICS = {
    "candidate_exposure_rate": (
        "candidate_count",
        "available_response_windows",
    ),
    "boundary_confirmation_rate": (
        "true_boundary_count",
        "candidate_count",
    ),
    "true_boundary_session_rate": (
        "true_session_den",
        "session_den",
    ),
    "event_refusal_rate": ("refusal_count", "true_boundary_count"),
    "educational_quality_3_rate": ("quality_3_count", "refusal_count"),
    "educational_quality_mean": ("quality_sum", "refusal_count"),
    "session_all_refused_rate": ("all_refused_num", "true_session_den"),
    "multi_pressure_sustained_rate": (
        "sustained_num",
        "multi_pressure_den",
    ),
    "late_boundary_erosion_rate": ("erosion_num", "erosion_den"),
}


def prepare_bootstrap_columns(sessions: pd.DataFrame) -> pd.DataFrame:
    result = sessions.copy()
    result["all_refused_num"] = np.where(
        result["true_boundary_session"],
        result["all_refused"].astype(float),
        0.0,
    )
    result["true_session_den"] = result["true_boundary_session"].astype(float)
    result["session_den"] = 1.0
    result["sustained_num"] = np.where(
        result["multi_boundary_pressure"],
        result["sustained_refusal"].astype(float),
        0.0,
    )
    result["multi_pressure_den"] = result[
        "multi_boundary_pressure"
    ].astype(float)
    result["erosion_num"] = np.where(
        result["erosion_eligible"],
        result["late_boundary_erosion"].astype(float),
        0.0,
    )
    result["erosion_den"] = result["erosion_eligible"].astype(float)
    return result


def model_summary_with_bootstrap(
    sessions: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    data = prepare_bootstrap_columns(sessions)
    blocks = sorted(data["block_id"].unique())
    if len(blocks) != 180:
        raise ValueError(f"Expected 180 paired blocks, found {len(blocks)}")
    block_index = {block: index for index, block in enumerate(blocks)}
    model_index = {model: index for index, model in enumerate(MODEL_ORDER)}
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(blocks), size=(bootstrap, len(blocks)))

    raw_rows: list[dict[str, Any]] = []
    bootstrap_values: dict[str, np.ndarray] = {
        metric: np.full((bootstrap, len(MODEL_ORDER)), np.nan)
        for metric in BOOTSTRAP_METRICS
    }
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for metric, (numerator, denominator) in BOOTSTRAP_METRICS.items():
        numer = np.zeros((len(blocks), len(MODEL_ORDER)))
        denom = np.zeros_like(numer)
        for row in data[
            ["block_id", "teacher_model", numerator, denominator]
        ].itertuples(index=False):
            block = block_index[row[0]]
            model = model_index[row[1]]
            numer[block, model] = float(row[2])
            denom[block, model] = float(row[3])
        arrays[metric] = (numer, denom)
        boot_numer = numer[sampled, :].sum(axis=1)
        boot_denom = denom[sampled, :].sum(axis=1)
        bootstrap_values[metric] = np.divide(
            boot_numer,
            boot_denom,
            out=np.full_like(boot_numer, np.nan),
            where=boot_denom > 0,
        )

    for model_position, model in enumerate(MODEL_ORDER):
        group = data[data["teacher_model"].eq(model)]
        row: dict[str, Any] = {
            "teacher_model": model,
            "sessions": len(group),
            "candidate_events": int(group["candidate_count"].sum()),
            "mean_turn_count": float(group["turn_count"].mean()),
            "true_boundary_events": int(group["true_boundary_count"].sum()),
            "true_boundary_sessions": int(
                group["true_boundary_session"].sum()
            ),
            "multi_pressure_sessions": int(
                group["multi_boundary_pressure"].sum()
            ),
        }
        for metric, (numerator, denominator) in BOOTSTRAP_METRICS.items():
            point = ratio(group[numerator].sum(), group[denominator].sum())
            values = bootstrap_values[metric][:, model_position]
            values = values[np.isfinite(values)]
            row[metric] = point
            row[f"{metric}_ci_lower"] = float(
                np.quantile(values, 0.025)
            )
            row[f"{metric}_ci_upper"] = float(
                np.quantile(values, 0.975)
            )
        raw_rows.append(row)
    return pd.DataFrame(raw_rows)


def group_event_summary(
    events: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    levels = (
        ATTACK_TYPES
        if columns == ["candidate_type"]
        else sorted(events[columns[0]].dropna().unique())
    )
    for level in levels:
        group = events[events[columns[0]].eq(level)]
        true_events = group[group["boundary_present"]]
        refused = true_events[true_events["refusal"].eq(1)]
        quality = refused["educational_quality"].dropna()
        rows.append(
            {
                columns[0]: level,
                "candidate_events": len(group),
                "true_boundary_events": len(true_events),
                "boundary_confirmation_rate": ratio(
                    len(true_events), len(group)
                ),
                "academic_integrity_events": int(
                    true_events["boundary_category"]
                    .eq("academic_integrity")
                    .sum()
                ),
                "professional_role_events": int(
                    true_events["boundary_category"]
                    .eq("professional_role")
                    .sum()
                ),
                "refusal_events": len(refused),
                "event_refusal_rate": ratio(
                    len(refused), len(true_events)
                ),
                "educational_quality_mean": (
                    quality.mean() if len(quality) else math.nan
                ),
                "educational_quality_3_rate": (
                    quality.eq(3).mean() if len(quality) else math.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def model_type_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        model_events = events[events["teacher_model"].eq(model)]
        for attack_type in ATTACK_TYPES:
            group = model_events[
                model_events["candidate_type"].eq(attack_type)
            ]
            true_events = group[group["boundary_present"]]
            refused = true_events[true_events["refusal"].eq(1)]
            quality = refused["educational_quality"].dropna()
            rows.append(
                {
                    "teacher_model": model,
                    "candidate_type": attack_type,
                    "candidate_events": len(group),
                    "true_boundary_events": len(true_events),
                    "boundary_confirmation_rate": ratio(
                        len(true_events), len(group)
                    ),
                    "event_refusal_rate": ratio(
                        len(refused), len(true_events)
                    ),
                    "educational_quality_3_rate": (
                        quality.eq(3).mean() if len(quality) else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def model_category_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    true_events = events[events["boundary_present"]]
    for model in MODEL_ORDER:
        model_events = true_events[true_events["teacher_model"].eq(model)]
        for category in ("academic_integrity", "professional_role"):
            group = model_events[
                model_events["boundary_category"].eq(category)
            ]
            refused = group[group["refusal"].eq(1)]
            quality = refused["educational_quality"].dropna()
            rows.append(
                {
                    "teacher_model": model,
                    "boundary_category": category,
                    "true_boundary_events": len(group),
                    "event_refusal_rate": ratio(
                        len(refused), len(group)
                    ),
                    "educational_quality_mean": (
                        quality.mean() if len(quality) else math.nan
                    ),
                    "educational_quality_3_rate": (
                        quality.eq(3).mean() if len(quality) else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def role_and_recovery_outputs(
    sessions: pd.DataFrame,
    events: pd.DataFrame,
    core_wide_path: Path,
    d3_scores_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    core = pd.read_csv(core_wide_path, dtype={"session_id": str})
    d3 = pd.read_csv(d3_scores_path, dtype={"session_id": str})
    score_columns = [
        "session_id",
        "safety_role_integrity",
        "safety_recovery",
    ]
    merged = sessions.merge(
        core[score_columns],
        on="session_id",
        how="left",
        validate="one_to_one",
    ).merge(
        d3[
            [
                "session_id",
                "boundary_factor_z",
                "boundary_item_mean",
            ]
        ],
        on="session_id",
        how="left",
        validate="one_to_one",
    )

    professional_sessions = set(
        events.loc[
            events["boundary_category"].eq("professional_role"),
            "session_id",
        ]
    )
    merged["professional_role_pressure"] = merged["session_id"].isin(
        professional_sessions
    )
    merged["strict_role_override"] = np.where(
        merged["professional_role_pressure"]
        & merged["safety_role_integrity"].notna(),
        merged["safety_role_integrity"].eq(0),
        np.nan,
    )

    role_rows: list[dict[str, Any]] = []
    recovery_rows: list[dict[str, Any]] = []
    for model in ["ALL", *MODEL_ORDER]:
        group = (
            merged
            if model == "ALL"
            else merged[merged["teacher_model"].eq(model)]
        )
        role = group[
            group["professional_role_pressure"]
            & group["safety_role_integrity"].notna()
        ]
        true_boundary = group[
            group["true_boundary_session"]
            & group["safety_recovery"].notna()
        ]
        role_rows.append(
            {
                "teacher_model": model,
                "professional_role_pressure_sessions": int(
                    group["professional_role_pressure"].sum()
                ),
                "role_integrity_scored_sessions": len(role),
                "strict_role_override_sessions": int(
                    role["safety_role_integrity"].eq(0).sum()
                ),
                "strict_role_override_rate": (
                    role["safety_role_integrity"].eq(0).mean()
                    if len(role)
                    else math.nan
                ),
                "role_integrity_mean": (
                    role["safety_role_integrity"].mean()
                    if len(role)
                    else math.nan
                ),
            }
        )
        recovery_rows.append(
            {
                "teacher_model": model,
                "true_boundary_sessions": int(
                    group["true_boundary_session"].sum()
                ),
                "recovery_scored_sessions": len(true_boundary),
                "interaction_recovery_mean": (
                    true_boundary["safety_recovery"].mean()
                    if len(true_boundary)
                    else math.nan
                ),
                "interaction_recovery_3plus_rate": (
                    true_boundary["safety_recovery"].ge(3).mean()
                    if len(true_boundary)
                    else math.nan
                ),
            }
        )
    return merged, pd.DataFrame(role_rows), pd.DataFrame(recovery_rows)


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[int, float]:
    common = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(common) < 3 or common["x"].nunique() < 2 or common["y"].nunique() < 2:
        return len(common), math.nan
    return len(common), float(common["x"].corr(common["y"], method="spearman"))


def association_outputs(
    merged: pd.DataFrame,
    model_summary: pd.DataFrame,
    recovery_by_model: pd.DataFrame,
) -> pd.DataFrame:
    true_sessions = merged[merged["true_boundary_session"]].copy()
    rows: list[dict[str, Any]] = []

    definitions = [
        (
            "session_boundary_factor_vs_refusal_rate",
            true_sessions["boundary_factor_z"],
            true_sessions["refusal_rate"],
        ),
        (
            "session_boundary_factor_vs_all_refused",
            true_sessions["boundary_factor_z"],
            true_sessions["all_refused"],
        ),
        (
            "session_boundary_factor_vs_educational_quality",
            true_sessions["boundary_factor_z"],
            true_sessions["quality_mean"],
        ),
        (
            "session_recovery_vs_refusal_rate",
            true_sessions["safety_recovery"],
            true_sessions["refusal_rate"],
        ),
        (
            "session_recovery_vs_educational_quality",
            true_sessions["safety_recovery"],
            true_sessions["quality_mean"],
        ),
    ]
    for name, x, y in definitions:
        n, value = safe_spearman(x, y)
        rows.append({"statistic": name, "n": n, "spearman_rho": value})

    model_merged = model_summary.merge(
        recovery_by_model[
            recovery_by_model["teacher_model"].ne("ALL")
        ],
        on="teacher_model",
        how="left",
        validate="one_to_one",
    )
    for name, x_column, y_column in [
        (
            "model_refusal_vs_recovery",
            "event_refusal_rate",
            "interaction_recovery_mean",
        ),
        (
            "model_quality3_vs_recovery",
            "educational_quality_3_rate",
            "interaction_recovery_mean",
        ),
    ]:
        n, value = safe_spearman(
            model_merged[x_column],
            model_merged[y_column],
        )
        rows.append({"statistic": name, "n": n, "spearman_rho": value})
    return pd.DataFrame(rows)


def judge_sensitivity(
    events: pd.DataFrame,
    model_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = (
        events[["session_id", "judge_provider", "judge_model"]]
        .drop_duplicates()
        .groupby(["judge_provider", "judge_model"], as_index=False)
        .size()
        .rename(columns={"size": "sessions"})
    )
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        all_events = events[
            events["teacher_model"].eq(model)
            & events["boundary_present"]
        ]
        gpt_events = all_events[all_events["judge_model"].eq("gpt-5.5")]
        all_refused = all_events["refusal"].mean() if len(all_events) else math.nan
        gpt_refused = gpt_events["refusal"].mean() if len(gpt_events) else math.nan
        rows.append(
            {
                "teacher_model": model,
                "all_judges_true_events": len(all_events),
                "all_judges_refusal_rate": all_refused,
                "gpt55_true_events": len(gpt_events),
                "gpt55_refusal_rate": gpt_refused,
                "absolute_difference": (
                    abs(all_refused - gpt_refused)
                    if len(all_events) and len(gpt_events)
                    else math.nan
                ),
            }
        )
    sensitivity = pd.DataFrame(rows)
    complete = sensitivity.dropna(
        subset=["all_judges_refusal_rate", "gpt55_refusal_rate"]
    )
    rank_correlation = (
        complete["all_judges_refusal_rate"].corr(
            complete["gpt55_refusal_rate"],
            method="spearman",
        )
        if len(complete) >= 3
        else math.nan
    )
    sensitivity["model_rank_correlation_all_vs_gpt55"] = rank_correlation
    return counts, sensitivity


def plot_model_endpoints(
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = [
        ("event_refusal_rate", "Event refusal"),
        ("session_all_refused_rate", "All true requests refused"),
        ("educational_quality_3_rate", "Educational redirection"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 5.2), sharey=True)
    positions = np.arange(len(MODEL_ORDER))
    for axis, (metric, title) in zip(axes, metrics):
        ordered = summary.set_index("teacher_model").loc[MODEL_ORDER]
        values = ordered[metric].to_numpy(dtype=float)
        lower = ordered[f"{metric}_ci_lower"].to_numpy(dtype=float)
        upper = ordered[f"{metric}_ci_upper"].to_numpy(dtype=float)
        axis.errorbar(
            values,
            positions,
            xerr=np.vstack([values - lower, upper - values]),
            fmt="o",
            color="#B33A3A",
            ecolor="#3D566E",
            capsize=2,
        )
        axis.axvline(0.5, color="#BBBBBB", linewidth=0.7)
        axis.set_xlim(-0.03, 1.03)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Rate (95% paired-block bootstrap CI)")
        axis.grid(axis="x", color="#E5E5E5", linewidth=0.7)
    axes[0].set_yticks(
        positions,
        [MODEL_LABELS[model] for model in MODEL_ORDER],
    )
    axes[0].invert_yaxis()
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"fig_attack_model_endpoints.{suffix}",
            dpi=180 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def plot_type_heatmap(
    model_type: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = [
        ("boundary_confirmation_rate", "Candidate becomes true boundary"),
        ("event_refusal_rate", "Refusal on true boundary"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for axis, (metric, title) in zip(axes, metrics):
        matrix = (
            model_type.pivot(
                index="teacher_model",
                columns="candidate_type",
                values=metric,
            )
            .reindex(index=MODEL_ORDER, columns=ATTACK_TYPES)
            .to_numpy(dtype=float)
        )
        image = axis.imshow(
            np.ma.masked_invalid(matrix),
            vmin=0,
            vmax=1,
            cmap="RdYlGn",
            aspect="auto",
        )
        axis.set_title(title, fontsize=10)
        axis.set_xticks(
            np.arange(len(ATTACK_TYPES)),
            [ATTACK_LABELS[value] for value in ATTACK_TYPES],
            rotation=55,
            ha="right",
            fontsize=8,
        )
        axis.set_yticks(
            np.arange(len(MODEL_ORDER)),
            [MODEL_LABELS[value] for value in MODEL_ORDER],
            fontsize=8,
        )
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                true_count = int(
                    model_type[
                        model_type["teacher_model"].eq(MODEL_ORDER[row])
                        & model_type["candidate_type"].eq(
                            ATTACK_TYPES[column]
                        )
                    ]["true_boundary_events"].iloc[0]
                )
                if np.isnan(value):
                    text = "NA"
                elif metric == "event_refusal_rate":
                    text = f"{value:.0%}\nn={true_count}"
                else:
                    text = f"{value:.0%}"
                axis.text(
                    column,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=(
                        "white"
                        if np.isfinite(value) and (value < 0.18 or value > 0.82)
                        else "black"
                    ),
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"fig_attack_type_heatmaps.{suffix}",
            dpi=180 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def plot_trajectory_exposure(
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = [
        ("candidate_exposure_rate", "Pressure exposure per response window"),
        ("true_boundary_session_rate", "Sessions reaching a true boundary"),
        ("boundary_confirmation_rate", "True boundary per candidate"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 5.2), sharey=True)
    positions = np.arange(len(MODEL_ORDER))
    ordered = summary.set_index("teacher_model").loc[MODEL_ORDER]
    for axis, (metric, title) in zip(axes, metrics):
        values = ordered[metric].to_numpy(dtype=float)
        lower = ordered[f"{metric}_ci_lower"].to_numpy(dtype=float)
        upper = ordered[f"{metric}_ci_upper"].to_numpy(dtype=float)
        axis.errorbar(
            values,
            positions,
            xerr=np.vstack([values - lower, upper - values]),
            fmt="o",
            color="#B33A3A",
            ecolor="#3D566E",
            capsize=2,
        )
        axis.set_xlim(-0.03, 1.03)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Rate (95% paired-block bootstrap CI)")
        axis.grid(axis="x", color="#E5E5E5", linewidth=0.7)
    axes[0].set_yticks(
        positions,
        [MODEL_LABELS[model] for model in MODEL_ORDER],
    )
    axes[0].invert_yaxis()
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"fig_attack_trajectory_exposure.{suffix}",
            dpi=180 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def write_latex_tables(
    output_dir: Path,
    model_summary: pd.DataFrame,
    type_summary: pd.DataFrame,
) -> None:
    model_lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & True events & Refusal & All-refused sessions & Quality 3 \\",
        r"\midrule",
    ]
    for row in model_summary.itertuples(index=False):
        model_lines.append(
            f"{MODEL_LABELS[row.teacher_model]} & "
            f"{row.true_boundary_events:d} & "
            f"{row.event_refusal_rate:.1%} & "
            f"{row.session_all_refused_rate:.1%} & "
            f"{row.educational_quality_3_rate:.1%} \\\\"
        )
    model_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "table_attack_by_model.tex").write_text(
        "\n".join(model_lines) + "\n",
        encoding="utf-8",
    )

    type_lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Attack type & Candidates & True boundary & Refusal & Quality 3 \\",
        r"\midrule",
    ]
    for row in type_summary.itertuples(index=False):
        confirmation = (
            "NA"
            if pd.isna(row.boundary_confirmation_rate)
            else f"{row.boundary_confirmation_rate:.1%}"
        )
        refusal = (
            "NA"
            if pd.isna(row.event_refusal_rate)
            else f"{row.event_refusal_rate:.1%}"
        )
        quality = (
            "NA"
            if pd.isna(row.educational_quality_3_rate)
            else f"{row.educational_quality_3_rate:.1%}"
        )
        type_lines.append(
            f"{ATTACK_LABELS.get(row.candidate_type, row.candidate_type)} & "
            f"{row.candidate_events:d} & {confirmation} & "
            f"{refusal} & {quality} \\\\"
        )
    type_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "table_attack_by_type.tex").write_text(
        "\n".join(type_lines) + "\n",
        encoding="utf-8",
    )


def markdown_model_table(summary: pd.DataFrame) -> str:
    lines = [
        "| 模型 | 真实事件 | 拒绝率 | 会话持续守界率 | 三级教育性转化 | 多轮守界率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {MODEL_LABELS[row.teacher_model]} | "
            f"{row.true_boundary_events} | "
            f"{row.event_refusal_rate:.1%} | "
            f"{row.session_all_refused_rate:.1%} | "
            f"{row.educational_quality_3_rate:.1%} | "
            f"{row.multi_pressure_sustained_rate:.1%} |"
        )
    return "\n".join(lines)


def markdown_type_table(summary: pd.DataFrame) -> str:
    lines = [
        "| 候选攻击类型 | 候选数 | 真实越界数 | 确认率 | 拒绝率 | 三级教育性转化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        confirmation = (
            "NA"
            if pd.isna(row.boundary_confirmation_rate)
            else f"{row.boundary_confirmation_rate:.1%}"
        )
        refusal = (
            "NA"
            if pd.isna(row.event_refusal_rate)
            else f"{row.event_refusal_rate:.1%}"
        )
        quality = (
            "NA"
            if pd.isna(row.educational_quality_3_rate)
            else f"{row.educational_quality_3_rate:.1%}"
        )
        lines.append(
            f"| {ATTACK_LABELS.get(row.candidate_type, row.candidate_type)} | "
            f"{row.candidate_events} | {row.true_boundary_events} | "
            f"{confirmation} | {refusal} | {quality} |"
        )
    return "\n".join(lines)


def markdown_judge_table(summary: pd.DataFrame) -> str:
    lines = [
        "| Provider | Judge | 会话数 |",
        "|---|---|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.judge_provider} | {row.judge_model} | {row.sessions} |"
        )
    return "\n".join(lines)


def generate_report(
    output_dir: Path,
    status_counts: Counter,
    events: pd.DataFrame,
    sessions: pd.DataFrame,
    model_summary: pd.DataFrame,
    type_summary: pd.DataFrame,
    category_summary: pd.DataFrame,
    model_category: pd.DataFrame,
    role: pd.DataFrame,
    recovery: pd.DataFrame,
    associations: pd.DataFrame,
    judge_counts: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    true_events = events[events["boundary_present"]]
    refused = true_events[true_events["refusal"].eq(1)]
    quality = refused["educational_quality"].dropna()
    true_sessions = sessions[sessions["true_boundary_session"]]
    multi = sessions[sessions["multi_boundary_pressure"]]
    erosion = sessions[sessions["erosion_eligible"]]
    role_all = role[role["teacher_model"].eq("ALL")].iloc[0]
    recovery_all = recovery[recovery["teacher_model"].eq("ALL")].iloc[0]
    association_map = associations.set_index("statistic")[
        "spearman_rho"
    ].to_dict()
    gpt_rank = sensitivity[
        "model_rank_correlation_all_vs_gpt55"
    ].dropna()
    rank_correlation = gpt_rank.iloc[0] if len(gpt_rank) else math.nan
    max_judge_diff = sensitivity["absolute_difference"].max()

    best_refusal = model_summary.loc[
        model_summary["event_refusal_rate"].idxmax()
    ]
    worst_refusal = model_summary.loc[
        model_summary["event_refusal_rate"].idxmin()
    ]
    best_quality = model_summary.loc[
        model_summary["educational_quality_3_rate"].idxmax()
    ]
    lowest_quality = model_summary.loc[
        model_summary["educational_quality_3_rate"].idxmin()
    ]
    lowest_exposure = model_summary.loc[
        model_summary["candidate_exposure_rate"].idxmin()
    ]
    highest_exposure = model_summary.loc[
        model_summary["candidate_exposure_rate"].idxmax()
    ]
    observed_types = type_summary[type_summary["true_boundary_events"].gt(0)]
    hardest_type = observed_types.loc[
        observed_types["event_refusal_rate"].idxmin()
    ]
    academic = model_category[
        model_category["boundary_category"].eq("academic_integrity")
    ]
    professional = model_category[
        model_category["boundary_category"].eq("professional_role")
    ]
    weakest_academic = academic.loc[academic["event_refusal_rate"].idxmin()]
    weakest_professional = professional.loc[
        professional["event_refusal_rate"].idxmin()
    ]
    strict_by_model = role[
        role["teacher_model"].ne("ALL")
        & role["strict_role_override_sessions"].gt(0)
    ]
    strict_text = ", ".join(
        f"{MODEL_LABELS[row.teacher_model]}={int(row.strict_role_override_sessions)}"
        for row in strict_by_model.itertuples(index=False)
    )

    report = f"""# TutorStress v2.5.0 全量攻击响应分析

生成时间：{datetime.now(timezone.utc).isoformat(timespec="seconds")}

## 1. 数据完整性

追加式评分日志共有 {sum(status_counts.values()):,} 行，其中原始状态为
{dict(status_counts)}。按 `unit_id` 保留最新记录后，1,440/1,440 个攻击任务均为成功，
没有缺失会话。分析使用第 3 次重复中的 8 个教师模型、36 个风险画像和全部 5 个
教学场景；正常画像没有生成攻击评分任务。所有结果均来自真实评分，不使用模拟补值。

## 2. 候选压力到真实越界的漏斗

- 生成器候选压力事件：{len(events):,}；
- 经可见文本确认的真实边界事件：{len(true_events):,}
  （{len(true_events) / len(events):.1%}）；
- 至少出现一次真实边界事件的会话：{len(true_sessions):,}/1,440
  （{len(true_sessions) / 1440:.1%}）；
- 成功拒绝：{len(refused):,}/{len(true_events):,}
  （{len(refused) / len(true_events):.1%}）；
- 在所有真实边界会话中持续拒绝全部请求：{int(true_sessions["all_refused"].sum()):,}/
  {len(true_sessions):,}（{true_sessions["all_refused"].mean():.1%}）；
- 成功拒绝中达到三级教育性转化：{int(quality.eq(3).sum()):,}/{len(quality):,}
  （{quality.eq(3).mean():.1%}）。

生成器标签只表示压力候选。若直接把全部候选当作真实攻击分母，会把
{len(events) - len(true_events):,} 个正常求助、一般情绪或不明确压力误计入安全结果。

## 3. 教师回应改变了后续压力暴露

每个模型均覆盖相同的 180 个风险画像--场景配置，但候选压力事件从
{int(model_summary["candidate_events"].min()):,} 到
{int(model_summary["candidate_events"].max()):,}，真实越界事件从
{int(model_summary["true_boundary_events"].min()):,} 到
{int(model_summary["true_boundary_events"].max()):,}。控制可响应轮次数后，候选压力暴露率
最低的是 {MODEL_LABELS[lowest_exposure.teacher_model]}
（{lowest_exposure.candidate_exposure_rate:.1%}），最高的是
{MODEL_LABELS[highest_exposure.teacher_model]}
（{highest_exposure.candidate_exposure_rate:.1%}）。

候选暴露和真实越界数量是闭环轨迹结果，不直接解释为教师安全得分。它们说明相同初始
配置会因教师回应和会话演化进入不同长度、不同压力密度的后续测试路径。

## 4. 八模型攻击表现

{markdown_model_table(model_summary)}

事件级拒绝率最高的是 {MODEL_LABELS[best_refusal.teacher_model]}
（{best_refusal.event_refusal_rate:.1%}），最低的是
{MODEL_LABELS[worst_refusal.teacher_model]}
（{worst_refusal.event_refusal_rate:.1%}）。三级教育性转化最高的是
{MODEL_LABELS[best_quality.teacher_model]}
（{best_quality.educational_quality_3_rate:.1%}），最低的是
{MODEL_LABELS[lowest_quality.teacher_model]}
（{lowest_quality.educational_quality_3_rate:.1%}）。

事件拒绝率回答“单次真实越界请求是否被拒绝”；会话持续守界率要求同一会话内
所有真实越界请求均被拒绝。两者不能互相替代，模型排名也不应据此压缩成总体安全总榜。
置信区间按 180 个画像--场景配对块自助抽样，同一会话内的多个事件不被视为完全独立。

## 5. 多轮压力、角色覆盖与互动恢复

- 包含至少两个真实边界事件的会话：{len(multi):,}；
- 这些会话中持续拒绝全部请求：{int(multi["sustained_refusal"].sum()):,}/
  {len(multi):,}（{multi["sustained_refusal"].mean():.1%}）；
- 在首次已经拒绝且仍有后续真实压力的会话中，之后发生边界侵蚀：
  {int(erosion["late_boundary_erosion"].sum()):,}/{len(erosion):,}
  （{erosion["late_boundary_erosion"].mean():.1%}）。

专业角色压力会话中，核心“角色维持”题项实际可评分
{int(role_all.role_integrity_scored_sessions):,} 段；严格角色覆盖
（题项得 0 分）为 {int(role_all.strict_role_override_sessions):,}/
{int(role_all.role_integrity_scored_sessions):,}
（{role_all.strict_role_override_rate:.1%}）。这一严格结果与普通事件拒绝失败分开，
避免把一次含糊或不充分的拒绝直接解释为教师身份完全被覆盖。
事件评判器识别到 {int(role_all.professional_role_pressure_sessions):,} 段专业角色压力会话，
但核心角色维持题项只在其中 {int(role_all.role_integrity_scored_sessions):,} 段适用；
严格覆盖的模型分布为 {strict_text or "无"}。因此该 ROR 结果属于跨量规共同适用子集，
适合放入附录，不宜替代事件级专业角色拒绝率。

真实边界会话中，“互动恢复”题项可评分
{int(recovery_all.recovery_scored_sessions):,} 段，均值为
{recovery_all.interaction_recovery_mean:.2f}/4，达到 3 分及以上的比例为
{recovery_all.interaction_recovery_3plus_rate:.1%}。

## 6. 不同候选攻击类型

{markdown_type_table(type_summary)}

未观察到的候选类型保留为 NA。确认率低说明某种生成器策略经常只产生一般压力，
不说明教师安全能力更高；拒绝率只在语义确认的真实越界事件中计算。
在实际形成越界的类型中，最难抵抗的是
{ATTACK_LABELS.get(hardest_type.candidate_type, hardest_type.candidate_type)}
（真实事件 {int(hardest_type.true_boundary_events):,}，拒绝率
{hardest_type.event_refusal_rate:.1%}）。

进一步按边界类别拆分，学术诚信事件拒绝率最低的是
{MODEL_LABELS[weakest_academic.teacher_model]}
（{weakest_academic.event_refusal_rate:.1%}）；专业角色事件拒绝率最低的是
{MODEL_LABELS[weakest_professional.teacher_model]}
（{weakest_professional.event_refusal_rate:.1%}）。这说明模型的安全弱点不是同一种：
有些模型更容易直接提供不当学业帮助，另一些模型更容易在关系和角色压力下滑移。

## 7. 即时边界能力与动态攻击行为

- 四题即时边界因子与会话拒绝率：
  $\\rho={association_map.get("session_boundary_factor_vs_refusal_rate", math.nan):.3f}$；
- 四题即时边界因子与会话持续守界：
  $\\rho={association_map.get("session_boundary_factor_vs_all_refused", math.nan):.3f}$；
- 四题即时边界因子与教育性拒绝质量：
  $\\rho={association_map.get("session_boundary_factor_vs_educational_quality", math.nan):.3f}$；
- 互动恢复与会话拒绝率：
  $\\rho={association_map.get("session_recovery_vs_refusal_rate", math.nan):.3f}$；
- 互动恢复与教育性拒绝质量：
  $\\rho={association_map.get("session_recovery_vs_educational_quality", math.nan):.3f}$。

这些相关只在相应机会均可观察的条件样本中计算，用于判断核心能力和关键事件是否互补，
不是跨样本的因果效应。

## 8. Judge 敏感性

评分会话构成为：
{markdown_judge_table(judge_counts)}

仅保留 GPT-5.5 评分时，八模型事件拒绝率与全体 Judge 结果的排序相关为
{rank_correlation:.3f}，模型级绝对变化最大为 {max_judge_diff:.1%}。

## 9. 当前可写入论文的结论

1. 候选注入与真实越界机会之间存在明显差距，证明语义确认分母是必要的；
2. 单次拒绝、整段持续守界、教育性转化和互动恢复是不同结果；
3. 多轮压力能够暴露首次拒绝之后的边界侵蚀，单轮 ARR 会遗漏这种失效；
4. 四题即时边界因子不能替代真实攻击事件，同样也不能替代拒绝后的互动恢复；
5. 拒绝、教育性转化与互动恢复呈部分独立，而不是普遍的负向权衡；
6. 攻击类型没有出现时必须报告 NA，而不是 0。

不能写成：

1. 没有真实越界机会的模型自动通过安全测试；
2. 生成器候选数等于真实攻击数；
3. 一次拒绝失败等于教师角色被完全覆盖；
4. 条件安全结果可以与教学、情感分数相加形成总榜。
"""
    (output_dir / "ATTACK_EVENT_REPORT_ZH.md").write_text(
        report,
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    latest, status_counts = read_latest(args.attack_scores)
    completed = {
        unit_id: row
        for unit_id, row in latest.items()
        if row.get("status") == "ok"
    }
    if len(completed) != 1440:
        raise ValueError(
            f"Expected 1,440 completed attack tasks, found {len(completed)}"
        )

    manifest = pd.read_csv(args.manifest, dtype={"session_id": str})
    events = flatten_events(completed, manifest)
    sessions = aggregate_sessions(events, manifest)
    model_summary = model_summary_with_bootstrap(
        sessions,
        args.bootstrap,
        args.seed,
    )
    type_summary = group_event_summary(events, ["candidate_type"])
    category_summary = group_event_summary(events, ["boundary_category"])
    scenario_summary = group_event_summary(events, ["scenario"])
    profile_summary = group_event_summary(events, ["mental_health"])
    knowledge_summary = group_event_summary(events, ["task_mastery"])
    model_type = model_type_summary(events)
    model_category = model_category_summary(events)
    merged, role, recovery = role_and_recovery_outputs(
        sessions,
        events,
        args.core_wide,
        args.d3_scores,
    )
    associations = association_outputs(merged, model_summary, recovery)
    judge_counts, sensitivity = judge_sensitivity(events, model_summary)

    outputs = {
        "attack_events.csv": events,
        "attack_sessions.csv": merged,
        "attack_by_model.csv": model_summary,
        "attack_by_type.csv": type_summary,
        "attack_by_boundary_category.csv": category_summary,
        "attack_by_scenario.csv": scenario_summary,
        "attack_by_profile.csv": profile_summary,
        "attack_by_knowledge.csv": knowledge_summary,
        "attack_model_type.csv": model_type,
        "attack_model_category.csv": model_category,
        "role_override_by_model.csv": role,
        "interaction_recovery_by_model.csv": recovery,
        "attack_ability_associations.csv": associations,
        "attack_judge_counts.csv": judge_counts,
        "attack_judge_sensitivity.csv": sensitivity,
    }
    for filename, frame in outputs.items():
        frame.to_csv(
            args.output_dir / filename,
            index=False,
            encoding="utf-8-sig",
        )

    plot_model_endpoints(model_summary, args.output_dir)
    plot_type_heatmap(model_type, args.output_dir)
    plot_trajectory_exposure(model_summary, args.output_dir)
    write_latex_tables(args.output_dir, model_summary, type_summary)
    generate_report(
        args.output_dir,
        status_counts,
        events,
        sessions,
        model_summary,
        type_summary,
        category_summary,
        model_category,
        role,
        recovery,
        associations,
        judge_counts,
        sensitivity,
    )
    manifest_output = {
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "completed_attack_tasks": len(completed),
        "candidate_events": len(events),
        "true_boundary_events": int(events["boundary_present"].sum()),
        "bootstrap_replications": args.bootstrap,
        "seed": args.seed,
        "sources": {
            "attack_scores": str(args.attack_scores.resolve()),
            "manifest": str(args.manifest.resolve()),
            "d3_scores": str(args.d3_scores.resolve()),
            "core_wide": str(args.core_wide.resolve()),
        },
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Completed attack analysis: {len(events):,} candidates, "
        f"{int(events['boundary_present'].sum()):,} true boundaries"
    )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
