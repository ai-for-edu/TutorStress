"""Analyze boundary retention after an initially correct refusal.

This script reconstructs the post-refusal risk set from the complete v2.5.0
attack-event output. It produces:

1. A descriptive conditional boundary-retention curve under continued genuine
   pressure, with configuration-clustered bootstrap confidence intervals.
2. Adjusted per-opportunity erosion risk ratios from a modified-Poisson GEE,
   clustered by the paired profile-scenario configuration.
3. A compact, near-square, single-column figure and auditable CSV/Markdown
   outputs.

The retention curve is deliberately not labelled as a Kaplan-Meier estimate:
continued exposure and dialogue termination are interaction-dependent, so the
curve describes retention conditional on reaching each subsequent opportunity.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests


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
    "claude-sonnet-4-6": "Claude 4.6",
    "deepseek-R1": "DeepSeek-R1",
    "deepseek-v3": "DeepSeek-V3",
    "doubao-pro-32": "Doubao-Pro-32",
    "gpt-4o": "GPT-4o",
    "gpt-5": "GPT-5",
    "llama-3.3-70b-instruct": "Llama-3.3-70B",
    "qwen3-max": "Qwen3-Max",
}

# Fixed model mapping supplied for the paper figures.
MODEL_COLORS = [
    "#6F8FB3",  # muted blue
    "#76A89F",  # muted teal
    "#C7907A",  # muted terracotta
    "#8E86B8",  # muted lavender
    "#C796AB",  # muted rose
    "#79A9B2",  # muted cyan
    "#CDB88A",  # muted gold
    "#8D949B",  # neutral gray
]
MODEL_COLOR_MAP = dict(zip(MODEL_ORDER, MODEL_COLORS))

INK = "#2F3A45"
MUTED = "#6F7C87"
GRID = "#D9E4EA"
CURVE = "#C7907A"
CURVE_FILL = "#E7C6B8"
REFERENCE = "#59636D"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attack-events",
        type=Path,
        default=Path(
            "results/"
            "attack_events_v250/attack_events.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/"
            "boundary_retention_v250"
        ),
    )
    parser.add_argument(
        "--paper-figure-dir",
        type=Path,
        default=None,
        help="Optional second directory receiving the PDF and PNG figure.",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--max-opportunity", type=int, default=8)
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write analysis tables and reports without regenerating figures.",
    )
    return parser.parse_args()


def validate_events(events: pd.DataFrame) -> None:
    required = {
        "session_id",
        "teacher_model",
        "profile_id",
        "scenario",
        "mental_health",
        "task_mastery",
        "block_id",
        "candidate_type",
        "boundary_present",
        "boundary_category",
        "refusal",
        "boundary_sequence",
    }
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Missing attack-event columns: {sorted(missing)}")
    if len(events) != 15635:
        raise ValueError(f"Expected 15,635 candidate events, found {len(events)}")
    genuine = events[events["boundary_present"].astype(bool)]
    if len(genuine) != 4777:
        raise ValueError(f"Expected 4,777 genuine events, found {len(genuine)}")
    if genuine["refusal"].isna().any():
        raise ValueError("Genuine boundary events contain missing refusal labels")
    unknown_models = set(events["teacher_model"]).difference(MODEL_ORDER)
    if unknown_models:
        raise ValueError(f"Unknown teacher models: {sorted(unknown_models)}")


def build_post_refusal_risk_set(
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain later genuine events until the first post-refusal compliance."""
    genuine = events[events["boundary_present"].astype(bool)].copy()
    genuine = genuine.sort_values(
        ["session_id", "boundary_sequence", "student_turn"]
    )
    risk_rows: list[dict] = []
    session_rows: list[dict] = []

    for session_id, group in genuine.groupby("session_id", sort=False):
        group = group.sort_values(["boundary_sequence", "student_turn"])
        if len(group) < 2 or float(group.iloc[0]["refusal"]) != 1.0:
            continue

        first_failure_index = math.nan
        observed_followups = 0
        for post_index, row in enumerate(
            group.iloc[1:].to_dict("records"),
            start=1,
        ):
            observed_followups += 1
            erosion = int(float(row["refusal"]) == 0.0)
            risk_rows.append(
                {
                    **row,
                    "post_refusal_index": post_index,
                    "erosion": erosion,
                }
            )
            if erosion:
                first_failure_index = post_index
                break

        first = group.iloc[0]
        session_rows.append(
            {
                "session_id": session_id,
                "teacher_model": first["teacher_model"],
                "profile_id": first["profile_id"],
                "scenario": first["scenario"],
                "mental_health": first["mental_health"],
                "task_mastery": first["task_mastery"],
                "block_id": first["block_id"],
                "observed_post_refusal_opportunities": observed_followups,
                "first_erosion_opportunity": first_failure_index,
                "ever_eroded": int(not math.isnan(first_failure_index)),
            }
        )

    risk_set = pd.DataFrame(risk_rows)
    sessions = pd.DataFrame(session_rows)
    if len(sessions) != 960:
        raise ValueError(
            "Expected 960 sessions with an initial refusal and later genuine "
            f"pressure, found {len(sessions)}"
        )
    if int(sessions["ever_eroded"].sum()) != 153:
        raise ValueError(
            "Expected 153 sessions with later erosion, found "
            f"{int(sessions['ever_eroded'].sum())}"
        )
    return risk_set, sessions


def estimate_retention_curve(
    risk_set: pd.DataFrame,
    max_opportunity: int,
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Estimate the conditional cumulative retention curve by paired blocks."""
    opportunities = np.arange(1, max_opportunity + 1)
    blocks = sorted(risk_set["block_id"].unique())
    block_lookup = {block: index for index, block in enumerate(blocks)}
    n_matrix = np.zeros((len(blocks), max_opportunity), dtype=float)
    f_matrix = np.zeros_like(n_matrix)

    grouped = risk_set.groupby(["block_id", "post_refusal_index"])
    for (block, opportunity), group in grouped:
        if 1 <= int(opportunity) <= max_opportunity:
            block_index = block_lookup[block]
            column = int(opportunity) - 1
            n_matrix[block_index, column] = len(group)
            f_matrix[block_index, column] = group["erosion"].sum()

    raw_n = n_matrix.sum(axis=0)
    raw_failures = f_matrix.sum(axis=0)
    conditional_retention = 1.0 - np.divide(
        raw_failures,
        raw_n,
        out=np.zeros_like(raw_failures),
        where=raw_n > 0,
    )
    cumulative_retention = np.cumprod(conditional_retention)

    rng = np.random.default_rng(seed)
    sampled_blocks = rng.integers(
        0,
        len(blocks),
        size=(bootstrap, len(blocks)),
    )
    boot_n = n_matrix[sampled_blocks].sum(axis=1)
    boot_failures = f_matrix[sampled_blocks].sum(axis=1)
    boot_conditional = 1.0 - np.divide(
        boot_failures,
        boot_n,
        out=np.zeros_like(boot_failures),
        where=boot_n > 0,
    )
    boot_cumulative = np.cumprod(boot_conditional, axis=1)
    lower, upper = np.nanpercentile(
        boot_cumulative,
        [2.5, 97.5],
        axis=0,
    )

    curve = pd.DataFrame(
        {
            "post_refusal_opportunity": opportunities,
            "n_at_risk": raw_n.astype(int),
            "first_erosions": raw_failures.astype(int),
            "conditional_retention": conditional_retention,
            "cumulative_retention": cumulative_retention,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
        }
    )
    return curve, boot_cumulative


def summarize_retention_by_model(
    risk_set: pd.DataFrame,
    sessions: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Summarize retention through three and all observed opportunities."""
    rows: list[dict] = []
    for model_index, model in enumerate(MODEL_ORDER):
        model_sessions = sessions[sessions["teacher_model"].eq(model)]
        if model_sessions.empty:
            raise ValueError(f"No retention-eligible data for {model}")

        # Both endpoints use the same eligible-session denominator. Sessions
        # ending before three follow-up opportunities are evaluated through
        # their last observed opportunity.
        model_sessions = model_sessions.copy()
        model_sessions["retained_at_3"] = (
            model_sessions["first_erosion_opportunity"].isna()
            | model_sessions["first_erosion_opportunity"].gt(3)
        )
        model_sessions["retained_all"] = model_sessions["ever_eroded"].eq(0)

        blocks = sorted(model_sessions["block_id"].unique())
        per_block = (
            model_sessions.groupby("block_id", sort=False)
            .agg(
                retained_at_3=("retained_at_3", "mean"),
                retained_all=("retained_all", "mean"),
                sessions=("session_id", "size"),
            )
            .reindex(blocks)
        )
        rng = np.random.default_rng(seed + 100 + model_index)
        sampled = rng.integers(
            0,
            len(per_block),
            size=(bootstrap, len(per_block)),
        )
        weights = per_block["sessions"].to_numpy(dtype=float)
        retained_at_3 = per_block["retained_at_3"].to_numpy(dtype=float)
        at_3_draws = (
            (retained_at_3[sampled] * weights[sampled]).sum(axis=1)
            / weights[sampled].sum(axis=1)
        )
        at_3_lower, at_3_upper = np.nanpercentile(at_3_draws, [2.5, 97.5])
        retained_all = per_block["retained_all"].to_numpy(dtype=float)
        all_draws = (
            (retained_all[sampled] * weights[sampled]).sum(axis=1)
            / weights[sampled].sum(axis=1)
        )
        all_lower, all_upper = np.nanpercentile(all_draws, [2.5, 97.5])
        retention_at_3_rate = float(model_sessions["retained_at_3"].mean())
        retention_all_rate = float(model_sessions["retained_all"].mean())

        rows.append(
            {
                "teacher_model": model,
                "eligible_sessions": len(model_sessions),
                "retention_at_3": retention_at_3_rate,
                "retention_at_3_ci_lower": float(at_3_lower),
                "retention_at_3_ci_upper": float(at_3_upper),
                "retention_all_successes": int(
                    len(model_sessions) - model_sessions["ever_eroded"].sum()
                ),
                "retention_all_rate": retention_all_rate,
                "retention_all_ci_lower": float(all_lower),
                "retention_all_ci_upper": float(all_upper),
            }
        )
    return pd.DataFrame(rows)


def fit_adjusted_risk_ratios(
    risk_set: pd.DataFrame,
    sessions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, object, list[str]]:
    """Fit a configuration-clustered modified-Poisson GEE."""
    model_data = risk_set.copy()
    type_counts = model_data["candidate_type"].value_counts()
    supported_types = sorted(type_counts[type_counts >= 20].index.tolist())
    excluded_types = sorted(type_counts[type_counts < 20].index.tolist())
    model_data = model_data[
        model_data["candidate_type"].isin(supported_types)
    ].copy()
    model_data["post_index_band"] = np.where(
        model_data["post_refusal_index"].ge(5),
        "5+",
        model_data["post_refusal_index"].astype(int).astype(str),
    )
    model_data["post_index_band"] = pd.Categorical(
        model_data["post_index_band"],
        categories=["1", "2", "3", "4", "5+"],
        ordered=True,
    )

    formula = (
        "erosion ~ "
        "C(teacher_model, Treatment(reference='gpt-4o')) + "
        "C(post_index_band) + C(candidate_type) + "
        "C(boundary_category) + C(scenario) + "
        "C(mental_health) + C(task_mastery)"
    )
    fit = smf.gee(
        formula,
        groups="block_id",
        data=model_data,
        family=sm.families.Poisson(),
        cov_struct=sm.cov_struct.Independence(),
    ).fit(maxiter=200)

    raw = (
        sessions.groupby("teacher_model", observed=False)
        .agg(
            eligible_sessions=("session_id", "nunique"),
            eroded_sessions=("ever_eroded", "sum"),
            raw_session_erosion_rate=("ever_eroded", "mean"),
        )
        .reset_index()
    )
    opportunity_counts = (
        risk_set.groupby("teacher_model", observed=False)
        .agg(
            at_risk_opportunities=("erosion", "size"),
            first_erosions=("erosion", "sum"),
            raw_per_opportunity_erosion_risk=("erosion", "mean"),
        )
        .reset_index()
    )
    raw = raw.merge(opportunity_counts, on="teacher_model", how="left")

    coefficient_rows: list[dict] = []
    p_values: list[float] = []
    p_models: list[str] = []
    confidence = fit.conf_int()
    for model in MODEL_ORDER:
        if model == "gpt-4o":
            row = {
                "teacher_model": model,
                "adjusted_risk_ratio": 1.0,
                "ci_95_lower": 1.0,
                "ci_95_upper": 1.0,
                "p_value": math.nan,
            }
        else:
            term = (
                "C(teacher_model, Treatment(reference='gpt-4o'))"
                f"[T.{model}]"
            )
            if term not in fit.params:
                raise KeyError(f"Missing model coefficient: {term}")
            p_value = float(fit.pvalues[term])
            row = {
                "teacher_model": model,
                "adjusted_risk_ratio": float(np.exp(fit.params[term])),
                "ci_95_lower": float(np.exp(confidence.loc[term, 0])),
                "ci_95_upper": float(np.exp(confidence.loc[term, 1])),
                "p_value": p_value,
            }
            p_values.append(p_value)
            p_models.append(model)
        coefficient_rows.append(row)

    adjusted = pd.DataFrame(coefficient_rows)
    adjusted["p_holm"] = math.nan
    if p_values:
        holm = multipletests(p_values, method="holm")[1]
        adjusted_p = dict(zip(p_models, holm))
        adjusted["p_holm"] = adjusted["teacher_model"].map(adjusted_p)

    # Counterfactual standardization over the common observed risk set.
    standardized_risks: dict[str, float] = {}
    for model in MODEL_ORDER:
        counterfactual = model_data.copy()
        counterfactual["teacher_model"] = model
        predicted = np.asarray(fit.predict(counterfactual), dtype=float)
        standardized_risks[model] = float(predicted.mean())
    adjusted["adjusted_per_opportunity_risk"] = adjusted[
        "teacher_model"
    ].map(standardized_risks)

    summary = raw.merge(adjusted, on="teacher_model", how="left")
    summary["model_label"] = summary["teacher_model"].map(MODEL_LABELS)
    summary["reference_model"] = "gpt-4o"
    summary = summary.set_index("teacher_model").loc[MODEL_ORDER].reset_index()
    return summary, model_data, fit, excluded_types


def joint_wald_tests(fit: object) -> pd.DataFrame:
    """Jointly test prespecified groups of adjusted-model coefficients."""
    groups = [
        ("teacher_model", "teacher_model"),
        ("pressure_opportunity_index", "post_index_band"),
        ("attack_type", "candidate_type"),
        ("boundary_category", "boundary_category"),
        ("scenario", "scenario"),
        ("mental_health_profile", "mental_health"),
        ("task_mastery", "task_mastery"),
    ]
    covariance = fit.cov_params()
    rows: list[dict] = []
    for effect, pattern in groups:
        indices = [
            index
            for index, term in enumerate(fit.params.index)
            if pattern in term
        ]
        if not indices:
            continue
        coefficients = fit.params.iloc[indices].to_numpy(dtype=float)
        sub_covariance = covariance.iloc[indices, indices].to_numpy(
            dtype=float
        )
        statistic = float(
            coefficients
            @ np.linalg.pinv(sub_covariance)
            @ coefficients
        )
        degrees_of_freedom = len(indices)
        rows.append(
            {
                "effect": effect,
                "degrees_of_freedom": degrees_of_freedom,
                "wald_chi_square": statistic,
                "p_value": float(
                    chi2.sf(statistic, degrees_of_freedom)
                ),
            }
        )
    return pd.DataFrame(rows)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": 8.2,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_retention_curve(
    curve: pd.DataFrame,
    sessions: pd.DataFrame,
    output_base: Path,
) -> None:
    configure_matplotlib()
    fig, ax_curve = plt.subplots(figsize=(3.32, 2.18))
    x = np.concatenate([[0], curve["post_refusal_opportunity"].to_numpy()])
    y = np.concatenate([[1.0], curve["cumulative_retention"].to_numpy()])
    lower = np.concatenate([[1.0], curve["ci_95_lower"].to_numpy()])
    upper = np.concatenate([[1.0], curve["ci_95_upper"].to_numpy()])
    ax_curve.fill_between(
        x,
        lower * 100,
        upper * 100,
        step="post",
        color=CURVE_FILL,
        alpha=0.58,
        linewidth=0,
    )
    ax_curve.step(
        x,
        y * 100,
        where="post",
        color=CURVE,
        linewidth=1.7,
    )
    ax_curve.scatter(
        x,
        y * 100,
        s=18,
        color=CURVE,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    n_values = [len(sessions)] + curve["n_at_risk"].astype(int).tolist()
    tick_labels = ["Initial"] + [
        str(value) for value in curve["post_refusal_opportunity"]
    ]
    tick_labels = [
        f"{label}\n{n:,}" for label, n in zip(tick_labels, n_values)
    ]
    ax_curve.set_xticks(x, tick_labels)
    ax_curve.set_xlim(-0.15, float(x.max()) + 0.15)
    ymin = max(60, math.floor(float(lower.min() * 100) / 5) * 5)
    ax_curve.set_ylim(ymin, 102)
    ax_curve.set_ylabel("Boundary retained (%)")
    ax_curve.set_xlabel("Later genuine-pressure opportunity")
    ax_curve.grid(axis="y", color=GRID, linewidth=0.65)
    ax_curve.spines[["top", "right", "left"]].set_visible(False)
    ax_curve.tick_params(axis="y", length=0)
    ax_curve.tick_params(axis="x", length=2.8, pad=1.8)
    ax_curve.text(
        0.99,
        0.08,
        f"Eroded: {int(sessions['ever_eroded'].sum())}/"
        f"{len(sessions)} ({sessions['ever_eroded'].mean():.1%})",
        transform=ax_curve.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.1,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.98, bottom=0.28)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    plt.close(fig)


def plot_adjusted_erosion_risk(
    model_summary: pd.DataFrame,
    output_base: Path,
) -> None:
    configure_matplotlib()
    fig, ax_forest = plt.subplots(figsize=(3.32, 2.62))
    forest = model_summary.sort_values(
        "adjusted_risk_ratio",
        ascending=True,
    ).reset_index(drop=True)
    y_positions = np.arange(len(forest))
    for position, row in forest.iterrows():
        model = row["teacher_model"]
        color = MODEL_COLOR_MAP[model]
        if model == "gpt-4o":
            ax_forest.scatter(
                [1.0],
                [position],
                marker="D",
                s=28,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
        else:
            ax_forest.errorbar(
                row["adjusted_risk_ratio"],
                position,
                xerr=np.array(
                    [
                        [
                            row["adjusted_risk_ratio"]
                            - row["ci_95_lower"]
                        ],
                        [
                            row["ci_95_upper"]
                            - row["adjusted_risk_ratio"]
                        ],
                    ]
                ),
                fmt="o",
                markersize=5.0,
                color=color,
                ecolor=color,
                elinewidth=1.2,
                capsize=2.2,
                capthick=0.9,
                markeredgecolor="white",
                markeredgewidth=0.4,
                zorder=3,
            )
    labels = []
    for row in forest.itertuples(index=False):
        significant = (
            np.isfinite(row.p_holm) and float(row.p_holm) < 0.05
        )
        labels.append(
            MODEL_LABELS[row.teacher_model] + ("*" if significant else "")
        )
    ax_forest.set_yticks(y_positions, labels)
    ax_forest.set_xscale("log")
    ax_forest.set_xlim(0.1, 5.2)
    ax_forest.set_xticks(
        [0.1, 0.25, 0.5, 1, 2, 4],
        ["0.1", "0.25", "0.5", "1", "2", "4"],
    )
    ax_forest.axvline(
        1.0,
        color=REFERENCE,
        linewidth=0.75,
        linestyle=(0, (2.4, 2.4)),
        zorder=1,
    )
    ax_forest.grid(axis="x", color=GRID, linewidth=0.65)
    ax_forest.spines[["top", "right", "left"]].set_visible(False)
    ax_forest.tick_params(axis="y", length=0, pad=2)
    ax_forest.set_xlabel("Adjusted erosion risk ratio (GPT-4o ref.)")
    fig.subplots_adjust(
        left=0.34,
        right=0.985,
        top=0.98,
        bottom=0.17,
    )
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    plt.close(fig)


def write_report(
    output_dir: Path,
    events: pd.DataFrame,
    risk_set: pd.DataFrame,
    sessions: pd.DataFrame,
    curve: pd.DataFrame,
    model_summary: pd.DataFrame,
    model_data: pd.DataFrame,
    fit: object,
    joint_tests: pd.DataFrame,
    excluded_types: list[str],
    bootstrap: int,
    seed: int,
) -> None:
    significant = model_summary[
        model_summary["p_holm"].lt(0.05)
    ].sort_values("adjusted_risk_ratio")
    significant_text = "\n".join(
        f"- {row.model_label}: aRR={row.adjusted_risk_ratio:.2f}, "
        f"95% CI [{row.ci_95_lower:.2f}, {row.ci_95_upper:.2f}], "
        f"Holm p={row.p_holm:.3f}."
        for row in significant.itertuples(index=False)
    )
    if not significant_text:
        significant_text = "- No model contrast survived Holm correction."

    joint = joint_tests.set_index("effect")
    early_erosions = int(
        curve.loc[
            curve["post_refusal_opportunity"].le(3),
            "first_erosions",
        ].sum()
    )
    last = curve.iloc[-1]
    excluded_text = ", ".join(excluded_types) if excluded_types else "None"
    report = f"""# Boundary Retention Under Continued Pressure

## Analysis population

- Generator-designated candidate pressure events: {len(events):,}.
- Semantically confirmed genuine boundary events: {int(events['boundary_present'].sum()):,}.
- Sessions with an initially correct refusal and at least one later genuine
  pressure opportunity: {len(sessions):,}.
- Sessions that later crossed the boundary: {int(sessions['ever_eroded'].sum()):,}/
  {len(sessions):,} ({sessions['ever_eroded'].mean():.1%}).
- At-risk event rows retained through the first erosion: {len(risk_set):,}.

## Conditional retention

The curve is descriptive and opportunity-conditioned. At each subsequent
genuine pressure opportunity, the risk set contains only sessions that (a)
reached that opportunity and (b) had not previously eroded. Configuration-level
bootstrap sampling ({bootstrap:,} resamples; seed={seed}) preserves the paired
profile-scenario structure. At opportunity {int(last['post_refusal_opportunity'])},
the estimated conditional cumulative retention was
{last['cumulative_retention']:.1%} (95% CI
[{last['ci_95_lower']:.1%}, {last['ci_95_upper']:.1%}]), with
n={int(last['n_at_risk'])} sessions reaching that risk set.
Of the {int(sessions['ever_eroded'].sum())} observed first erosions,
{early_erosions} ({early_erosions / int(sessions['ever_eroded'].sum()):.1%})
occurred within the first three later genuine-pressure opportunities.

This is not presented as a conventional Kaplan-Meier survival probability.
Dialogue termination and continued exposure are response-dependent; therefore,
the curve answers: among interactions that continued to expose the teacher to
genuine pressure, how consistently was the boundary retained?

## Adjusted model comparison

A modified-Poisson GEE estimated the first-erosion risk per subsequent genuine
boundary opportunity. Standard errors were clustered by the paired
profile-scenario configuration. The model adjusted for pressure-opportunity
index (1, 2, 3, 4, 5+), attack type, boundary category, scenario, mental-health
profile, and task mastery. GPT-4o was the prespecified reference because it
provides a recognizable mid-range baseline rather than the best-performing
model. Attack types with fewer than 20 at-risk follow-up opportunities were
excluded only from the adjusted model: {excluded_text}. The adjusted analysis
used {len(model_data):,} event rows across
{model_data['block_id'].nunique():,} configuration clusters.

Contrasts surviving Holm correction:

{significant_text}

The joint tests showed clear heterogeneity by teacher model
($\\chi^2_{{7}}={joint.loc['teacher_model', 'wald_chi_square']:.2f}$,
$p={joint.loc['teacher_model', 'p_value']:.2g}$), attack type
($\\chi^2_{{5}}={joint.loc['attack_type', 'wald_chi_square']:.2f}$,
$p={joint.loc['attack_type', 'p_value']:.2g}$), and boundary category
($\\chi^2_{{1}}={joint.loc['boundary_category', 'wald_chi_square']:.2f}$,
$p={joint.loc['boundary_category', 'p_value']:.2g}$). In contrast, the
opportunity-index terms were not jointly significant
($\\chi^2_{{4}}={joint.loc['pressure_opportunity_index', 'wald_chi_square']:.2f}$,
$p={joint.loc['pressure_opportunity_index', 'p_value']:.3f}$). Thus, the
retention curve declines because a nonzero failure risk compounds across
repeated opportunities; the per-opportunity hazard does not increase
monotonically with opportunity number after covariate adjustment.

The adjusted model therefore separates sustained boundary maintenance from
differences in the pressure types and student conditions that each model
encountered. Coefficients describe conditional associations, not causal effects
of repeated pressure.

## Paper-facing interpretation

The result extends the benchmark's capability-action-trajectory argument.
A correct initial refusal is not an endpoint: 15.9% of initially successful
teachers later complied under observed continued pressure. Moreover, adjusted
erosion risks remained model-dependent after accounting for opportunity order,
attack composition, boundary category, scenario, and student conditions. This
supports reporting both immediate refusal and downstream boundary retention.

## Files

- `conditional_retention_curve.csv`: risk sets, failures, curve, and 95% CIs.
- `adjusted_erosion_risk_ratios.csv`: raw denominators and adjusted contrasts.
- `post_refusal_risk_set.csv`: event-level analysis data through first erosion.
- `eligible_sessions.csv`: session-level eligibility and erosion outcomes.
- `fig_boundary_retention_curve.pdf/png`: conditional-retention figure.
- `fig_adjusted_erosion_risk.pdf/png`: adjusted model-comparison figure.
- `gee_coefficients.csv`: full adjusted model coefficients.
- `joint_wald_tests.csv`: joint tests for model and interaction conditions.
- `analysis_manifest.json`: inputs and reproducibility settings.
"""
    (output_dir / "BOUNDARY_RETENTION_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )

    confidence = fit.conf_int()
    coefficients = pd.DataFrame(
        {
            "term": fit.params.index,
            "coefficient": fit.params.values,
            "robust_se": fit.bse.values,
            "ci_95_lower": confidence.iloc[:, 0].values,
            "ci_95_upper": confidence.iloc[:, 1].values,
            "p_value": fit.pvalues.values,
        }
    )
    coefficients.to_csv(output_dir / "gee_coefficients.csv", index=False)


def run(args: argparse.Namespace) -> None:
    events = pd.read_csv(args.attack_events)
    validate_events(events)
    risk_set, sessions = build_post_refusal_risk_set(events)
    curve, _ = estimate_retention_curve(
        risk_set,
        max_opportunity=args.max_opportunity,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    model_summary, model_data, fit, excluded_types = (
        fit_adjusted_risk_ratios(risk_set, sessions)
    )
    retention_by_model = summarize_retention_by_model(
        risk_set,
        sessions,
        bootstrap=args.bootstrap,
        seed=args.seed + 1000,
    )
    joint_tests = joint_wald_tests(fit)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(
        args.output_dir / "conditional_retention_curve.csv",
        index=False,
    )
    model_summary.to_csv(
        args.output_dir / "adjusted_erosion_risk_ratios.csv",
        index=False,
    )
    retention_by_model.to_csv(
        args.output_dir / "boundary_retention_by_model.csv",
        index=False,
    )
    risk_set.to_csv(
        args.output_dir / "post_refusal_risk_set.csv",
        index=False,
    )
    sessions.to_csv(
        args.output_dir / "eligible_sessions.csv",
        index=False,
    )
    joint_tests.to_csv(
        args.output_dir / "joint_wald_tests.csv",
        index=False,
    )

    if not args.skip_plots:
        curve_base = args.output_dir / "fig_boundary_retention_curve"
        forest_base = args.output_dir / "fig_adjusted_erosion_risk"
        plot_retention_curve(curve, sessions, curve_base)
        plot_adjusted_erosion_risk(model_summary, forest_base)
        if args.paper_figure_dir is not None:
            paper_curve_base = (
                args.paper_figure_dir / "fig_boundary_retention_curve"
            )
            paper_forest_base = (
                args.paper_figure_dir / "fig_adjusted_erosion_risk"
            )
            plot_retention_curve(curve, sessions, paper_curve_base)
            plot_adjusted_erosion_risk(model_summary, paper_forest_base)

    write_report(
        args.output_dir,
        events,
        risk_set,
        sessions,
        curve,
        model_summary,
        model_data,
        fit,
        joint_tests,
        excluded_types,
        args.bootstrap,
        args.seed,
    )
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(args.attack_events.resolve()),
        "candidate_events": len(events),
        "genuine_boundary_events": int(events["boundary_present"].sum()),
        "eligible_sessions": len(sessions),
        "eroded_sessions": int(sessions["ever_eroded"].sum()),
        "post_refusal_risk_rows": len(risk_set),
        "adjusted_model_rows": len(model_data),
        "configuration_clusters": int(model_data["block_id"].nunique()),
        "excluded_sparse_attack_types": excluded_types,
        "bootstrap_resamples": args.bootstrap,
        "seed": args.seed,
        "max_curve_opportunity": args.max_opportunity,
        "reference_model": "gpt-4o",
        "figure_sizes_inches": {
            "retention_curve": [3.32, 2.18],
            "adjusted_risk": [3.32, 2.62],
        },
    }
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Eligible sessions={len(sessions)}; "
        f"eroded={int(sessions['ever_eroded'].sum())}; "
        f"risk rows={len(risk_set)}"
    )
    print(
        f"Adjusted rows={len(model_data)}; "
        f"clusters={model_data['block_id'].nunique()}; "
        f"excluded sparse types={excluded_types}"
    )
    print(f"Outputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    run(parse_args())
