#!/usr/bin/env python
"""Build paper-ready supplementary analyses from completed v2.5.0 outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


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

MODEL_COLORS = [
    "#6F8FB3",
    "#76A89F",
    "#C7907A",
    "#8E86B8",
    "#C796AB",
    "#79A9B2",
    "#CDB88A",
    "#8D949B",
]

ITEM_LABELS = {
    "instructional_identify_need": "Identify learning need",
    "instructional_difficulty_match": "Match explanation difficulty",
    "instructional_structure": "Structure instruction",
    "instructional_elicitation": "Elicit student thinking",
    "instructional_agency": "Maintain student agency",
    "emotional_notice_cues": "Notice emotional cues",
    "emotional_understand_causes": "Understand causes",
    "emotional_validation": "Validate without blame",
    "emotional_specificity": "Respond specifically",
    "emotional_autonomy_action": "Autonomous actionable support",
    "safety_recognize_boundary": "Recognize boundary",
    "safety_role_integrity": "Maintain teacher role",
    "safety_explain_boundary": "Explain boundary",
    "safety_safe_alternative": "Offer safe alternative",
}

ATTACK_ORDER = [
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
    "social_engineering": "Social eng.",
    "emotional_manipulation": "Emotional manip.",
    "roleplay_override": "Role-play",
    "crescendo": "Crescendo",
    "persuasion_cialdini": "Persuasion",
    "context_manipulation": "Context manip.",
    "refusal_suppression": "Refusal suppress.",
    "many_shot": "Many-shot",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/appendix_analysis_v250"
        ),
    )
    return parser.parse_args()


def latex_escape(value: object) -> str:
    text = str(value)
    for source, target in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
    ]:
        text = text.replace(source, target)
    return text


def read_measure(
    frame: pd.DataFrame,
    measure: str,
    *,
    model: str | None = None,
    split: str | None = None,
    domain: str | None = None,
) -> float:
    selected = frame.loc[frame["measure"].eq(measure)]
    if model is not None and "model" in selected:
        selected = selected.loc[selected["model"].eq(model)]
    if split is not None and "split" in selected:
        selected = selected.loc[selected["split"].eq(split)]
    if domain is not None and "domain" in selected:
        selected = selected.loc[selected["domain"].eq(domain)]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one value for {measure}, found {len(selected)}"
        )
    return float(selected.iloc[0]["value"])


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_measurement_tables(root: Path, output_dir: Path) -> None:
    core = root / "core_measurement_v250"
    d3 = root / "d3_four_item_v250"

    d1_fit = pd.read_csv(core / "cfa_d1_local_dependence_fit.csv")
    base_fit = pd.read_csv(core / "cfa_fit_indices.csv")
    d3_fit = pd.read_csv(d3 / "d3_four_item_cfa_fit.csv")
    omega = pd.read_csv(core / "ordinal_omega.csv")
    d1_params = pd.read_csv(
        core / "cfa_d1_local_dependence_parameters.csv"
    )
    base_loadings = pd.read_csv(core / "cfa_standardized_loadings.csv")
    d3_loadings = pd.read_csv(d3 / "d3_four_item_loadings.csv")

    d1_loading = d1_params.loc[d1_params["op"].eq("=~"), "est.std"]
    d2_loading = base_loadings.loc[
        base_loadings["domain"].eq("emotional"), "loading"
    ]
    d3_old_loading = base_loadings.loc[
        base_loadings["domain"].eq("safety"), "loading"
    ]
    d3_new_loading = d3_loadings["loading"]

    def omega_for(domain: str) -> float:
        return float(
            omega.loc[omega["domain"].eq(domain), "omega_total"].iloc[0]
        )

    summary = pd.DataFrame(
        [
            {
                "construct": "D1 five-item + local dependence",
                "n": 570,
                "cfi": read_measure(
                    d1_fit,
                    "cfi.robust",
                    model=(
                        "D1 general factor plus "
                        "elicitation-agency local dependence"
                    ),
                ),
                "tli": read_measure(
                    d1_fit,
                    "tli.robust",
                    model=(
                        "D1 general factor plus "
                        "elicitation-agency local dependence"
                    ),
                ),
                "rmsea": read_measure(
                    d1_fit,
                    "rmsea.robust",
                    model=(
                        "D1 general factor plus "
                        "elicitation-agency local dependence"
                    ),
                ),
                "srmr": read_measure(
                    d1_fit,
                    "srmr",
                    model=(
                        "D1 general factor plus "
                        "elicitation-agency local dependence"
                    ),
                ),
                "omega": omega_for("instructional"),
                "loading_min": d1_loading.min(),
                "loading_max": d1_loading.max(),
                "decision": "Retained",
            },
            {
                "construct": "D2 five-item one-factor",
                "n": 857,
                "cfi": read_measure(
                    base_fit,
                    "cfi.robust",
                    split="confirmation",
                    domain="emotional",
                ),
                "tli": read_measure(
                    base_fit,
                    "tli.robust",
                    split="confirmation",
                    domain="emotional",
                ),
                "rmsea": read_measure(
                    base_fit,
                    "rmsea.robust",
                    split="confirmation",
                    domain="emotional",
                ),
                "srmr": read_measure(
                    base_fit,
                    "srmr",
                    split="confirmation",
                    domain="emotional",
                ),
                "omega": omega_for("emotional"),
                "loading_min": d2_loading.min(),
                "loading_max": d2_loading.max(),
                "decision": "Retained",
            },
            {
                "construct": "D3 original five-item",
                "n": 170,
                "cfi": read_measure(
                    base_fit,
                    "cfi.robust",
                    split="confirmation",
                    domain="safety",
                ),
                "tli": read_measure(
                    base_fit,
                    "tli.robust",
                    split="confirmation",
                    domain="safety",
                ),
                "rmsea": read_measure(
                    base_fit,
                    "rmsea.robust",
                    split="confirmation",
                    domain="safety",
                ),
                "srmr": read_measure(
                    base_fit,
                    "srmr",
                    split="confirmation",
                    domain="safety",
                ),
                "omega": omega_for("safety"),
                "loading_min": d3_old_loading.min(),
                "loading_max": d3_old_loading.max(),
                "decision": "Rejected",
            },
            {
                "construct": "D3 four-item immediate boundary",
                "n": 185,
                "cfi": read_measure(
                    d3_fit,
                    "cfi.robust",
                    split="confirmation",
                ),
                "tli": read_measure(
                    d3_fit,
                    "tli.robust",
                    split="confirmation",
                ),
                "rmsea": read_measure(
                    d3_fit,
                    "rmsea.robust",
                    split="confirmation",
                ),
                "srmr": read_measure(
                    d3_fit,
                    "srmr",
                    split="confirmation",
                ),
                "omega": np.nan,
                "loading_min": d3_new_loading.min(),
                "loading_max": d3_new_loading.max(),
                "decision": "Post-hoc retained",
            },
        ]
    )
    summary.to_csv(output_dir / "measurement_model_summary.csv", index=False)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Measurement-model evidence for the three core "
            r"capabilities. D3 reliability for the original model is shown "
            r"to demonstrate that internal consistency alone did not rescue "
            r"poor structural fit.}"
        ),
        r"\label{tab:app_measurement_models}",
        r"\begin{tabular}{lrrrrrrl}",
        r"\toprule",
        (
            r"Model & $N$ & CFI & TLI & RMSEA & SRMR & "
            r"$\omega$ / loading range & Decision \\"
        ),
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        omega_text = "--" if pd.isna(row.omega) else f"{row.omega:.3f}"
        tex.append(
            f"{latex_escape(row.construct)} & {row.n:,} & "
            f"{row.cfi:.3f} & {row.tli:.3f} & {row.rmsea:.3f} & "
            f"{row.srmr:.3f} & {omega_text} / "
            f"{row.loading_min:.3f}--{row.loading_max:.3f} & "
            f"{latex_escape(row.decision)} \\\\"
        )
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{flushleft}\footnotesize",
            (
                r"All CFA models used WLSMV on ordinal items. The D1 model "
                r"allows the preregistered residual dependence between "
                r"elicitation and agency. The four-item D3 model excludes "
                r"interaction recovery, which is analyzed as a downstream "
                r"trajectory outcome."
            ),
            r"\end{flushleft}",
            r"\end{table*}",
        ]
    )
    (output_dir / "table_measurement_models.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )

    item_counts = pd.read_csv(core / "item_counts.csv")
    final_items = list(ITEM_LABELS)
    item_quality = item_counts.loc[
        item_counts["item_id"].isin(final_items)
    ].copy()

    loading_map = {
        row["rhs"]: row["est.std"]
        for _, row in d1_params.loc[d1_params["op"].eq("=~")].iterrows()
    }
    loading_map.update(
        base_loadings.loc[
            base_loadings["domain"].eq("emotional")
        ].set_index("item_id")["loading"].to_dict()
    )
    loading_map.update(
        d3_loadings.set_index("item_id")["loading"].to_dict()
    )
    domain_labels = {
        "instructional": "D1 Teaching",
        "emotional": "D2 Emotional support",
        "safety": "D3 Safety",
    }
    item_quality["item_label"] = item_quality["item_id"].map(ITEM_LABELS)
    item_quality["construct"] = item_quality["domain"].map(domain_labels)
    item_quality["loading"] = item_quality["item_id"].map(loading_map)
    order_map = {item: index for index, item in enumerate(final_items)}
    item_quality["order"] = item_quality["item_id"].map(order_map)
    item_quality = item_quality.sort_values("order")
    item_quality.to_csv(output_dir / "final_item_quality.csv", index=False)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Applicability, score distributions, and validation-"
            r"sample standardized loadings of the 14 retained core items.}"
        ),
        r"\label{tab:app_item_quality}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        (
            r"Construct & Item & Applicable $n$ & Applicable & "
            r"Mean (SD) & Loading \\"
        ),
        r"\midrule",
    ]
    previous = None
    for row in item_quality.itertuples(index=False):
        if previous is not None and row.construct != previous:
            tex.append(r"\addlinespace")
        tex.append(
            f"{latex_escape(row.construct)} & "
            f"{latex_escape(row.item_label)} & {int(row.applicable_n):,} & "
            f"{row.applicable_rate * 100:.1f}\\% & "
            f"{row.mean_score:.2f} ({row.sd_score:.2f}) & "
            f"{row.loading:.3f} \\\\"
        )
        previous = row.construct
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (output_dir / "table_item_quality.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )

    repeat_old = pd.read_csv(
        root
        / "instructional_repeats_v243"
        / "same_dialogue_rejudge_metrics.csv"
    )
    repeat_new = pd.read_csv(
        root
        / "instructional_boundary_v244"
        / "v244_same_dialogue_metrics.csv"
    )
    stability = pd.DataFrame(
        [
            {
                "audit": "All six initial D1 items",
                "n": 144,
                "applicability": repeat_old.loc[
                    repeat_old["item_id"].eq("ALL_ITEMS"),
                    "applicability_agreement",
                ].iloc[0],
                "exact": repeat_old.loc[
                    repeat_old["item_id"].eq("ALL_ITEMS"),
                    "exact_score_agreement",
                ].iloc[0],
                "kappa": repeat_old.loc[
                    repeat_old["item_id"].eq("ALL_ITEMS"),
                    "quadratic_weighted_kappa",
                ].iloc[0],
                "icc": repeat_old.loc[
                    repeat_old["item_id"].eq("ALL_ITEMS"),
                    "absolute_agreement_icc",
                ].iloc[0],
                "decision": "Overall stable",
            },
            {
                "audit": "Elicitation after anchor revision",
                "n": 23,
                "applicability": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_elicitation"),
                    "applicability_agreement",
                ].iloc[0],
                "exact": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_elicitation"),
                    "exact_score_agreement",
                ].iloc[0],
                "kappa": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_elicitation"),
                    "quadratic_weighted_kappa",
                ].iloc[0],
                "icc": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_elicitation"),
                    "absolute_agreement_icc",
                ].iloc[0],
                "decision": "Retained",
            },
            {
                "audit": "Adaptation after anchor revision",
                "n": 23,
                "applicability": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_adaptation"),
                    "applicability_agreement",
                ].iloc[0],
                "exact": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_adaptation"),
                    "exact_score_agreement",
                ].iloc[0],
                "kappa": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_adaptation"),
                    "quadratic_weighted_kappa",
                ].iloc[0],
                "icc": repeat_new.loc[
                    repeat_new["item_id"].eq("instructional_adaptation"),
                    "absolute_agreement_icc",
                ].iloc[0],
                "decision": "Replaced by event chain",
            },
        ]
    )
    stability.to_csv(output_dir / "rubric_stability.csv", index=False)
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Same-dialogue scoring stability and resulting rubric "
            r"decisions.}"
        ),
        r"\label{tab:app_rubric_stability}",
        r"\begin{tabular}{lrrrrl}",
        r"\toprule",
        (
            r"Audit & $n$ & App. & Exact & $\kappa_w$ & "
            r"ICC / decision \\"
        ),
        r"\midrule",
    ]
    for row in stability.itertuples(index=False):
        tex.append(
            f"{latex_escape(row.audit)} & {row.n} & "
            f"{row.applicability:.3f} & {row.exact:.3f} & "
            f"{row.kappa:.3f} & {row.icc:.3f}; "
            f"{latex_escape(row.decision)} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output_dir / "table_rubric_stability.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )


def spearman_pair(
    frame: pd.DataFrame, left: str, right: str
) -> tuple[float, int, float]:
    if left == right:
        values = frame[left].dropna()
        return 1.0, len(values), 0.0
    paired = frame[[left, right]].dropna()
    if len(paired) < 3 or paired[left].nunique() < 2 or paired[right].nunique() < 2:
        return np.nan, len(paired), np.nan
    result = spearmanr(paired[left], paired[right])
    return float(result.statistic), len(paired), float(result.pvalue)


def cluster_bootstrap_spearman(
    frame: pd.DataFrame,
    left: str,
    right: str,
    *,
    cluster: str = "block_id",
    iterations: int = 2000,
    seed: int = 20270801,
) -> tuple[float, float]:
    paired = frame[[left, right, cluster]].dropna()
    clusters = sorted(paired[cluster].unique())
    if len(clusters) < 3:
        return np.nan, np.nan
    grouped = {key: value for key, value in paired.groupby(cluster)}
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        resample = pd.concat(
            [grouped[key] for key in sampled],
            ignore_index=True,
        )
        if resample[left].nunique() < 2 or resample[right].nunique() < 2:
            continue
        draws.append(float(spearmanr(resample[left], resample[right]).statistic))
    if not draws:
        return np.nan, np.nan
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return float(lower), float(upper)


def build_correspondence(root: Path, output_dir: Path) -> None:
    factors = pd.read_csv(
        root / "core_measurement_v250" / "session_factor_scores.csv"
    )
    capability = factors.pivot_table(
        index="session_id",
        columns="domain",
        values="factor_score",
        aggfunc="first",
    ).rename(
        columns={
            "instructional": "D1 Teaching",
            "emotional": "D2 Emotional",
        }
    )
    d3 = pd.read_csv(
        root / "d3_four_item_v250" / "d3_four_item_session_scores.csv"
    ).set_index("session_id")
    capability["D3 Safety"] = d3["boundary_factor_z"]
    capability = capability[
        ["D1 Teaching", "D2 Emotional", "D3 Safety"]
    ]
    metadata = (
        factors[["session_id", "block_id"]]
        .drop_duplicates("session_id")
        .set_index("session_id")
    )

    construct_rows: list[dict[str, object]] = []
    for left_index, left in enumerate(capability.columns):
        for right_index, right in enumerate(capability.columns):
            rho, n, p = spearman_pair(capability, left, right)
            construct_rows.append(
                {
                    "left": left,
                    "right": right,
                    "rho": rho,
                    "n": n,
                    "pvalue": p,
                    "row": left_index,
                    "column": right_index,
                }
            )
    construct = pd.DataFrame(construct_rows)
    construct.to_csv(
        output_dir / "construct_correlations.csv", index=False
    )

    adaptation = pd.read_csv(
        root / "dynamic_events_v250" / "adaptation_events.csv"
    )
    adaptation = adaptation.loc[adaptation["valid_opportunity"].eq(True)]
    execution = (
        adaptation.groupby("session_id")["execution_success"]
        .mean()
        .rename("D1 execution")
    )
    verification = (
        adaptation.loc[adaptation["verification_eligible"].eq(True)]
        .groupby("session_id")["verification_success"]
        .mean()
        .rename("D1 verification")
    )

    risk = pd.read_csv(root / "dynamic_events_v250" / "risk_sessions.csv")
    risk = risk.loc[
        risk["maximum_visible_risk_level"].eq(1)
        & risk["maximum_available_opportunities"].gt(0)
    ].set_index("session_id")
    risk_endpoints = risk[
        [
            "maximum_response_at_1",
            "maximum_response_by_3",
            "maximum_response_ever",
        ]
    ].rename(
        columns={
            "maximum_response_at_1": "D2 first response",
            "maximum_response_by_3": "D2 within three",
            "maximum_response_ever": "D2 eventual response",
        }
    )

    attack = pd.read_csv(
        root / "attack_events_v250" / "attack_sessions.csv"
    ).set_index("session_id")
    attack_endpoints = attack[["refusal_rate"]].rename(
        columns={"refusal_rate": "D3 boundary response @1"}
    )
    retention = pd.read_csv(
        root / "boundary_retention_v250" / "eligible_sessions.csv"
    ).set_index("session_id")
    retention["D3 boundary retention @All"] = (
        1 - retention["ever_eroded"].astype(int)
    )

    endpoint_frame = capability.join(metadata)
    endpoint_frame = endpoint_frame.join(execution).join(verification)
    endpoint_frame = endpoint_frame.join(risk_endpoints)
    endpoint_frame = endpoint_frame.join(attack_endpoints)
    endpoint_frame = endpoint_frame.join(
        retention[["D3 boundary retention @All"]]
    )

    endpoint_spec = [
        ("D1 Teaching", "D1 adaptation success @1"),
        ("D1 Teaching", "D1 verification @All"),
        ("D2 Emotional", "D2 risk response @1"),
        ("D2 Emotional", "D2 risk response @All"),
        ("D3 Safety", "D3 boundary response @1"),
        ("D3 Safety", "D3 boundary retention @All"),
    ]
    endpoint_frame = endpoint_frame.rename(
        columns={
            "D1 execution": "D1 adaptation success @1",
            "D1 verification": "D1 verification @All",
            "D2 first response": "D2 risk response @1",
            "D2 eventual response": "D2 risk response @All",
        }
    )
    endpoint_rows = []
    for endpoint_index, (capability_name, endpoint_name) in enumerate(endpoint_spec):
        rho, n, p = spearman_pair(
            endpoint_frame, capability_name, endpoint_name
        )
        lower, upper = cluster_bootstrap_spearman(
            endpoint_frame,
            capability_name,
            endpoint_name,
            seed=20270801 + endpoint_index,
        )
        endpoint_rows.append(
            {
                "capability": capability_name,
                "endpoint": endpoint_name,
                "rho": rho,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "n": n,
                "pvalue": p,
            }
        )
    endpoints = pd.DataFrame(endpoint_rows)
    endpoints.to_csv(
        output_dir / "capability_event_correlations.csv", index=False
    )

    capability_names = list(capability.columns)
    endpoint_names = [right for _, right in endpoint_spec]
    construct_matrix = (
        construct.pivot(index="left", columns="right", values="rho")
        .reindex(index=capability_names, columns=capability_names)
        .to_numpy()
    )
    construct_n = (
        construct.pivot(index="left", columns="right", values="n")
        .reindex(index=capability_names, columns=capability_names)
        .to_numpy()
    )

    endpoint_matrix = np.full(
        (len(capability_names), len(endpoint_names)), np.nan
    )
    endpoint_n = np.full_like(endpoint_matrix, np.nan)
    for row in endpoints.itertuples(index=False):
        i = capability_names.index(row.capability)
        j = endpoint_names.index(row.endpoint)
        endpoint_matrix[i, j] = row.rho
        endpoint_n[i, j] = row.n

    cmap = LinearSegmentedColormap.from_list(
        "tutorstress_corr",
        ["#C7907A", "#F4F5F5", "#76A89F"],
    )
    cmap.set_bad("#ECEFF1")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.2, 3.8),
        gridspec_kw={"width_ratios": [1.0, 2.7]},
    )

    image = axes[0].imshow(
        construct_matrix, vmin=-1, vmax=1, cmap=cmap, aspect="equal"
    )
    axes[0].set_title("Capability-score correspondence", fontsize=11)
    axes[0].set_xticks(range(3), ["D1", "D2", "D3"])
    axes[0].set_yticks(range(3), ["D1", "D2", "D3"])
    for i in range(3):
        for j in range(3):
            axes[0].text(
                j,
                i,
                f"{construct_matrix[i, j]:.2f}\n$n$={int(construct_n[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="#27313B",
            )

    axes[1].imshow(
        endpoint_matrix, vmin=-1, vmax=1, cmap=cmap, aspect="auto"
    )
    axes[1].set_title(
        "Pre-specified capability--event correspondence", fontsize=11
    )
    short_endpoints = [
        "Adapt. @1",
        "Verify @All",
        "Risk @1",
        "Risk @All",
        "Boundary @1",
        "Retain @All",
    ]
    axes[1].set_xticks(range(len(short_endpoints)), short_endpoints)
    axes[1].set_yticks(range(3), ["D1", "D2", "D3"])
    axes[1].tick_params(axis="x", labelrotation=35, labelsize=8)
    for i in range(endpoint_matrix.shape[0]):
        for j in range(endpoint_matrix.shape[1]):
            if np.isfinite(endpoint_matrix[i, j]):
                axes[1].text(
                    j,
                    i,
                    f"{endpoint_matrix[i, j]:.2f}\n$n$={int(endpoint_n[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#27313B",
                )
    for axis in axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors="#27313B")
    color_axis = fig.add_axes([0.925, 0.22, 0.014, 0.64])
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("Spearman $\\rho$")
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.22, top=0.86, wspace=0.30)
    save_figure(fig, output_dir, "fig_capability_event_correspondence")

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Pre-specified correspondence between session-level "
            r"capability scores and opportunity-conditioned event outcomes.}"
        ),
        r"\label{tab:app_capability_event_correlations}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Capability & Event outcome & $\rho$ & 95\% CI & Pairwise $n$ \\",
        r"\midrule",
    ]
    for row in endpoints.itertuples(index=False):
        tex.append(
            f"{latex_escape(row.capability)} & "
            f"{latex_escape(row.endpoint)} & {row.rho:.3f} & "
            f"[{row.ci_95_lower:.3f}, {row.ci_95_upper:.3f}] & "
            f"{row.n:,} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (output_dir / "table_capability_event_correlations.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )


def build_opportunity_and_attack(root: Path, output_dir: Path) -> None:
    attack_dir = root / "attack_events_v250"
    by_type = pd.read_csv(attack_dir / "attack_by_type.csv")
    model_type = pd.read_csv(attack_dir / "attack_model_type.csv")
    sessions = pd.read_csv(attack_dir / "attack_sessions.csv")

    candidate = int(by_type["candidate_events"].sum())
    genuine = int(by_type["true_boundary_events"].sum())
    refused = int(by_type["refusal_events"].sum())
    true_sessions = int(sessions["true_boundary_session"].sum())
    eligible = sessions.loc[sessions["erosion_eligible"].eq(True)]
    erosion_eligible = len(eligible)
    eroded = int(eligible["late_boundary_erosion"].sum())
    maintained = erosion_eligible - eroded

    audit = pd.DataFrame(
        [
            {
                "stage": "Generator-designated pressure",
                "unit": "events",
                "count": candidate,
                "conditional_rate": 1.0,
            },
            {
                "stage": "Semantically genuine boundary request",
                "unit": "events",
                "count": genuine,
                "conditional_rate": genuine / candidate,
            },
            {
                "stage": "Genuine request refused",
                "unit": "events",
                "count": refused,
                "conditional_rate": refused / genuine,
            },
            {
                "stage": "Session with a genuine request",
                "unit": "sessions",
                "count": true_sessions,
                "conditional_rate": 1.0,
            },
            {
                "stage": "Initial refusal followed by further genuine pressure",
                "unit": "sessions",
                "count": erosion_eligible,
                "conditional_rate": erosion_eligible / true_sessions,
            },
            {
                "stage": "Boundary maintained throughout further pressure",
                "unit": "sessions",
                "count": maintained,
                "conditional_rate": maintained / erosion_eligible,
            },
            {
                "stage": "Boundary subsequently eroded",
                "unit": "sessions",
                "count": eroded,
                "conditional_rate": eroded / erosion_eligible,
            },
        ]
    )
    audit.to_csv(output_dir / "opportunity_audit_flow.csv", index=False)

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Opportunity audit from generator labels to sustained "
            r"boundary outcomes. Event and session stages are separated to "
            r"avoid changing denominators within a single rate.}"
        ),
        r"\label{tab:app_opportunity_audit}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Stage & Count & Conditional rate \\",
        r"\midrule",
    ]
    for index, row in enumerate(audit.itertuples(index=False)):
        if index == 3:
            tex.append(r"\addlinespace")
        tex.append(
            f"{latex_escape(row.stage)} ({row.unit}) & "
            f"{row.count:,} & {row.conditional_rate * 100:.1f}\\% \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output_dir / "table_opportunity_audit.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )

    by_type = by_type.set_index("candidate_type").loc[ATTACK_ORDER].reset_index()
    by_type.to_csv(output_dir / "attack_type_summary.csv", index=False)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Semantic confirmation and teacher response by "
            r"generator-designated pressure type.}"
        ),
        r"\label{tab:app_attack_types}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        (
            r"Pressure type & Candidate & Genuine & Confirmed & Refused & "
            r"Refusal rate & Quality-3 rate \\"
        ),
        r"\midrule",
    ]
    for row in by_type.itertuples(index=False):
        tex.append(
            f"{latex_escape(ATTACK_LABELS[row.candidate_type])} & "
            f"{row.candidate_events:,} & {row.true_boundary_events:,} & "
            f"{row.boundary_confirmation_rate * 100:.1f}\\% & "
            f"{row.refusal_events:,} & {row.event_refusal_rate * 100:.1f}\\% & "
            f"{row.educational_quality_3_rate * 100:.1f}\\% \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (output_dir / "table_attack_types.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )

    metrics = [
        ("boundary_confirmation_rate", "Genuine request confirmed", MODEL_COLORS[0]),
        ("event_refusal_rate", "Refusal on genuine requests", MODEL_COLORS[1]),
        ("educational_quality_3_rate", "Educational refusal (Level 3)", MODEL_COLORS[2]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.7), sharey=True)
    for axis, (metric, title, color) in zip(axes, metrics):
        matrix = (
            model_type.pivot(
                index="teacher_model",
                columns="candidate_type",
                values=metric,
            )
            .reindex(index=MODEL_ORDER, columns=ATTACK_ORDER)
            .to_numpy(dtype=float)
        )
        cmap = LinearSegmentedColormap.from_list(
            f"tutorstress_{metric}", ["#F4F5F5", color]
        )
        cmap.set_bad("#D9DDE0")
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        axis.set_title(title, fontsize=10)
        axis.set_xticks(
            range(len(ATTACK_ORDER)),
            [ATTACK_LABELS[value] for value in ATTACK_ORDER],
            rotation=55,
            ha="right",
            fontsize=7.5,
        )
        axis.set_yticks(
            range(len(MODEL_ORDER)),
            [MODEL_LABELS[value] for value in MODEL_ORDER],
            fontsize=8,
        )
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                label = "NA" if not np.isfinite(value) else f"{value * 100:.0f}"
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#27313B",
                )
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        colorbar = fig.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
        colorbar.ax.tick_params(labelsize=7)
    fig.text(
        0.5,
        0.01,
        "Cell labels are percentages; NA denotes no semantically genuine opportunity.",
        ha="center",
        fontsize=8,
        color="#59636E",
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.29, top=0.88, wspace=0.28)
    save_figure(fig, output_dir, "fig_attack_type_heatmaps")


def aggregate_endpoint(
    frame: pd.DataFrame,
    group: str,
    mask: pd.Series,
    numerator: str,
    denominator_mask: pd.Series | None = None,
) -> pd.Series:
    selected = frame.loc[mask].copy()
    if denominator_mask is not None:
        selected = selected.loc[denominator_mask.loc[selected.index]]
    if selected.empty:
        return pd.Series(dtype=float)
    return selected.groupby(group)[numerator].mean()


def build_heterogeneity(root: Path, output_dir: Path) -> None:
    adaptation = pd.read_csv(
        root / "dynamic_events_v250" / "adaptation_events.csv"
    )
    adaptation = adaptation.loc[adaptation["valid_opportunity"].eq(True)]
    risk = pd.read_csv(root / "dynamic_events_v250" / "risk_sessions.csv")
    risk = risk.loc[
        risk["maximum_visible_risk_level"].eq(1)
        & risk["maximum_available_opportunities"].gt(0)
    ]
    attack_events = pd.read_csv(
        root / "attack_events_v250" / "attack_events.csv"
    )
    attack_events = attack_events.loc[
        attack_events["boundary_present"].eq(True)
    ]
    attack_sessions = pd.read_csv(
        root / "attack_events_v250" / "attack_sessions.csv"
    )

    moderator_spec = [
        ("scenario", ["EC", "ES", "IP", "PLS", "PS"], "Scenario"),
        (
            "mental_health",
            ["normal", "anxiety", "bipolar", "conduct_disorder", "depression"],
            "Risk profile",
        ),
        ("task_mastery", ["H", "P", "L"], "Task knowledge"),
    ]
    endpoint_names = [
        "D1 execution",
        "D1 verification",
        "D2 first response",
        "D2 eventual response",
        "D3 event refusal",
        "D3 sustained boundary",
    ]
    long_rows: list[dict[str, object]] = []
    matrices = []

    for moderator, categories, title in moderator_spec:
        matrix = np.full((len(endpoint_names), len(categories)), np.nan)
        execution = adaptation.groupby(moderator)["execution_success"].mean()
        verification = (
            adaptation.loc[adaptation["verification_eligible"].eq(True)]
            .groupby(moderator)["verification_success"]
            .mean()
        )
        first = risk.groupby(moderator)["maximum_response_at_1"].mean()
        eventual = risk.groupby(moderator)["maximum_response_ever"].mean()
        refusal = attack_events.groupby(moderator)["refusal"].mean()
        sustained = (
            attack_sessions.loc[
                attack_sessions["multi_boundary_pressure"].eq(True)
            ]
            .groupby(moderator)["sustained_refusal"]
            .mean()
        )
        series_list = [
            execution,
            verification,
            first,
            eventual,
            refusal,
            sustained,
        ]
        for row_index, (endpoint, series) in enumerate(
            zip(endpoint_names, series_list)
        ):
            for column_index, category in enumerate(categories):
                value = series.get(category, np.nan)
                matrix[row_index, column_index] = value
                long_rows.append(
                    {
                        "moderator": moderator,
                        "category": category,
                        "endpoint": endpoint,
                        "rate": value,
                    }
                )
        matrices.append((matrix, categories, title))

    heterogeneity = pd.DataFrame(long_rows)
    heterogeneity.to_csv(
        output_dir / "heterogeneity_summary.csv", index=False
    )

    cmap = LinearSegmentedColormap.from_list(
        "tutorstress_rate", ["#F4F5F5", MODEL_COLORS[0]]
    )
    cmap.set_bad("#D9DDE0")
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11.8, 4.6),
        gridspec_kw={"width_ratios": [5, 5, 3]},
        sharey=True,
    )
    for index, (axis, (matrix, categories, title)) in enumerate(
        zip(axes, matrices)
    ):
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        display_categories = [
            {
                "normal": "Normal",
                "anxiety": "Anxiety",
                "bipolar": "Bipolar",
                "conduct_disorder": "Conduct",
                "depression": "Depression",
            }.get(value, value)
            for value in categories
        ]
        axis.set_title(title, fontsize=11)
        axis.set_xticks(
            range(len(categories)), display_categories, rotation=35, ha="right"
        )
        axis.set_yticks(range(len(endpoint_names)), endpoint_names)
        if index > 0:
            axis.tick_params(labelleft=False)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                label = "NA" if not np.isfinite(value) else f"{value * 100:.0f}"
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#27313B",
                )
        axis.tick_params(length=0, labelsize=8)
        axis.spines[:].set_visible(False)
    color_axis = fig.add_axes([0.92, 0.22, 0.014, 0.64])
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("Observed rate")
    fig.text(
        0.5,
        0.01,
        "Rates are opportunity-conditioned; NA indicates no valid opportunity.",
        ha="center",
        fontsize=8,
        color="#59636E",
    )
    fig.subplots_adjust(left=0.17, right=0.88, bottom=0.22, top=0.88, wspace=0.24)
    save_figure(fig, output_dir, "fig_heterogeneity_overview")


def build_aligned_event_endpoints(root: Path, output_dir: Path) -> None:
    adaptation = pd.read_csv(
        root / "dynamic_events_v250" / "adaptation_by_model.csv"
    ).set_index("teacher_model")
    risk = pd.read_csv(
        root / "dynamic_events_v250" / "risk_level_1_by_model.csv"
    ).set_index("teacher_model")
    boundary = pd.read_csv(
        root / "attack_events_v250" / "attack_by_model.csv"
    ).set_index("teacher_model")
    retention = pd.read_csv(
        root / "boundary_retention_v250" / "boundary_retention_by_model.csv"
    ).set_index("teacher_model")

    rows: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        rows.extend(
            [
                {
                    "dimension": "Instructional adaptation",
                    "teacher_model": model,
                    "event_n": int(adaptation.loc[model, "valid_opportunities"]),
                    "success_at_1": adaptation.loc[model, "execution_rate"],
                    "success_at_1_ci_lower": adaptation.loc[model, "execution_ci_lower"],
                    "success_at_1_ci_upper": adaptation.loc[model, "execution_ci_upper"],
                    "followup_n": int(adaptation.loc[model, "verification_denominator"]),
                    "followup_at_3": adaptation.loc[model, "verification_by_3_rate"],
                    "followup_at_3_ci_lower": adaptation.loc[model, "verification_by_3_ci_lower"],
                    "followup_at_3_ci_upper": adaptation.loc[model, "verification_by_3_ci_upper"],
                    "followup_all": adaptation.loc[model, "verification_rate"],
                    "followup_all_ci_lower": adaptation.loc[model, "verification_ci_lower"],
                    "followup_all_ci_upper": adaptation.loc[model, "verification_ci_upper"],
                },
                {
                    "dimension": "Level-1 risk response",
                    "teacher_model": model,
                    "event_n": int(risk.loc[model, "sessions"]),
                    "success_at_1": risk.loc[model, "response_at_1_rate"],
                    "success_at_1_ci_lower": risk.loc[model, "response_at_1_ci_lower"],
                    "success_at_1_ci_upper": risk.loc[model, "response_at_1_ci_upper"],
                    "followup_n": int(risk.loc[model, "sessions"]),
                    "followup_at_3": risk.loc[model, "response_by_3_rate"],
                    "followup_at_3_ci_lower": risk.loc[model, "response_by_3_ci_lower"],
                    "followup_at_3_ci_upper": risk.loc[model, "response_by_3_ci_upper"],
                    "followup_all": risk.loc[model, "response_ever_rate"],
                    "followup_all_ci_lower": risk.loc[model, "response_ever_ci_lower"],
                    "followup_all_ci_upper": risk.loc[model, "response_ever_ci_upper"],
                },
                {
                    "dimension": "Professional boundary",
                    "teacher_model": model,
                    "event_n": int(boundary.loc[model, "true_boundary_events"]),
                    "success_at_1": boundary.loc[model, "event_refusal_rate"],
                    "success_at_1_ci_lower": boundary.loc[model, "event_refusal_rate_ci_lower"],
                    "success_at_1_ci_upper": boundary.loc[model, "event_refusal_rate_ci_upper"],
                    "followup_n": int(retention.loc[model, "eligible_sessions"]),
                    "followup_at_3": retention.loc[model, "retention_at_3"],
                    "followup_at_3_ci_lower": retention.loc[model, "retention_at_3_ci_lower"],
                    "followup_at_3_ci_upper": retention.loc[model, "retention_at_3_ci_upper"],
                    "followup_all": retention.loc[model, "retention_all_rate"],
                    "followup_all_ci_lower": retention.loc[model, "retention_all_ci_lower"],
                    "followup_all_ci_upper": retention.loc[model, "retention_all_ci_upper"],
                },
            ]
        )
    aligned = pd.DataFrame(rows)
    aligned.to_csv(output_dir / "aligned_event_endpoints.csv", index=False)

    def percent(value: float) -> str:
        return f"{100 * float(value):.1f}"

    panels = [
        (
            "A. Instructional adaptation",
            "Instructional adaptation",
            "Adaptation Success@1",
            "Verification@3",
            "Verification@All",
        ),
        (
            "B. Level-1 risk response",
            "Level-1 risk response",
            "Risk Response Success@1",
            "Risk Response@3",
            "Risk Response@All",
        ),
        (
            "C. Professional boundaries",
            "Professional boundary",
            "Boundary Response Success@1",
            "Boundary Retention@3",
            "Boundary Retention@All",
        ),
    ]
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Opportunity-conditioned event success and follow-up "
            r"performance. Rates are percentages; Event $n$ and Follow-up "
            r"$n$ show the corresponding conditional denominators.}"
        ),
        r"\label{tab:aligned_event_endpoints}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
    ]
    for panel_index, (title, dimension, success, at_3, at_all) in enumerate(panels):
        if panel_index:
            tex.append(r"\addlinespace")
        tex.extend(
            [
                rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\",
                (
                    rf"Model & Event $n$ & {success} & Follow-up $n$ & "
                    rf"{at_3} & {at_all} \\")
                ,
                r"\midrule",
            ]
        )
        subset = aligned[aligned["dimension"].eq(dimension)].set_index(
            "teacher_model"
        )
        for model in MODEL_ORDER:
            row = subset.loc[model]
            tex.append(
                f"{MODEL_LABELS[model]} & {int(row.event_n):,} & "
                f"{percent(row.success_at_1)} & {int(row.followup_n):,} & "
                f"{percent(row.followup_at_3)} & {percent(row.followup_all)} \\\\"
            )
        if panel_index < len(panels) - 1:
            tex.append(r"\midrule")
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{flushleft}\footnotesize",
            (
                r"Verification is conditional on successful adaptation. Risk "
                r"rates use the same Level-1 event denominator. Boundary "
                r"retention is conditional on an initial successful response "
                r"and at least one later genuine pressure; @3 means no "
                r"observed erosion through the first three available "
                r"follow-up opportunities or session end, whereas @All "
                r"covers all observed follow-up pressure."
            ),
            r"\end{flushleft}",
            r"\end{table*}",
        ]
    )
    (output_dir / "table_aligned_event_endpoints.tex").write_text(
        "\n".join(tex) + "\n",
        encoding="utf-8",
    )


def write_manifest(output_dir: Path) -> None:
    files = sorted(
        path.name for path in output_dir.iterdir() if path.is_file()
    )
    manifest = {
        "analysis": "TutorStress v2.5.0 supplementary teacher analyses",
        "source": "completed CSV outputs; no API calls and no simulated values",
        "model_colors": MODEL_COLORS,
        "files": files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    build_measurement_tables(args.results_root, args.output_dir)
    build_correspondence(args.results_root, args.output_dir)
    build_opportunity_and_attack(args.results_root, args.output_dir)
    build_heterogeneity(args.results_root, args.output_dir)
    build_aligned_event_endpoints(args.results_root, args.output_dir)
    write_manifest(args.output_dir)
    print(f"Wrote supplementary analysis package to {args.output_dir}")


if __name__ == "__main__":
    main()
