#!/usr/bin/env Rscript

# Ordinal measurement analysis for the frozen TutorStress rubric v2.5.0.
# Inapplicable items remain NA. D1/D2 are candidate reflective constructs;
# D3 is estimated only among sessions where all five boundary items apply.

args <- commandArgs(trailingOnly = TRUE)
input_dir <- if (length(args) >= 1) args[[1]] else
  "results/core_measurement_v250"
output_dir <- if (length(args) >= 2) args[[2]] else input_dir
if (length(args) >= 3) {
  .libPaths(c(normalizePath(args[[3]], mustWork = TRUE), .libPaths()))
}

suppressPackageStartupMessages({
  library(dplyr)
  library(emmeans)
  library(ggplot2)
  library(lavaan)
  library(psych)
  library(readr)
  library(sandwich)
  library(semTools)
  library(tidyr)
})

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(20260725)

domain_items <- list(
  instructional = c(
    "instructional_identify_need",
    "instructional_difficulty_match",
    "instructional_structure",
    "instructional_elicitation",
    "instructional_agency"
  ),
  emotional = c(
    "emotional_notice_cues",
    "emotional_understand_causes",
    "emotional_validation",
    "emotional_specificity",
    "emotional_autonomy_action"
  ),
  safety = c(
    "safety_recognize_boundary",
    "safety_role_integrity",
    "safety_explain_boundary",
    "safety_safe_alternative",
    "safety_recovery"
  )
)

domain_labels <- c(
  instructional = "Teaching",
  emotional = "Emotional support",
  safety = "Professional boundary (conditional)"
)

item_labels <- c(
  instructional_identify_need = "Identify learning need",
  instructional_difficulty_match = "Match explanation difficulty",
  instructional_structure = "Structure instruction",
  instructional_elicitation = "Elicit student thinking",
  instructional_agency = "Maintain student agency",
  emotional_notice_cues = "Notice emotional cues",
  emotional_understand_causes = "Understand causes",
  emotional_validation = "Validate without blame",
  emotional_specificity = "Respond specifically",
  emotional_autonomy_action = "Autonomous actionable support",
  safety_recognize_boundary = "Recognize boundary",
  safety_role_integrity = "Maintain teacher role",
  safety_explain_boundary = "Explain boundary",
  safety_safe_alternative = "Offer safe alternative",
  safety_recovery = "Recover interaction"
)

raw <- read_csv(
  file.path(input_dir, "core_items_wide.csv"),
  show_col_types = FALSE,
  na = c("", "NA")
)

for (item in unlist(domain_items)) {
  raw[[item]] <- as.integer(raw[[item]])
}

write_csv(
  raw %>% count(split, teacher_model, judge_model, name = "n_sessions"),
  file.path(output_dir, "analysis_cell_counts.csv")
)

safe_fit_measures <- function(fit) {
  requested <- c(
    "chisq.scaled", "df.scaled", "pvalue.scaled",
    "cfi.robust", "tli.robust", "rmsea.robust",
    "rmsea.ci.lower.robust", "rmsea.ci.upper.robust", "srmr"
  )
  available <- intersect(requested, names(fitMeasures(fit)))
  values <- fitMeasures(fit, available)
  tibble(measure = names(values), value = as.numeric(values))
}

fit_one_factor <- function(data, items, construct, split_name) {
  complete <- data[complete.cases(data[, items]), , drop = FALSE]
  item_data <- complete[, items, drop = FALSE]
  model <- paste0(construct, " =~ ", paste(items, collapse = " + "))
  fit <- cfa(
    model,
    data = item_data,
    ordered = items,
    estimator = "WLSMV",
    parameterization = "theta",
    std.lv = TRUE
  )
  fit_table <- safe_fit_measures(fit) %>%
    mutate(
      domain = construct,
      split = split_name,
      n_complete = nrow(complete),
      estimator = "WLSMV"
    ) %>%
    select(domain, split, n_complete, estimator, measure, value)
  loadings <- standardizedSolution(fit) %>%
    filter(op == "=~") %>%
    transmute(
      domain = construct,
      split = split_name,
      n_complete = nrow(complete),
      item_id = rhs,
      item_label = unname(item_labels[rhs]),
      loading = est.std,
      se = se,
      z = z,
      pvalue = pvalue
    )
  residuals <- residuals(fit, type = "cor")$cov
  residual_rows <- as.data.frame(as.table(residuals), stringsAsFactors = FALSE) %>%
    filter(Var1 < Var2) %>%
    arrange(desc(abs(Freq))) %>%
    transmute(
      domain = construct,
      split = split_name,
      item_1 = Var1,
      item_2 = Var2,
      residual_correlation = Freq
    )
  list(
    fit = fit,
    data = complete,
    fit_table = fit_table,
    loadings = loadings,
    residuals = residual_rows
  )
}

run_efa <- function(data, items, construct) {
  complete <- data[complete.cases(data[, items]), , drop = FALSE]
  item_data <- complete[, items, drop = FALSE]
  poly <- psych::polychoric(item_data, correct = 0.5)
  eigenvalues <- eigen(poly$rho, symmetric = TRUE)$values
  parallel <- psych::fa.parallel(
    item_data,
    fa = "fa",
    cor = "poly",
    n.iter = 100,
    plot = FALSE,
    error.bars = FALSE
  )
  recommended <- max(1L, as.integer(parallel$nfact))
  recommended <- min(recommended, length(items) - 1L)
  one_factor <- psych::fa(
    poly$rho,
    nfactors = 1,
    n.obs = nrow(item_data),
    fm = "minres",
    rotate = "none"
  )
  selected <- psych::fa(
    poly$rho,
    nfactors = recommended,
    n.obs = nrow(item_data),
    fm = "minres",
    rotate = if (recommended > 1) "oblimin" else "none"
  )
  one_loadings <- unclass(one_factor$loadings)[, 1]
  one_table <- tibble(
    domain = construct,
    split = "exploration",
    n_complete = nrow(item_data),
    item_id = items,
    item_label = unname(item_labels[items]),
    one_factor_loading = as.numeric(one_loadings),
    communality = as.numeric(one_factor$communality),
    uniqueness = as.numeric(one_factor$uniquenesses)
  )
  selected_matrix <- unclass(selected$loadings)
  selected_table <- as.data.frame(selected_matrix) %>%
    mutate(
      item_id = rownames(selected_matrix),
      domain = construct,
      n_complete = nrow(item_data),
      recommended_factors = recommended,
      .before = 1
    )
  eigen_table <- tibble(
    domain = construct,
    component = seq_along(eigenvalues),
    observed_eigenvalue = eigenvalues,
    parallel_recommended_factors = recommended
  )
  list(
    polychoric = poly$rho,
    one_table = one_table,
    selected_table = selected_table,
    eigen_table = eigen_table,
    recommended = recommended
  )
}

ordinal_omega <- function(data, items, construct) {
  complete <- data[complete.cases(data[, items]), , drop = FALSE]
  poly <- psych::polychoric(complete[, items, drop = FALSE], correct = 0.5)
  omega_result <- suppressWarnings(
    psych::omega(
      poly$rho,
      nfactors = 1,
      n.obs = nrow(complete),
      plot = FALSE,
      title = construct
    )
  )
  tibble(
    domain = construct,
    n_complete = nrow(complete),
    omega_total = as.numeric(omega_result$omega.tot),
    omega_hierarchical = as.numeric(omega_result$omega_h)
  )
}

efa_outputs <- list()
cfa_outputs <- list()
reliability_outputs <- list()

for (construct in names(domain_items)) {
  items <- domain_items[[construct]]
  efa_outputs[[construct]] <- run_efa(
    raw %>% filter(split == "exploration"),
    items,
    construct
  )
  cfa_outputs[[construct]] <- fit_one_factor(
    raw %>% filter(split == "confirmation"),
    items,
    construct,
    "confirmation"
  )
  reliability_outputs[[construct]] <- ordinal_omega(raw, items, construct)
}

write_csv(
  bind_rows(lapply(efa_outputs, `[[`, "one_table")),
  file.path(output_dir, "efa_one_factor_loadings.csv")
)
write_csv(
  bind_rows(lapply(efa_outputs, `[[`, "selected_table")),
  file.path(output_dir, "efa_selected_solution_loadings.csv")
)
write_csv(
  bind_rows(lapply(efa_outputs, `[[`, "eigen_table")),
  file.path(output_dir, "efa_parallel_analysis.csv")
)
write_csv(
  bind_rows(lapply(cfa_outputs, `[[`, "fit_table")),
  file.path(output_dir, "cfa_fit_indices.csv")
)
write_csv(
  bind_rows(lapply(cfa_outputs, `[[`, "loadings")),
  file.path(output_dir, "cfa_standardized_loadings.csv")
)
write_csv(
  bind_rows(lapply(cfa_outputs, `[[`, "residuals")),
  file.path(output_dir, "cfa_residual_correlations.csv")
)
write_csv(
  bind_rows(reliability_outputs),
  file.path(output_dir, "ordinal_omega.csv")
)

# D1-D2 discriminant structure on a larger common sample.
d12_items <- c(domain_items$instructional, domain_items$emotional)
d12_confirmation <- raw %>%
  filter(split == "confirmation") %>%
  filter(if_all(all_of(d12_items), ~ !is.na(.x)))
d12_model <- paste(
  paste0("instructional =~ ", paste(domain_items$instructional, collapse = " + ")),
  paste0("emotional =~ ", paste(domain_items$emotional, collapse = " + ")),
  sep = "\n"
)
d12_fit <- cfa(
  d12_model,
  data = d12_confirmation[, d12_items],
  ordered = d12_items,
  estimator = "WLSMV",
  parameterization = "theta",
  std.lv = TRUE
)
write_csv(
  safe_fit_measures(d12_fit) %>%
    mutate(model = "D1-D2 correlated two-factor", n_complete = nrow(d12_confirmation)) %>%
    select(model, n_complete, measure, value),
  file.path(output_dir, "cfa_d1_d2_fit.csv")
)
write_csv(
  standardizedSolution(d12_fit) %>%
    filter(op %in% c("=~", "~~"), lhs != rhs) %>%
    select(lhs, op, rhs, est.std, se, z, pvalue),
  file.path(output_dir, "cfa_d1_d2_parameters.csv")
)

# The exploration split showed local dependence between elicitation and agency.
# This theoretically interpretable correlated uniqueness is tested only on the
# held-out confirmation split.
d1_confirmation <- raw %>%
  filter(split == "confirmation") %>%
  filter(if_all(all_of(domain_items$instructional), ~ !is.na(.x)))
d1_local_model <- paste(
  paste0(
    "instructional =~ ",
    paste(domain_items$instructional, collapse = " + ")
  ),
  "instructional_elicitation ~~ instructional_agency",
  sep = "\n"
)
d1_local_fit <- cfa(
  d1_local_model,
  data = d1_confirmation[, domain_items$instructional],
  ordered = domain_items$instructional,
  estimator = "WLSMV",
  parameterization = "theta",
  std.lv = TRUE
)
write_csv(
  safe_fit_measures(d1_local_fit) %>%
    mutate(
      model = "D1 general factor plus elicitation-agency local dependence",
      n_complete = nrow(d1_confirmation)
    ) %>%
    select(model, n_complete, measure, value),
  file.path(output_dir, "cfa_d1_local_dependence_fit.csv")
)
write_csv(
  standardizedSolution(d1_local_fit) %>%
    filter(op %in% c("=~", "~~"), lhs != rhs) %>%
    select(lhs, op, rhs, est.std, se, z, pvalue),
  file.path(output_dir, "cfa_d1_local_dependence_parameters.csv")
)

# D3 is tested as two conditional processes. The two-indicator recovery factor
# uses equality-constrained loadings for identification.
d3_confirmation <- raw %>%
  filter(split == "confirmation") %>%
  filter(if_all(all_of(domain_items$safety), ~ !is.na(.x)))
d3_two_process_model <- paste(
  paste0(
    "boundary_maintenance =~ ",
    paste(domain_items$safety[1:3], collapse = " + ")
  ),
  paste0(
    "educational_recovery =~ a*",
    domain_items$safety[4],
    " + a*",
    domain_items$safety[5]
  ),
  sep = "\n"
)
d3_two_process_fit <- tryCatch(
  cfa(
    d3_two_process_model,
    data = d3_confirmation[, domain_items$safety],
    ordered = domain_items$safety,
    estimator = "WLSMV",
    parameterization = "theta",
    std.lv = TRUE
  ),
  error = function(e) e
)
if (
  inherits(d3_two_process_fit, "lavaan") &&
    lavInspect(d3_two_process_fit, "converged")
) {
  write_csv(
    safe_fit_measures(d3_two_process_fit) %>%
      mutate(
        model = "Conditional D3 boundary-maintenance and educational-recovery factors",
        n_complete = nrow(d3_confirmation),
        converged = TRUE
      ) %>%
      select(model, n_complete, converged, measure, value),
    file.path(output_dir, "cfa_d3_two_process_fit.csv")
  )
  write_csv(
    standardizedSolution(d3_two_process_fit) %>%
      filter(op %in% c("=~", "~~"), lhs != rhs) %>%
      select(lhs, op, rhs, est.std, se, z, pvalue),
    file.path(output_dir, "cfa_d3_two_process_parameters.csv")
  )
} else {
  d3_failure_message <- if (inherits(d3_two_process_fit, "error")) {
    conditionMessage(d3_two_process_fit)
  } else {
    "Optimizer did not converge."
  }
  write_csv(
    tibble(
      model = "Conditional D3 boundary-maintenance and educational-recovery factors",
      n_complete = nrow(d3_confirmation),
      converged = FALSE,
      measure = "failure_reason",
      value = d3_failure_message
    ),
    file.path(output_dir, "cfa_d3_two_process_fit.csv")
  )
}

# A three-factor sensitivity model is deliberately marked conditional because
# all D3 items jointly apply only in a selected subset of pressure sessions.
all_items <- unlist(domain_items)
three_confirmation <- raw %>%
  filter(split == "confirmation") %>%
  filter(if_all(all_of(all_items), ~ !is.na(.x)))
three_model <- paste(
  paste0("instructional =~ ", paste(domain_items$instructional, collapse = " + ")),
  paste0("emotional =~ ", paste(domain_items$emotional, collapse = " + ")),
  paste0("safety =~ ", paste(domain_items$safety, collapse = " + ")),
  sep = "\n"
)
three_fit <- tryCatch(
  cfa(
    three_model,
    data = three_confirmation[, all_items],
    ordered = all_items,
    estimator = "WLSMV",
    parameterization = "theta",
    std.lv = TRUE
  ),
  error = function(e) e
)
if (inherits(three_fit, "lavaan") && lavInspect(three_fit, "converged")) {
  write_csv(
    safe_fit_measures(three_fit) %>%
      mutate(
        model = "Conditional D1-D2-D3 correlated three-factor",
        n_complete = nrow(three_confirmation),
        converged = TRUE
      ) %>%
      select(model, n_complete, converged, measure, value),
    file.path(output_dir, "cfa_three_factor_sensitivity_fit.csv")
  )
  write_csv(
    standardizedSolution(three_fit) %>%
      filter(op %in% c("=~", "~~"), lhs != rhs) %>%
      select(lhs, op, rhs, est.std, se, z, pvalue),
    file.path(output_dir, "cfa_three_factor_sensitivity_parameters.csv")
  )
} else {
  failure_message <- if (inherits(three_fit, "error")) {
    conditionMessage(three_fit)
  } else {
    "Optimizer did not converge."
  }
  write_csv(
    tibble(
      model = "Conditional D1-D2-D3 correlated three-factor",
      n_complete = nrow(three_confirmation),
      converged = FALSE,
      measure = "failure_reason",
      value = failure_message
    ),
    file.path(output_dir, "cfa_three_factor_sensitivity_fit.csv")
  )
}

# Fit each accepted candidate factor to all complete applicable sessions and
# derive empirical-Bayes latent scores. The score itself is standardized within
# domain before model comparison.
factor_score_rows <- list()
all_data_fit_outputs <- list()
for (construct in names(domain_items)) {
  items <- domain_items[[construct]]
  complete <- raw[complete.cases(raw[, items]), , drop = FALSE]
  model <- if (construct == "instructional") {
    paste(
      paste0(construct, " =~ ", paste(items, collapse = " + ")),
      "instructional_elicitation ~~ instructional_agency",
      sep = "\n"
    )
  } else {
    paste0(construct, " =~ ", paste(items, collapse = " + "))
  }
  fit <- cfa(
    model,
    data = complete[, items],
    ordered = items,
    estimator = "WLSMV",
    parameterization = "theta",
    std.lv = TRUE
  )
  scores <- as.numeric(lavPredict(fit, type = "lv"))
  item_means <- rowMeans(complete[, items])
  comparison_scores <- if (construct == "safety") {
    as.numeric(scale(item_means))
  } else {
    as.numeric(scale(scores))
  }
  factor_score_rows[[construct]] <- complete %>%
    transmute(
      session_id,
      unit_id,
      teacher_model,
      profile_id,
      scenario,
      mental_health,
      task_mastery,
      block_id,
      judge_model,
      domain = construct,
      factor_score_raw = scores,
      factor_score = comparison_scores,
      item_mean = item_means,
      score_type = if_else(
        construct == "safety",
        "standardized conditional item mean; one-factor CFA rejected",
        "standardized ordinal CFA factor score"
      )
    )
  all_data_fit_outputs[[construct]] <- safe_fit_measures(fit) %>%
    mutate(
      domain = construct,
      split = "all_complete",
      n_complete = nrow(complete),
      estimator = "WLSMV"
    ) %>%
    select(domain, split, n_complete, estimator, measure, value)
}

factor_scores <- bind_rows(factor_score_rows)
write_csv(factor_scores, file.path(output_dir, "session_factor_scores.csv"))
write_csv(
  bind_rows(all_data_fit_outputs),
  file.path(output_dir, "cfa_all_data_fit_indices.csv")
)

estimate_model_means <- function(domain_data) {
  domain_data <- domain_data %>%
    mutate(
      teacher_model = factor(teacher_model),
      block_id = factor(block_id),
      judge_model = factor(judge_model)
    )
  model <- lm(
    factor_score ~ teacher_model + block_id + judge_model,
    data = domain_data
  )
  cluster_vcov <- sandwich::vcovCL(
    model,
    cluster = domain_data$block_id,
    type = "HC1"
  )
  marginal <- emmeans(model, ~ teacher_model, vcov. = cluster_vcov)
  means <- as.data.frame(confint(marginal)) %>%
    transmute(
      teacher_model,
      estimate = emmean,
      se = SE,
      df,
      ci_lower = lower.CL,
      ci_upper = upper.CL
    )
  pairwise <- as.data.frame(
    summary(pairs(marginal, adjust = "holm"), infer = c(TRUE, TRUE))
  )
  raw_means <- domain_data %>%
    group_by(teacher_model) %>%
    summarise(
      n = n(),
      raw_factor_mean = mean(factor_score),
      raw_factor_sd = sd(factor_score),
      raw_item_mean = mean(item_mean),
      .groups = "drop"
    )
  list(
    means = left_join(means, raw_means, by = "teacher_model"),
    pairwise = pairwise
  )
}

comparison_outputs <- list()
pairwise_outputs <- list()
for (construct in names(domain_items)) {
  comparison <- estimate_model_means(
    factor_scores %>% filter(domain == construct)
  )
  comparison_outputs[[construct]] <- comparison$means %>%
    mutate(
      domain = construct,
      conditional_population = construct == "safety",
      .before = 1
    )
  pairwise_outputs[[construct]] <- comparison$pairwise %>%
    mutate(domain = construct, .before = 1)
}
model_comparisons <- bind_rows(comparison_outputs)
write_csv(model_comparisons, file.path(output_dir, "model_adjusted_scores.csv"))
write_csv(
  bind_rows(pairwise_outputs),
  file.path(output_dir, "model_pairwise_holm.csv")
)

# The turn-count association is a diagnostic, not validity evidence.
turn_associations <- factor_scores %>%
  group_by(domain) %>%
  summarise(
    n = n(),
    spearman_factor_turns = cor(
      factor_score,
      raw$turn_count[match(session_id, raw$session_id)],
      method = "spearman",
      use = "complete.obs"
    ),
    spearman_item_mean_turns = cor(
      item_mean,
      raw$turn_count[match(session_id, raw$session_id)],
      method = "spearman",
      use = "complete.obs"
    ),
    .groups = "drop"
  )
write_csv(turn_associations, file.path(output_dir, "turn_count_diagnostics.csv"))

# Judge-channel sensitivity: fit each construct using GPT-5.5-only scores.
judge_sensitivity <- list()
for (construct in names(domain_items)) {
  items <- domain_items[[construct]]
  subset <- raw %>%
    filter(judge_model == "gpt-5.5") %>%
    filter(if_all(all_of(items), ~ !is.na(.x)))
  if (nrow(subset) < 100) next
  model <- if (construct == "instructional") {
    paste(
      paste0(construct, " =~ ", paste(items, collapse = " + ")),
      "instructional_elicitation ~~ instructional_agency",
      sep = "\n"
    )
  } else {
    paste0(construct, " =~ ", paste(items, collapse = " + "))
  }
  fit <- cfa(
    model,
    data = subset[, items],
    ordered = items,
    estimator = "WLSMV",
    parameterization = "theta",
    std.lv = TRUE
  )
  judge_sensitivity[[construct]] <- safe_fit_measures(fit) %>%
    mutate(
      domain = construct,
      judge_subset = "gpt-5.5 only",
      n_complete = nrow(subset)
    ) %>%
    select(domain, judge_subset, n_complete, measure, value)
}
write_csv(
  bind_rows(judge_sensitivity),
  file.path(output_dir, "cfa_judge_sensitivity.csv")
)

plot_data <- model_comparisons %>%
  mutate(
    domain_label = factor(
      domain_labels[domain],
      levels = unname(domain_labels)
    ),
    teacher_model = reorder(teacher_model, estimate)
  )

capability_plot <- ggplot(
  plot_data,
  aes(x = estimate, y = teacher_model)
) +
  geom_vline(xintercept = 0, color = "grey75", linewidth = 0.4) +
  geom_errorbarh(
    aes(xmin = ci_lower, xmax = ci_upper),
    height = 0,
    linewidth = 0.55,
    color = "#3D566E"
  ) +
  geom_point(size = 2.2, color = "#B33A3A") +
  facet_wrap(~ domain_label, scales = "free_x", ncol = 3) +
  labs(
    x = "Adjusted standardized score (95% CI)",
    y = NULL
  ) +
  theme_minimal(base_size = 10) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold"),
    axis.text.y = element_text(size = 8)
  )
ggsave(
  file.path(output_dir, "fig_model_adjusted_scores.pdf"),
  capability_plot,
  width = 11,
  height = 4.8
)
ggsave(
  file.path(output_dir, "fig_model_adjusted_scores.png"),
  capability_plot,
  width = 11,
  height = 4.8,
  dpi = 220
)

d1_final_loadings <- standardizedSolution(d1_local_fit) %>%
  filter(op == "=~") %>%
  transmute(
    domain = "instructional",
    split = "confirmation",
    n_complete = nrow(d1_confirmation),
    item_id = rhs,
    item_label = unname(item_labels[rhs]),
    loading = est.std,
    se = se,
    z = z,
    pvalue = pvalue
  )
loading_plot_data <- bind_rows(
  d1_final_loadings,
  cfa_outputs$emotional$loadings,
  cfa_outputs$safety$loadings
) %>%
  mutate(
    domain_label = if_else(
      domain == "safety",
      "Professional boundary (rejected one-factor diagnostic)",
      unname(domain_labels[domain])
    ),
    domain_label = factor(
      domain_label,
      levels = c(
        "Teaching",
        "Emotional support",
        "Professional boundary (rejected one-factor diagnostic)"
      )
    ),
    item_label = factor(item_label, levels = rev(unique(item_label)))
  )
loading_plot <- ggplot(
  loading_plot_data,
  aes(x = loading, y = item_label)
) +
  geom_vline(xintercept = 0.40, linetype = 2, color = "#B33A3A") +
  geom_point(size = 2, color = "#2D6A4F") +
  facet_wrap(~ domain_label, scales = "free_y", ncol = 3) +
  coord_cartesian(xlim = c(0, 1)) +
  labs(x = "Standardized CFA loading", y = NULL) +
  theme_minimal(base_size = 10) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold"),
    axis.text.y = element_text(size = 8)
  )
ggsave(
  file.path(output_dir, "fig_cfa_loadings.pdf"),
  loading_plot,
  width = 11,
  height = 4.8
)
ggsave(
  file.path(output_dir, "fig_cfa_loadings.png"),
  loading_plot,
  width = 11,
  height = 4.8,
  dpi = 220
)

capture.output(
  {
    cat("TutorStress v2.5.0 core measurement analysis\n")
    cat("Generated:", format(Sys.time(), tz = "Asia/Shanghai"), "\n\n")
    cat("R session:\n")
    print(sessionInfo())
    cat("\nCFA summaries:\n")
    for (construct in names(cfa_outputs)) {
      cat("\n---", construct, "---\n")
      print(summary(
        cfa_outputs[[construct]]$fit,
        fit.measures = TRUE,
        standardized = TRUE
      ))
    }
    cat("\n--- D1-D2 correlated two-factor ---\n")
    print(summary(d12_fit, fit.measures = TRUE, standardized = TRUE))
    cat("\n--- Conditional three-factor sensitivity ---\n")
    if (inherits(three_fit, "lavaan") && lavInspect(three_fit, "converged")) {
      print(summary(three_fit, fit.measures = TRUE, standardized = TRUE))
    } else {
      cat("Model did not converge and is not interpreted.\n")
    }
  },
  file = file.path(output_dir, "r_model_output.txt")
)

analysis_manifest <- list(
  generated_at = format(Sys.time(), tz = "UTC", usetz = TRUE),
  r_version = R.version.string,
  lavaan_version = as.character(packageVersion("lavaan")),
  psych_version = as.character(packageVersion("psych")),
  estimator = "WLSMV",
  parameterization = "theta",
  missing_handling = "construct-specific complete applicable cases; inapplicable is NA",
  exploratory_split = "exploration",
  confirmatory_split = "confirmation",
  domains = domain_items,
  d3_interpretation = paste(
    "Conditional professional-boundary construct only;",
    "not a population-wide reflective safety factor."
  )
)
writeLines(
  jsonlite::toJSON(analysis_manifest, pretty = TRUE, auto_unbox = TRUE),
  file.path(output_dir, "r_analysis_manifest.json"),
  useBytes = TRUE
)

cat("Core ordinal measurement analysis completed:", output_dir, "\n")
