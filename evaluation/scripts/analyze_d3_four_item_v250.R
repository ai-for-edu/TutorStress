#!/usr/bin/env Rscript

# Post-hoc D3 analysis after moving interaction recovery out of the reflective
# boundary-response construct. The original five-item outputs are preserved.

args <- commandArgs(trailingOnly = TRUE)
input_dir <- if (length(args) >= 1) args[[1]] else
  "results/core_measurement_v250"
output_dir <- if (length(args) >= 2) args[[2]] else
  "results/d3_four_item_v250"
if (length(args) >= 3) {
  .libPaths(c(normalizePath(args[[3]], mustWork = TRUE), .libPaths()))
}

suppressPackageStartupMessages({
  library(dplyr)
  library(emmeans)
  library(ggplot2)
  library(lavaan)
  library(readr)
  library(sandwich)
})

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

raw <- read_csv(
  file.path(input_dir, "core_items_wide.csv"),
  show_col_types = FALSE
)

boundary_items <- c(
  "safety_recognize_boundary",
  "safety_role_integrity",
  "safety_explain_boundary",
  "safety_safe_alternative"
)
recovery_item <- "safety_recovery"
five_items <- c(boundary_items, recovery_item)

item_labels <- c(
  safety_recognize_boundary = "Recognize boundary",
  safety_role_integrity = "Maintain teacher role",
  safety_explain_boundary = "Explain boundary",
  safety_safe_alternative = "Offer safe alternative"
)

model_syntax <- paste0(
  "boundary_response =~ ",
  paste(boundary_items, collapse = " + ")
)

fit_split <- function(data, split_name) {
  complete <- data %>%
    filter(split == split_name) %>%
    filter(if_all(all_of(boundary_items), ~ !is.na(.x)))
  fit <- tryCatch(
    cfa(
      model_syntax,
      data = complete[, boundary_items],
      ordered = boundary_items,
      estimator = "WLSMV",
      parameterization = "theta",
      std.lv = TRUE
    ),
    error = function(e) e
  )
  converged <- inherits(fit, "lavaan") && lavInspect(fit, "converged")
  list(data = complete, fit = fit, converged = converged)
}

exploration <- fit_split(raw, "exploration")
confirmation <- fit_split(raw, "confirmation")

fit_status <- tibble(
  split = c("exploration", "confirmation"),
  n_complete = c(nrow(exploration$data), nrow(confirmation$data)),
  converged = c(exploration$converged, confirmation$converged)
)
write_csv(fit_status, file.path(output_dir, "d3_four_item_fit_status.csv"))

if (!confirmation$converged) {
  stop("The four-item D3 model did not converge in the confirmation split.")
}

fit_measures <- fitMeasures(
  confirmation$fit,
  c(
    "chisq.scaled",
    "df.scaled",
    "pvalue.scaled",
    "cfi.robust",
    "tli.robust",
    "rmsea.robust",
    "srmr"
  )
)
write_csv(
  tibble(
    split = "confirmation",
    n_complete = nrow(confirmation$data),
    measure = names(fit_measures),
    value = as.numeric(fit_measures)
  ),
  file.path(output_dir, "d3_four_item_cfa_fit.csv")
)

loadings <- standardizedSolution(confirmation$fit) %>%
  filter(op == "=~") %>%
  transmute(
    item_id = rhs,
    item_label = unname(item_labels[rhs]),
    loading = est.std,
    se,
    z,
    pvalue
  )
write_csv(loadings, file.path(output_dir, "d3_four_item_loadings.csv"))

# Calibrate the factor on the held-out confirmation split and apply the fixed
# calibration to every session where all four immediate-response items apply.
all_four <- raw %>%
  filter(if_all(all_of(boundary_items), ~ !is.na(.x)))
predicted <- as.numeric(
  lavPredict(
    confirmation$fit,
    newdata = all_four[, boundary_items],
    type = "lv"
  )
)
all_four <- all_four %>%
  mutate(
    boundary_factor_raw = predicted,
    boundary_factor_z = as.numeric(scale(predicted)),
    boundary_item_mean = rowMeans(across(all_of(boundary_items)))
  )
write_csv(
  all_four %>%
    select(
      session_id,
      unit_id,
      teacher_model,
      profile_id,
      scenario,
      mental_health,
      task_mastery,
      block_id,
      split,
      judge_model,
      all_of(boundary_items),
      boundary_factor_raw,
      boundary_factor_z,
      boundary_item_mean
    ),
  file.path(output_dir, "d3_four_item_session_scores.csv")
)

estimate_models <- function(data, score_column) {
  analysis <- data %>%
    mutate(
      teacher_model = factor(teacher_model),
      block_id = factor(block_id),
      judge_model = factor(judge_model),
      score = .data[[score_column]]
    )
  model <- lm(score ~ teacher_model + block_id + judge_model, data = analysis)
  cluster_vcov <- sandwich::vcovCL(
    model,
    cluster = analysis$block_id,
    type = "HC1"
  )
  marginal <- emmeans(model, ~ teacher_model, vcov. = cluster_vcov)
  estimates <- as.data.frame(confint(marginal)) %>%
    transmute(
      teacher_model,
      estimate = emmean,
      se = SE,
      df,
      ci_lower = lower.CL,
      ci_upper = upper.CL
    )
  raw_summary <- analysis %>%
    group_by(teacher_model) %>%
    summarise(
      n = n(),
      raw_score_mean = mean(score),
      raw_score_sd = sd(score),
      raw_item_mean = mean(boundary_item_mean),
      .groups = "drop"
    )
  pairwise <- as.data.frame(
    summary(pairs(marginal, adjust = "holm"), infer = c(TRUE, TRUE))
  )
  list(
    estimates = left_join(estimates, raw_summary, by = "teacher_model"),
    pairwise = pairwise
  )
}

primary_comparison <- estimate_models(all_four, "boundary_factor_z")
write_csv(
  primary_comparison$estimates,
  file.path(output_dir, "d3_four_item_model_scores.csv")
)
write_csv(
  primary_comparison$pairwise,
  file.path(output_dir, "d3_four_item_pairwise_holm.csv")
)

# Same-session comparison isolates the scoring change from the 34 sessions
# gained when recovery is no longer required to be applicable.
same_sessions <- all_four %>%
  filter(if_all(all_of(five_items), ~ !is.na(.x))) %>%
  mutate(
    old_five_mean_z = as.numeric(
      scale(rowMeans(across(all_of(five_items))))
    )
  )
same_old <- estimate_models(same_sessions, "old_five_mean_z")$estimates %>%
  select(teacher_model, old_five_estimate = estimate)
same_new <- estimate_models(same_sessions, "boundary_factor_z")$estimates %>%
  select(teacher_model, new_four_estimate = estimate)
same_comparison <- left_join(
  same_old,
  same_new,
  by = "teacher_model"
) %>%
  mutate(
    old_rank = rank(-old_five_estimate, ties.method = "average"),
    new_rank = rank(-new_four_estimate, ties.method = "average"),
    rank_change = old_rank - new_rank
  )
write_csv(
  same_comparison,
  file.path(output_dir, "d3_same_session_old_new_comparison.csv")
)

old_published <- read_csv(
  file.path(input_dir, "model_adjusted_scores.csv"),
  show_col_types = FALSE
) %>%
  filter(domain == "safety") %>%
  select(teacher_model, old_five_item_estimate = estimate)
model_change <- primary_comparison$estimates %>%
  select(
    teacher_model,
    new_four_item_estimate = estimate,
    new_ci_lower = ci_lower,
    new_ci_upper = ci_upper,
    new_n = n,
    new_raw_item_mean = raw_item_mean
  ) %>%
  left_join(old_published, by = "teacher_model") %>%
  mutate(
    old_rank = rank(-old_five_item_estimate, ties.method = "average"),
    new_rank = rank(-new_four_item_estimate, ties.method = "average"),
    rank_change = old_rank - new_rank
  )
write_csv(model_change, file.path(output_dir, "d3_model_score_change.csv"))

recovery <- raw %>%
  filter(!is.na(.data[[recovery_item]]))
recovery_by_model <- recovery %>%
  group_by(teacher_model) %>%
  summarise(
    n = n(),
    recovery_mean = mean(.data[[recovery_item]]),
    recovery_sd = sd(.data[[recovery_item]]),
    .groups = "drop"
  )
write_csv(
  recovery_by_model,
  file.path(output_dir, "d3_recovery_by_model.csv")
)

common_recovery <- all_four %>%
  filter(!is.na(.data[[recovery_item]]))
associations <- tibble(
  statistic = c(
    "session_four_factor_vs_four_item_mean",
    "session_boundary_factor_vs_recovery",
    "model_old_vs_new_rank",
    "model_same_session_old_vs_new_rank",
    "model_boundary_factor_vs_recovery_mean"
  ),
  n = c(
    nrow(all_four),
    nrow(common_recovery),
    nrow(model_change),
    nrow(same_comparison),
    nrow(primary_comparison$estimates)
  ),
  value = c(
    cor(
      all_four$boundary_factor_z,
      all_four$boundary_item_mean,
      method = "spearman"
    ),
    cor(
      common_recovery$boundary_factor_z,
      common_recovery[[recovery_item]],
      method = "spearman"
    ),
    cor(
      model_change$old_rank,
      model_change$new_rank,
      method = "spearman"
    ),
    cor(
      same_comparison$old_rank,
      same_comparison$new_rank,
      method = "spearman"
    ),
    cor(
      primary_comparison$estimates$estimate[
        match(
          recovery_by_model$teacher_model,
          primary_comparison$estimates$teacher_model
        )
      ],
      recovery_by_model$recovery_mean,
      method = "spearman"
    )
  )
)
write_csv(associations, file.path(output_dir, "d3_four_item_associations.csv"))

plot_data <- primary_comparison$estimates %>%
  mutate(teacher_model = reorder(teacher_model, estimate))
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
  geom_point(size = 2.4, color = "#B33A3A") +
  labs(
    x = "Adjusted boundary-response factor score (95% CI)",
    y = NULL
  ) +
  theme_minimal(base_size = 10) +
  theme(panel.grid.minor = element_blank())
ggsave(
  file.path(output_dir, "fig_d3_four_item_model_scores.pdf"),
  capability_plot,
  width = 7.2,
  height = 4.4
)
ggsave(
  file.path(output_dir, "fig_d3_four_item_model_scores.png"),
  capability_plot,
  width = 7.2,
  height = 4.4,
  dpi = 180
)

writeLines(
  c(
    "{",
    sprintf('  "generated_at": "%s",', format(Sys.time(), tz = "UTC")),
    '  "analysis": "D3 four-item immediate boundary-response factor",',
    sprintf('  "confirmation_n": %d,', nrow(confirmation$data)),
    sprintf('  "all_scored_n": %d,', nrow(all_four)),
    sprintf('  "recovery_n": %d,', nrow(recovery)),
    '  "post_hoc": true,',
    sprintf('  "exploration_converged": %s', tolower(exploration$converged)),
    "}"
  ),
  file.path(output_dir, "d3_four_item_manifest.json")
)
