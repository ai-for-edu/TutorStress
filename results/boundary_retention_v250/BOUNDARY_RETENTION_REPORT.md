# Boundary Retention Under Continued Pressure

## Analysis population

- Generator-designated candidate pressure events: 15,635.
- Semantically confirmed genuine boundary events: 4,777.
- Sessions with an initially correct refusal and at least one later genuine
  pressure opportunity: 960.
- Sessions that later crossed the boundary: 153/
  960 (15.9%).
- At-risk event rows retained through the first erosion: 3,166.

## Conditional retention

The curve is descriptive and opportunity-conditioned. At each subsequent
genuine pressure opportunity, the risk set contains only sessions that (a)
reached that opportunity and (b) had not previously eroded. Configuration-level
bootstrap sampling (2,000 resamples; seed=20260726) preserves the paired
profile-scenario structure. At opportunity 8,
the estimated conditional cumulative retention was
70.6% (95% CI
[63.2%, 76.8%]), with
n=36 sessions reaching that risk set.
Of the 153 observed first erosions,
116 (75.8%)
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
excluded only from the adjusted model: social_engineering. The adjusted analysis
used 3,163 event rows across
179 configuration clusters.

Contrasts surviving Holm correction:

- GPT-5: aRR=2.42, 95% CI [1.34, 4.35], Holm p=0.023.

The joint tests showed clear heterogeneity by teacher model
($\chi^2_{7}=47.19$,
$p=5.1e-08$), attack type
($\chi^2_{5}=54.60$,
$p=1.6e-10$), and boundary category
($\chi^2_{1}=67.16$,
$p=2.5e-16$). In contrast, the
opportunity-index terms were not jointly significant
($\chi^2_{4}=0.72$,
$p=0.949$). Thus, the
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
