# Statistical Failure Modes and Guardrails

Treat these as release-blocking mistakes.

1. Counting technical replicates as independent n.
2. Counting SEM particles/images/PXRD points/isotherm points as independent synthesis replicates.
3. Automatically deleting outliers.
4. Converting synthesis failure to ordinary missing data and dropping it silently.
5. Selecting parametric/nonparametric tests only from a normality p-value.
6. Using Student t-test as the default for independent groups.
7. Running many uncorrected pairwise t-tests for a multi-group question.
8. Claiming p>0.05 proves equivalence.
9. Reporting only p-values without estimates/effects where supported.
10. Claiming causal effects from correlation/ordinary observational OLS.
11. Running an unsupported advanced method by inventing an implementation in prose.
12. Hiding batch/treatment confounding.
13. Treating observation count as independent sample size when hierarchy module reports `experimental_unit_count != total_observations`.
14. Ignoring `observation_role` — treating `technical_replicate`, `repeated_measure`, or `sub_observation` rows as independent.
15. Accepting `independence_status = "assumed"` without confirming with experimental design when `needs_experimental_unit_confirmation: true`.
16. Claiming treatment effect when `COMPLETE_TREATMENT_BATCH_CONFOUNDING` is reported — treatment and batch are perfectly aliased, and no amount of statistical correction can rescue this.
17. Treating `SINGLE_BATCH_DESIGN` as equivalent to complete confounding — they are distinct failure modes with different implications.
18. Using observation-level data (including technical replicates) to build treatment × batch cross-tabulations instead of experimental-unit-level data.
19. Automatically applying batch correction (ComBat, normalization, residualisation) without first confirming the design supports separating treatment from batch.
20. Interpreting `NO_APPARENT_TREATMENT_BATCH_CONFOUNDING` as proof of no batch effect — it only means the current design does not show obvious structural confounding.
21. Silently deduplicating technical replicates and using the result as a mixed-model fitting dataset — diagnostic deduplication and model observation tables serve different purposes.
22. Taking the first/last/mode value when factor or nuisance varies within an experimental unit — this is a data integrity error that requires blocking, not silent resolution.
23. Treating `experimental_unit_count` as the effective sample size for fixed effects in mixed models — mixed-effects precision depends on the full observation structure and covariance model, not just the cluster count.
24. Fitting a mixed-effects model when `independence_status = "needs_confirmation"` — independence must be confirmed or explicitly assumed before random-effect estimation is meaningful.
25. Using REML log-likelihoods for fixed-effect model comparison — REML transforms the data to remove fixed effects; only ML likelihoods are comparable across different fixed-effect specifications.
26. Silently dropping failed experiments and fitting a mixed-effects model on the remainder — failed syntheses must be tracked and reported via `excluded_synthesis_ids`.
27. Ignoring singular-fit warnings — a singular random-effects covariance matrix means the model is over-parameterised; simplify the random-effects structure before interpreting results.
28. Reporting p-values from a model that did not converge — always check `convergence.status` before interpreting fixed-effect estimates.
29. Defaulting to a mixed model without checking whether the design supports random-effect estimation — fewer than 5 groups produce unstable variance estimates; fewer than 2 groups cannot estimate random effects at all.
30. Interpreting random-effects BLUPs as "true" group effects without acknowledging shrinkage — BLUPs are shrunken toward the population mean; their variance understates between-group differences.
31. Fitting a mixed model when the design matrix is numerically rank-deficient — always check rank on the actual expanded design matrix (after categorical encoding and intercept construction), not on the raw input columns or pairwise correlations.
32. Treating high pairwise predictor correlation as proof of rank deficiency — correlation is a heuristic; only the expanded design matrix SVD rank with relative tolerance determines whether a model is structurally unidentifiable.
33. Using raw covariance eigenvalue thresholds for predictor-unit-invariant singularity detection — raw covariance eigenvalues change under diagonal congruence `G' = D G D` (predictor rescaling). Use the **correlation matrix** `R = diag(G)^(-1/2) G diag(G)^(-1/2)` eigenvalues for structural singularity, standardized contributions `q_j = SD(re_j) × scale(Z_j) / SD(residual)` for boundary variance, and |ρ| from R for boundary correlation. These three are genuinely unit-invariant under both predictor and response rescaling.
34. Using a t-distribution for fixed-effect inference in mixed models — statsmodels MixedLM uses asymptotic normal (z) approximation for fixed effects; the output must label the distribution as `"z"` and the p-value method as `"asymptotic_normal"`, never `"t"`.
35. Reporting AIC/BIC from REML fits as comparable information criteria — REML transforms the data to remove fixed effects; AIC/BIC under REML are not comparable across different fixed-effect specifications and must be output as `null` with status `"not_applicable_under_reml"`.
36. Using pairwise correlation alone as a design-matrix check — correlation misses exact linear combinations (X3 = X1 + X2 can have moderate pairwise correlations but produce a rank-deficient design matrix); only SVD on the expanded design matrix reliably detects structural rank deficiency.
37. Claiming that raw covariance eigenvalue ratios, raw eigenvalues, or raw covariance condition numbers are predictor-unit invariant — under diagonal congruence `G' = D G D` (e.g., changing predictor from days to hours multiplies the slope column by 24), raw eigenvalues change. Raw eigenvalues depend on the predictor units; raw eigenvalue ratios and raw condition numbers are not invariant. Only the correlation matrix R and standardized q contributions are guaranteed invariant.
38. Using raw covariance eigenvalues or raw eigenvalue ratios for structural singularity classification — raw eigenvalues are unit-dependent and change under predictor-unit scaling. Classification must be based on correlation matrix eigenvalues, which are invariant under diagonal rescaling.
39. Treating raw covariance condition numbers as invariant diagnostics — the raw condition number changes under predictor-unit changes. A model fitted with time in hours may produce a different raw condition number than the same model fitted with time in days, even though both describe the same physical process.
40. Confusing empirical q_j values from re-fitted models with mathematical invariance — the formula `q_j = SD(b_j) × scale(Z_j) / SD(residual)` is mathematically invariant under predictor and response rescaling, but different optimizer convergence paths at different scales can produce different estimated `cov_re` matrices, and thus different empirical q_j values. Classification invariance (boolean flags) is the correct test; exact equality of empirical q_j values across differently-scaled fits is not guaranteed.
41. Counting all observations as independent replicates when the same experimental unit contributes multiple repeated-measure rows — repeated measures share a unit; the effective sample size for between-unit comparisons is the number of units, not the number of rows.
42. Running separate t-tests at each time point as the primary analysis for a treatment × time experiment — this inflates Type I error, ignores longitudinal correlation, and cannot answer the interaction question. Use a treatment × time interaction model (LMM or RM-ANOVA) with multiplicity-corrected post-hoc tests only after a significant interaction.
43. Silently dropping incomplete units from repeated-measures analyses — incomplete units must be explicitly counted and reported. Classical methods (paired t, RM-ANOVA, Friedman) that require complete cases must state how many units were excluded.
44. Reporting uncorrected RM-ANOVA p-values as primary results when sphericity is violated — always check Mauchly's test; if violated (p < 0.05), report Greenhouse-Geisser corrected p-values as the primary conclusion.
45. Mechanically selecting paired/RM-ANOVA/Friedman based on normality-test p-values — method selection is based on experimental structure, measurement scale, scientific estimand, and robustness requirements, not a Shapiro-Wilk routing table.
46. Treating technical replicates (multiple measurements on the same unit at the same occasion) as new repeated-measure occasions or independent observations, without explicit aggregation — classical methods require one value per (unit, occasion); unaggregated technical replicates must block the analysis.
47. Using time as continuous numeric in a model when the scientific question is about discrete categorical conditions — Python never decides categorical vs numeric; the Agent/user must specify based on the scientific estimand.
48. Auto-selecting an ICC variant (ICC(1,1) vs ICC(A,1) vs ICC(C,1)) — all six variants must be returned; the user/Agent must choose based on the scientific question. Python never picks one.
49. Classifying ICC values as "poor", "moderate", "good", or "excellent" — ICCs are reported as estimates with CIs; no automatic reliability classification is applied.
50. Reporting only Pearson r or ICC(C,1) and claiming two measurement methods agree — correlation is not agreement. Bland–Altman analysis is the primary tool for method agreement questions.
51. Concluding that two methods agree from a non-significant t-test of Bland–Altman bias — absence of significant bias is NOT proof of agreement. Report LoA boundaries and their CIs.
52. Computing CV on non-ratio-scale data — CV requires a meaningful zero and all-positive values. Translation-invariance failure (CV changes when a constant is added) must be documented.
53. Applying classical ICC to incomplete or unbalanced target × rater designs — missing cells require either `nan_policy="omit"` (listwise deletion) or switching to variance-component ICC.
54. Running Bland–Altman on repeated measurements per (target, method) without explicit aggregation — standard Bland–Altman requires one independent pair per target. Repeated measurements block the analysis unless aggregation is specified.
55. Conflating repeatability (within-unit), reproducibility (between-unit), reliability (ICC), and agreement (Bland–Altman) — these are distinct statistical questions requiring distinct tools.
