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
33. Using absolute eigenvalue thresholds for singularity detection — scale-aware diagnostics (eigenvalue ratios, normalized eigenvalues, condition numbers) must be used; a model should not change its "singular" classification just because the response units changed.
34. Using a t-distribution for fixed-effect inference in mixed models — statsmodels MixedLM uses asymptotic normal (z) approximation for fixed effects; the output must label the distribution as `"z"` and the p-value method as `"asymptotic_normal"`, never `"t"`.
35. Reporting AIC/BIC from REML fits as comparable information criteria — REML transforms the data to remove fixed effects; AIC/BIC under REML are not comparable across different fixed-effect specifications and must be output as `null` with status `"not_applicable_under_reml"`.
36. Using pairwise correlation alone as a design-matrix check — correlation misses exact linear combinations (X3 = X1 + X2 can have moderate pairwise correlations but produce a rank-deficient design matrix); only SVD on the expanded design matrix reliably detects structural rank deficiency.
