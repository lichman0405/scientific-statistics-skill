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
