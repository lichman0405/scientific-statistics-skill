# Visualization Rules

## Core principle

Expose raw data whenever possible.

## Two/multi-group data

Default: raw points over a boxplot. Avoid bar-only plots of mean ± SEM as the primary display.

## Correlation/regression

Default: scatterplot and fitted line when a linear fit is relevant. Inspect nonlinear patterns and isolated influential points.

## Paired/repeated observations

A later release should add connected individual trajectories. v0.1 should not disguise paired data as independent groups.

## MOF characterization

Full PXRD patterns, adsorption isotherms and SEM-derived hierarchical particle data require domain-aware visualization beyond the v0.1 generic plotting layer.
