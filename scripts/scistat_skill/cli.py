from __future__ import annotations

import argparse
import sys

from .batch_check import (
    build_model_observation_table,
    check_batch_confounding,
    experimental_unit_column_issue,
)
from .compare import compare_multiple, compare_two_independent, compare_two_paired
from .correlation import correlate
from .descriptive import summarize
from .hierarchy import from_dataframe as hierarchy_from_dataframe
from .hierarchy import validate as hierarchy_validate
from .io import load_table
from .mixed import (
    compare_nested_fixed_effect_models,
    fit_mixed_model,
    formula_fixed_effect_terms,
    validate_mixed_model_spec,
)
from .plots import group_plot, scatter_plot
from .qc import inspect_dataframe
from .regression import ols_regression
from .repeated import (
    compare_two_paired_occasions,
    fit_friedman,
    fit_repeated_anova,
    fit_repeated_lmm,
    inspect_repeated_structure,
    recommend_repeated_method,
)
from .reproducibility import (
    bland_altman_agreement,
    compute_cv,
    compute_icc,
    compute_variance_component_icc,
    estimate_variance_components,
    inspect_reproducibility_structure,
    recommend_reproducibility_method,
)
from .utils import emit_json


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scistat", description="Deterministic statistical helpers for the Scientific Statistics Skill")
    sub = p.add_subparsers(dest="command", required=True)

    def add_input(sp):
        sp.add_argument("file")
        sp.add_argument("--sheet", default=None)
        sp.add_argument("--output", default=None)

    sp = sub.add_parser("inspect")
    add_input(sp)

    sp = sub.add_parser("describe")
    add_input(sp)
    sp.add_argument("--columns", nargs="+", required=True)
    sp.add_argument("--group")

    sp = sub.add_parser("compare")
    add_input(sp)
    sp.add_argument("--response", required=True)
    sp.add_argument("--group", required=True)
    sp.add_argument("--method", required=True, choices=["welch", "student", "mannwhitney", "paired_t", "wilcoxon", "anova", "welch_anova", "kruskal"])
    sp.add_argument("--levels", nargs=2)
    sp.add_argument("--pair-id")
    sp.add_argument("--no-posthoc", action="store_true")
    sp.add_argument("--correction", default="holm")

    sp = sub.add_parser("correlate")
    add_input(sp)
    sp.add_argument("--x", required=True)
    sp.add_argument("--y", required=True)
    sp.add_argument("--method", choices=["pearson", "spearman"], default="pearson")
    sp.add_argument("--bootstrap", type=int, default=2000)
    sp.add_argument("--seed", type=int, default=20260807)

    sp = sub.add_parser("regress")
    add_input(sp)
    sp.add_argument("--formula", required=True)

    sp = sub.add_parser("plot-group")
    sp.add_argument("file")
    sp.add_argument("--sheet", default=None)
    sp.add_argument("--response", required=True)
    sp.add_argument("--group", required=True)
    sp.add_argument("--output", required=True)

    sp = sub.add_parser("plot-scatter")
    sp.add_argument("file")
    sp.add_argument("--sheet", default=None)
    sp.add_argument("--x", required=True)
    sp.add_argument("--y", required=True)
    sp.add_argument("--output", required=True)

    sp = sub.add_parser("batch-check")
    add_input(sp)
    sp.add_argument("--treatment", default=None, dest="treatment_column")
    sp.add_argument("--batch", default=None, dest="batch_column")
    sp.add_argument("--synthesis", default=None, dest="synthesis_column")
    sp.add_argument("--experimental-unit", default=None, dest="experimental_unit_column")
    sp.add_argument("--operator", default=None, dest="operator_column")
    sp.add_argument("--instrument", default=None, dest="instrument_column")
    sp.add_argument("--factor", default=None, dest="factor_col")
    sp.add_argument("--nuisance", default=None, dest="nuisance_col")
    sp.add_argument("--factor-label", default=None)
    sp.add_argument("--nuisance-label", default=None)
    sp.add_argument("--independence-status", default=None, dest="independence_status")

    sp = sub.add_parser("mixed")
    add_input(sp)
    sp.add_argument("--response", required=True, help="Numeric response column")
    sp.add_argument("--fixed-effects", nargs="*", default=None, help="Fixed-effect column names (optional when --formula is given)")
    sp.add_argument("--random-effects", nargs="+", required=True, help="Random-effect terms (e.g. 1 for random intercept, 1 temperature for random slope)")
    sp.add_argument("--grouping", default="experimental_unit_id", help="Grouping column (default: experimental_unit_id)")
    sp.add_argument("--no-reml", action="store_true", dest="no_reml", help="Use ML instead of REML")
    sp.add_argument("--formula", default=None, help="Full R-style formula (overrides --fixed-effects)")
    sp.add_argument("--independence-status", default="assumed", dest="independence_status", choices=["confirmed", "assumed", "needs_confirmation"])
    sp.add_argument("--random-slope", default=None, dest="random_slope", help="Single random-slope column")
    sp.add_argument("--synthesis", default=None, dest="synthesis_column", help="Experimental unit column for build_model_observation_table")
    sp.add_argument("--experimental-unit", default=None, dest="experimental_unit_column", help="Explicit experimental-unit column (wins over --synthesis)")
    sp.add_argument("--status-column", default=None, dest="status_column", help="Column with synthesis status for exclusion classification")
    sp.add_argument("--confidence-level", type=float, default=0.95, dest="confidence_level", help="Confidence level for fixed-effect CIs (default: 0.95)")
    sp.add_argument("--validate-only", action="store_true", dest="validate_only", help="Only validate, do not fit")
    sp.add_argument("--compare", action="store_true", help="Compare nested models (requires --reduced-fixed-effects or --reduced-formula)")
    sp.add_argument("--reduced-fixed-effects", nargs="*", default=None, dest="reduced_fixed_effects", help="Reduced fixed effects for nested comparison")
    sp.add_argument("--reduced-formula", default=None, dest="reduced_formula", help="Reduced R-style formula for nested comparison (with --formula)")

    sp = sub.add_parser("repeated")
    add_input(sp)
    sp.add_argument("--response", required=True, help="Numeric response column")
    sp.add_argument("--occasion", required=True, help="Occasion / time column")
    sp.add_argument("--experimental-unit", default="experimental_unit_id", help="Experimental unit column (default: experimental_unit_id)")
    sp.add_argument("--treatment", default=None, help="Treatment column for treatment x time designs")
    sp.add_argument("--independence-status", default="assumed", choices=["confirmed", "assumed", "needs_confirmation"])
    sp.add_argument("--method", default="recommend", choices=["recommend", "inspect", "paired_t", "wilcoxon", "rm_anova", "friedman", "lmm"], help="Analysis method (default: recommend)")
    sp.add_argument("--aggregation", default="none", choices=["none", "mean", "median"], help="Technical replicate aggregation (default: none)")
    sp.add_argument("--occasion-levels", nargs=2, default=None, help="Two occasion levels for paired analysis")
    sp.add_argument("--confidence-level", type=float, default=0.95, help="Confidence level for paired CI (default: 0.95)")
    sp.add_argument("--occasion-numeric", action="store_true", default=False, help="Treat occasion as numeric continuous (shortcut for --occasion-representation continuous)")
    sp.add_argument("--occasion-representation", default="unspecified", choices=["categorical", "continuous", "unspecified"], help="Scientific representation of occasion: categorical (discrete labels) or continuous (numeric quantity). Python never auto-decides. (default: unspecified)")
    sp.add_argument("--random-slope", default=None, help="Random slope column for LMM")

    sp = sub.add_parser("reproducibility")
    add_input(sp)
    sp.add_argument("--response", required=True, help="Numeric response column")
    sp.add_argument("--experimental-unit", default="experimental_unit_id", help="Experimental unit column (default: experimental_unit_id)")
    sp.add_argument("--target", default=None, help="Target / subject column (for ICC, Bland-Altman)")
    sp.add_argument("--rater", default=None, help="Rater / method / session column (for ICC)")
    sp.add_argument("--method-column", default=None, dest="method_column", help="Method / instrument column (for Bland-Altman)")
    sp.add_argument("--operator", default=None, help="Operator column")
    sp.add_argument("--instrument", default=None, help="Instrument column")
    sp.add_argument("--method", default="recommend", choices=["recommend", "inspect", "variance_decomposition", "vc_icc", "classical_icc", "cv", "bland_altman"], help="Analysis method (default: recommend)")
    sp.add_argument("--aggregation", default="none", choices=["none", "mean", "median"], help="Technical replicate aggregation (default: none)")
    sp.add_argument("--method-a", default=None, dest="method_a", help="Method A label (for Bland-Altman)")
    sp.add_argument("--method-b", default=None, dest="method_b", help="Method B label (for Bland-Altman)")
    sp.add_argument("--nan-policy", default="raise", choices=["raise", "omit"], help="NaN handling (default: raise)")
    sp.add_argument("--scale-type", default="unknown", choices=["ratio", "unknown"], help="Scale type (default: unknown)")
    sp.add_argument("--acceptable-lower", type=float, default=None, help="User-defined acceptable lower bound (Bland-Altman)")
    sp.add_argument("--acceptable-upper", type=float, default=None, help="User-defined acceptable upper bound (Bland-Altman)")
    sp.add_argument("--measurement", default=None, help="Column identifying individual measurement replicates")
    sp.add_argument("--session", default=None, help="Session / day column")
    sp.add_argument("--repro-status-column", default=None, dest="repro_status_column", help="Synthesis status column for failed-synthesis provenance")
    sp.add_argument("--independence-status", default="assumed", choices=["confirmed", "assumed", "needs_confirmation"])

    sp = sub.add_parser("hierarchy")
    add_input(sp)
    sp.add_argument("--id-column")
    sp.add_argument("--synthesis-column")
    sp.add_argument("--sample-column")
    sp.add_argument("--measurement-column")
    sp.add_argument("--observation-role-column")
    sp.add_argument("--replicate-type-column")  # deprecated, mapped to observation_role
    sp.add_argument("--batch-column")
    sp.add_argument("--operator-column")
    sp.add_argument("--instrument-column")
    sp.add_argument("--response-column")
    sp.add_argument("--time-column")
    sp.add_argument("--cycle-column")
    sp.add_argument("--status-column")
    sp.add_argument("--experimental-unit-column", default=None, dest="experimental_unit_column")
    return p


def _handle_hierarchy(args) -> dict:
    """Route hierarchy command to JSON validation or DataFrame builder."""
    import json
    from pathlib import Path

    ext = Path(args.file).suffix.lower()
    if ext == ".json":
        with open(args.file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        observations = payload.get("observations", payload if isinstance(payload, list) else [])
        return hierarchy_validate(observations)

    # Tabular input — use from_dataframe
    df = load_table(args.file, getattr(args, "sheet", None))
    return hierarchy_from_dataframe(
        df,
        id_column=args.id_column,
        synthesis_column=args.synthesis_column,
        sample_column=args.sample_column,
        measurement_column=args.measurement_column,
        observation_role_column=args.observation_role_column,
        replicate_type_column=args.replicate_type_column,
        batch_column=args.batch_column,
        operator_column=args.operator_column,
        instrument_column=args.instrument_column,
        response_column=args.response_column,
        time_column=args.time_column,
        cycle_column=args.cycle_column,
        status_column=args.status_column,
        experimental_unit_column=getattr(args, "experimental_unit_column", None),
    )


def _handle_batch_check(args) -> dict:
    """Run batch / confounding diagnostics on tabular data."""
    df = load_table(args.file, getattr(args, "sheet", None))
    return check_batch_confounding(
        df,
        treatment_column=args.treatment_column,
        batch_column=args.batch_column,
        synthesis_column=args.synthesis_column,
        experimental_unit_column=args.experimental_unit_column,
        operator_column=args.operator_column,
        instrument_column=args.instrument_column,
        factor=args.factor_label,
        factor_column=args.factor_col,
        nuisance=args.nuisance_label,
        nuisance_column=args.nuisance_col,
        independence_status=args.independence_status,
    )


def _handle_mixed(args) -> dict:
    """Fit or validate a linear mixed-effects model."""
    df = load_table(args.file, getattr(args, "sheet", None))

    synthesis_column = getattr(args, "synthesis_column", None)
    experimental_unit_column = getattr(args, "experimental_unit_column", None)
    formula = getattr(args, "formula", None)

    # An explicitly declared experimental-unit column must exist.  A typo
    # must never silently fall back to --synthesis or row pseudo-units,
    # and never record fake "explicit_column" provenance.
    eu_issue = experimental_unit_column_issue(df, experimental_unit_column)
    if eu_issue is not None:
        return {
            "error": eu_issue["code"],
            "fitted": False,
            "fit_status": "blocked",
            "issues": [eu_issue],
        }

    # When --formula is given without --fixed-effects, derive the
    # validation terms from the formula RHS so pre-fit validation
    # (predictor existence, constant predictors, complete-case rows) uses
    # the same predictors as the actual formula fit.
    formula_terms = formula_fixed_effect_terms(formula) if formula else []

    # Build model observation table when synthesis or an explicit
    # experimental-unit column is provided.  Explicit wins: it takes
    # precedence over --synthesis (build_model_observation_table).
    grouping_provenance: dict | None = None
    if synthesis_column or experimental_unit_column:
        df = build_model_observation_table(
            df,
            synthesis_column=synthesis_column,
            experimental_unit_column=experimental_unit_column,
        )
        if experimental_unit_column and synthesis_column:
            grouping_provenance = {
                "source": "explicit_column",
                "experimental_unit_column": experimental_unit_column,
                "synthesis_column": synthesis_column,
                "note": (
                    "explicit experimental-unit column takes precedence "
                    "over --synthesis for the experimental_unit_id grouping."
                ),
            }
        elif experimental_unit_column:
            grouping_provenance = {
                "source": "explicit_column",
                "experimental_unit_column": experimental_unit_column,
            }
        else:
            grouping_provenance = {
                "source": "synthesis_column",
                "synthesis_column": synthesis_column,
            }

    if args.validate_only:
        payload = validate_mixed_model_spec(
            df,
            response=args.response,
            fixed_effects=args.fixed_effects or formula_terms,
            random_effects=args.random_effects,
            grouping=args.grouping,
            independence_status=args.independence_status,
            random_slope=args.random_slope,
            status_column=getattr(args, "status_column", None),
        )
    elif args.compare:
        reduced_formula = getattr(args, "reduced_formula", None)
        if reduced_formula:
            if formula is None:
                return {
                    "error": "--reduced-formula requires --formula",
                    "hint": "Provide the full formula for nested comparison.",
                }
            payload = compare_nested_fixed_effect_models(
                df,
                response=args.response,
                fixed_effects_full=args.fixed_effects or [],
                fixed_effects_reduced=args.reduced_fixed_effects or [],
                random_effects=args.random_effects,
                grouping=args.grouping,
                independence_status=args.independence_status,
                formula_full=formula,
                formula_reduced=reduced_formula,
            )
        elif args.reduced_fixed_effects is None:
            return {
                "error": "--compare requires --reduced-fixed-effects or --reduced-formula",
                "hint": "Specify the reduced model for nested comparison.",
            }
        elif not args.fixed_effects:
            return {
                "error": "--compare with --reduced-fixed-effects requires --fixed-effects",
                "hint": "Provide the full model's fixed effects for list-based comparison.",
            }
        else:
            payload = compare_nested_fixed_effect_models(
                df,
                response=args.response,
                fixed_effects_full=args.fixed_effects,
                fixed_effects_reduced=args.reduced_fixed_effects,
                random_effects=args.random_effects,
                grouping=args.grouping,
                independence_status=args.independence_status,
            )
    else:
        if not args.fixed_effects and not formula:
            return {
                "error": "--fixed-effects or --formula is required",
                "hint": "Specify fixed effects as column names or an R-style formula.",
            }
        payload = fit_mixed_model(
            df,
            response=args.response,
            fixed_effects=args.fixed_effects or formula_terms,
            random_effects=args.random_effects,
            grouping=args.grouping,
            reml=not args.no_reml,
            formula=formula,
            independence_status=args.independence_status,
            random_slope=args.random_slope,
            status_column=getattr(args, "status_column", None),
            confidence_level=getattr(args, "confidence_level", 0.95),
        )

    if grouping_provenance is not None:
        payload["experimental_unit_provenance"] = grouping_provenance
    return payload


def _handle_repeated(args) -> dict:
    """Route repeated command to inspection, recommendation, or fitting."""
    df = load_table(args.file, getattr(args, "sheet", None))

    if args.method == "inspect":
        return inspect_repeated_structure(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            treatment=args.treatment,
            independence_status=args.independence_status,
        )

    if args.method == "recommend":
        # Resolve occasion representation: --occasion-representation takes
        # precedence; --occasion-numeric maps to "continuous" for back compat.
        representation = args.occasion_representation
        if representation == "unspecified" and args.occasion_numeric:
            representation = "continuous"
        return recommend_repeated_method(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            treatment=args.treatment,
            independence_status=args.independence_status,
            occasion_representation=representation,
        )

    if args.method in ("paired_t", "wilcoxon"):
        return compare_two_paired_occasions(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            occasion_levels=args.occasion_levels,
            method=args.method,
            aggregation=args.aggregation,
            confidence=getattr(args, "confidence_level", 0.95),
        )

    if args.method == "rm_anova":
        return fit_repeated_anova(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            aggregation=args.aggregation,
        )

    if args.method == "friedman":
        return fit_friedman(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            aggregation=args.aggregation,
        )

    if args.method == "lmm":
        return fit_repeated_lmm(
            df,
            experimental_unit=args.experimental_unit,
            occasion=args.occasion,
            response=args.response,
            occasion_numeric=args.occasion_numeric,
            random_slope=args.random_slope,
            treatment=args.treatment,
            independence_status=args.independence_status,
            aggregation=args.aggregation,
        )

    return {"error": f"Unknown repeated method: {args.method}"}


def _handle_reproducibility(args) -> dict:
    """Route reproducibility command to inspection, recommendation, or analysis."""
    df = load_table(args.file, getattr(args, "sheet", None))
    repro_status = getattr(args, "repro_status_column", None)
    session = getattr(args, "session", None)

    if args.method == "inspect":
        return inspect_reproducibility_structure(
            df,
            experimental_unit=args.experimental_unit,
            target=args.target,
            measurement=args.measurement,
            response=args.response,
            method_column=args.method_column,
            instrument=args.instrument,
            operator=args.operator,
            session=session,
            independence_status=args.independence_status,
            status_column=repro_status,
        )

    if args.method == "recommend":
        return recommend_reproducibility_method(
            df,
            experimental_unit=args.experimental_unit,
            target=args.target,
            response=args.response,
            method_column=args.method_column,
            measurement=args.measurement,
            instrument=args.instrument,
            session=session,
            independence_status=args.independence_status,
            status_column=repro_status,
        )

    if args.method == "variance_decomposition":
        return estimate_variance_components(
            df,
            experimental_unit=args.experimental_unit,
            response=args.response,
            independence_status=args.independence_status,
            scale_type=args.scale_type,
            status_column=repro_status,
        )

    if args.method == "vc_icc":
        return compute_variance_component_icc(
            df,
            experimental_unit=args.experimental_unit,
            response=args.response,
            independence_status=args.independence_status,
            scale_type=args.scale_type,
        )

    if args.method == "classical_icc":
        if args.target is None or args.rater is None:
            return {
                "error": "--target and --rater are required for classical ICC",
                "status": "invalid",
            }
        return compute_icc(
            df,
            target=args.target,
            rater=args.rater,
            response=args.response,
            nan_policy=args.nan_policy,
        )

    if args.method == "cv":
        return compute_cv(
            df,
            experimental_unit=args.experimental_unit,
            response=args.response,
            scale_type=args.scale_type,
            overall=True,
            status_column=repro_status,
        )

    if args.method == "bland_altman":
        if args.target is None or args.method_column is None:
            return {
                "error": "--target and --method-column are required for Bland-Altman",
                "status": "invalid",
            }
        if args.method_a is None or args.method_b is None:
            return {
                "error": "--method-a and --method-b are required for Bland-Altman",
                "status": "invalid",
            }
        return bland_altman_agreement(
            df,
            target=args.target,
            method_column=args.method_column,
            method_a=args.method_a,
            method_b=args.method_b,
            response=args.response,
            aggregation=args.aggregation,
            acceptable_lower=args.acceptable_lower,
            acceptable_upper=args.acceptable_upper,
        )

    return {"error": f"Unknown reproducibility method: {args.method}"}


def main(argv=None) -> int:
    # Machine-readable output must be UTF-8 even on consoles with legacy
    # encodings (e.g. Windows GBK): statistical symbols such as "²" in
    # partial-eta² notes would otherwise raise UnicodeEncodeError on print.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass  # pre-3.7 streams or redirected handles

    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except ValueError as exc:
        # User-data conditions (e.g. <3 groups for a multi-group test,
        # non-numeric correlation input) must produce a clean machine-
        # readable payload, not a raw traceback.
        payload = {"error": "INVALID_INPUT", "detail": str(exc)}
        print(emit_json(payload, getattr(args, "output", None)))
        return 1


def _dispatch(args) -> int:

    if args.command == "hierarchy":
        payload = _handle_hierarchy(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    if args.command == "batch-check":
        payload = _handle_batch_check(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    if args.command == "mixed":
        payload = _handle_mixed(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    if args.command == "repeated":
        payload = _handle_repeated(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    if args.command == "reproducibility":
        payload = _handle_reproducibility(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    df = load_table(args.file, getattr(args, "sheet", None))

    if args.command == "inspect":
        payload = inspect_dataframe(df)
    elif args.command == "describe":
        payload = summarize(df, args.columns, args.group)
    elif args.command == "compare":
        if args.method in {"paired_t", "wilcoxon"}:
            if not args.pair_id:
                raise SystemExit("--pair-id is required for paired methods")
            payload = compare_two_paired(df, args.response, args.group, args.pair_id, args.method, args.levels)
        elif args.method in {"welch", "student", "mannwhitney"}:
            payload = compare_two_independent(df, args.response, args.group, args.method, args.levels)
        else:
            payload = compare_multiple(df, args.response, args.group, args.method, not args.no_posthoc, args.correction)
    elif args.command == "correlate":
        payload = correlate(df, args.x, args.y, args.method, bootstrap=args.bootstrap, seed=args.seed)
    elif args.command == "regress":
        payload = ols_regression(df, args.formula)
    elif args.command == "plot-group":
        path = group_plot(df, args.response, args.group, args.output)
        print(path)
        return 0
    elif args.command == "plot-scatter":
        path = scatter_plot(df, args.x, args.y, args.output)
        print(path)
        return 0
    else:
        raise RuntimeError("Unhandled command")

    print(emit_json(payload, getattr(args, "output", None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
