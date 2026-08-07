from __future__ import annotations

import argparse

from .batch_check import check_batch_confounding
from .compare import compare_multiple, compare_two_independent, compare_two_paired
from .correlation import correlate
from .descriptive import summarize
from .hierarchy import from_dataframe as hierarchy_from_dataframe
from .hierarchy import validate as hierarchy_validate
from .io import load_table
from .plots import group_plot, scatter_plot
from .qc import inspect_dataframe
from .regression import ols_regression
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


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "hierarchy":
        payload = _handle_hierarchy(args)
        print(emit_json(payload, getattr(args, "output", None)))
        return 0

    if args.command == "batch-check":
        payload = _handle_batch_check(args)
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
