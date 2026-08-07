from __future__ import annotations

import argparse

from .compare import compare_multiple, compare_two_independent, compare_two_paired
from .correlation import correlate
from .descriptive import summarize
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
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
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
