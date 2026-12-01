"""Command-line interface for the SMARTSurv benchmark harness.

Examples::

    # one cell (PBC2, landmark 0, full data, Cox), split-level long table
    smartsurv run --cohort PBC2 --landmark 0 --setting full --model cox --out one.csv

    # full main-model grid over all five cohorts
    smartsurv run --role main --out results/run_main.csv

    # supplementary arms only
    smartsurv run --role supp --out results/run_supp.csv

    # register a third-party model by --model; see examples/new_model.py
"""
import argparse
import sys

import pandas as pd

from . import config, datasets, runner
from .models.registry import list_models


def _parse_settings(args):
    if args.setting == "full":
        return [("full", "-", 0.0)]
    rates = args.rate if args.rate else [0.4, 0.6]
    return [("missing", args.mechanism, float(rate)) for rate in rates]


def _parse_models(args):
    if args.model:
        return args.model
    if args.role == "all":
        return list_models()
    return list_models(role=args.role)


def cmd_run(args):
    settings = _parse_settings(args)
    models = _parse_models(args)
    cohorts = args.cohort or list(datasets.LOADERS)
    repeats = range(args.repeats) if args.repeats else range(config.B)

    rows = []
    for key in cohorts:
        data = datasets.load_cohort(key)
        t0s = args.landmark if args.landmark else data["landmarks"]
        for t0 in t0s:
            for setting, mech, rate in settings:
                for model_name in models:
                    for repeat in repeats:
                        try:
                            row = runner.evaluate_cell(key, data, float(t0), setting,
                                                      mech, rate, model_name, repeat)
                        except Exception as exc:  # keep the grid intact on a failed cell
                            row = dict(dataset=key, landmark=float(t0), setting=setting,
                                       mechanism=mech, rate=float(rate),
                                       model=model_name, repeat=repeat, auc=float("nan"))
                            if args.verbose:
                                print(f"[{key} t0={t0} {model_name}] failed: {exc}",
                                      file=sys.stderr)
                        if row is not None:
                            rows.append(row)

    df = pd.DataFrame(rows)
    if args.aggregate:
        df = runner.aggregate(df)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} rows -> {args.out}")
    else:
        print(df.to_string(index=False))
    return df


def cmd_list_models(_args):
    for role in ("main", "supp"):
        print(f"[{role}]")
        for name in list_models(role=role):
            print(f"  {name}")


def cmd_list_cohorts(_args):
    for key, loader in datasets.LOADERS.items():
        try:
            data = loader()
        except FileNotFoundError:
            print(f"{key}: not bundled (obtain under its data-use agreement; "
                  f"see DATA_SOURCES.md)")
            continue
        print(f"{key}: n={len(data['idf'])}, landmarks={data['landmarks']}, "
              f"horizon={data['horizon']}, biomarkers={data['biomarkers']}")


def build_parser():
    p = argparse.ArgumentParser(prog="smartsurv", description="SMARTSurv harness")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("run", help="evaluate a benchmark grid")
    pr.add_argument("--cohort", action="append", choices=list(datasets.LOADERS))
    pr.add_argument("--landmark", action="append", type=float)
    pr.add_argument("--setting", choices=["full", "missing"], default="full")
    pr.add_argument("--mechanism", default="MNAR", choices=["MCAR", "MAR", "MNAR"])
    pr.add_argument("--rate", action="append", type=float)
    pr.add_argument("--model", action="append", help="registered model name (repeatable)")
    pr.add_argument("--role", choices=["main", "supp", "all"], default="main")
    pr.add_argument("--repeats", type=int, help="number of fixed-seed splits (default B=5)")
    pr.add_argument("--aggregate", action="store_true", help="mean AUC over repeats")
    pr.add_argument("--out", help="output CSV path")
    pr.add_argument("--verbose", action="store_true")
    pr.set_defaults(func=cmd_run)

    pm = sub.add_parser("list-models", help="show registered models")
    pm.set_defaults(func=cmd_list_models)

    pc = sub.add_parser("list-cohorts", help="show loaded cohorts")
    pc.set_defaults(func=cmd_list_cohorts)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
