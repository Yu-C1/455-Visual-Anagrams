"""Builds the results tables from results/scores.csv, next to the paper's numbers.

Run:
    python scripts/make_tables.py               # Table 1: per dataset and method
    python scripts/make_tables.py --table 2     # Table 2: one row per setting (ablations)

Table 1 uses only the main runs, settings named <method>_<dataset> such as
ours_cifar and tancik_custom. Other settings (ablations) are left out and listed;
they belong in Table 2. --settings overrides this.

Writes results/tables/table<N>.md and table<N>.tex and prints the markdown.
Columns: n images, mean alignment A, its 90th and 95th percentiles, same for C.
Paper rows are marked source = paper. The paper's own dataset is not public, so
its rows (dataset paper-own) are a reference for our custom set, not a match.
"""
import argparse
import os
import sys

import pandas as pd

from anagrams.results import format_table, paper_table, read_scores, split_main_runs, summarize

DATASET_ORDER = {"cifar": 0, "custom": 1, "paper-own": 2}
METHOD_ORDER = {"burgert": 0, "tancik": 1, "ours": 2}


def pick_clip_model(scores, wanted):
    models = sorted(scores["clip_model"].dropna().unique())
    if wanted:
        if wanted not in models:
            sys.exit(f"no scores for CLIP {wanted}; the CSV has {models}")
        return scores[scores["clip_model"] == wanted], wanted
    if len(models) > 1:
        sys.exit(f"scores from several CLIP models {models}: choose one with --clip-model")
    return scores, models[0] if models else "none"


def table1(scores, with_paper):
    ours = summarize(scores, by=["dataset", "method"])
    ours.insert(0, "source", "this work")
    parts = [ours]
    if with_paper:
        paper = paper_table(1)
        paper.insert(0, "source", "paper")
        parts.append(paper)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(
        by=["dataset", "method", "source"],
        key=lambda col: col.map(DATASET_ORDER) if col.name == "dataset"
        else col.map(METHOD_ORDER) if col.name == "method" else col,
        na_position="last", kind="stable",
    )
    return df[["dataset", "method", "source", "n", "A", "A_0.9", "A_0.95", "C", "C_0.9", "C_0.95"]]


def table2(scores, with_paper):
    ours = summarize(scores, by=["setting"])
    ours.insert(0, "source", "this work")
    parts = [ours]
    if with_paper:
        paper = paper_table(2)
        paper.insert(0, "source", "paper")
        parts.append(paper)
    df = pd.concat(parts, ignore_index=True)
    return df[["source", "setting", "n", "A", "A_0.9", "A_0.95", "C", "C_0.9", "C_0.95"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default=os.path.join("results", "scores.csv"))
    parser.add_argument("--table", type=int, choices=[1, 2], default=1)
    parser.add_argument("--settings", nargs="+", help="only these settings")
    parser.add_argument("--clip-model", help="needed when the CSV holds several CLIP models")
    parser.add_argument("--no-paper", action="store_true")
    parser.add_argument("--out-dir", default=os.path.join("results", "tables"))
    args = parser.parse_args()

    scores = read_scores(args.scores)
    if scores.empty:
        sys.exit(f"{args.scores} has no scores yet: run scripts/evaluate.py first")
    if args.settings:
        scores = scores[scores["setting"].isin(args.settings)]
    elif args.table == 1:
        scores, others = split_main_runs(scores)
        if others:
            print(f"Table 1 leaves out these settings (not <method>_<dataset>; use --table 2): {', '.join(others)}\n")
        if scores.empty:
            sys.exit("no main runs (settings like ours_cifar); pick settings with --settings")
    scores, clip_model = pick_clip_model(scores, args.clip_model)

    build = table1 if args.table == 1 else table2
    df = build(scores, with_paper=not args.no_paper)

    os.makedirs(args.out_dir, exist_ok=True)
    for fmt, ext in (("markdown", "md"), ("latex", "tex")):
        path = os.path.join(args.out_dir, f"table{args.table}.{ext}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(format_table(df, fmt) + "\n")
    print(f"Table {args.table}, CLIP {clip_model} (paper rows: CLIP model not stated)\n")
    print(format_table(df))
    print(f"\nwritten to {args.out_dir}/table{args.table}.md and .tex")


if __name__ == "__main__":
    main()
