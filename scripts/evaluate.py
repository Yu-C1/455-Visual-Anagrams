"""Scores one folder of generated illusions and appends the rows to results/scores.csv.

Run (CPU works, a GPU is faster):
    python scripts/evaluate.py results/ours_cifar    --pairs prompts/cifar.csv  --method ours
    python scripts/evaluate.py results/tancik_custom --pairs prompts/custom.csv --method tancik

Images must be named <pair_id>_seed<k>.png (see anagrams/results.py). Images
already in the CSV are skipped, so rerun it whenever more images arrive.
The setting name defaults to the folder name. Ablations: one folder per setting,
e.g. results/ablate_alternating, scored with --method ours.
"""
import argparse
import os

from anagrams.metrics import ClipScorer, get_views
from anagrams.prompts import load_pairs
from anagrams.results import append_scores, done_keys, format_table, read_scores, score_folder, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder of <pair_id>_seed<k>.png images")
    parser.add_argument("--pairs", required=True, help="prompt-pair CSV the images were made from")
    parser.add_argument("--method", required=True, help="ours, tancik, burgert, ...")
    parser.add_argument("--setting", help="name for this run (default: folder name)")
    parser.add_argument("--views", nargs=2, default=["identity", "vflip"])
    parser.add_argument("--scores", default=os.path.join("results", "scores.csv"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--expect-seeds", type=int, default=10, help="warn about pairs with fewer seeds")
    args = parser.parse_args()

    setting = args.setting or os.path.basename(os.path.normpath(args.folder))
    pairs = load_pairs(args.pairs)
    scorer = ClipScorer(args.model, args.pretrained, args.device)
    scores = read_scores(args.scores)

    rows = score_folder(
        scorer, args.folder, pairs, get_views(args.views), args.views,
        setting=setting, method=args.method, skip=done_keys(scores), batch_size=args.batch_size,
    )
    append_scores(rows, args.scores)
    print(f"{setting}: scored {len(rows)} new images with CLIP {scorer.name} -> {args.scores}")

    scores = read_scores(args.scores)
    mine = scores[(scores["setting"] == setting) & (scores["clip_model"] == scorer.name)]
    if mine.empty:
        print("no images found: names must look like <pair_id>_seed<k>.png")
        return
    counts = mine.groupby("pair_id")["seed"].nunique()
    missing = sorted(set(pairs) - set(counts.index))
    short = counts[counts < args.expect_seeds]
    if missing:
        print(f"warning: {len(missing)} pairs have no images, e.g. {missing[:5]}")
    if len(short):
        print(f"warning: {len(short)} pairs have fewer than {args.expect_seeds} seeds, e.g. {dict(short.head())}")
    print(format_table(summarize(mine, by=["setting", "method", "dataset"])))


if __name__ == "__main__":
    main()
