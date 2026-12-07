"""Density plot of the two views' CLIP scores (paper Fig. 4).

x = CLIP score of the upright view with its own prompt (s_00),
y = CLIP score of the flipped view with its own prompt (s_11).
Dashed line = parity. Points near the line are balanced illusions; points
further up and right are better on both views.

The paper's caption does not state the axes or plot type; this is our reading.
Like Table 1, it uses only the main runs (ours_cifar, tancik_custom, ...) unless
--settings is given, so ablations do not mix into the Ours panels.

Run:
    python scripts/plot_density.py
    python scripts/plot_density.py --methods ours tancik --datasets cifar custom
Writes results/figures/density.png (and .pdf for the report).
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from anagrams.results import gaussian_kde_grid, read_scores, split_main_runs  # noqa: E402

LABELS = {"ours": "Ours", "tancik": "Tancik", "burgert": "Burgert et al.",
          "cifar": "CIFAR pairs", "custom": "Custom pairs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default=os.path.join("results", "scores.csv"))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--settings", nargs="+", help="only these settings (default: all)")
    parser.add_argument("--clip-model", default=None)
    parser.add_argument("--out", default=os.path.join("results", "figures", "density.png"))
    args = parser.parse_args()

    scores = read_scores(args.scores)
    if scores.empty:
        sys.exit(f"{args.scores} has no scores yet")
    scores = scores[scores["views"] == "identity+vflip"]
    if args.settings:
        scores = scores[scores["setting"].isin(args.settings)]
    else:
        scores, others = split_main_runs(scores)
        if others:
            print(f"left out (not <method>_<dataset>; pass --settings to plot them): {', '.join(others)}")
    if scores.empty:
        sys.exit("no scores left to plot; check --settings")
    models = sorted(scores["clip_model"].unique())
    if args.clip_model:
        scores = scores[scores["clip_model"] == args.clip_model]
    elif len(models) > 1:
        sys.exit(f"scores from several CLIP models {models}: choose one with --clip-model")
    methods = args.methods or sorted(scores["method"].unique())
    datasets = args.datasets or sorted(scores["dataset"].unique())

    lo = min(scores["s_00"].min(), scores["s_11"].min())
    hi = max(scores["s_00"].max(), scores["s_11"].max())
    pad = 0.1 * (hi - lo)
    lo, hi = np.floor((lo - pad) * 50) / 50, np.ceil((hi + pad) * 50) / 50
    grid = np.linspace(lo, hi, 160)

    fig, axes = plt.subplots(len(datasets), len(methods), squeeze=False,
                             figsize=(3.2 * len(methods), 3.2 * len(datasets)),
                             sharex=True, sharey=True, constrained_layout=True)
    for r, dataset in enumerate(datasets):
        for c, method in enumerate(methods):
            ax = axes[r][c]
            sub = scores[(scores["dataset"] == dataset) & (scores["method"] == method)]
            ax.plot([lo, hi], [lo, hi], linestyle="--", color="0.4", linewidth=1)
            if len(sub) >= 3:
                density = gaussian_kde_grid(sub["s_00"], sub["s_11"], grid, grid)
                # Start above zero so regions with no illusions stay white.
                levels = np.linspace(0.08, 1.0, 8) * density.max()
                ax.contourf(grid, grid, density, levels=levels, cmap="Blues", extend="max")
                ax.contour(grid, grid, density, levels=levels, colors="#1f4e79", linewidths=0.4)
            ax.scatter(sub["s_00"], sub["s_11"], s=3, color="#0b2545", alpha=0.35, linewidths=0)
            ax.set_title(f"{LABELS.get(method, method)}, {LABELS.get(dataset, dataset)} (n={len(sub)})", fontsize=9)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            if r == len(datasets) - 1:
                ax.set_xlabel("CLIP score, upright view")
            if c == 0:
                ax.set_ylabel("CLIP score, flipped view")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    fig.savefig(os.path.splitext(args.out)[0] + ".pdf")
    print(f"saved {args.out} and .pdf ({len(scores)} illusions, CLIP {', '.join(sorted(scores['clip_model'].unique()))})")


if __name__ == "__main__":
    main()
