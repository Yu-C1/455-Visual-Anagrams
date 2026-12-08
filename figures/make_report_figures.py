"""Figures for the final report. Saves into report/figures/.

Run from the repo root:
    python figures/make_report_figures.py

Needs the images in report_data/ (run 3, random samples, weight sweep scores).
The density plot is made separately with scripts/plot_density.py.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from anagrams.prompts import load_pairs

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)

pairs = {}
pairs.update(load_pairs("prompts/cifar.csv"))
pairs.update(load_pairs("prompts/custom.csv"))


def load(path):
    return np.array(Image.open(path).convert("RGB"))


def short(subject):
    # "an old man" -> "old man"
    for article in ["a ", "an "]:
        if subject.startswith(article):
            return subject[len(article):]
    return subject


# 1. random samples from the Table 1 run (not picked by hand) -------------------
picks = []
with open("report_data/random_samples/picks.csv") as f:
    for row in csv.DictReader(f):
        picks.append(row)

fig, axes = plt.subplots(4, 6, figsize=(12, 8.6))
for i, row in enumerate(picks):
    img = load("report_data/random_samples/" + row["image"].replace("results/", ""))
    pair = pairs[row["pair_id"]]
    r, c = i // 3, (i % 3) * 2
    axes[r, c].imshow(img)
    axes[r, c + 1].imshow(img[::-1])  # flipped upside down
    axes[r, c].set_title(short(pair["subject_a"]), fontsize=10)
    axes[r, c + 1].set_title(short(pair["subject_b"]) + " (flipped)", fontsize=10)
for ax in axes.flatten():
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/random_samples.png", dpi=130)
plt.close()
print("saved random_samples.png")


# 2. one example per view from run 3 ---------------------------------------------
# (folder, seed, label for the first view, label for the second view)
SHOWCASE = [
    ("vflip", 6, "waterfalls", "deer (vflip)"),
    ("rot90", 0, "snowy village", "horse (rot90)"),
    ("rot180", 3, "teddy bear", "rabbit (rot180)"),
    ("negate_b", 2, "snowman", "owl (negate)"),
    ("jigsaw", 4, "puppy", "cat (jigsaw)"),
    ("patch_shuffle_b", 2, "house", "tree (patch shuffle)"),
]
fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
for i, (folder, seed, label_a, label_b) in enumerate(SHOWCASE):
    row = load(f"report_data/run3_views/{folder}/seed{seed}_256.png")
    r, c = i // 3, (i % 3) * 2
    axes[r, c].imshow(row[:, :256])
    axes[r, c + 1].imshow(row[:, 256:])
    axes[r, c].set_title(label_a, fontsize=10)
    axes[r, c + 1].set_title(label_b, fontsize=10)
for ax in axes.flatten():
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT}/views_showcase.png", dpi=130)
plt.close()
print("saved views_showcase.png")


# 3. three and four views ---------------------------------------------------------
MULTI = [
    ("three_views", 2, ["bird", "fish (rot90)", "rabbit (rot180)"], "3 views, mean"),
    ("four_views_mean", 0, ["bird", "fish (rot90)", "rabbit (rot180)", "giraffe (rot270)"], "4 views, mean"),
    ("four_views_alternate", 0, ["bird", "fish (rot90)", "rabbit (rot180)", "giraffe (rot270)"],
     "4 views, alternating"),
]
fig, axes = plt.subplots(3, 4, figsize=(9, 7.2))
for r, (folder, seed, labels, row_label) in enumerate(MULTI):
    row = load(f"report_data/run3_views/{folder}/seed{seed}_256.png")
    for c in range(4):
        ax = axes[r, c]
        ax.axis("off")
        if c < len(labels):
            ax.imshow(row[:, c * 256:(c + 1) * 256])
            ax.set_title(labels[c], fontsize=10)
    axes[r, 0].text(-20, 128, row_label, rotation=90, ha="right", va="center", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}/multiview.png", dpi=130)
plt.close()
print("saved multiview.png")


# 4. view weighting: alignment and imbalance against the weight -------------------
rows = list(csv.DictReader(open("report_data/run2_weights_3800/scores_weights.csv")))
rows += list(csv.DictReader(open("report_data/run1_table1_950/scores.csv")))
weights = [0.3, 0.4, 0.5, 0.6, 0.7]


def weight_of(setting):
    # ours_w03_cifar -> 0.3, ours_cifar -> 0.5 (the normal run)
    if setting.startswith("ours_w0"):
        return int(setting[7]) / 10
    if setting in ("ours_cifar", "ours_custom"):
        return 0.5
    return None


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for dataset in ["cifar", "custom"]:
    up, down, align = [], [], []
    for w in weights:
        sel = [r for r in rows if r["dataset"] == dataset and weight_of(r["setting"]) == w]
        up.append(np.mean([float(r["s_00"]) for r in sel]))
        down.append(np.mean([float(r["s_11"]) for r in sel]))
        align.append(np.mean([float(r["alignment"]) for r in sel]))
    axes[0].plot(weights, up, "o-", label=f"{dataset}: upright view")
    axes[0].plot(weights, down, "s--", label=f"{dataset}: flipped view")
    axes[1].plot(weights, align, "o-", label=dataset)
axes[0].set_xlabel("weight on the upright view (w)")
axes[0].set_ylabel("CLIP score with own prompt")
axes[0].legend(fontsize=8)
axes[1].set_xlabel("weight on the upright view (w)")
axes[1].set_ylabel("alignment score A")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT}/weights.png", dpi=130)
plt.close()
print("saved weights.png")
