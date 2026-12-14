import csv
import glob
import os
import random
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw

from anagrams.prompts import load_pairs

OUT = "report_data/figures"
WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7]
FOLDER = {0.3: "ours_w03", 0.4: "ours_w04", 0.5: "ours", 0.6: "ours_w06", 0.7: "ours_w07"}
PICKS = [("vflip", 0), ("rot90", 0), ("rot180", 0), ("negate", 0), ("patch_shuffle", 0), ("jigsaw", 0)]
FOUR_VIEW_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
VIEW_NAMES = {"vflip": "vertical flip", "rot90": "90 degree rotation", "rot180": "180 degree rotation",
              "negate": "color inversion", "patch_shuffle": "patch shuffle", "jigsaw": "jigsaw",
              "three_views": "three views (0 / 90 / 180 degrees)"}
PROMPTS = {
    "vflip": ["a lithograph of waterfalls", "a lithograph of a deer"],
    "vflip_b": ["an oil painting of a sailing ship", "an oil painting of a mountain lake"],
    "vflip_c": ["a watercolor of a fox", "a watercolor of a bouquet of flowers"],
    "rot90": ["an oil painting of a snowy mountain village", "an oil painting of a horse"],
    "rot90_b": ["a lithograph of a waterfall", "a lithograph of an old woman"],
    "rot90_c": ["an ink drawing of a penguin", "an ink drawing of a giraffe"],
    "rot180": ["a watercolor of a teddy bear", "a watercolor of a rabbit"],
    "rot180_b": ["an oil painting of a rabbit", "an oil painting of a duck"],
    "rot180_c": ["a lithograph of a castle", "a lithograph of an owl"],
    "negate": ["a pencil sketch of a cat", "a pencil sketch of a dog"],
    "negate_b": ["an ink drawing of a snowman", "an ink drawing of an owl"],
    "negate_c": ["a charcoal drawing of a lighthouse", "a charcoal drawing of a wolf"],
    "negate_d": ["a lithograph of a skull", "a lithograph of a bouquet of flowers"],
    "negate_e": ["an ink drawing of a candle", "an ink drawing of a penguin"],
    "negate_f": ["a charcoal drawing of a full moon over a lake", "a charcoal drawing of a black cat"],
    "patch_shuffle": ["a pixel art of a duck", "a pixel art of a rabbit"],
    "patch_shuffle_b": ["a pixel art of a house", "a pixel art of a tree"],
    "patch_shuffle_c": ["a pixel art of a cat", "a pixel art of a car"],
    "jigsaw": ["an oil painting of a puppy", "an oil painting of a cat"],
    "jigsaw_b": ["an oil painting of a teddy bear", "an oil painting of a bowl of fruit"],
    "jigsaw_c": ["a watercolor of a panda", "a watercolor of a red barn"],
    "three_views": ["an ink drawing of a bird", "an ink drawing of a fish", "an ink drawing of a rabbit"],
    "three_views_b": ["an oil painting of a cat", "an oil painting of a horse", "an oil painting of a teapot"],
    "four_views": ["an ink drawing of a bird", "an ink drawing of a fish", "an ink drawing of a rabbit",
                   "an ink drawing of a giraffe"],
    "four_views_b": ["an oil painting of a cat", "an oil painting of a horse", "an oil painting of a teapot",
                     "an oil painting of a tree"],
}
SETTING = {f"{name}_{d}": w for w, name in FOLDER.items() for d in ("cifar", "custom")}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def load_scores():
    scores = defaultdict(list)
    dataset = {}
    for path in ("results/scores.csv", "results/scores_weights.csv"):
        if not os.path.exists(path):
            continue
        for r in csv.DictReader(open(path)):
            if r["setting"] in SETTING:
                key = (r["pair_id"], SETTING[r["setting"]])
                scores[key].append((float(r["alignment"]), float(r["s_00"]), float(r["s_11"])))
                dataset[r["pair_id"]] = r["dataset"]
    return scores, dataset


def col(scores, pair, w, i):
    return mean(row[i] for row in scores[(pair, w)])


def flipped(img):
    return img.transpose(Image.FLIP_TOP_BOTTOM)


def side_by_side(img):
    both = Image.new("RGB", (img.width * 2 + 8, img.height), "white")
    both.paste(img, (0, 0))
    both.paste(flipped(img), (img.width + 8, 0))
    return both


def short(prompt):
    return prompt.split(" of ", 1)[-1]


def fig_imbalance(scores, dataset):
    gaps = {p: col(scores, p, 0.5, 1) - col(scores, p, 0.5, 2) for p in dataset}
    fig, ax = plt.subplots(figsize=(5, 3))
    bins = [i * 0.01 for i in range(-12, 13)]
    groups = [[g for p, g in gaps.items() if dataset[p] == d] for d in ("cifar", "custom")]
    ax.hist(groups, bins=bins, stacked=True, label=["CIFAR pairs", "custom pairs"], color=["#4c72b0", "#dd8452"])
    for x in (-0.03, 0.03):
        ax.axvline(x, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("CLIP score of upright view - CLIP score of flipped view")
    ax.set_ylabel("number of prompt pairs")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/imbalance_distribution.png", dpi=200)
    plt.close(fig)
    return gaps


def fig_scores_vs_w(scores, dataset, gaps):
    worst = max(gaps, key=lambda p: abs(gaps[p]))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    panels = [(f"all {len(dataset)} prompt pairs", list(dataset)), (f"most imbalanced pair ({worst})", [worst])]
    for ax, (title, pairs) in zip(axes, panels):
        up = [mean(col(scores, p, w, 1) for p in pairs) for w in WEIGHTS]
        down = [mean(col(scores, p, w, 2) for p in pairs) for w in WEIGHTS]
        align = [mean(col(scores, p, w, 0) for p in pairs) for w in WEIGHTS]
        ax.plot(WEIGHTS, up, marker="o", label="upright view", color="#4c72b0")
        ax.plot(WEIGHTS, down, marker="s", label="flipped view", color="#dd8452")
        ax.plot(WEIGHTS, align, marker="^", label="alignment (min of the two)", color="black", linestyle="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("weight of upright view (w)")
        ax.set_xticks(WEIGHTS)
    axes[0].set_ylabel("CLIP score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT}/scores_vs_weight.png", dpi=200)
    plt.close(fig)
    return worst


def fig_random_samples(pairs, rows=3, cols=4):
    files = sorted(glob.glob("results/ours_cifar/*.png") + glob.glob("results/ours_custom/*.png"))
    if not files:
        return
    chosen = random.Random(0).sample(files, rows * cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 1.75))
    for ax, path in zip(axes.flat, chosen):
        pid = os.path.basename(path).split("_seed")[0]
        ax.imshow(side_by_side(Image.open(path).convert("RGB")))
        ax.set_title(f"{short(pairs[pid]['prompt_a'])}  /  {short(pairs[pid]['prompt_b'])}", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/random_samples.png", dpi=200)
    plt.close(fig)


def fig_before_after(pairs, pid, seeds=range(5, 10)):
    best = 0.5
    path = "report_data/run2_weights_3800/weights_per_pair.csv"
    for r in csv.DictReader(open(path)):
        if r["pair_id"] == pid:
            best = float(r["best_w_seeds0to4"])
    d = pid.split("_")[0]
    rows = []
    for w in (0.5, best):
        imgs = [Image.open(f"results/{FOLDER[w]}_{d}/{pid}_seed{s:03d}.png").convert("RGB") for s in seeds]
        rows.append((f"w = {w}\nupright", imgs))
        rows.append((f"w = {w}\nflipped", [flipped(i) for i in imgs]))
    fig, axes = plt.subplots(4, len(seeds), figsize=(len(seeds) * 1.6 + 0.8, 4 * 1.6))
    for r, (label, imgs) in enumerate(rows):
        for c, img in enumerate(imgs):
            ax = axes[r][c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.suptitle(f"upright: {pairs[pid]['prompt_a']}     flipped: {pairs[pid]['prompt_b']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/before_after_{pid}.png", dpi=200)
    plt.close(fig)


def contact_sheets():
    os.makedirs(f"{OUT}/run3_contact", exist_ok=True)
    for folder in sorted(glob.glob("results/run3_views/*/")):
        files = sorted(glob.glob(f"{folder}*_256.png"))
        if not files:
            continue
        imgs = [Image.open(f).convert("RGB") for f in files]
        w, h = imgs[0].size
        sheet = Image.new("RGB", (w, (h + 20) * len(imgs)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (f, img) in enumerate(zip(files, imgs)):
            draw.text((4, i * (h + 20) + 4), os.path.basename(f), fill="black")
            sheet.paste(img, (0, i * (h + 20) + 20))
        sheet.save(f"{OUT}/run3_contact/{os.path.basename(folder.rstrip('/'))}.jpg", quality=85)


def fig_views():
    items = [(name, f"results/run3_views/{name}/seed{seed}_256.png") for name, seed in PICKS]
    items = [(name, path) for name, path in items if os.path.exists(path)]
    if not items:
        return
    cols = 2
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 2.3), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, path) in zip(axes.flat, items):
        ax.imshow(Image.open(path).convert("RGB"))
        base = name[:-2] if name[-2:] in ("_b", "_c", "_d", "_e", "_f") else name
        prompts = "  /  ".join(short(p) for p in PROMPTS.get(name, []))
        ax.set_title(f"{VIEW_NAMES.get(base, base)}\n{prompts}", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/views_showcase.png", dpi=200)
    plt.close(fig)


def fig_four_views(suffix=""):
    folders = [f"results/run3_views/four_views_mean{suffix}", f"results/run3_views/four_views_alternate{suffix}"]
    if not all(os.path.exists(f"{f}/seed{FOUR_VIEW_SEEDS[0]}_256.png") for f in folders):
        return
    fig, axes = plt.subplots(len(FOUR_VIEW_SEEDS), 2, figsize=(12, len(FOUR_VIEW_SEEDS) * 1.6), squeeze=False)
    for r, seed in enumerate(FOUR_VIEW_SEEDS):
        for c, (folder, title) in enumerate(zip(folders, ("mean (Eq. 2)", "alternating"))):
            ax = axes[r][c]
            ax.imshow(Image.open(f"{folder}/seed{seed}_256.png").convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"seed {seed}", fontsize=8)
    prompts = PROMPTS.get(f"four_views{suffix}", [])
    fig.suptitle("views: 0 / 90 / 180 / 270 degrees      prompts: " + "  /  ".join(short(p) for p in prompts),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/four_views_mean_vs_alternate{suffix}.png", dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = {**load_pairs("prompts/cifar.csv"), **load_pairs("prompts/custom.csv")}
    scores, dataset = load_scores()
    gaps = fig_imbalance(scores, dataset)
    worst = fig_scores_vs_w(scores, dataset, gaps)
    fig_random_samples(pairs)
    fig_before_after(pairs, worst)
    contact_sheets()
    fig_views()
    fig_four_views()
    fig_four_views("_b")
    print("saved to", OUT)
    for f in sorted(glob.glob(f"{OUT}/*.png")):
        print(" ", f)


if __name__ == "__main__":
    main()
