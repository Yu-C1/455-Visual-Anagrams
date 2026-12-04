"""Prompt-pair datasets for evaluation (paper Sec. 4.1 and Appendix B).

Every method (ours, Tancik, ablations) is scored on the same pairs:

- cifar:  the 10 CIFAR-10 classes, every unordered pair (45 pairs). Each prompt
          is "a painting of" followed by the class, as in the paper.
- custom: 50 pairs. Each pair is one style and two different subjects, drawn at
          random with a fixed seed from the hand-written lists below, the same
          recipe as the paper's own dataset.

prompt_a goes with the upright (identity) view, prompt_b with the flipped view.
subject_a and subject_b are the subjects without the style. The negative
prompting ablation uses them as negatives (paper Sec. 4.2: "a cat", "a dog").

Paper gaps and our choices (state these in the report):
- The paper does not list its CIFAR class strings or how articles were added.
  We use the standard CIFAR-10 names with a grammatical article
  ("a painting of an airplane", "a painting of an automobile").
- The paper's own 50 pairs and its style and subject lists are not published.
  Ours are written from scratch, so scores on "custom" are not directly
  comparable to the paper's "Ours" dataset rows. CIFAR is the direct comparison.

The pairs are committed as CSV files so everyone uses exactly the same ones.
Regenerate them (and check nothing changed) with:
    python -m anagrams.prompts
"""
import argparse
import csv
import itertools
import os
import random

CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CIFAR_STYLE = "a painting of"

# Abstract styles: Appendix E of the paper finds they work much better than "a photo of".
CUSTOM_STYLES = [
    "an oil painting of",
    "a watercolor painting of",
    "a lithograph of",
    "a charcoal drawing of",
    "an ink drawing of",
    "a pencil sketch of",
    "a woodcut print of",
    "a street art of",
]

# None of these are CIFAR classes, so the two datasets test different subjects.
CUSTOM_SUBJECTS = [
    "an old man",
    "an old woman",
    "people at a campfire",
    "a snowy mountain village",
    "a rabbit",
    "a duck",
    "a teddy bear",
    "a giraffe",
    "an elephant",
    "a penguin",
    "a lion",
    "a tiger",
    "an owl",
    "a dolphin",
    "a red panda",
    "a butterfly",
    "a castle",
    "a lighthouse",
    "a waterfall",
    "a forest",
    "a city skyline",
    "a cottage",
    "a bowl of fruit",
    "a bouquet of flowers",
    "a library",
    "a kitchen",
    "a skull",
    "a sailboat",
]
CUSTOM_SEED = 455
CUSTOM_NUM_PAIRS = 50

FIELDS = ["pair_id", "dataset", "style", "subject_a", "subject_b", "prompt_a", "prompt_b"]
DEFAULT_DIR = "prompts"


def with_article(noun):
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def make_pair(dataset, index, style, subject_a, subject_b):
    return {
        "pair_id": f"{dataset}_{index:02d}",
        "dataset": dataset,
        "style": style,
        "subject_a": subject_a,
        "subject_b": subject_b,
        "prompt_a": f"{style} {subject_a}",
        "prompt_b": f"{style} {subject_b}",
    }


def cifar_pairs():
    subjects = [with_article(name) for name in CIFAR_CLASSES]
    return [
        make_pair("cifar", i, CIFAR_STYLE, a, b)
        for i, (a, b) in enumerate(itertools.combinations(subjects, 2))
    ]


def custom_pairs(num_pairs=CUSTOM_NUM_PAIRS, seed=CUSTOM_SEED):
    """Random style + two different subjects, no unordered subject pair repeated."""
    n = len(CUSTOM_SUBJECTS)
    if num_pairs > n * (n - 1) // 2:
        raise ValueError(f"only {n * (n - 1) // 2} distinct subject pairs exist")
    rng = random.Random(seed)
    used, pairs = set(), []
    while len(pairs) < num_pairs:
        style = rng.choice(CUSTOM_STYLES)
        a, b = rng.sample(CUSTOM_SUBJECTS, 2)
        if frozenset((a, b)) in used:
            continue
        used.add(frozenset((a, b)))
        pairs.append(make_pair("custom", len(pairs), style, a, b))
    return pairs


DATASETS = {"cifar": cifar_pairs, "custom": custom_pairs}


def dataset_path(name, directory=DEFAULT_DIR):
    return os.path.join(directory, f"{name}.csv")


def write_pairs(pairs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)


def load_pairs(path):
    """Reads a pairs CSV. Returns a dict from pair_id to the pair's fields."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(FIELDS) - set(rows[0]):
        raise ValueError(f"{path} is not a prompt-pair file (expected columns {FIELDS})")
    pairs = {row["pair_id"]: row for row in rows}
    if len(pairs) != len(rows):
        raise ValueError(f"{path} has repeated pair_id values")
    return pairs


def all_prompts(pairs):
    """Every string that needs a T5 embedding: both prompts, both subjects
    (negatives for the negative-prompting ablation) and "" for guidance."""
    if isinstance(pairs, dict):
        pairs = pairs.values()
    prompts = {""}
    for pair in pairs:
        prompts.update(pair[k] for k in ("prompt_a", "prompt_b", "subject_a", "subject_b"))
    return sorted(prompts)


def main():
    parser = argparse.ArgumentParser(description="Writes the prompt-pair CSV files.")
    parser.add_argument("--out-dir", default=DEFAULT_DIR)
    args = parser.parse_args()
    for name, build in DATASETS.items():
        pairs = build()
        path = dataset_path(name, args.out_dir)
        write_pairs(pairs, path)
        print(f"{path}: {len(pairs)} pairs, {len(all_prompts(pairs))} prompts to encode")


if __name__ == "__main__":
    main()
