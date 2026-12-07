"""Score folders of generated images into one CSV, and summarize the CSV.

Contract with the generation scripts (generate.py, run_tancik.py):

    <setting dir>/<pair_id>_seed<seed>.png      e.g. results/ours_cifar/cifar_07_seed003.png

pair_id is a row of a prompt-pair CSV (prompts/cifar.csv or prompts/custom.csv).
prompt_a belongs to the first view (identity), prompt_b to the second (vflip).

Every image found is scored, failures included. Rows are never dropped: the
paper reports means and quantiles over all samples.

Scores CSV, one row per (setting, image, CLIP model):
    setting, method, dataset, pair_id, seed, views, clip_model,
    alignment, concealment, s_00, s_01, s_10, s_11, ..., image
s_ij = CLIP similarity of view i with prompt j.
"""
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

from anagrams.metrics import alignment, concealment

IMAGE_NAME = re.compile(r"^(?P<pair_id>.+)_seed(?P<seed>\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)
KEY = ["setting", "pair_id", "seed", "clip_model"]
QUANTILES = (0.9, 0.95)
METRICS = {"A": "alignment", "C": "concealment"}

# Paper Table 1: vertical flips, 10 samples per pair. Columns A, A_0.9, A_0.95, C, C_0.9, C_0.95.
# Our dataset ids: "cifar" is the paper's CIFAR set. The paper's own set is not
# published, so its rows are listed as dataset "paper-own" and compared with "custom".
PAPER_TABLE1 = [
    ("cifar", "burgert", 0.225, 0.253, 0.260, 0.501, 0.526, 0.537),
    ("cifar", "tancik", 0.278, 0.310, 0.316, 0.595, 0.692, 0.712),
    ("cifar", "ours", 0.287, 0.321, 0.327, 0.624, 0.717, 0.739),
    ("paper-own", "burgert", 0.233, 0.270, 0.283, 0.501, 0.526, 0.538),
    ("paper-own", "tancik", 0.256, 0.294, 0.309, 0.545, 0.621, 0.655),
    ("paper-own", "ours", 0.275, 0.315, 0.326, 0.574, 0.668, 0.694),
]
# Paper Table 2: ablations on the paper's own dataset, 500 illusions per row.
# "no negative prompting", "mean reduction" and "guidance 7" print identical numbers.
PAPER_TABLE2 = [
    ("negative prompting", 0.240, 0.270, 0.276, 0.576, 0.659, 0.683),
    ("no negative prompting", 0.255, 0.285, 0.295, 0.567, 0.643, 0.679),
    ("alternating reduction", 0.252, 0.286, 0.292, 0.560, 0.639, 0.664),
    ("mean reduction", 0.255, 0.285, 0.295, 0.567, 0.643, 0.679),
    ("guidance 3", 0.239, 0.271, 0.285, 0.537, 0.610, 0.629),
    ("guidance 7", 0.255, 0.285, 0.295, 0.567, 0.643, 0.679),
    ("guidance 10", 0.259, 0.290, 0.297, 0.576, 0.664, 0.702),
]
SUMMARY_COLUMNS = ["n", "A", "A_0.9", "A_0.95", "C", "C_0.9", "C_0.95"]


def find_images(folder):
    """Returns sorted (pair_id, seed, path) for every image named <pair_id>_seed<k>.<ext>."""
    found = []
    for name in sorted(os.listdir(folder)):
        match = IMAGE_NAME.match(name)
        if match:
            found.append((match["pair_id"], int(match["seed"]), os.path.join(folder, name)))
    return found


def read_scores(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=KEY)
    return pd.read_csv(path, dtype={"setting": str, "pair_id": str, "clip_model": str})


def append_scores(rows, path):
    """Appends rows to the CSV, keeping every earlier column (new s_ij columns are added)."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    old = read_scores(path)
    out = new if old.empty else pd.concat([old, new], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out.to_csv(path, index=False)


def done_keys(scores):
    if scores.empty:
        return set()
    return set(zip(scores["setting"], scores["pair_id"], scores["seed"].astype(int), scores["clip_model"]))


def score_folder(scorer, folder, pairs, views, view_names, setting, method,
                 skip=frozenset(), batch_size=32):
    """Scores every image in folder that is not in skip. Returns the new rows.

    pairs: dict from load_pairs. views: view objects, one per prompt column
    (prompt_a for views[0], prompt_b for views[1]).
    """
    if len(views) != 2:
        raise ValueError("prompt-pair files hold two prompts, so score with exactly two views")
    images = find_images(folder)
    unknown = sorted({pair_id for pair_id, _, _ in images} - set(pairs))
    if unknown:
        raise ValueError(f"{folder} has images for pair ids not in the pairs file: {unknown[:5]}")
    todo = [im for im in images if (setting, im[0], im[1], scorer.name) not in skip]

    rows = []
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        pils = [Image.open(path).convert("RGB") for _, _, path in batch]
        prompts = [[pairs[pid]["prompt_a"], pairs[pid]["prompt_b"]] for pid, _, _ in batch]
        for (pair_id, seed, path), S in zip(batch, scorer.score_matrices(pils, views, prompts)):
            row = {
                "setting": setting,
                "method": method,
                "dataset": pairs[pair_id]["dataset"],
                "pair_id": pair_id,
                "seed": seed,
                "views": "+".join(view_names),
                "clip_model": scorer.name,
                "alignment": alignment(S),
                "concealment": concealment(S, scorer.temperature),
            }
            for i in range(S.shape[0]):
                for j in range(S.shape[1]):
                    row[f"s_{i}{j}"] = S[i, j].item()
            row["image"] = path.replace(os.sep, "/")
            rows.append(row)
    return rows


def seed_counts(scores, setting):
    """Number of scored seeds per pair for one setting, to spot missing images."""
    sub = scores[scores["setting"] == setting]
    return sub.groupby("pair_id")["seed"].nunique()


def split_main_runs(scores):
    """Split rows into main runs and other experiments.

    A main run is a setting named <method>_<dataset>, e.g. ours_cifar or
    tancik_custom. Ablations (e.g. ablate_g3_cifar) are also saved with method
    "ours", so grouping by method alone would average them into the Ours row of
    Table 1 and the Ours panels of Fig. 4. Returns (main rows, other setting names).
    """
    is_main = scores["setting"] == scores["method"] + "_" + scores["dataset"]
    return scores[is_main], sorted(scores.loc[~is_main, "setting"].unique())


def summarize(scores, by=("dataset", "method")):
    """Mean and 90th / 95th percentiles of alignment and concealment per group."""
    by = list(by)
    rows = []
    for keys, group in scores.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n"] = len(group)
        for short, column in METRICS.items():
            values = group[column].to_numpy(dtype=float)
            row[short] = values.mean()
            for q in QUANTILES:
                row[f"{short}_{q}"] = np.quantile(values, q)
        rows.append(row)
    return pd.DataFrame(rows, columns=by + SUMMARY_COLUMNS)


def paper_table(table=1):
    if table == 1:
        rows = [dict(zip(["dataset", "method"] + SUMMARY_COLUMNS[1:], r)) for r in PAPER_TABLE1]
        df = pd.DataFrame(rows)
        df.insert(2, "n", [450 if d == "cifar" else 500 for d in df["dataset"]])
        return df
    rows = [dict(zip(["setting"] + SUMMARY_COLUMNS[1:], r)) for r in PAPER_TABLE2]
    df = pd.DataFrame(rows)
    df.insert(1, "n", 500)
    return df


def format_table(df, fmt="markdown", digits=3):
    """Plain markdown or LaTeX (booktabs) table, no extra dependencies."""
    columns = list(df.columns)

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    body = [[cell(v) for v in row] for row in df.itertuples(index=False)]
    if fmt == "markdown":
        head = "| " + " | ".join(columns) + " |"
        rule = "|" + "|".join("---" for _ in columns) + "|"
        return "\n".join([head, rule] + ["| " + " | ".join(r) + " |" for r in body])
    if fmt == "latex":
        def tex(text):
            return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

        lines = [r"\begin{tabular}{" + "l" * (columns.index("n")) + "r" * (len(columns) - columns.index("n")) + "}",
                 r"\toprule",
                 " & ".join(tex(c) for c in columns) + r" \\",
                 r"\midrule"]
        lines += [" & ".join(tex(c) for c in r) + r" \\" for r in body]
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines)
    raise ValueError(f"unknown format {fmt!r}")


def gaussian_kde_grid(x, y, grid_x, grid_y, bandwidth=None):
    """2D Gaussian kernel density on a grid, Scott's rule bandwidth per axis.

    Returns an array shaped (len(grid_y), len(grid_x)) that integrates to about 1.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if bandwidth is None:
        factor = n ** (-1.0 / 6.0)  # Scott's rule in 2 dimensions
        bandwidth = (max(x.std(ddof=1), 1e-6) * factor, max(y.std(ddof=1), 1e-6) * factor)
    hx, hy = bandwidth
    gx = (grid_x[None, :] - x[:, None]) / hx  # (n, X)
    gy = (grid_y[None, :] - y[:, None]) / hy  # (n, Y)
    kx = np.exp(-0.5 * gx ** 2)
    ky = np.exp(-0.5 * gy ** 2)
    return ky.T @ kx / (n * 2 * np.pi * hx * hy)
