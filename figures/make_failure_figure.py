"""Failure case figure (paper Fig. 9): the same prompts and seed with a valid view
(vflip) and the two invalid views (scale15, rot45).

Images come from slurm/b_failure_cases.sbatch, copied into report_data/b_failure/.
Each image is [identity | view applied to the same illusion].

Run from the repo root:
    python figures/make_failure_figure.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SEED = 1
PAIRS = [
    ("campfire_oldman", "campfire / old man"),
    ("cat_dog", "cat / dog"),
]
VIEWS = [
    ("vflip", "vflip (valid)"),
    ("scale15", "scale15 (x1.5)"),
    ("rot45", "rot45 (bilinear)"),
]

fig, axes = plt.subplots(len(VIEWS), len(PAIRS), figsize=(10, 7.5))
for r, (view, view_label) in enumerate(VIEWS):
    for c, (pair, pair_label) in enumerate(PAIRS):
        img = Image.open(f"report_data/b_failure/{pair}_{view}/seed{SEED}_256.png")
        ax = axes[r, c]
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(f"{pair_label}\n(left: as is, right: after the view)")
        if c == 0:
            ax.set_ylabel(view_label, fontsize=12)

plt.tight_layout()
plt.savefig("figures/failure_cases.png", dpi=120)
print("saved figures/failure_cases.png")
