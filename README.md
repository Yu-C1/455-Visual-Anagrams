# Visual Anagrams reimplementation (CSE 455, Autumn 2026)

From-scratch reimplementation of *Visual Anagrams: Generating Multi-View Optical
Illusions with Diffusion Models* (Geng, Park, Owens, CVPR 2024).

Setup: `pip install -r requirements.txt` then `pip install -e .` (so scripts can import `anagrams`).
Tests: `python -m pytest` (CPU, no model downloads).

## Models, setup and ablations (A)

| file | what it does |
|---|---|
| `scripts/download.py` | downloads DeepFloyd IF, Stable Diffusion 1.5 and CLIP into the Hugging Face cache, so runs work offline |
| `anagrams/models.py` | loads both DeepFloyd IF stages (IF-I-M and IF-II-M, fp16); can skip the T5 text encoder |
| `scripts/cache_embeddings.py` | encodes every prompt with T5 once and saves them to one file |
| `scripts/smoke_test.py` | makes one normal image to check the setup, and prints time and GPU memory |

**Get the models:** accept the DeepFloyd IF license on Hugging Face and run
`hf auth login` first. A GPU is needed to generate images.

```
python scripts/download.py # IF, SD 1.5, CLIP
python scripts/smoke_test.py # GPU
```

**Without loading T5 (~11 GB):** download `t5.pt` from the repo's Releases page
(`t5-embeddings-v1`) and add `--embeds t5.pt` to `scripts/generate.py`.
The runs in the report loaded T5 directly.

**Ablations (Table 2):** custom pairs, 10 seeds, one setting changed at a time.

```
python scripts/generate.py --pairs prompts/custom.csv --out results/ablate_g3_custom --guidance 3
python scripts/generate.py --pairs prompts/custom.csv --out results/ablate_g10_custom --guidance 10
python scripts/generate.py --pairs prompts/custom.csv --out results/ablate_alternating_custom --reduction alternate
python scripts/generate.py --pairs prompts/custom.csv --out results/ablate_negative_custom --negative-prompting
```

Score each folder with `scripts/evaluate.py <folder> --pairs prompts/custom.csv --method ours`.
Scores, configs and Table 2 are in `report_data/run2_table2/`, and all 2,000 images
are in `figures/a_ablation/`.

## Views and failure cases (B)

| file | what it does |
|---|---|
| `anagrams/views/__init__.py` | `get_view(name)` to get a view by its name |
| `anagrams/views/permute.py` | base class for views that just move pixels around |
| `anagrams/views/basic.py` | identity, flips, rotations (90/180/270) and color inversion (`negate`) |
| `anagrams/views/shuffle.py` | patch shuffle, cuts the image into 4x4 squares and shuffles them |
| `anagrams/views/jigsaw.py` | 4x4 jigsaw puzzle view |
| `anagrams/views/invalid.py` | `scale15` and `rot45`, two views that are supposed to fail |
| `tests/test_views.py` | tests for all the views |
| `figures/make_view_figures.py` | makes the view example figures in `figures/` |
| `slurm/b_failure_cases.sbatch` | runs the failure cases on Tillicum |
| `figures/make_failure_figure.py` | makes `figures/failure_cases.png` from the failure case images |

**How to use a view:**

```python
from anagrams.views import get_view
view = get_view("jigsaw")
y = view.forward(x)       # x is [B, C, H, W], 64x64 or 256x256
x_back = view.inverse(y)
```

**Views we have:** `identity`, `vflip`, `hflip`, `rot90`, `rot180`, `rot270`,
`negate`, `patch_shuffle`, `jigsaw`. `scale15` and `rot45` are only for the
failure cases. They mess up the noise (std 1.50 and 0.61 instead of 1.00), so
the model can't denoise properly.

```
python -m pytest tests/test_views.py
python figures/make_view_figures.py
sbatch slurm/b_failure_cases.sbatch   # GPU
python figures/make_failure_figure.py
```

The failure case images we used are in `report_data/b_failure/`.

## Sampler and extension (C)

| file | what it does |
|---|---|
| `anagrams/sampler.py` | multi-view denoising loop for Stage I and Stage II; fixed or step-dependent view weights (`switch_weights`) |
| `tests/test_schedule.py` | tests for the weight schedules (a full-length schedule equals fixed weights, a zero-length one equals equal weights) |
| `scripts/generate.py` | weight options added to the generation script: `--weights` for fixed view weights, `--schedule-from` and related flags for time-varying weights from a measured gap |
| `scripts/analyze_weights.py` | fixed-weight sweep: alignment per weight, best weight per pair (chosen on seeds 0-4, reported on seeds 5-9) |
| `scripts/analyze_schedule.py` | time-varying weights: gap and alignment per schedule, bootstrap intervals, gap-proportional rule |
| `scripts/make_figures.py` | report figures: imbalance distribution, scores vs. weight, random samples, view showcase, 4-view comparison |

**Data for the report** is in `report_data/`:

| folder | contents |
|---|---|
| `run1_table1_950/` | main run, 95 pairs x 10 seeds, vertical flip, equal weights |
| `run2_weights_3800/` | weight sweep, w = 0.3, 0.4, 0.6, 0.7; `weights_per_pair.csv`, `weights_summary.txt` |
| `run3_views/` | view showcase and 3- and 4-view runs, 8 seeds each |
| `run4_schedule/` | time-varying and gap-proportional weights on the 41 unbalanced pairs; `schedule_summary.txt` |
| `figures/` | figures used in the report |

**Weight options in `generate.py`:**

- `--weights 0.4 0.6`: fixed weights for the upright and flipped view.
- `--schedule-from <weights_per_pair.csv> --early-frac 0.5 --early-weight 0.7`: weight 0.7 on the weaker view for the first half of the steps, then equal weights. Only pairs with a gap of at least `--min-gap` (default 0.03) are generated.
- `--gain 4.7 --max-weight 0.9`: sets the early weight per pair to `min(0.5 + gain * |gap|, max-weight)` instead of a fixed value.
- `--favor-late`: applies the larger weight to the last part of the steps instead of the first.

## Evaluation (D)

| file | what it does |
|---|---|
| `anagrams/prompts.py` | builds the two prompt-pair datasets, committed as `prompts/cifar.csv` (45 pairs) and `prompts/custom.csv` (50 pairs) |
| `anagrams/metrics.py` | CLIP score matrix, alignment, concealment |
| `anagrams/results.py` | scores image folders into one CSV, summaries, paper numbers |
| `anagrams/tancik.py` | Tancik baseline: Stable Diffusion v1.5, alternating views |
| `scripts/evaluate.py` | scores one folder of illusions, appends to `results/scores.csv` |
| `scripts/make_tables.py` | Table 1 (and Table 2 for ablations) next to the paper's numbers |
| `scripts/plot_density.py` | Fig. 4 density plot: upright vs flipped CLIP score |
| `scripts/run_tancik.py` | generates the Tancik baseline images (GPU) |

**Image naming (for generate.py and run_tancik.py):** one folder per setting,
one file per illusion, named `<pair_id>_seed<k>.png`, e.g.
`results/ours_cifar/cifar_07_seed003.png`. Save the upright image (the 256x256
stage II output for our method). `prompt_a` of the pair is the upright view's
prompt and `prompt_b` the flipped view's. Seeds 0-9 for every pair.

**Folder names decide where results go:** Table 1 and the density plot use only
the main runs, folders named `<method>_<dataset>` (`ours_cifar`, `tancik_custom`).
Any other name (`ablate_g3_cifar`) counts as an ablation and goes to Table 2 only.

**Prompts to embed (for cache_embeddings.py):** `anagrams.prompts.all_prompts(pairs)`
returns every prompt, every subject alone (negatives for the negative-prompting
ablation, as in paper Sec. 4.2) and `""`.

```
python scripts/run_tancik.py --pairs prompts/cifar.csv --out results/tancik_cifar        # GPU
python scripts/evaluate.py results/ours_cifar   --pairs prompts/cifar.csv --method ours
python scripts/evaluate.py results/tancik_cifar --pairs prompts/cifar.csv --method tancik
python scripts/make_tables.py
python scripts/plot_density.py
```

Choices the paper leaves open (report them): CLIP ViT-B/32 with OpenAI weights,
tau = CLIP's temperature (0.01), concealment averages the softmax over prompts
and over views, CIFAR prompts `a painting of a/an <class>`, custom pairs drawn
from our own style and subject lists (the paper's are not published), Tancik
baseline settings (SD v1.5, DDIM 50 steps, guidance 7.5, 512x512).
