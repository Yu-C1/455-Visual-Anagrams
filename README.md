# Visual Anagrams reimplementation (CSE 455, Autumn 2026)

From-scratch reimplementation of *Visual Anagrams: Generating Multi-View Optical
Illusions with Diffusion Models* (Geng, Park, Owens, CVPR 2024).

Setup: `pip install -r requirements.txt` then `pip install -e .` (so scripts can import `anagrams`).
Tests: `python -m pytest` (CPU, no model downloads).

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
and over views, CIFAR prompts "a painting of a/an <class>", custom pairs drawn
from our own style and subject lists (the paper's are not published), Tancik
baseline settings (SD v1.5, DDIM 50 steps, guidance 7.5, 512x512).
