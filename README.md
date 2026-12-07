# Visual Anagrams reimplementation (CSE 455, Autumn 2026)

From-scratch reimplementation of *Visual Anagrams: Generating Multi-View Optical
Illusions with Diffusion Models* (Geng, Park, Owens, CVPR 2024).

Setup: `pip install -r requirements.txt` then `pip install -e .` (so scripts can import `anagrams`).
Tests: `python -m pytest` (CPU, no model downloads).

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
and over views, CIFAR prompts "a painting of a/an <class>", custom pairs drawn
from our own style and subject lists (the paper's are not published), Tancik
baseline settings (SD v1.5, DDIM 50 steps, guidance 7.5, 512x512).
