# Run 2: Table 2 ablations (custom set, 4 x 500 images)

Ablations from paper Table 2, run on Tillicum (1 H200) with Felicia's
`scripts/generate.py` at the commit in `code_version.txt` (same code as run 1).
Each setting changes one thing from the baseline: custom prompts (50 pairs x 10 seeds),
views identity + vflip, IF-I-M / IF-II-M, 50 + 50 steps, guidance 7 (stage I) / 4 (stage II),
mean reduction, no negative prompt.

| setting | change | config |
|---|---|---|
| ablate_g3_custom | stage I guidance 3 | ablate_g3_custom_config.json |
| ablate_g10_custom | stage I guidance 10 | ablate_g10_custom_config.json |
| ablate_alternating_custom | alternating reduction | ablate_alternating_custom_config.json |
| ablate_negative_custom | negative prompting | ablate_negative_custom_config.json |
| ours_custom | baseline (rows copied from run1_table1_950) | ../run1_table1_950/ours_custom_config.json |

Files
- `scores.csv`: 2,500 CLIP ViT-B-32/openai score rows (4 ablations + the 500 baseline rows from run 1).
- `table2.md/.tex`: built with `scripts/make_tables.py --table 2` (from main), our rows then the paper's.
- `table2_paired.md/.tex`: same numbers, each of our settings next to the matching paper row.
- `ablation_example_custom_02_seed004.png`: one pair/seed under all 5 settings, upright and flipped.
  The pair/seed was picked as the one with the highest mean per-view alignment across settings
  (a good example, not a typical one). Raw images are in `example_custom_02_seed004/`.

Rebuild the table (from a checkout of main):

    python scripts/make_tables.py --scores report_data/run2_table2/scores.csv --table 2 --out-dir report_data/run2_table2

Images (2,000 + 2,000 stage I) stay on Tillicum in `$PROJ/results/ablate_*_custom{,_stage1}/`.
