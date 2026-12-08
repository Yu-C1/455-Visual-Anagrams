# Final report (draft)

- `main.tex`: the report, NIPS 2015 format. Red `[TODO: ...]` marks things a teammate still needs to fill in.
- `refs.bib`: references.
- `figures/`: all figures used in the report.

## Build it on Overleaf

1. New Project -> Upload Project, and upload this `report/` folder as a zip.
2. Download the NIPS 2015 style file `nips15submit_e.sty` from
   https://nips.cc/Conferences/2015/PaperInformation/StyleFiles and upload it next to `main.tex`.
3. Compile with pdfLaTeX (Overleaf runs BibTeX for the references by itself).

## Remaking the figures

From the repo root:

    python figures/make_report_figures.py      # random samples, view showcase, multi-view, weights
    python scripts/plot_density.py --scores report_data/run1_table1_950/scores.csv --out report/figures/density.png
    python figures/make_failure_figure.py      # then copy figures/failure_cases.png here
    python figures/make_view_figures.py        # then copy all_views.png and view_jigsaw_pieces.png here

The random samples are listed in `report_data/random_samples/picks.csv` (chosen with a fixed seed from the
Table 1 run, not by hand).
