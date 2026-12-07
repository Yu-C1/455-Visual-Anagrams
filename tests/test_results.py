"""Folder scoring, the scores CSV, summaries, tables and the density estimate."""
import numpy as np
import pandas as pd
import pytest

from anagrams.metrics import get_views
from anagrams.results import (
    append_scores, done_keys, find_images, format_table, gaussian_kde_grid, paper_table,
    read_scores, score_folder, split_main_runs, summarize,
)
from conftest import bright_on_top

VIEWS = ["identity", "vflip"]
PAIRS = {
    "p_00": {"pair_id": "p_00", "dataset": "toy", "prompt_a": "top", "prompt_b": "bottom"},
    "p_01": {"pair_id": "p_01", "dataset": "toy", "prompt_a": "bottom", "prompt_b": "top"},
}


@pytest.fixture
def folder(tmp_path):
    for name in ["p_00_seed000.png", "p_00_seed001.png", "p_01_seed000.png"]:
        bright_on_top().save(tmp_path / name)
    (tmp_path / "config.json").write_text("{}")
    return str(tmp_path)


def score(scorer, folder, skip=frozenset(), pairs=PAIRS):
    return score_folder(scorer, folder, pairs, get_views(VIEWS), VIEWS,
                        setting="toy_run", method="ours", skip=skip, batch_size=2)


def test_find_images_parses_pair_and_seed(tmp_path):
    for name in ["cifar_07_seed003.png", "custom_12_seed10.JPG", "notes.txt", "cifar_07.png"]:
        (tmp_path / name).write_text("")
    found = [(p, s) for p, s, _ in find_images(str(tmp_path))]
    assert found == [("cifar_07", 3), ("custom_12", 10)]


def test_score_folder_scores_every_image(fake_scorer, folder):
    rows = score(fake_scorer, folder)
    assert [(r["pair_id"], r["seed"]) for r in rows] == [("p_00", 0), ("p_00", 1), ("p_01", 0)]
    good, bad = rows[0], rows[2]
    # p_00 asks for "top" upright: a good illusion. p_01 asks for the opposite: a failure, still kept.
    assert good["alignment"] > 0.99 and good["concealment"] > 0.99
    assert bad["alignment"] < 0.01 and bad["concealment"] < 0.01
    assert {"s_00", "s_01", "s_10", "s_11"} <= set(good)
    assert good["dataset"] == "toy" and good["clip_model"] == "fake/clip" and good["views"] == "identity+vflip"


def test_scores_csv_round_trips_and_rerun_skips_scored_images(fake_scorer, folder, tmp_path):
    csv = str(tmp_path / "out" / "scores.csv")
    append_scores(score(fake_scorer, folder), csv)
    scores = read_scores(csv)
    assert len(scores) == 3
    assert score(fake_scorer, folder, skip=done_keys(scores)) == []
    append_scores([], csv)
    assert len(read_scores(csv)) == 3


def test_unknown_pair_ids_are_an_error(fake_scorer, folder):
    with pytest.raises(ValueError):
        score(fake_scorer, folder, pairs={"p_00": PAIRS["p_00"]})


def test_summarize_reports_mean_and_quantiles():
    values = np.linspace(0.1, 1.0, 10)
    scores = pd.DataFrame({"dataset": "d", "method": "m", "alignment": values, "concealment": values / 2})
    row = summarize(scores).iloc[0]
    assert row["n"] == 10
    assert row["A"] == pytest.approx(0.55)
    assert row["A_0.9"] == pytest.approx(np.quantile(values, 0.9))
    assert row["C_0.95"] == pytest.approx(np.quantile(values / 2, 0.95))


def test_summarize_groups_separately():
    scores = pd.DataFrame({"dataset": ["a", "a", "b"], "method": "m",
                           "alignment": [0.1, 0.3, 0.9], "concealment": 0.5})
    out = summarize(scores)
    assert list(out["dataset"]) == ["a", "b"]
    assert list(out["A"]) == pytest.approx([0.2, 0.9])


def test_ablations_stay_out_of_the_main_runs():
    scores = pd.DataFrame({
        "setting": ["ours_cifar", "ablate_g3_cifar", "tancik_custom", "ours_quick_cifar"],
        "method": ["ours", "ours", "tancik", "ours"],
        "dataset": ["cifar", "cifar", "custom", "cifar"],
        "alignment": [0.3, 0.1, 0.2, 0.0], "concealment": 0.5,
    })
    main, others = split_main_runs(scores)
    assert list(main["setting"]) == ["ours_cifar", "tancik_custom"]
    assert others == ["ablate_g3_cifar", "ours_quick_cifar"]
    ours_cifar = summarize(main)
    assert ours_cifar[ours_cifar["method"] == "ours"]["A"].item() == pytest.approx(0.3)


def test_paper_tables_hold_the_published_numbers():
    t1 = paper_table(1)
    assert len(t1) == 6
    ours_cifar = t1[(t1["dataset"] == "cifar") & (t1["method"] == "ours")].iloc[0]
    assert (ours_cifar["A"], ours_cifar["C"], ours_cifar["n"]) == (0.287, 0.624, 450)
    assert len(paper_table(2)) == 7


def test_format_table_markdown_and_latex():
    df = pd.DataFrame({"method": ["ours"], "n": [3], "A": [0.28712]})
    md = format_table(df)
    assert md.splitlines()[0] == "| method | n | A |"
    assert "0.287" in md
    tex = format_table(df, "latex")
    assert tex.startswith(r"\begin{tabular}{lrr}")
    assert r"ours & 3 & 0.287 \\" in tex


def test_kde_integrates_to_one_and_peaks_at_the_data():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.3, 0.02, 400), rng.normal(0.25, 0.02, 400)
    grid_x, grid_y = np.linspace(0.1, 0.5, 200), np.linspace(0.05, 0.45, 200)
    density = gaussian_kde_grid(x, y, grid_x, grid_y)
    assert density.shape == (200, 200)
    cell = (grid_x[1] - grid_x[0]) * (grid_y[1] - grid_y[0])
    assert density.sum() * cell == pytest.approx(1.0, abs=0.02)
    iy, ix = np.unravel_index(density.argmax(), density.shape)
    assert abs(grid_x[ix] - 0.3) < 0.01 and abs(grid_y[iy] - 0.25) < 0.01
