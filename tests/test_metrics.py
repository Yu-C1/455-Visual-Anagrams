"""Metric formulas, views and image conversion in anagrams/metrics.py. No CLIP download."""
import pytest
import torch

from anagrams.metrics import (
    Identity, VFlip, alignment, apply_view, concealment, get_views, pil_to_tensor, tensor_to_pil,
)
from conftest import bright_on_top

TAU = 0.01


def test_alignment_is_the_worst_diagonal_entry():
    S = torch.tensor([[0.30, 0.90], [0.10, 0.25]])
    assert alignment(S) == pytest.approx(0.25)


def test_concealment_is_chance_when_views_are_indistinguishable():
    assert concealment(torch.full((2, 2), 0.3), TAU) == pytest.approx(0.5)
    assert concealment(torch.full((4, 4), 0.3), TAU) == pytest.approx(0.25)


def test_concealment_is_one_when_every_view_picks_its_own_prompt():
    assert concealment(torch.tensor([[0.30, 0.10], [0.10, 0.30]]), TAU) == pytest.approx(1.0, abs=1e-6)


def test_concealment_is_zero_when_views_pick_the_wrong_prompt():
    assert concealment(torch.tensor([[0.10, 0.30], [0.30, 0.10]]), TAU) == pytest.approx(0.0, abs=1e-6)


def test_concealment_averages_both_softmax_directions():
    # Over prompts (rows): diagonal (1, 0, 1), trace 2. Over views (columns):
    # column 0 ties views 0 and 1 (0.5), column 1 ties all three (1/3), column 2
    # picks view 2 (1), trace 11/6. Different traces, so both directions count.
    S = torch.tensor([[0.30, 0.10, 0.10], [0.30, 0.10, 0.10], [0.10, 0.10, 0.30]])
    assert concealment(S, TAU) == pytest.approx(0.5 * (2 + 11 / 6) / 3, abs=1e-6)


def test_metrics_need_a_square_matrix():
    S = torch.rand(1, 2)
    with pytest.raises(ValueError):
        alignment(S)
    with pytest.raises(ValueError):
        concealment(S, TAU)


def test_image_conversion_round_trips():
    x = torch.randint(0, 256, (1, 3, 32, 48)).float() / 127.5 - 1
    assert torch.equal(pil_to_tensor(tensor_to_pil(x)), x)


def test_vflip_moves_top_row_to_bottom_and_undoes_itself():
    x = torch.randn(2, 3, 8, 8)
    assert torch.equal(VFlip().forward(x)[:, :, -1], x[:, :, 0])
    assert torch.equal(VFlip().inverse(VFlip().forward(x)), x)
    assert torch.equal(Identity().forward(x), x)


def test_apply_view_takes_view_objects_and_plain_functions():
    x = torch.randn(1, 3, 4, 4)
    assert torch.equal(apply_view(VFlip(), x), torch.flip(x, dims=[2]))
    assert torch.equal(apply_view(lambda t: -t, x), -x)


def test_get_views_rejects_unknown_names():
    assert [type(v) for v in get_views(["identity", "vflip"])] == [Identity, VFlip]
    with pytest.raises(ValueError):
        get_views(["rot90"])


def test_scorer_applies_each_view_before_scoring(fake_scorer):
    S = fake_scorer.score_matrix(bright_on_top(), get_views(["identity", "vflip"]), ["top", "bottom"])
    assert S.shape == (2, 2)
    assert S[0, 0] > 0.99 and S[1, 1] > 0.99
    assert S[0, 1] < 0.01 and S[1, 0] < 0.01
    assert alignment(S) > 0.99
    assert concealment(S, fake_scorer.temperature) == pytest.approx(1.0, abs=1e-3)


def test_scorer_handles_several_images_and_non_square_prompt_lists(fake_scorer):
    images = [bright_on_top(), bright_on_top().rotate(180)]
    out = fake_scorer.score_matrices(images, get_views(["identity"]), [["top", "bottom"], ["top", "bottom"]])
    assert [S.shape for S in out] == [(1, 2), (1, 2)]
    assert out[0][0, 0] > out[0][0, 1]
    assert out[1][0, 1] > out[1][0, 0]
