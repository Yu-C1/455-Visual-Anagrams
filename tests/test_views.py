import pytest
import torch
import torch.nn.functional as F

from anagrams.views import INVALID_VIEWS, VIEWS, PermuteView, get_view
from anagrams.views.jigsaw import CENTERS, CORNERS, E_EDGES, F_EDGES, make_piece_map

VALID = list(VIEWS.keys())
INVALID = list(INVALID_VIEWS.keys())
PERMUTE = [name for name in VALID if isinstance(get_view(name), PermuteView)]


def noise_stats(y):
    # mean, std, and correlation between neighboring pixels (left-right and up-down)
    def corr(a, b):
        a = a.flatten() - a.mean()
        b = b.flatten() - b.mean()
        return ((a * b).mean() / (a.std() * b.std())).item()

    mean = y.mean().item()
    std = y.std().item()
    corr_h = corr(y[:, :, :, :-1], y[:, :, :, 1:])
    corr_v = corr(y[:, :, :-1, :], y[:, :, 1:, :])
    return mean, std, corr_h, corr_v


def looks_like_noise(y):
    mean, std, corr_h, corr_v = noise_stats(y)
    return abs(mean) < 0.01 and abs(std - 1) < 0.01 and abs(corr_h) < 0.02 and abs(corr_v) < 0.02


def random_noise(size):
    torch.manual_seed(0)
    return torch.randn(64, 3, size, size)


# check 1: inverse(forward(x)) == x

@pytest.mark.parametrize("size", [64, 256])
@pytest.mark.parametrize("name", VALID)
def test_inverse(name, size):
    view = get_view(name)
    for channels in [3, 6]:
        x = torch.rand(2, channels, size, size) * 2 - 1
        y = view.forward(x)
        assert y.shape == x.shape
        assert torch.equal(view.inverse(y), x)


def test_negate_keeps_variance():
    view = get_view("negate")
    v = torch.rand(2, 3, 64, 64)
    assert torch.equal(view.inverse_variance(v), v)


def test_views_change_the_image():
    x = torch.rand(1, 3, 64, 64)
    for name in VALID:
        if name != "identity":
            assert not torch.equal(get_view(name).forward(x), x), name


# check 2: noise should still look like standard gaussian noise

@pytest.mark.parametrize("size", [64, 256])
@pytest.mark.parametrize("name", VALID)
def test_noise_stays_noise(name, size):
    y = get_view(name).forward(random_noise(size))
    assert looks_like_noise(y), noise_stats(y)


# check 4: the invalid views should fail check 2

@pytest.mark.parametrize("size", [64, 256])
@pytest.mark.parametrize("name", INVALID)
def test_invalid_views_fail(name, size):
    y = get_view(name).forward(random_noise(size))
    assert not looks_like_noise(y), noise_stats(y)


def test_invalid_view_numbers():
    x = random_noise(64)
    mean, std, corr_h, corr_v = noise_stats(get_view("scale15").forward(x))
    assert abs(std - 1.5) < 0.01

    mean, std, corr_h, corr_v = noise_stats(get_view("rot45").forward(x))
    assert std < 0.9
    assert corr_h > 0.1 and corr_v > 0.1


# check 3: perm is a real permutation

@pytest.mark.parametrize("size", [64, 256])
@pytest.mark.parametrize("name", PERMUTE)
def test_perm_is_permutation(name, size):
    perm = get_view(name).make_perm(size)
    assert torch.equal(torch.sort(perm).values, torch.arange(size * size))


def test_flips_and_rotations_match_torch():
    x = torch.rand(2, 3, 64, 64)
    assert torch.equal(get_view("vflip").forward(x), torch.flip(x, dims=[2]))
    assert torch.equal(get_view("hflip").forward(x), torch.flip(x, dims=[3]))
    assert torch.equal(get_view("rot90").forward(x), torch.rot90(x, 1, dims=[2, 3]))
    assert torch.equal(get_view("rot180").forward(x), torch.rot90(x, 2, dims=[2, 3]))
    assert torch.equal(get_view("rot270").forward(x), torch.rot90(x, 3, dims=[2, 3]))


# 64x64 and 256x256 should be the same shuffle

@pytest.mark.parametrize("name", PERMUTE)
def test_same_shuffle_at_64_and_256(name):
    view = get_view(name)
    x = torch.rand(1, 3, 64, 64)
    big = F.interpolate(x, scale_factor=4, mode="nearest")
    assert torch.equal(view.forward(big), F.interpolate(view.forward(x), scale_factor=4, mode="nearest"))


def test_patch_shuffle_moves_whole_patches():
    view = get_view("patch_shuffle")
    # image where each 16x16 patch is filled with its patch number
    patch_ids = torch.arange(16).float().reshape(1, 1, 4, 4)
    x = F.interpolate(patch_ids, scale_factor=16, mode="nearest")
    y = view.forward(x)
    for i in range(16):
        r, c = i // 4, i % 4
        patch = y[0, 0, r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
        assert (patch == view.patch_perm[i]).all()


# jigsaw

def test_slot_lists_are_rotations():
    # rotating the grid by 90 degrees moves cell (r, c) to (3 - c, r)
    for group in [CORNERS, CENTERS, E_EDGES, F_EDGES]:
        for k in range(4):
            r, c = group[k]
            assert group[(k + 1) % 4] == (3 - c, r)


def test_jigsaw_pieces_have_tabs():
    pieces = torch.tensor(make_piece_map())
    rows = torch.arange(64).reshape(-1, 1)
    cols = torch.arange(64).reshape(1, -1)
    squares = (rows // 16) * 4 + (cols // 16)
    assert (pieces != squares).any()


def test_jigsaw_same_type_pieces_same_size():
    counts = torch.bincount(torch.tensor(make_piece_map()).flatten(), minlength=16)
    for group in [CORNERS, CENTERS, E_EDGES + F_EDGES]:
        sizes = [counts[r * 4 + c].item() for r, c in group]
        assert len(set(sizes)) == 1, sizes


def test_jigsaw_only_swaps_same_type():
    view = get_view("jigsaw")
    for group in [CORNERS, CENTERS, E_EDGES + F_EDGES]:
        for cell in group:
            assert view.dest[cell] in group
            assert view.dest[cell] != cell


def test_jigsaw_pieces_fit_new_slots():
    # color every pixel by its piece number, apply the jigsaw, and check that
    # each slot is now filled by exactly one whole piece (the one sent there)
    view = get_view("jigsaw")
    pieces = torch.tensor(make_piece_map())
    moved = view.forward(pieces.float().reshape(1, 1, 64, 64))[0, 0].long()
    for cell, new_cell in view.dest.items():
        slot = moved[pieces == new_cell[0] * 4 + new_cell[1]]
        assert (slot == cell[0] * 4 + cell[1]).all()


def test_unknown_view():
    with pytest.raises(ValueError):
        get_view("not_a_view")


def test_names():
    for name in VALID + INVALID:
        assert get_view(name).name == name
