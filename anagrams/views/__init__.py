"""Views for visual anagrams.

Usage:
    from anagrams.views import get_view
    view = get_view("vflip")
    x_t = view.forward(x)          # x is [B, C, H, W]
    eps_back = view.inverse(eps)

For IF's 6 channel output use view.inverse on the noise (first 3 channels)
and view.inverse_variance on the variance (last 3). They only differ for negate.
"""
from .basic import HFlip, Identity, Negate, Rot90, Rot180, Rot270, VFlip
from .invalid import Rot45, Scale15
from .jigsaw import Jigsaw
from .permute import PermuteView
from .shuffle import PatchShuffle

VIEWS = {
    "identity": Identity,
    "vflip": VFlip,
    "hflip": HFlip,
    "rot90": Rot90,
    "rot180": Rot180,
    "rot270": Rot270,
    "negate": Negate,
    "patch_shuffle": PatchShuffle,
    "jigsaw": Jigsaw,
}

# these two are supposed to fail
INVALID_VIEWS = {
    "scale15": Scale15,
    "rot45": Rot45,
}


def get_view(name, **kwargs):
    if name in VIEWS:
        return VIEWS[name](**kwargs)
    if name in INVALID_VIEWS:
        return INVALID_VIEWS[name](**kwargs)
    raise ValueError("unknown view: " + name)
