"""Simple views: identity, flips, rotations, color inversion.

For the permutation ones we flip/rotate an index grid instead of the image,
which gives the perm directly.
"""
import torch

from .permute import PermuteView, index_grid


class Identity(PermuteView):
    name = "identity"

    def make_perm(self, size):
        return index_grid(size).flatten()


class VFlip(PermuteView):
    name = "vflip"

    def make_perm(self, size):
        return torch.flip(index_grid(size), dims=[0]).flatten()


class HFlip(PermuteView):
    name = "hflip"

    def make_perm(self, size):
        return torch.flip(index_grid(size), dims=[1]).flatten()


# rotations are counter-clockwise, same as torch.rot90
class Rot90(PermuteView):
    name = "rot90"

    def make_perm(self, size):
        return torch.rot90(index_grid(size), 1).flatten()


class Rot180(PermuteView):
    name = "rot180"

    def make_perm(self, size):
        return torch.rot90(index_grid(size), 2).flatten()


class Rot270(PermuteView):
    name = "rot270"

    def make_perm(self, size):
        return torch.rot90(index_grid(size), 3).flatten()


class Negate:
    name = "negate"

    def forward(self, x):
        return -x

    def inverse(self, x):
        return -x

    def inverse_variance(self, v):
        # variance is always positive so we don't negate it
        # (the original paper code does the same thing)
        return v
